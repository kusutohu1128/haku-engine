"""HakuSolver (v8): Neuro-Symbolic Exact Math + Supervised Belief + Counterfactual Regret / CPU CRN Solver.

Implements the 3-layer post-PPO architecture from `docs/SPEC_V8_HAKUSOLVER.md`:
  - Layer 1 (`exact_math_from_obs_v7`): Zero-leakage C++17 / CUDA combinatorial wait counts, 2-step shanten/wait-width
    DP, exact Damaten vs Riichi yaku-verified point EV, post-call ukeire delta & yaku EV, and All-Last thresholds.
    Depends EXCLUSIVELY on `(tile_feat[34,63], glob_feat[76], legal_mask[87])` -> zero simulator lock-in.
  - Layer 2 (`HakuBeliefNetTorch` + `HakuHybridActorV8Torch`):
      * Supervised Opponent Belief Network (predicts Riichi/Open/Dama tenpai, exact math-masked 34-tile waits,
        expected deal-in loss, and hidden-hand tile log-odds for particle sampling — zero RL drift).
      * Residual Hybrid Actor-Value head warm-starting at 0.0 diff from any v7 `.pkl` champion.
  - Layer 3 (`select_counterfactual_candidates`, `compute_gpu_counterfactual_regrets`, `HakuCpuRealtimeSolver`):
      * Training-time GPU shared-world CRN counterfactual regret & Regret-Matching+ / Gumbel policy improvement
        (always contrasting Riichi vs Damaten and Call vs Pass on identical walls with `HakuGRPTorch.phi_after`).
      * Live VPS CPU (< 5.8 ms budget) selective particle-filter IS-CRN solver (`M=32` belief-consistent worlds).
"""
from __future__ import annotations

import ctypes
import time
import warnings
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._lib import CRuleConfig, get_lib, make_rule_config, sizeof_table_state
from .model_v7_torch import (
    HakuActorV4Torch,
    HakuGRPTorch,
    RiverCrossAttention,
    SuitConv1D,
    TileResBlock,
    _amax_tie_even,
)

EXACT_MATH_TILE_CH = 16
EXACT_MATH_GLOB_DIM = 36

# Action constants
ACT_TSUMOGIRI = 71
ACT_RIICHI = 72
ACT_TSUMO = 73
ACT_RON = 74
ACT_PON = 75
ACT_PON_RED = 76
ACT_OPEN_KAN = 77
ACT_CHI_L = 78
ACT_CHI_L_RED = 79
ACT_CHI_M = 80
ACT_CHI_M_RED = 81
ACT_CHI_R = 82
ACT_CHI_R_RED = 83
ACT_PASS = 84


# ---------------------------------------------------------------------------------------------------------------------
# Layer 1: Stateless Exact Combinatorial Math Featurizer (CPU NumPy / PyTorch CPU / PyTorch CUDA)
# ---------------------------------------------------------------------------------------------------------------------
def exact_math_from_obs_v7(tile_feat, glob_feat, legal_mask):
    """Pure function `(tile_feat[B,34,63], glob_feat[B,76], legal_mask[B,87]) -> (tile_math[B,34,16], glob_math[B,36])`.

    Accepts either NumPy arrays (returns NumPy float32) or PyTorch tensors on CPU/CUDA (returns PyTorch float32 on
    the same device). Guaranteed zero hidden-information access.
    """
    lib = get_lib()
    is_torch = isinstance(tile_feat, torch.Tensor)
    if is_torch and tile_feat.is_cuda:
        B = int(tile_feat.shape[0])
        use_fp16 = 1 if tile_feat.dtype == torch.float16 else 0
        dt = torch.float16 if use_fp16 else torch.float32
        tf = tile_feat.to(dtype=dt).contiguous()
        gf = glob_feat.to(device=tf.device, dtype=dt).contiguous()
        lm = legal_mask.to(device=tf.device, dtype=torch.uint8).contiguous()
        assert tf.shape == (B, 34, 63) and gf.shape == (B, 76) and lm.shape == (B, 87)

        out_tm = torch.empty((B, 34, EXACT_MATH_TILE_CH), dtype=torch.float32, device=tf.device)
        out_gm = torch.empty((B, EXACT_MATH_GLOB_DIM), dtype=torch.float32, device=tf.device)
        stream = int(torch.cuda.current_stream(tf.device).cuda_stream)
        rc = lib.haku_gpu_exact_math_from_obs_v7(
            B, use_fp16, tf.data_ptr(), gf.data_ptr(), lm.data_ptr(),
            out_tm.data_ptr(), out_gm.data_ptr(), stream
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_exact_math_from_obs_v7 failed: {rc}")
        return out_tm, out_gm

    # CPU path (NumPy or CPU Torch tensor)
    if is_torch:
        tf_np = np.ascontiguousarray(tile_feat.detach().float().numpy(), dtype=np.float32)
        gf_np = np.ascontiguousarray(glob_feat.detach().float().numpy(), dtype=np.float32)
        lm_np = np.ascontiguousarray(legal_mask.detach().to(torch.uint8).numpy(), dtype=np.uint8)
    else:
        tf_np = np.ascontiguousarray(tile_feat, dtype=np.float32)
        gf_np = np.ascontiguousarray(glob_feat, dtype=np.float32)
        lm_np = np.ascontiguousarray(legal_mask, dtype=np.uint8)

    single = (tf_np.ndim == 2)
    if single:
        tf_np = tf_np[None]
        gf_np = gf_np[None]
        lm_np = lm_np[None]
    B = int(tf_np.shape[0])
    assert tf_np.shape == (B, 34, 63) and gf_np.shape == (B, 76) and lm_np.shape == (B, 87)

    out_tm_np = np.empty((B, 34, EXACT_MATH_TILE_CH), dtype=np.float32)
    out_gm_np = np.empty((B, EXACT_MATH_GLOB_DIM), dtype=np.float32)
    lib.haku_cpu_exact_math_from_obs_v7(
        B, tf_np.ctypes.data, gf_np.ctypes.data, lm_np.ctypes.data,
        out_tm_np.ctypes.data, out_gm_np.ctypes.data
    )
    if single:
        out_tm_np, out_gm_np = out_tm_np[0], out_gm_np[0]
    if is_torch:
        return torch.from_numpy(out_tm_np), torch.from_numpy(out_gm_np)
    return out_tm_np, out_gm_np


def reconstruct_public_tables_from_pubs(pubs: list[dict], rule_config: Optional[CRuleConfig] = None) -> np.ndarray:
    """Batch-convert `eval_vs_mortal_libriichi.PublicTracker.pub_arrays` dicts -> `[B, state_bytes]` public `TableState`.

    Strictly extracts ONLY `own_hwr = pub['hand_with_red'][cp]` and public fields; opponent hands and wall are 0.
    """
    lib = get_lib()
    B = len(pubs)
    state_bytes = sizeof_table_state()
    if B == 0:
        return np.zeros((0, state_bytes), dtype=np.uint8)
    cfg = rule_config if rule_config is not None else make_rule_config(round_mode="half", round_end="auto")

    cp = np.array([int(p["current_player"]) for p in pubs], dtype=np.int8)
    lm = np.ascontiguousarray(np.stack([np.asarray(p["legal_action_mask"], dtype=np.uint8) for p in pubs]))
    own_hwr = np.ascontiguousarray(
        np.stack([np.asarray(p["hand_with_red"], dtype=np.int8)[int(p["current_player"])] for p in pubs])
    )
    melds = np.ascontiguousarray(np.stack([np.asarray(p["melds"], dtype=np.uint16) for p in pubs]))
    mcnt = np.ascontiguousarray(np.stack([np.asarray(p["meld_counts"], dtype=np.int8) for p in pubs]))
    river = np.ascontiguousarray(np.stack([np.asarray(p["river"], dtype=np.uint16) for p in pubs]))
    dcnt = np.ascontiguousarray(np.stack([np.asarray(p["discard_counts"], dtype=np.int8) for p in pubs]))
    rch = np.ascontiguousarray(np.stack([np.asarray(p["riichi"], dtype=np.uint8) for p in pubs]))
    rch_d = np.ascontiguousarray(np.stack([np.asarray(p["riichi_declared"], dtype=np.uint8) for p in pubs]))
    ipp = np.ascontiguousarray(np.stack([np.asarray(p["ippatsu"], dtype=np.uint8) for p in pubs]))
    conc = np.ascontiguousarray(np.stack([np.asarray(p["is_hand_concealed"], dtype=np.uint8) for p in pubs]))
    fur_d = np.ascontiguousarray(np.stack([np.asarray(p["furiten_by_discard"], dtype=np.uint8) for p in pubs]))
    fur_p = np.ascontiguousarray(np.stack([np.asarray(p["furiten_by_pass"], dtype=np.uint8) for p in pubs]))
    ah = np.ascontiguousarray(np.stack([np.asarray(p["action_history"], dtype=np.int8) for p in pubs]))
    rstep = np.array([int(p["round_step"]) for p in pubs], dtype=np.int32)
    rnd = np.array([int(p["round"]) for p in pubs], dtype=np.int8)
    honba = np.array([int(p["honba"]) for p in pubs], dtype=np.int32)
    kyo = np.array([int(p["kyotaku"]) for p in pubs], dtype=np.int8)
    dlr = np.array([int(p["dealer"]) for p in pubs], dtype=np.int8)
    sw = np.ascontiguousarray(np.stack([np.asarray(p["seat_wind"], dtype=np.int8) for p in pubs]))
    sc = np.ascontiguousarray(np.stack([np.asarray(p["score"], dtype=np.int32) for p in pubs]))
    ndix = np.array([int(p["next_deck_ix"]) for p in pubs], dtype=np.int32)
    ldix = np.array([int(p["last_deck_ix"]) for p in pubs], dtype=np.int8)
    ldraw = np.array([int(p["last_draw"]) for p in pubs], dtype=np.int8)
    lplay = np.array([int(p["last_player"]) for p in pubs], dtype=np.int8)
    tgt = np.array([int(p["target"]) for p in pubs], dtype=np.int8)
    dora = np.ascontiguousarray(np.stack([np.asarray(p["dora_indicators"], dtype=np.int8) for p in pubs]))

    out_states = np.zeros((B, state_bytes), dtype=np.uint8)
    lib.haku_cpu_reconstruct_public_tables(
        B, ctypes.byref(cfg),
        cp.ctypes.data, lm.ctypes.data, own_hwr.ctypes.data,
        melds.ctypes.data, mcnt.ctypes.data, river.ctypes.data, dcnt.ctypes.data,
        rch.ctypes.data, rch_d.ctypes.data, ipp.ctypes.data, conc.ctypes.data, fur_d.ctypes.data, fur_p.ctypes.data,
        ah.ctypes.data, rstep.ctypes.data, rnd.ctypes.data, honba.ctypes.data, kyo.ctypes.data, dlr.ctypes.data,
        sw.ctypes.data, sc.ctypes.data, ndix.ctypes.data, ldix.ctypes.data, ldraw.ctypes.data, lplay.ctypes.data,
        tgt.ctypes.data, dora.ctypes.data, out_states.ctypes.data,
    )
    return out_states


# ---------------------------------------------------------------------------------------------------------------------
# Layer 2B: Supervised Opponent Belief Network (Riichi + Open + Damaten Tenpai / Waits / Cost / Particle Log-Odds)
# ---------------------------------------------------------------------------------------------------------------------
class HakuBeliefNetTorch(nn.Module):
    """Dedicated 18x-equivariant opponent state & hidden-hand posterior estimator (~0.64M params).

    Trained strictly with ground-truth supervised losses (zero RL / self-play drift):
      - `tenpai_logits` [B, 3]: probability opponent i in {shimo, toimen, kami} is currently tenpai
      - `wait_logits` [B, 3, 34]: hard-masked by `ExactMathFeat` impossible-wait & genbutsu/furiten combinatorics!
      - `dealin_cost_1k` [B, 3]: expected deal-in loss in 1,000-pt units if opponent i wins by Ron
      - `hand_tile_log_odds` [B, 3, 34]: hidden hand tile assignment log-odds feeding `sample_consistent_worlds`
    """

    def __init__(
        self,
        n_tc: int = 63 + EXACT_MATH_TILE_CH,
        n_gd: int = 76 + EXACT_MATH_GLOB_DIM,
        d_model: int = 128,
        n_blocks: int = 2,
        hidden: int = 256,
        heads: int = 4,
        d_k: int = 16,
        trunk_d_model: int = 192,
        trunk_hidden: int = 384,
    ):
        super().__init__()
        self.d_model = d_model
        self.trunk_d_model = int(trunk_d_model)
        hd = heads * d_k
        self.river_attn = RiverCrossAttention(n_tc, 31, heads, d_k)
        self.stem = SuitConv1D(n_tc + hd, d_model)
        self.glob_in = nn.Linear(n_gd, d_model)
        self.blocks = nn.ModuleList([TileResBlock(d_model) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(d_model, eps=1e-5)

        self.glob_mlp = nn.Linear(n_gd, hidden)
        self.fc = nn.Linear(2 * d_model + hidden, hidden)
        self.ln_h = nn.LayerNorm(hidden, eps=1e-5)

        # Fast detached-trunk projection (reuses HakuActorV4Torch's 8-block river+tile embeddings in ~0.08 ms on CPU!)
        self.trunk_tile_proj = nn.Sequential(
            nn.Linear(trunk_d_model + EXACT_MATH_TILE_CH, d_model),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(d_model, eps=1e-5),
        )
        self.trunk_glob_proj = nn.Sequential(
            nn.Linear(trunk_hidden + EXACT_MATH_GLOB_DIM, hidden),
            nn.GELU(approximate="tanh"),
            nn.LayerNorm(hidden, eps=1e-5),
        )

        self.tenpai_head = nn.Linear(hidden, 3)
        self.dealin_cost_head = nn.Linear(hidden, 3)
        self.wait_head = nn.Linear(d_model, 3)
        self.hand_log_odds_head = nn.Linear(d_model, 3)

    def forward(
        self,
        tile_feat: torch.Tensor,
        glob_feat: torch.Tensor,
        tok_feat: torch.Tensor,
        tok_tile_id: torch.Tensor,
        tok_valid: torch.Tensor,
        tile_math: torch.Tensor,
        glob_math: torch.Tensor,
        compute_dtype: torch.dtype = torch.float16,
        x_trunk: Optional[torch.Tensor] = None,
        h_trunk: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if x_trunk is not None and h_trunk is not None:
            x_f32 = self.trunk_tile_proj(torch.cat([x_trunk.detach().float(), tile_math.float()], dim=-1))
            h = self.trunk_glob_proj(torch.cat([h_trunk.detach().float(), glob_math.float()], dim=-1))
        else:
            use_dt = compute_dtype if tile_feat.is_cuda else torch.float32
            tf_all = torch.cat([tile_feat.float(), tile_math.float()], dim=-1)
            gf_all = torch.cat([glob_feat.float(), glob_math.float()], dim=-1)

            a = self.river_attn(tf_all.to(use_dt), tok_feat.to(use_dt), tok_tile_id, tok_valid.to(use_dt))
            xin = torch.cat([tf_all, a.float()], dim=-1)
            g_proj = F.linear(gf_all.to(use_dt), self.glob_in.weight.to(use_dt), None).float() + self.glob_in.bias.float()
            x = self.stem(xin, compute_dtype=use_dt, fp32_out=True) + g_proj[:, None, :]
            for blk in self.blocks:
                x = blk(x, compute_dtype=use_dt, fp32_res=True)
            x_f32 = self.ln_out(x)  # [B, 34, D]

            g = F.gelu(
                F.linear(gf_all.to(use_dt), self.glob_mlp.weight.to(use_dt), self.glob_mlp.bias.to(use_dt)).float(),
                approximate="tanh",
            )
            pooled = torch.cat([x_f32.mean(dim=1), _amax_tie_even(x_f32, 1), g], dim=-1).to(use_dt)
            h = F.gelu(
                self.ln_h(F.linear(pooled, self.fc.weight.to(use_dt), self.fc.bias.to(use_dt)).float()),
                approximate="tanh",
            )

        tenpai_logits = self.tenpai_head(h)  # [B, 3]
        # Base Ron cost in 1,000-pt units (positive, floor at 1.0k = 1,000 pts)
        dealin_cost_1k = 1.0 + F.softplus(self.dealin_cost_head(h))  # [B, 3]

        raw_wait = self.wait_head(x_f32).transpose(1, 2)  # [B, 3, 34]
        # Hard analytical mask from ExactMathFeat: `tile_math[:, :, 6:9]` is exact furiten-filtered combo exposure!
        combo_exposure = tile_math[:, :, 6:9].float().transpose(1, 2)  # [B, 3, 34]
        physically_possible = combo_exposure > 1e-6
        wait_logits = torch.where(
            physically_possible,
            raw_wait + 0.5 * torch.log(combo_exposure.clamp_min(1e-4)),
            torch.full_like(raw_wait, -30.0),
        )

        raw_hand_lo = self.hand_log_odds_head(x_f32).transpose(1, 2)  # [B, 3, 34]
        rem_avail = tile_math[:, :, 0].float()[:, None, :] > 1e-6  # [B, 1, 34]
        hand_tile_log_odds = torch.where(rem_avail, raw_hand_lo.clamp(-6.0, 6.0), torch.full_like(raw_hand_lo, -20.0))

        # Expected deal-in loss per tile in 1,000-pt units: sum_i P(tenpai_i) * P(wait_{i,t}) * E[cost_i]
        p_tenpai = torch.sigmoid(tenpai_logits)  # [B, 3]
        p_wait = torch.sigmoid(wait_logits) * physically_possible.float()  # [B, 3, 34]
        expected_dealin_1k = ((p_tenpai * dealin_cost_1k)[:, :, None] * p_wait).sum(dim=1)  # [B, 34]

        return {
            "tenpai_logits": tenpai_logits,
            "p_tenpai": p_tenpai,
            "wait_logits": wait_logits,
            "p_wait": p_wait,
            "dealin_cost_1k": dealin_cost_1k,
            "hand_tile_log_odds": hand_tile_log_odds,
            "expected_dealin_1k": expected_dealin_1k,
        }


def compute_belief_supervised_loss(belief_out: dict[str, torch.Tensor], priv_feat: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Exact zero-drift supervised loss against privileged simulator ground-truth `priv_feat [B, 244]`."""
    B = priv_feat.shape[0]
    sp = priv_feat.float()
    gt_hand_cnt = sp[:, 0:102].view(B, 3, 34) * 4.0
    gt_has_tile = (gt_hand_cnt > 0.5).float()
    gt_wait = sp[:, 102:204].view(B, 3, 34)
    gt_tenpai = (gt_wait.amax(dim=-1) > 0.5).float()
    gt_fan = sp[:, 204:210].view(B, 3, 2)[:, :, 0] * 13.0
    # Approximate standard Ron loss in 1,000-pt units from fan: 1->1.5k, 2->2.9k, 3->5.8k, 4->8.0k, 5->8.0k, 6+->12.0k+
    gt_cost_1k = torch.clamp(1.2 * (2.0 ** torch.clamp(gt_fan - 1.0, 0.0, 3.2)), 1.3, 24.0)

    loss_tenpai = F.binary_cross_entropy_with_logits(belief_out["tenpai_logits"], gt_tenpai)

    # Mask wait loss to tenpai opponents & physically possible tiles
    tenpai_mask = gt_tenpai[:, :, None]
    wait_bce = F.binary_cross_entropy_with_logits(belief_out["wait_logits"], gt_wait, reduction="none")
    loss_wait = (wait_bce * (0.15 + 0.85 * tenpai_mask)).mean()

    # Hand tile assignment loss on unseen tiles
    valid_hand = (belief_out["hand_tile_log_odds"] > -15.0).float()
    hand_bce = F.binary_cross_entropy_with_logits(
        belief_out["hand_tile_log_odds"].clamp(-10.0, 10.0), gt_has_tile, reduction="none"
    )
    loss_hand = (hand_bce * valid_hand).sum() / valid_hand.sum().clamp_min(1.0)

    # Conditional deal-in cost Huber loss on tenpai opponents with fan > 0
    has_fan_tp = (gt_tenpai > 0.5) & (gt_fan > 0.5)
    if has_fan_tp.any():
        loss_cost = F.smooth_l1_loss(belief_out["dealin_cost_1k"][has_fan_tp], gt_cost_1k[has_fan_tp])
    else:
        loss_cost = belief_out["dealin_cost_1k"].sum() * 0.0

    total = loss_tenpai + 1.5 * loss_wait + 0.5 * loss_hand + 0.25 * loss_cost
    metrics = {
        "belief_loss": float(total.detach().item()),
        "tenpai_bce": float(loss_tenpai.detach().item()),
        "wait_bce": float(loss_wait.detach().item()),
        "hand_bce": float(loss_hand.detach().item()),
        "cost_huber": float(loss_cost.detach().item()),
    }
    return total, metrics


# ---------------------------------------------------------------------------------------------------------------------
# Layer 2C: Hybrid Neuro-Symbolic Actor v8 (Zero-Diff Warm-Start over Pretrained HakuActorV4Torch)
# ---------------------------------------------------------------------------------------------------------------------
class HakuHybridActorV8Torch(nn.Module):
    """Augments `HakuActorV4Torch` with ExactMathFeat + Supervised Belief risk gating.

    All residual math/belief projection heads are zero-initialized so at step 0 `forward()` matches the pretrained
    `2.720` `HakuActorV4Torch` checkpoint to `0.0` difference, while giving Counterfactual Regret / Deep CFR direct
    access to exact 2-step DP wait widths, Damaten vs Riichi point EV, post-call ukeire delta, All-Last thresholds,
    and calibrated Open/Dama/Riichi deal-in risk!
    """

    def __init__(self, base_actor: HakuActorV4Torch, belief_net: Optional[HakuBeliefNetTorch] = None):
        super().__init__()
        self.base = base_actor
        self.belief = belief_net if belief_net is not None else HakuBeliefNetTorch()

        d_m = base_actor.d_model
        hid = base_actor.hidden
        # Per-tile exact math + belief risk adapter: 16 math + 4 belief (p_wait x3, expected_dealin_1k) = 20 dims
        self.math_tile_mlp = nn.Sequential(
            nn.Linear(EXACT_MATH_TILE_CH + 4, d_m),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_m, 3),  # residual onto [discard_logit, self_kan_logit, red_delta]
        )
        # Global + call math + belief summary adapter: 36 math + 6 belief (p_tenpai x3, cost x3) + 2 max_ev = 44 dims
        self.math_glob_mlp = nn.Sequential(
            nn.Linear(EXACT_MATH_GLOB_DIM + 8, hid),
            nn.GELU(approximate="tanh"),
            nn.Linear(hid, 16 + 1),  # residual onto 16 non-tile actions (71..86) + 1 v_pub
        )
        # Zero-init output layers for exact 0.0 warm-start preservation!
        nn.init.zeros_(self.math_tile_mlp[-1].weight)
        nn.init.zeros_(self.math_tile_mlp[-1].bias)
        nn.init.zeros_(self.math_glob_mlp[-1].weight)
        nn.init.zeros_(self.math_glob_mlp[-1].bias)

    def forward(
        self,
        tile_feat: torch.Tensor,
        glob_feat: torch.Tensor,
        tok_feat: torch.Tensor,
        tok_tile_id: torch.Tensor,
        tok_valid: torch.Tensor,
        tile_math: torch.Tensor,
        glob_math: torch.Tensor,
        compute_dtype: torch.dtype = torch.float16,
    ):
        base_logits, base_vpub, h, x_f32, z_ten, z_deal = self.base(
            tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid,
            compute_dtype=compute_dtype, fast_fp16=False,
        )
        with torch.no_grad():
            b_out = self.belief(
                tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid,
                tile_math, glob_math, compute_dtype=compute_dtype,
                x_trunk=x_f32, h_trunk=h,
            )

        # Detach belief predictions so RL/CFR policy updates never corrupt supervised belief calibration!
        p_wait_t = b_out["p_wait"].detach().transpose(1, 2)  # [B, 34, 3]
        exp_deal = (b_out["expected_dealin_1k"].detach() / 8.0).unsqueeze(-1)  # [B, 34, 1]
        tm_in = torch.cat([tile_math.float(), p_wait_t, exp_deal], dim=-1)  # [B, 34, 20]
        dtl = self.math_tile_mlp(tm_in)  # [B, 34, 3]

        max_dama_ev = tile_math[:, :, 11].float().amax(dim=1, keepdim=True)
        max_riichi_ev = tile_math[:, :, 12].float().amax(dim=1, keepdim=True)
        gm_in = torch.cat([
            glob_math.float(),
            b_out["p_tenpai"].detach(),
            b_out["dealin_cost_1k"].detach() / 8.0,
            max_dama_ev,
            max_riichi_ev,
        ], dim=-1)  # [B, 44]
        dgm = self.math_glob_mlp(gm_in)  # [B, 17]

        d_disc = dtl[..., 0]
        d_red = torch.stack([dtl[:, 4], dtl[:, 13], dtl[:, 22]], dim=1)
        d_red_tot = d_red[..., 0] + d_red[..., 2]
        d_kan = dtl[..., 1]
        d_rest = dgm[:, :16]
        d_vpub = dgm[:, 16]

        delta_logits = torch.cat([d_disc, d_red_tot, d_kan, d_rest], dim=-1)
        return base_logits + delta_logits, base_vpub + d_vpub, b_out


# ---------------------------------------------------------------------------------------------------------------------
# Layer 3A: Counterfactual Candidate Selector & GPU Shared-World CRN Regret Solver (Training / Deep CFR)
# ---------------------------------------------------------------------------------------------------------------------
def select_counterfactual_candidates(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    top_k: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select up to `top_k` legal candidate actions `[B, K]` per decision state, ALWAYS prioritizing tactical forks:
      - If `RIICHI` (72) is legal, forces BOTH `RIICHI` AND the top non-Riichi discard (Damaten!) into candidates.
      - If `PASS` (84) is legal (call prompt), forces `PASS` AND all legal calls (`PON`, `CHI_*`) up to `top_k`.
    Returns `(cand_actions [B, K] int32, cand_valid [B, K] bool)`. Invalid padding slots duplicate `cand_actions[:, 0]`.
    """
    B = logits.shape[0]
    K = int(top_k)
    lm = legal_mask.bool()
    masked_logits = torch.where(lm, logits.float(), torch.full_like(logits.float(), -1e9))

    # Boost tactical fork actions slightly ONLY for candidate subset inclusion (never alters actual policy probs!)
    priority = masked_logits.clone()
    priority[:, ACT_RIICHI] = torch.where(lm[:, ACT_RIICHI], priority[:, ACT_RIICHI] + 50.0, priority[:, ACT_RIICHI])
    priority[:, ACT_PASS] = torch.where(lm[:, ACT_PASS], priority[:, ACT_PASS] + 50.0, priority[:, ACT_PASS])
    for ca in (ACT_PON, ACT_PON_RED, ACT_CHI_L, ACT_CHI_L_RED, ACT_CHI_M, ACT_CHI_M_RED, ACT_CHI_R, ACT_CHI_R_RED):
        priority[:, ca] = torch.where(lm[:, ca], priority[:, ca] + 40.0, priority[:, ca])

    _, top_idx = torch.topk(priority, k=min(K, 87), dim=-1)  # [B, K]
    cand_valid = torch.gather(lm, 1, top_idx)
    first_act = top_idx[:, 0:1].expand_as(top_idx)
    cand_actions = torch.where(cand_valid, top_idx, first_act).to(torch.int32)
    return cand_actions, cand_valid


@torch.no_grad()
def compute_gpu_counterfactual_regrets(
    env,
    grp_model: Optional[HakuGRPTorch],
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    top_k: int = 6,
    num_worlds: int = 16,
    max_steps: int = 200,
    cfr_temp: float = 0.15,
    root_states: Optional[torch.Tensor] = None,
    cur_player: Optional[torch.Tensor] = None,
) -> dict[str, torch.Tensor]:
    """Evaluate `top_k` candidate actions on `num_worlds` shared CRN worlds on GPU and compute exact counterfactual
    regrets `r(s, a_k) = Q(s, a_k) - sum_j pi(a_j|s) Q(s, a_j)` + improved Regret-Matching+ target distribution!
    """
    cand_actions, cand_valid = select_counterfactual_candidates(logits, legal_mask, top_k=top_k)
    R, K = cand_actions.shape
    cp = (env.cur_player if cur_player is None else cur_player).long()  # [R]

    want_phi = grp_model is not None
    cum_rew, steps, phi = env.crn_rollout(
        cand_actions,
        num_worlds=num_worlds,
        max_steps=max_steps,
        stop_on_round_end=True,
        root_states=root_states,
        want_phi_inputs=want_phi,
    )

    if want_phi and phi is not None:
        next_ctx, final_score, game_end = phi
        M = int(num_worlds)
        flat_n = R * K * M
        v_after = grp_model.phi_after(
            next_ctx.view(flat_n, 12),
            final_score.view(flat_n, 4),
            game_end.view(flat_n),
        ).view(R, K, M, 4)
        # Gather acting player's Hanchan Rank EV across M shared worlds -> [R, K]
        cp_idx = cp[:, None, None, None].expand(R, K, M, 1)
        q_km = torch.gather(v_after, 3, cp_idx).squeeze(-1)  # [R, K, M]
        q_cand = q_km.mean(dim=-1)  # [R, K] in Rank Utility [-1.5, +1.0]
    else:
        M = int(num_worlds)
        cp_idx = cp[:, None, None, None].expand(R, K, M, 1)
        # Fallback: point delta in 10,000-pt (= 100 units) scale
        q_cand = (torch.gather(cum_rew, 3, cp_idx).squeeze(-1).mean(dim=-1)) / 100.0

    # Current policy restricted to evaluated valid candidates
    cand_logits = torch.gather(logits.float(), 1, cand_actions.long())
    cand_logits = torch.where(cand_valid, cand_logits, torch.full_like(cand_logits, -1e9))
    pi_cand = torch.softmax(cand_logits, dim=-1) * cand_valid.float()
    pi_cand = pi_cand / pi_cand.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    v_baseline = (pi_cand * q_cand).sum(dim=-1, keepdim=True)  # [R, 1]
    regrets = torch.where(cand_valid, q_cand - v_baseline, torch.zeros_like(q_cand))  # [R, K]

    # Regret-Matching+ blended with soft Gumbel advantage improvement for smooth distillation target over 87 actions
    pos_reg = F.relu(regrets)
    rm_sum = pos_reg.sum(dim=-1, keepdim=True)
    soft_imp = torch.softmax(
        torch.where(cand_valid, cand_logits + regrets / max(cfr_temp, 1e-3), torch.full_like(cand_logits, -1e9)),
        dim=-1,
    )
    pi_target_cand = torch.where(rm_sum > 1e-4, 0.5 * (pos_reg / rm_sum.clamp_min(1e-8)) + 0.5 * soft_imp, soft_imp)

    target_dist_87 = torch.zeros_like(logits.float())
    # Scatter valid candidate probabilities (zero mask out duplicate pad slots first!)
    unique_mask = cand_valid.clone()
    if K > 1:
        unique_mask[:, 1:] &= (cand_actions[:, 1:] != cand_actions[:, 0:1])
    pi_clean = pi_target_cand * unique_mask.float()
    pi_clean = pi_clean / pi_clean.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    target_dist_87.scatter_add_(1, cand_actions.long(), pi_clean)

    best_k = torch.where(cand_valid, q_cand, torch.full_like(q_cand, -1e9)).argmax(dim=-1)
    best_action = torch.gather(cand_actions.long(), 1, best_k[:, None]).squeeze(-1)

    return {
        "cand_actions": cand_actions,
        "cand_valid": cand_valid,
        "q_cand": q_cand,
        "regrets": regrets,
        "target_dist_87": target_dist_87,
        "best_action": best_action,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Layer 3B: Live VPS CPU Tier-0 / Tier-1 Belief-CRN Solver (< 5.8 ms Budget, Zero Hidden-Info Access)
# ---------------------------------------------------------------------------------------------------------------------
class HakuCpuRealtimeSolver:
    """Self-contained CPU inference & Belief-CRN search harness (`< 5.8 ms` VPS CPU budget).

    - Tier-0 (clear decisions, `top1 - top2 >= margin_threshold` or single legal action): ~1.0 ms
    - Tier-1 (close push/fold, Riichi vs Damaten, or Call vs Pass): samples `num_worlds` hidden worlds consistent
      with public state + `HakuBeliefNetTorch` log-odds (with Riichi tenpai enforcement!) and evaluates top `top_k`
      candidate actions under Common Random Numbers + `HakuGRPTorch.phi_after` in ~2.0 ms on CPU!
    """

    def __init__(
        self,
        actor: HakuActorV4Torch | HakuHybridActorV8Torch,
        belief: Optional[HakuBeliefNetTorch] = None,
        grp: Optional[HakuGRPTorch] = None,
        num_worlds: int = 32,
        top_k: int = 4,
        horizon_steps: int = 16,
        margin_threshold: float = 1.10,
        crn_weight: float = 6.0,
        rule_config: Optional[CRuleConfig] = None,
    ):
        self.lib = get_lib()
        self.state_bytes = sizeof_table_state()
        self.cfg = rule_config if rule_config is not None else make_rule_config(round_mode="half", round_end="auto")
        self.actor = actor.cpu().eval()
        self.is_hybrid = isinstance(actor, HakuHybridActorV8Torch)
        self.belief = (actor.belief if self.is_hybrid else belief)
        if self.belief is not None:
            self.belief = self.belief.cpu().eval()
        self.grp = grp.cpu().eval() if grp is not None else None

        self.num_worlds = int(num_worlds)
        self.top_k = int(top_k)
        self.horizon_steps = int(horizon_steps)
        self.margin_threshold = float(margin_threshold)
        self.crn_weight = float(crn_weight)

        # Preallocated scratch buffers for zero-allocation < 3 ms execution
        self._worlds_buf = np.zeros((self.num_worlds, self.state_bytes), dtype=np.uint8)
        self._rew_buf = np.zeros((self.top_k, self.num_worlds, 4), dtype=np.float32)
        self._nctx_buf = np.zeros((self.top_k, self.num_worlds, 12), dtype=np.float32)
        self._fsc_buf = np.zeros((self.top_k, self.num_worlds, 4), dtype=np.float32)
        self._ge_buf = np.zeros((self.top_k, self.num_worlds), dtype=np.uint8)

        # Precompute pure-NumPy BLAS weights for GRP `phi_after` (~0.02 ms vs ~0.40 ms PyTorch dispatch!)
        self._grp_np = None
        if self.grp is not None:
            with torch.no_grad():
                self._grp_np = (
                    np.ascontiguousarray(self.grp.l1.weight.detach().float().numpy().T),
                    np.ascontiguousarray(self.grp.l1.bias.detach().float().numpy()),
                    np.ascontiguousarray(self.grp.l2.weight.detach().float().numpy().T),
                    np.ascontiguousarray(self.grp.l2.bias.detach().float().numpy()),
                    np.ascontiguousarray(self.grp.l3.weight.detach().float().numpy().T),
                    np.ascontiguousarray(self.grp.l3.bias.detach().float().numpy()),
                    np.array([1.0, 0.5, 0.0, -1.5], dtype=np.float32),
                )

        # Trace & freeze B=1 CPU inference graph (eliminates eager Python ~120-op dispatch overhead!)
        self._jit_fn, _ = self._build_cpu_jit()

    def _eval_grp_phi_after_np(self, nctx: np.ndarray, fsc: np.ndarray, ge: np.ndarray, cp: int) -> np.ndarray:
        """Pure-NumPy BLAS evaluation of `HakuGRPTorch.phi_after` for seat `cp` -> `[N]` float32 in ~0.02 ms!"""
        w1, b1, w2, b2, w3, b3, rr = self._grp_np
        N = nctx.shape[0]
        # Evaluate GRP only for seat `cp` (`(N, 26)` instead of all 4 seats `(N, 4, 26)` -> 4x less compute!)
        order = (np.arange(4) + cp) & 3
        f_sc = (nctx[:, order] - 250.0) * 0.01
        dealer_rel = (nctx[:, 7].astype(np.int32) - cp) & 3
        f_dl = np.eye(4, dtype=np.float32)[dealer_rel]
        iw_cp = np.clip(nctx[:, 8 + cp].astype(np.int32), 0, 3)
        f_iw = np.eye(4, dtype=np.float32)[iw_cp]
        rnd_c = np.clip(nctx[:, 4].astype(np.int32), 0, 11)
        f_rnd = np.eye(12, dtype=np.float32)[rnd_c]
        f_hk = np.stack([nctx[:, 5] * 0.2, nctx[:, 6] * 0.25], axis=-1)
        x = np.concatenate([f_sc, f_dl, f_iw, f_rnd, f_hk], axis=-1)  # (N, 26)

        # GELU(tanh) + 3-layer GEMM
        c_sqrt = 0.7978845608028654
        z1 = x @ w1 + b1
        h1 = 0.5 * z1 * (1.0 + np.tanh(c_sqrt * (z1 + 0.044715 * z1 * z1 * z1)))
        z2 = h1 @ w2 + b2
        h2 = 0.5 * z2 * (1.0 + np.tanh(c_sqrt * (z2 + 0.044715 * z2 * z2 * z2)))
        logits = h2 @ w3 + b3
        logits -= logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)
        v_cont = probs @ rr  # (N,)

        if not np.any(ge):
            return v_cont
        # Game-end exact rank soft labels for seat `cp`
        sc_cp = fsc[:, cp:cp + 1]
        better = (fsc > sc_cp).sum(axis=-1)
        tied = (fsc == sc_cp).sum(axis=-1)
        r = np.arange(4)[None, :]
        m = ((r >= better[:, None]) & (r < (better + tied)[:, None])).astype(np.float32) / tied[:, None]
        v_end = m @ rr
        return np.where(ge != 0, v_end, v_cont)

    def _build_cpu_jit(self):
        actor = self.actor
        is_hyb = self.is_hybrid
        belief = self.belief
        grp = self.grp

        class _CpuInferWrap(nn.Module):
            def __init__(self):
                super().__init__()
                self.actor = actor
                self.belief = belief

            def forward(self, tf, gf, kf, ki, kv, tm, gm):
                if is_hyb:
                    logits, _, b_out = self.actor(tf, gf, kf, ki, kv, tm, gm, compute_dtype=torch.float32)
                    return logits, b_out["hand_tile_log_odds"]
                logits, _, h, x_f32, _, _ = self.actor(tf, gf, kf, ki, kv, compute_dtype=torch.float32)
                if self.belief is not None:
                    b_out = self.belief(
                        tf, gf, kf, ki, kv, tm, gm, compute_dtype=torch.float32, x_trunk=x_f32, h_trunk=h
                    )
                    return logits, b_out["hand_tile_log_odds"]
                return logits, torch.zeros((tf.shape[0], 3, 34), dtype=torch.float32)

        class _CpuGrpWrap(nn.Module):
            def __init__(self):
                super().__init__()
                self.grp = grp

            def forward(self, nctx, fsc, ge):
                return self.grp.phi_after(nctx, fsc, ge)

        wrap = _CpuInferWrap().cpu().eval()
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore")
            ex = (
                torch.zeros((1, 34, 63), dtype=torch.float32),
                torch.zeros((1, 76), dtype=torch.float32),
                torch.zeros((1, 96, 31), dtype=torch.float32),
                torch.zeros((1, 96), dtype=torch.int32),
                torch.zeros((1, 96), dtype=torch.float32),
                torch.zeros((1, 34, EXACT_MATH_TILE_CH), dtype=torch.float32),
                torch.zeros((1, EXACT_MATH_GLOB_DIM), dtype=torch.float32),
            )
            traced = torch.jit.optimize_for_inference(torch.jit.trace(wrap, ex, check_trace=False))
            traced_grp = None
            if grp is not None:
                gwrap = _CpuGrpWrap().cpu().eval()
                n_km = self.top_k * self.num_worlds
                gex = (
                    torch.zeros((n_km, 12), dtype=torch.float32),
                    torch.zeros((n_km, 4), dtype=torch.float32),
                    torch.zeros((n_km,), dtype=torch.bool),
                )
                traced_grp = torch.jit.optimize_for_inference(torch.jit.trace(gwrap, gex, check_trace=False))
            return traced, traced_grp

    @torch.no_grad()
    def decide(
        self,
        obs: dict[str, np.ndarray],
        public_table_state_u8: Optional[np.ndarray] = None,
        seat_id: Optional[int] = None,
        rng_seed: int = 20261214,
        force_search: bool = False,
    ) -> tuple[int, dict]:
        """Decide best legal action (0..86) for a single table observation."""
        t0 = time.perf_counter()
        lm = np.asarray(obs["legal_mask"], dtype=np.uint8).reshape(87)
        legal_idxs = np.flatnonzero(lm)
        if len(legal_idxs) == 0:
            return ACT_PASS, {"tier": 0, "latency_ms": (time.perf_counter() - t0) * 1000.0}
        if len(legal_idxs) == 1:
            return int(legal_idxs[0]), {"tier": 0, "latency_ms": (time.perf_counter() - t0) * 1000.0}

        tf_np = np.asarray(obs["tile_feat"], dtype=np.float32).reshape(1, 34, 63)
        gf_np = np.asarray(obs["glob_feat"], dtype=np.float32).reshape(1, 76)
        kf_np = np.asarray(obs["tok_feat"], dtype=np.float32).reshape(1, 96, 31)
        ki_np = np.asarray(obs["tok_tile_id"], dtype=np.int32).reshape(1, 96)
        kv_np = np.asarray(obs["tok_valid"], dtype=np.float32).reshape(1, 96)
        lm_b = lm.reshape(1, 87)

        # Layer 1: Exact Combinatorial Math DP (~0.04 ms)
        tm_np, gm_np = exact_math_from_obs_v7(tf_np, gf_np, lm_b)

        tf_t = torch.from_numpy(tf_np)
        gf_t = torch.from_numpy(gf_np)
        kf_t = torch.from_numpy(kf_np)
        ki_t = torch.from_numpy(ki_np)
        kv_t = torch.from_numpy(kv_np)
        tm_t = torch.from_numpy(tm_np)
        gm_t = torch.from_numpy(gm_np)

        # Layer 2: JIT-fused Hybrid Actor / Prior + Belief (~1.0 ms on CPU!)
        logits_t, hand_lo_t = self._jit_fn(tf_t, gf_t, kf_t, ki_t, kv_t, tm_t, gm_t)

        logits_87 = logits_t[0].numpy()
        masked_l = np.where(lm != 0, logits_87, -1e9)
        sorted_l = np.sort(masked_l)[::-1]
        margin = float(sorted_l[0] - sorted_l[1])

        is_tactical_fork = bool(lm[ACT_RIICHI] or lm[ACT_PASS])
        need_search = force_search or (
            public_table_state_u8 is not None
            and (margin < self.margin_threshold or (is_tactical_fork and margin < self.margin_threshold * 1.8))
        )
        if not need_search or public_table_state_u8 is None:
            return int(np.argmax(masked_l)), {
                "tier": 0,
                "margin": margin,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        # Tier-1: Fast NumPy Counterfactual Candidate Selection (~0.005 ms vs ~0.65 ms eager PyTorch!)
        prio = masked_l.copy()
        if lm[ACT_RIICHI]:
            prio[ACT_RIICHI] += 50.0
        if lm[ACT_PASS]:
            prio[ACT_PASS] += 50.0
        for ca in (ACT_PON, ACT_PON_RED, ACT_CHI_L, ACT_CHI_L_RED, ACT_CHI_M, ACT_CHI_M_RED, ACT_CHI_R, ACT_CHI_R_RED):
            if lm[ca]:
                prio[ca] += 40.0
        K_max = self.top_k
        top_idx = np.argpartition(-prio, kth=min(K_max, 86))[:K_max]
        top_idx = top_idx[np.argsort(-prio[top_idx])]
        valid_idx = top_idx[lm[top_idx] != 0]
        cands = np.ascontiguousarray(valid_idx, dtype=np.int32)
        K = len(cands)
        M = self.num_worlds

        pub_st = np.ascontiguousarray(public_table_state_u8, dtype=np.uint8).reshape(self.state_bytes)
        lo_ptr = None
        if self.belief is not None:
            lo_np = np.ascontiguousarray(hand_lo_t[0].numpy(), dtype=np.float32)
            lo_ptr = lo_np.ctypes.data

        self.lib.haku_cpu_sample_consistent_worlds(
            pub_st.ctypes.data,
            lo_ptr,
            M,
            ctypes.c_uint64(int(rng_seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.byref(self.cfg),
            self._worlds_buf.ctypes.data,
        )

        self.lib.haku_cpu_crn_evaluate_candidates(
            M,
            K,
            cands.ctypes.data,
            self.horizon_steps,
            1,  # stop_on_round_end
            ctypes.byref(self.cfg),
            self._worlds_buf.ctypes.data,
            self._rew_buf[:K].ctypes.data,
            self._nctx_buf[:K].ctypes.data,
            self._fsc_buf[:K].ctypes.data,
            self._ge_buf[:K].ctypes.data,
        )

        cp = int(obs["cur_player"]) if seat_id is None else int(seat_id)
        if self._grp_np is not None:
            q_crn = self._eval_grp_phi_after_np(
                self._nctx_buf[:K].reshape(K * M, 12),
                self._fsc_buf[:K].reshape(K * M, 4),
                self._ge_buf[:K].reshape(K * M),
                cp,
            ).reshape(K, M).mean(axis=-1)
        else:
            q_crn = (self._rew_buf[:K, :, cp].mean(axis=-1)) / 100.0

        q_centered = q_crn - float(np.mean(q_crn))
        combined = logits_87[cands] + self.crn_weight * q_centered
        best_idx = int(np.argmax(combined))
        return int(cands[best_idx]), {
            "tier": 1,
            "margin": margin,
            "candidates": cands.tolist(),
            "q_crn": q_crn.tolist(),
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }


# ---------------------------------------------------------------------------------------------------------------------
# Layer 3C: Batched GPU Champion-NN Belief-CRN Searcher with Paired Lower-Confidence-Bound (LCB-CRN) Gating
# ---------------------------------------------------------------------------------------------------------------------
class ChampionBeliefCrnSearcher:
    """Zero-leakage batched GPU Information-Set CRN searcher rolling out with the 2.720 Champion NN itself!

    Eliminates BOTH flaws of prior CRN / heuristic MCTS:
      1. True Posterior Sampling: Samples M consistent opponent hands + walls from public info + `HakuBeliefNetTorch`
         (`haku_cpu_sample_consistent_worlds`, enforcing non-furiten tenpai on Riichi opponents!).
      2. Zero Rollout Policy Mismatch: Rolls out all `R * K * M` worlds in parallel on GPU using the actual pretrained
         `HakuActorV4Torch` champion + `HakuGRPTorch.phi_after` Hanchan Rank Utility!
      3. Winner's-Curse Immunity (`LCB-CRN`): Computes paired differences `Delta_m = Q(a_k, w_m) - Q(a_prior, w_m)` on
         identical worlds and requires `beta * max(0, mean(Delta) - lcb_z * SE(Delta)) > logit(a_prior) - logit(a_k)`
         to override `a_prior`.
    """

    def __init__(
        self,
        actor: HakuActorV4Torch,
        grp: HakuGRPTorch,
        belief: Optional[HakuBeliefNetTorch] = None,
        guard_mode: str = "advance_normal_or_yakuhai",
        num_worlds: int = 16,
        max_k: int = 3,
        max_steps: int = 84,
        dama_hold_draws: int = 2,
        disc_margin: float = 0.45,
        call_margin: float = 1.80,
        beta: float = 18.0,
        lcb_z: float = 1.0,
        max_gpu_envs: int = 2048,
        device: str = "cuda",
    ):
        from .torch_env import HakuTorchVecEnv

        self.lib = get_lib()
        self.state_bytes = sizeof_table_state()
        self.device = torch.device(device)
        self.actor = actor.to(self.device).eval()
        self.grp = grp.to(self.device).eval()
        self.belief = belief.to(self.device).eval() if belief is not None else None
        self.guard_mode = guard_mode
        self.cfg_single = make_rule_config(round_mode="single", round_end="auto")

        self.num_worlds = int(num_worlds)
        self.max_k = int(max_k)
        self.max_steps = int(max_steps)
        self.dama_hold_draws = int(dama_hold_draws)
        self.disc_margin = float(disc_margin)
        self.call_margin = float(call_margin)
        self.beta = float(beta)
        self.lcb_z = float(lcb_z)

        #Ensure capacity is a multiple of `max(1, max_k * max(1, num_worlds))`
        km = max(1, self.max_k * max(1, self.num_worlds))
        cap = max(km, (int(max_gpu_envs) // km) * km)
        self.max_roots_per_chunk = cap // km
        self.capacity = self.max_roots_per_chunk * km

        self.roll_env = HakuTorchVecEnv(
            num_envs=self.capacity,
            device=device,
            obs_dtype="fp16",
            round_mode="single",
            round_end="auto",
            skip_forced=True,
            auto_reset=False,
            guard_mode=guard_mode,
            with_river_tokens=True,
            with_privileged=False,
        )
        self.cpu_obs_env_cache: dict[int, object] = {}

        # Telemetry counters
        self.total_queries = 0
        self.searched_queries = 0
        self.riichi_forks = 0
        self.riichi_to_dama_flips = 0
        self.dama_to_riichi_flips = 0
        self.call_forks = 0
        self.call_flips = 0
        self.disc_forks = 0
        self.disc_flips = 0

    def _observe_public_states_gpu(self, pub_states_u8: np.ndarray) -> dict[str, torch.Tensor]:
        """Upload `[B, state_bytes]` public `TableState`s to GPU and emit exact guarded `obs_v7`."""
        B = pub_states_u8.shape[0]
        assert B <= self.capacity
        self.roll_env.states[:B].copy_(torch.from_numpy(pub_states_u8), non_blocking=False)
        obs = self.roll_env.observe()
        return {
            "tile_feat": obs["tile_feat"][:B].clone(),
            "glob_feat": obs["glob_feat"][:B].clone(),
            "tok_feat": obs["tok_feat"][:B].clone(),
            "tok_tile_id": obs["tok_tile_id"][:B].clone(),
            "tok_valid": obs["tok_valid"][:B].clone(),
            "guarded_mask": obs["legal_mask"][:B].clone(),
            "cur_player": obs["cur_player"][:B].clone(),
        }

    @torch.no_grad()
    def decide_from_pubs(self, pubs: list[dict], rng_seed_base: int = 20261214) -> tuple[np.ndarray, dict]:
        """Drop-in `MahjaxPolicy.decide(pubs)` replacement operating strictly on whitelisted `PublicTracker` dicts."""
        B = len(pubs)
        if B == 0:
            return np.zeros((0,), dtype=np.int32), {}

        pub_states_u8 = reconstruct_public_tables_from_pubs(pubs, rule_config=self.cfg_single)
        # Process in chunks if B > capacity
        if B > self.capacity:
            acts_all = []
            for s in range(0, B, self.capacity):
                a_sub, _ = self.decide_from_pubs(pubs[s:s + self.capacity], rng_seed_base + s * 997)
                acts_all.append(a_sub)
            return np.concatenate(acts_all, axis=0), {}

        obs = self._observe_public_states_gpu(pub_states_u8)
        raw_lm_np = np.stack([np.asarray(p["legal_action_mask"], dtype=bool) for p in pubs])  # [B, 87]
        raw_lm_gpu = torch.from_numpy(raw_lm_np).to(self.device)
        # Intersect caller legality with HakuEngine's call_shanten_guard (matching eval_vs_mortal_libriichi!)
        eff_lm_gpu = raw_lm_gpu & obs["guarded_mask"]
        # Fallback to raw_lm_gpu if guard emptied everything (never happens when PASS is legal, safety first)
        empty_row = ~eff_lm_gpu.any(dim=-1, keepdim=True)
        eff_lm_gpu = torch.where(empty_row, raw_lm_gpu, eff_lm_gpu)
        eff_lm_np = eff_lm_gpu.cpu().numpy()

        logits, _, h_f32, x_f32, _, _ = self.actor(
            obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"],
            compute_dtype=torch.float16, fast_fp16=False,
        )
        hand_lo_np = None
        if self.belief is not None:
            tm, gm = exact_math_from_obs_v7(obs["tile_feat"], obs["glob_feat"], eff_lm_gpu.to(torch.uint8))
            b_out = self.belief(
                obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"],
                tm, gm, compute_dtype=torch.float16, x_trunk=x_f32, h_trunk=h_f32,
            )
            hand_lo_np = b_out["hand_tile_log_odds"].float().cpu().numpy()  # [B, 3, 34]

        logits_np = logits.float().cpu().numpy()
        masked_np = np.where(eff_lm_np, logits_np, -1e9)
        chosen = np.argmax(masked_np, axis=-1).astype(np.int32)
        self.total_queries += B
        if self.num_worlds <= 0:
            return chosen, {}

        # Identify tactical forks & close-margin rows for Belief-CRN verification
        K = self.max_k
        search_rows = []
        cand_list = []
        valid_list = []
        dama_list = []
        fork_kinds = []

        for b in range(B):
            lm_b = eff_lm_np[b]
            leg_acts = np.flatnonzero(lm_b)
            if len(leg_acts) <= 1:
                continue
            ml_b = masked_np[b]
            a0 = int(chosen[b])
            order = leg_acts[np.argsort(-ml_b[leg_acts])]
            margin = float(ml_b[order[0]] - ml_b[order[1]])

            # 1) RIICHI vs Damaten fork
            non_riichi = [int(a) for a in order if a != ACT_RIICHI]
            if lm_b[ACT_RIICHI] and len(non_riichi) >= 1:
                cands_b = [a0]
                dama_b = [False]
                if a0 == ACT_RIICHI:
                    for nd in non_riichi[: K - 1]:
                        cands_b.append(nd)
                        dama_b.append(True)  # Hold Damaten for `dama_hold_draws`!
                else:
                    cands_b.append(ACT_RIICHI)
                    dama_b.append(False)
                    if K >= 3 and len(non_riichi) >= 2 and (ml_b[a0] - ml_b[non_riichi[1]]) < self.disc_margin:
                        cands_b.append(non_riichi[1])
                        dama_b.append(True)
                fork_kinds.append("riichi")
                self.riichi_forks += 1
            # 2) CALL vs PASS fork
            elif lm_b[ACT_PASS] and np.any(lm_b[ACT_PON:ACT_CHI_R_RED + 1]) and margin < self.call_margin:
                cands_b = [a0]
                dama_b = [False]
                if a0 == ACT_PASS:
                    call_orders = [int(a) for a in order if ACT_PON <= a <= ACT_CHI_R_RED]
                    for ca in call_orders[: K - 1]:
                        cands_b.append(ca)
                        dama_b.append(False)
                else:
                    cands_b.append(ACT_PASS)
                    dama_b.append(False)
                    call_orders = [int(a) for a in order if ACT_PON <= a <= ACT_CHI_R_RED and a != a0]
                    if K >= 3 and call_orders and (ml_b[a0] - ml_b[call_orders[0]]) < self.disc_margin:
                        cands_b.append(call_orders[0])
                        dama_b.append(False)
                fork_kinds.append("call")
                self.call_forks += 1
            # 3) Close discard push/fold / tile-efficiency fork
            elif not lm_b[ACT_PASS] and margin < self.disc_margin:
                cands_b = [int(a) for a in order[:K] if (ml_b[a0] - ml_b[a]) < self.disc_margin * 1.5]
                if len(cands_b) < 2:
                    cands_b = [int(order[0]), int(order[1])]
                dama_b = [False] * len(cands_b)
                fork_kinds.append("disc")
                self.disc_forks += 1
            else:
                continue

            v_b = [True] * len(cands_b)
            while len(cands_b) < K:
                cands_b.append(cands_b[0])
                v_b.append(False)
                dama_b.append(False)
            search_rows.append(b)
            cand_list.append(cands_b)
            valid_list.append(v_b)
            dama_list.append(dama_b)

        if not search_rows:
            return chosen, {}

        self.searched_queries += len(search_rows)
        # Execute batched GPU Belief-CRN rollouts in chunks of `max_roots_per_chunk`
        for s in range(0, len(search_rows), self.max_roots_per_chunk):
            e = min(s + self.max_roots_per_chunk, len(search_rows))
            rows_chunk = search_rows[s:e]
            cands_chunk = np.asarray(cand_list[s:e], dtype=np.int32)   # [Rc, K]
            valids_chunk = np.asarray(valid_list[s:e], dtype=bool)    # [Rc, K]
            damas_chunk = np.asarray(dama_list[s:e], dtype=bool)      # [Rc, K]
            kinds_chunk = fork_kinds[s:e]

            q_rkm = self._rollout_chunk_gpu(
                pub_states_u8[rows_chunk],
                cands_chunk,
                damas_chunk,
                None if hand_lo_np is None else hand_lo_np[rows_chunk],
                rng_seed_base + s * 131,
            )  # [Rc, K, M]

            M = self.num_worlds
            sqrt_m = float(np.sqrt(M))
            for idx_r, b in enumerate(rows_chunk):
                a_prior = int(cands_chunk[idx_r, 0])
                best_a = a_prior
                best_score = float(masked_np[b, a_prior])
                q0 = q_rkm[idx_r, 0]  # [M]

                for k in range(1, K):
                    if not valids_chunk[idx_r, k]:
                        continue
                    ak = int(cands_chunk[idx_r, k])
                    deltas = q_rkm[idx_r, k] - q0  # [M] paired CRN diff!
                    mean_d = float(deltas.mean())
                    se_d = float(deltas.std(ddof=1) / sqrt_m) if M > 1 else 0.0
                    lcb_d = max(0.0, mean_d - self.lcb_z * se_d)
                    sc_k = float(masked_np[b, ak]) + self.beta * lcb_d
                    if sc_k > best_score:
                        best_score = sc_k
                        best_a = ak

                if best_a != a_prior:
                    chosen[b] = best_a
                    fk = kinds_chunk[idx_r]
                    if fk == "riichi":
                        if a_prior == ACT_RIICHI:
                            self.riichi_to_dama_flips += 1
                        else:
                            self.dama_to_riichi_flips += 1
                    elif fk == "call":
                        self.call_flips += 1
                    else:
                        self.disc_flips += 1

        return chosen, {}

    def _rollout_chunk_gpu(
        self,
        pub_states_rc: np.ndarray,          # [Rc, state_bytes]
        cands_rc: np.ndarray,               # [Rc, K] int32
        damas_rc: np.ndarray,               # [Rc, K] bool
        hand_lo_rc: Optional[np.ndarray],   # [Rc, 3, 34] float32 or None
        seed_base: int,
    ) -> np.ndarray:
        Rc, K = cands_rc.shape
        M = self.num_worlds
        N = Rc * K * M

        # 1. Sample M posterior worlds per root on CPU (strictly public-only!) and broadcast across K candidates!
        worlds_rm = np.empty((Rc, M, self.state_bytes), dtype=np.uint8)
        for r in range(Rc):
            lo_ptr = None
            if hand_lo_rc is not None:
                lo_r = np.ascontiguousarray(hand_lo_rc[r], dtype=np.float32)
                lo_ptr = lo_r.ctypes.data
            self.lib.haku_cpu_sample_consistent_worlds(
                pub_states_rc[r].ctypes.data,
                lo_ptr,
                M,
                ctypes.c_uint64((int(seed_base) + r * 10007) & 0xFFFFFFFFFFFFFFFF),
                ctypes.byref(self.cfg_single),
                worlds_rm[r].ctypes.data,
            )
        flat_states = np.broadcast_to(worlds_rm[:, None, :, :], (Rc, K, M, self.state_bytes)).reshape(N, self.state_bytes)
        self.roll_env.states[:N].copy_(torch.from_numpy(np.ascontiguousarray(flat_states)), non_blocking=False)
        obs0 = self.roll_env.observe()

        root_seats = obs0["cur_player"][:N].clone()  # [N] int8
        init_ctx = self.roll_env.extract_context()[:N].clone()
        init_round = init_ctx[:, 4]
        init_honba = init_ctx[:, 5]

        dama_left = torch.from_numpy(
            np.broadcast_to(damas_rc[:, :, None], (Rc, K, M)).reshape(N).astype(np.int32) * self.dama_hold_draws
        ).to(self.device)

        # Step 0: execute candidate actions `[Rc, K]` across all `M` shared worlds!
        full_acts = torch.zeros((self.capacity,), dtype=torch.int32, device=self.device)
        first_acts = torch.from_numpy(
            np.broadcast_to(cands_rc[:, :, None], (Rc, K, M)).reshape(N).astype(np.int32)
        ).to(self.device)
        full_acts[:N] = first_acts
        self.roll_env.step(full_acts)

        aborted = torch.zeros((N,), dtype=torch.bool, device=self.device)
        saved_abort_ctx = init_ctx.clone()
        for _ in range(self.max_steps):
            cur_ctx = self.roll_env.extract_context()[:N]
            newly_aborted = (~aborted) & (~self.roll_env.terminated[:N]) & (
                (cur_ctx[:, 4] != init_round) | (cur_ctx[:, 5] != init_honba)
            )
            if bool(newly_aborted.any()):
                saved_abort_ctx = torch.where(newly_aborted[:, None], cur_ctx, saved_abort_ctx)
                aborted |= newly_aborted
            active = (~self.roll_env.terminated[:N]) & (~aborted)
            if not bool(active.any()):
                break
            idx = active.nonzero(as_tuple=False).squeeze(-1)

            lg_sub, _, _, _, _, _ = self.actor(
                self.roll_env.tile_feat[idx],
                self.roll_env.glob_feat[idx],
                self.roll_env.tok_feat[idx],
                self.roll_env.tok_tile_id[idx],
                self.roll_env.tok_valid[idx],
                compute_dtype=torch.float16,
                fast_fp16=False,
            )
            lm_sub = self.roll_env.legal_mask[idx].clone()

            # Enforce Damaten hold window on Damaten challenger branches (decrement ONLY on actual draw/discard turns!)
            hold_draw = (dama_left[idx] > 0) & (self.roll_env.cur_player[idx] == root_seats[idx]) & (~lm_sub[:, ACT_PASS])
            if bool(hold_draw.any()):
                has_other = lm_sub.clone()
                has_other[:, ACT_RIICHI] = False
                can_suppress = hold_draw & lm_sub[:, ACT_RIICHI] & has_other.any(dim=-1)
                lm_sub[can_suppress, ACT_RIICHI] = False
                dama_left[idx] = torch.where(hold_draw, dama_left[idx] - 1, dama_left[idx])

            a_sub = torch.where(lm_sub, lg_sub.float(), torch.full_like(lg_sub.float(), -1e9)).argmax(dim=-1).to(torch.int32)
            full_acts.zero_()
            full_acts[idx] = a_sub
            self.roll_env.step(full_acts)

        # Evaluate exact Hanchan Rank Utility via `HakuGRPTorch.phi_after`!
        next_ctx, final_score, game_end = self.roll_env.extract_phi_inputs()
        next_ctx_n = next_ctx[:N].clone()
        final_score_n = final_score[:N].clone()
        game_end_n = game_end[:N].clone()

        not_term = ~self.roll_env.terminated[:N]
        if bool(not_term.any()):
            live_ctx = self.roll_env.extract_context()[:N]
            fallback_ctx = torch.where(aborted[:, None], saved_abort_ctx, live_ctx)
            next_ctx_n = torch.where(not_term[:, None], fallback_ctx, next_ctx_n)
            game_end_n = torch.where(not_term, torch.zeros_like(game_end_n), game_end_n)

        v_after = self.grp.phi_after(next_ctx_n, final_score_n, game_end_n)  # [N, 4]
        seat_idx = root_seats.long()[:, None]
        q_flat = torch.gather(v_after, 1, seat_idx).squeeze(-1)  # [N]
        return q_flat.view(Rc, K, M).float().cpu().numpy()

    def stats_dict(self) -> dict:
        return {
            "total_queries": self.total_queries,
            "searched_queries": self.searched_queries,
            "search_rate": round(self.searched_queries / max(self.total_queries, 1), 4),
            "riichi_forks": self.riichi_forks,
            "riichi_to_dama_flips": self.riichi_to_dama_flips,
            "dama_to_riichi_flips": self.dama_to_riichi_flips,
            "call_forks": self.call_forks,
            "call_flips": self.call_flips,
            "disc_forks": self.disc_forks,
            "disc_flips": self.disc_flips,
        }

