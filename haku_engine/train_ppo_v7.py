#!/usr/bin/env python3
"""Phase 1B: native PyTorch (+ torch.compile) production PPO trainer on HakuEngine (`HakuTorchVecEnv`).

PyTorch / CUDA port of `colab_mahjax_v1/phase2d_arm_bplusplus_v2.py` restricted to the `v7_exactv6cfg` recipe
(v4 actor "v6net" on obs v7 (34x63 / 76) + river tokens, tile critic + aux_hand, online GRP + EMA target):

  * all 4 anti-drift stabilisers: --bucket-sd-floor-global (phase3_v4_modules.bucket_normalize_safe),
    --fix-boundary-ood (per-player GAE, rollout-end bootstrap only for the acting seat), PFSP snapshot pool
    (--pool-size 24 --snap-every 15, EMA-winrate weighted sampling), --rollout-len 128;
  * exact 18x tile/suit symmetry augmentation on GPU (tile_feat, tok_tile_id, action, legal_mask, s_priv);
  * 4-seat Duplicate groups in the PFSP half + static anchor slice (any v4/v6/v7 `.pkl`, prefix-sliced obs);
  * opponent decode variants on the non-anchor PFSP slice: PFSP snapshot (0), self_def (3), self_sel_riichi (4),
    self_yaku_call (5) -- the same codes / thresholds as the JAX trainer;
  * side half-game context pool + online GRP (16 x Adam steps / side run, EMA 0.99 target), late-game context
    sampling (--late-game-frac), potential reward r4 = phi_after(target) - grp_value(target, ctx_start) on done;
  * compact learner-only PPO minibatches (only w > 0 rows are gathered: zero padded rows), clipped surrogate +
    privileged tile critic + V_pub aux + aux_def (tenpai / deal-in BCE) + aux_hand + bucketed call entropy,
    scheduled entropy coefficients, dynamic loss scaling (JAX semantics), AdamW / Adam, grad clipping, target KL;
  * torch.compile (--compile / --no-compile); the default forward matches JAX `_dense16` numerics
    (fast_fp16=False actor, jax_exact=True critic); --fast-fp16 is an opt-in pure-FP16 path (a deviation);
  * resume from / save to the exact JAX `.pkl` checkpoint layout (atomic), periodic GPU Duplicate `vs_anchor`
    evaluation, report JSON with args / history / evals / throughput / provenance / checkpoint SHA-256.

Deliberate, documented deviations from the JAX trainer (see the report's `features.deviations`):
  * walls / dealers come from HakuEngine's splitmix64 RNG (not jax.random): runs are not wall-for-wall comparable
    with Mahjax runs, and eval seeds live in a different namespace than the ledger's Mahjax ranges;
  * --fix-boundary-ood is mandatory (the legacy 4-seat bootstrap needs `observe_as`, which the engine lacks);
  * training default is the engine's fused skip-forced step (JAX recipe ran --no-skip-forced; with gamma = 1 the
    advantages of decision rows are identical, but a --rollout-len window holds more decisions: D-24 confound);
    --no-skip-forced reproduces the pass-through rows, detecting forced nodes on the GUARDED mask;
  * self_def's TSUMOGIRI risk uses the observation's own last-draw one-hot (TC_LAST_DRAW), equal to the raw
    `last_draw` on every node where TSUMOGIRI is legal; --self-yaku-call-min-dora must be 0 (raw target unavailable);
  * empty compact minibatches (n_active < n_mb) are skipped instead of taking a zero-gradient AdamW step;
  * --num-envs defaults to 256 (== v7_exactv6cfg); any other value and --fast-fp16 are listed as deviations.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ENGINE_ROOT = Path(__file__).resolve().parent.parent
MAHJONG_AI_DIR = ENGINE_ROOT.parent / "colab_mahjax_v1"
if __package__ in (None, ""):
    sys.path.insert(0, str(ENGINE_ROOT))

from haku_engine._lib import GUARD_MODE_MAP  # noqa: E402
from haku_engine.model_v7_torch import (  # noqa: E402
    NON_TILE_ACTION_START,
    RANK_REWARD,
    HakuActorV4Torch,
    HakuGRPTorch,
    HakuTileCriticTorch,
    grp_features,
    rank_soft_labels,
)
from haku_engine.torch_env import CTX_DIM, HakuTorchVecEnv  # noqa: E402

TAG = "[HakuPPOv7]"
REPORT_NAME = "train_ppo_v7_report.json"
CKPT_FILES = ("actor_params_Bplusplus_v2.pkl", "critic_params_Bplusplus_v2.pkl", "grp_params_Bplusplus_v2.pkl",
              "grp_target_params_Bplusplus_v2.pkl")
PARENT_REPORT_NAMES = (REPORT_NAME, "phase2d_arm_bplusplus_v2_report.json")

# ---- layout constants (fast_mahjax / mahjax 0.3.3 red_4p; asserted against the JAX modules in the tests) ----
NP = 4
NUM_ACTIONS = 87
NUM_TILE = 34
N_TC_V7, N_GD_V7 = 63, 76
PRIV_DIM = 244
A_TSUMOGIRI, A_RIICHI, A_TSUMO, A_RON = 71, 72, 73, 74
A_PON, A_PON_RED, A_OPEN_KAN = 75, 76, 77
A_CHI_R_RED = 83
A_PASS = 84
PONCHI_ACTS = (75, 76, 78, 79, 80, 81, 82, 83)  # PON / CHI incl. red variants (no open kan)
RED_ROWS = (4, 13, 22)
TC_LAST_DRAW, TC_DORA, TC_TARGET, TC_UKEIRE, TC_MAX_UKEIRE_MIN_SHANTEN = 2, 3, 17, 40, 41
GC_LAST_PLAYER, GC_CUR_SHANTEN, GC_OWN_DORA = 36, 43, 51
GC_BAD_WAIT, GC_HAS_NONRIICHI_YAKU, GC_CALL_CONFIRMS_YAKU = 55, 56, 57
PC_OPP_HAND, PC_OPP_CAN_WIN, PC_OPP_FAN, PC_DECK = 0, 102, 204, 210
CTX_SCORE, CTX_ROUND, CTX_HONBA, CTX_KYOTAKU, CTX_DEALER = 0, 4, 5, 6, 7
MAX_SLOTS = 16  # phase2_ab_trainer.MAX_SLOTS
LATE_ROUND = 6  # half-game round index >= 6 = South-3 / All-Last / West
SELF_DEF_THREAT_THRESH = 0.25
NUM_SYM18 = 18
BUCKET_NAMES = ("discard", "call", "win_riichi")
TELEMETRY_KEYS = ("win", "deal_in", "riichi", "call")
TENHOU_PT = (90.0, 45.0, 0.0, -135.0)
ORACLE_MARKER_KEY = "oracle_omniscient_marker"
DROP_UK_MARKER = "drop_greedy_ukeire_marker"


# ======================================================================================================================
# Exact 18x symmetry (== fast_mahjax SYM18_*): 3! suit permutations x 3 cyclic dragon rotations, index = sp * 3 + k
# ======================================================================================================================
def build_sym18_tables() -> dict:
    suit_perms = np.array(list(itertools.permutations(range(3))), np.int32)  # (6, 3)
    tile_perms, action_perms = [], []
    for sp in suit_perms:
        for k in range(3):
            g = np.arange(NUM_TILE, dtype=np.int32)
            for s in range(3):
                for n in range(9):
                    g[s * 9 + n] = sp[s] * 9 + n
            for d in range(3):
                g[31 + d] = 31 + (d + k) % 3
            ga = np.arange(NUM_ACTIONS, dtype=np.int32)
            ga[:NUM_TILE] = g
            for s in range(3):
                ga[NUM_TILE + s] = NUM_TILE + sp[s]
            ga[37:71] = 37 + g
            tile_perms.append(g)
            action_perms.append(ga)
    tile_perms = np.stack(tile_perms).astype(np.int32)  # (18, 34) forward map g
    action_perms = np.stack(action_perms).astype(np.int32)  # (18, 87)
    tile_inv = np.argsort(tile_perms, axis=1).astype(np.int32)
    action_inv = np.argsort(action_perms, axis=1).astype(np.int32)
    priv_inv = np.stack([
        np.concatenate(
            [PC_OPP_HAND + r * NUM_TILE + tile_inv[i] for r in range(3)]
            + [PC_OPP_CAN_WIN + r * NUM_TILE + tile_inv[i] for r in range(3)]
            + [np.arange(PC_OPP_FAN, PC_DECK)]
            + [PC_DECK + tile_inv[i]])
        for i in range(NUM_SYM18)
    ]).astype(np.int32)  # (18, 244)
    return {"tile_perms": tile_perms, "action_perms": action_perms, "tile_inv": tile_inv, "action_inv": action_inv,
            "priv_inv": priv_inv}


class Sym18:
    """Per-sample GPU relabeling: new_tf[g(i)] = tf[i], a' = g(a), new_mask[g(a)] = mask[a], s_priv tile axes
    permuted, token tile ids relabeled (padding -1 stays -1). glob_feat / tok_feat / tok_valid are invariant."""

    def __init__(self, device):
        t = build_sym18_tables()
        self.tile_perms = torch.as_tensor(t["tile_perms"], dtype=torch.long, device=device)
        self.action_perms = torch.as_tensor(t["action_perms"], dtype=torch.long, device=device)
        self.tile_inv = torch.as_tensor(t["tile_inv"], dtype=torch.long, device=device)
        self.action_inv = torch.as_tensor(t["action_inv"], dtype=torch.long, device=device)
        self.priv_inv = torch.as_tensor(t["priv_inv"], dtype=torch.long, device=device)

    def apply(self, sym, tf, tid, a, mask, sp):
        sym = sym.long()
        tinv = self.tile_inv[sym]  # (B, 34)
        tf_n = torch.gather(tf, 1, tinv[:, :, None].expand(-1, -1, tf.shape[2]))
        a_n = torch.gather(self.action_perms[sym], 1, a.long()[:, None])[:, 0].to(a.dtype)
        mask_n = torch.gather(mask, 1, self.action_inv[sym])
        sp_n = torch.gather(sp, 1, self.priv_inv[sym])
        t = tid.long()
        tid_n = torch.where(t >= 0, torch.gather(self.tile_perms[sym], 1, t.clamp_min(0)), torch.full_like(t, -1))
        return tf_n, tid_n.to(tid.dtype), a_n, mask_n, sp_n


# ======================================================================================================================
# Advantage plumbing (torch twins of phase2c / phase3_v4_modules / phase2d; parity-tested)
# ======================================================================================================================
def decision_bucket(mask: torch.Tensor) -> torch.Tensor:
    """(..., 87) mask -> (...,) int64: 2 if TSUMO/RON/RIICHI legal, 1 if PASS or PON..CHI_R_RED legal, else 0."""
    win = mask[..., A_TSUMO] | mask[..., A_RON] | mask[..., A_RIICHI]
    call = mask[..., A_PASS] | mask[..., A_PON:A_CHI_R_RED + 1].any(-1)
    return torch.where(win, 2, torch.where(call, 1, 0)).long()


def bucket_normalize_safe(adv, w, bucket, min_samples: float = 16.0, sd_floor_global: bool = True):
    """== phase3_v4_modules.bucket_normalize_safe (per-bucket std optionally floored by the global std)."""
    adv, w = adv.float(), w.float()
    wsum = w.sum().clamp_min(1.0)
    g_mu = (w * adv).sum() / wsum
    g_sd = torch.sqrt((w * torch.square(adv - g_mu)).sum() / wsum)
    out = torch.zeros_like(adv)
    stats = {"adv_raw_std": g_sd}
    for b_id, name in enumerate(BUCKET_NAMES):
        wb = w * (bucket == b_id).float()
        cnt = wb.sum()
        use_own = cnt >= min_samples
        cnt_safe = cnt.clamp_min(1.0)
        b_mu = (wb * adv).sum() / cnt_safe
        b_sd = torch.sqrt((wb * torch.square(adv - b_mu)).sum() / cnt_safe)
        mu = torch.where(use_own, b_mu, g_mu)
        sd_raw = torch.where(use_own, b_sd, g_sd)
        sd = torch.maximum(sd_raw, g_sd) if sd_floor_global else sd_raw
        out = torch.where(bucket == b_id, (adv - mu) / (sd + 1e-8), out)
        stats[f"bkt_{name}_frac"] = cnt / wsum
        stats[f"bkt_{name}_std"] = b_sd
        stats[f"bkt_{name}_own"] = use_own.float()
    return out, stats


def bucket_normalize(adv, w, bucket, min_samples: float = 16.0):
    """== phase2c_arm_bplusplus.bucket_normalize (no global sd floor; legacy)."""
    adv, w = adv.float(), w.float()
    wsum = w.sum().clamp_min(1.0)
    mu = (w * adv).sum() / wsum
    sd = torch.sqrt((w * torch.square(adv - mu)).sum() / wsum)
    oh = F.one_hot(bucket.long(), 3).float() * w[:, None]
    n_b = oh.sum(0)
    nb1 = n_b.clamp_min(1.0)
    mu_b = (oh * adv[:, None]).sum(0) / nb1
    sd_b = torch.sqrt((oh * torch.square(adv[:, None] - mu_b[None])).sum(0) / nb1)
    ok = n_b >= min_samples
    mu_b = torch.where(ok, mu_b, mu)
    sd_b = torch.where(ok, sd_b, sd)
    out = (adv - mu_b[bucket]) / (sd_b[bucket] + 1e-8)
    stats = {"adv_raw_std": sd}
    for i, nm in enumerate(BUCKET_NAMES):
        stats[f"bkt_{nm}_frac"] = n_b[i] / wsum
        stats[f"bkt_{nm}_std"] = sd_b[i]
        stats[f"bkt_{nm}_own"] = ok[i].float()
    return out, stats


def per_player_gae(r4, val, done, cp, v4_last, end_cp, gamma: float, lam: float, fix_boundary_ood: bool = True,
                   forced=None, skip=None):
    """== phase2d per_player_gae (reverse scan over T). r4 (T,B,4), val (T,B), done (T,B) bool, cp (T,B) int,
    v4_last (B,4), end_cp (B,). Returns (adv (T,B), ret (T,B), keep (T,B) bool)."""
    T, B = val.shape
    dev = val.device
    if forced is None:
        forced = torch.zeros((T, B), dtype=torch.bool, device=dev)
    if skip is None:
        skip = torch.zeros((T, B), dtype=torch.bool, device=dev)
    if fix_boundary_ood:
        vnext = F.one_hot(end_cp.long(), NP).bool()
    else:
        vnext = torch.ones((B, NP), dtype=torch.bool, device=dev)
    nv4 = v4_last.float().clone()
    ar4 = torch.zeros((B, NP), dtype=torch.float32, device=dev)
    g4 = torch.zeros((B, NP), dtype=torch.float32, device=dev)
    adv = torch.empty((T, B), dtype=torch.float32, device=dev)
    keep = torch.empty((T, B), dtype=torch.bool, device=dev)
    gl = gamma * lam
    for t in range(T - 1, -1, -1):
        d = done[t]
        nt = (1.0 - d.float())[:, None]
        nv4 = nv4 * nt
        g4 = g4 * nt
        ar4 = ar4 * nt + r4[t].float()
        vnext = vnext | d[:, None]
        oh = F.one_hot(cp[t].long(), NP).float()
        ohb = oh > 0.5
        has_valid = (vnext & ohb).any(-1)
        skp = skip[t]
        sel = ohb & (~skp)[:, None]
        kp = has_valid & (~forced[t]) & (~skp)
        v = val[t].float()
        delta = (ar4 * oh).sum(-1) + gamma * (nv4 * oh).sum(-1) - v
        ng_raw = delta + gl * (g4 * oh).sum(-1)
        ng = torch.where(kp, ng_raw, torch.zeros_like(ng_raw))
        nv4 = torch.where(sel, v[:, None], nv4)
        ar4 = torch.where(sel, torch.zeros_like(ar4), ar4)
        g4 = torch.where(sel, ng[:, None], g4)
        vnext = vnext | sel
        adv[t] = ng
        keep[t] = kp
    return adv, adv + val.float(), keep


# ======================================================================================================================
# Opponent decode variants (== phase2d opp_decode_variants / risk_decode.apply_deal_in_risk)
# ======================================================================================================================
def apply_deal_in_risk_torch(logits, z_ten, z_deal, glob_feat, last_draw_oh, *, alpha_sh2: float, alpha_sh1: float,
                             alpha_tenpai: float = 0.0, threat_thresh: float = 0.0, row_mask=None):
    """Subtract alpha * P(deal-in | tile) from every discard logit (plain, red five, TSUMOGIRI). `last_draw_oh` is the
    observation's (B, 34) own-last-draw one-hot (TC_LAST_DRAW), == risk_decode's p_deal[ld34] * ld_valid wherever
    TSUMOGIRI is legal."""
    p_ten = torch.sigmoid(z_ten.float())
    p_deal = torch.sigmoid(z_deal.float())
    active = (p_ten.amax(-1) >= threat_thresh).float()
    if row_mask is not None:
        active = active * row_mask.float()
    sh = torch.round(glob_feat[:, GC_CUR_SHANTEN].float() * 8.0)
    a_w = torch.where(sh >= 2.0, alpha_sh2, torch.where(sh >= 1.0, alpha_sh1, alpha_tenpai)) * active
    out = logits.float().clone()
    out[:, 0:NUM_TILE] -= a_w[:, None] * p_deal
    out[:, NUM_TILE:NUM_TILE + 3] -= a_w[:, None] * p_deal[:, list(RED_ROWS)]
    p_ld = (p_deal * last_draw_oh.float()).sum(-1)
    out[:, A_TSUMOGIRI] -= a_w * p_ld
    return out


def masked_logits(logits, mask):
    return torch.where(mask, logits.float(), torch.full_like(logits, -1e9, dtype=torch.float32))


def gumbel_sample(ml, gen):
    """Categorical sample of masked logits (Gumbel-max with Exp(1) noise; illegal -1e9 rows never chosen)."""
    e = torch.empty_like(ml).exponential_(generator=gen)
    return torch.argmax(ml - torch.log(e), dim=-1)


# ======================================================================================================================
# Small utils
# ======================================================================================================================
def sha256_file(path) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_provenance(work_dir) -> dict:
    def _git(*a):
        try:
            r = subprocess.run(["git", "-C", str(work_dir), *a], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None
    head = _git("rev-parse", "HEAD")
    if not head or not head.strip():
        return {"git_commit": None, "git_dirty": None}
    st = _git("status", "--porcelain")
    return {"git_commit": head.strip(), "git_dirty": None if st is None else bool(st.strip())}


def lineage_provenance(resume_dir, cur_train_sec: float) -> dict:
    """provenance_meta.lineage_provenance twin that also walks torch-trainer reports (REPORT_NAME)."""
    cur = round(float(cur_train_sec), 1)
    if not resume_dir:
        return {"parent_dir": None, "parent_actor_sha256": None, "parent_critic_sha256": None,
                "parent_cumulative_train_sec": 0.0, "cumulative_lineage_train_sec": cur, "lineage_chain_complete": True}
    parent = Path(resume_dir)
    total, complete, seen = 0.0, True, set()
    d = parent
    while d is not None:
        key = str(d.resolve())
        if key in seen:
            complete = False
            break
        seen.add(key)
        rep = None
        for nm in PARENT_REPORT_NAMES:
            try:
                rep = json.loads((d / nm).read_text())
                break
            except (OSError, ValueError):
                continue
        sec = rep.get("train_sec_used") if isinstance(rep, dict) else None
        if not isinstance(sec, (int, float)) or isinstance(sec, bool):
            complete = False
            break
        total += float(sec)
        feats = rep.get("features") if isinstance(rep.get("features"), dict) else {}
        res = feats.get("resume") if isinstance(feats.get("resume"), dict) else {}
        args = rep.get("args") if isinstance(rep.get("args"), dict) else {}
        nxt = res.get("dir") or args.get("resume_dir") or ""
        d = Path(nxt) if nxt else None
    total = round(total, 1)
    return {"parent_dir": str(resume_dir), "parent_actor_sha256": sha256_file(parent / CKPT_FILES[0]),
            "parent_critic_sha256": sha256_file(parent / CKPT_FILES[1]),
            "parent_cumulative_train_sec": total, "cumulative_lineage_train_sec": round(total + cur, 1),
            "lineage_chain_complete": complete}


def _pkg_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:  # noqa: BLE001
        return None


def t_crit_975(df):
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(0.975, df))
    except Exception:  # noqa: BLE001  (Cornish-Fisher, == phase2_ab_trainer.t_crit_975)
        z = 1.959963985
        return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
                + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def summarize_duplicate(scores, term, seat, n_seeds):
    """== phase2_ab_trainer.summarize_duplicate (seed-clustered mean rank / Tenhou pt with t 95% CI)."""
    s = np.asarray(scores, np.float64)
    term, seat = np.asarray(term, bool), np.asarray(seat)
    better = (s[:, None, :] > s[:, :, None]).sum(-1)
    tied = (s[:, None, :] == s[:, :, None]).sum(-1)
    r = np.arange(NP)
    lab = ((r >= better[..., None]) & (r < (better + tied)[..., None])) / tied[..., None]
    my = lab[np.arange(len(seat)), seat]
    exp_rank = my @ np.arange(1, 5)
    pt = my @ np.asarray(TENHOU_PT, np.float64)
    term2 = term.reshape(n_seeds, NP)
    out = {"n_games": int(term.size), "n_completed": int(term.sum())}
    for name, vals in (("mean_rank", exp_rank), ("tenhou_pt", pt)):
        v = vals.reshape(n_seeds, NP)
        cnt = term2.sum(1)
        keep = cnt > 0
        seed_mean = np.where(term2, v, 0.0).sum(1)[keep] / cnt[keep]
        n = int(keep.sum())
        mu = float(seed_mean.mean()) if n else float("nan")
        sd = float(seed_mean.std(ddof=1)) if n > 1 else float("nan")
        half = t_crit_975(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
        out[name] = {"mean": round(mu, 4), "std_seed": round(sd, 4), "ci95_low": round(mu - half, 4),
                     "ci95_high": round(mu + half, 4), "n_seed_clusters": n}
    rates = my[term].mean(0) if term.any() else np.full(NP, np.nan)
    out["rank_rates"] = {f"{i + 1}": round(float(rates[i]), 4) for i in range(NP)}
    out["mean_rank_by_seat"] = {str(si): (round(float(exp_rank[term & (seat == si)].mean()), 4)
                                          if (term & (seat == si)).any() else None) for si in range(NP)}
    return out


def summarize_telemetry(kyoku, cnt):
    kyoku, cnt = np.asarray(kyoku, np.float64), np.asarray(cnt, np.float64)
    nk = max(float(kyoku.sum()), 1.0)
    out = {"kyoku": int(kyoku.sum())}
    for j, k in enumerate(TELEMETRY_KEYS):
        out[f"{k}_rate"] = round(float(cnt[:, j].sum()) / nk, 4)
    return out


def _f(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().float().item()
    x = float(x)
    return round(x, 6) if math.isfinite(x) else x


# ======================================================================================================================
# Model construction / checkpoint I/O
# ======================================================================================================================
def _dense_init_(lin: nn.Linear, gen: torch.Generator, scale: Optional[float] = None) -> None:
    """phase2_ab_trainer._dense_init: w ~ N(0, 1) * (sqrt(2 / din) or scale), b = 0."""
    din = lin.in_features
    s = math.sqrt(2.0 / din) if scale is None else scale
    with torch.no_grad():
        lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) * s)
        lin.bias.zero_()


def _ln_init_(ln: nn.LayerNorm) -> None:
    with torch.no_grad():
        ln.weight.fill_(1.0)
        ln.bias.zero_()


def init_actor_fresh(args, gen) -> HakuActorV4Torch:
    """init_actor_v4 (phase3_v4_modules) layout / scales + PASS / RIICHI init biases (set_init_bias_v2)."""
    m = HakuActorV4Torch(n_tc=N_TC_V7, n_gd=N_GD_V7, d_model=args.d_model, n_blocks=args.n_blocks, hidden=args.hidden,
                         heads=args.attn_heads, d_k=args.attn_dk)
    ra = m.river_attn
    for lin in (ra.q, ra.k, ra.v, ra.o, m.glob_in, m.glob_mlp, m.fc):
        _dense_init_(lin, gen)
    with torch.no_grad():
        ra.rel_bias.zero_()
        m.red_bias.zero_()
    _dense_init_(m.stem.proj, gen)
    for blk in m.blocks:
        _ln_init_(blk.ln1)
        _ln_init_(blk.ln2)
        _dense_init_(blk.c1.proj, gen)
        _dense_init_(blk.c2.proj, gen, scale=0.1 * math.sqrt(2.0 / (3 * args.d_model)))
    _ln_init_(m.ln_out)
    _ln_init_(m.ln_h)
    for lin in (m.tile_head, m.type_head, m.pi, m.vpub, m.aux_tenpai, m.aux_dealin, m.def_tile_gate, m.def_pi_gate,
                m.def_type_gate):
        _dense_init_(lin, gen, scale=0.01)
    with torch.no_grad():
        m.pi.bias[A_PASS - NON_TILE_ACTION_START] = float(args.pass_init_bias)
        m.pi.bias[A_RIICHI - NON_TILE_ACTION_START] = float(args.riichi_init_bias)
    return m


def init_critic_fresh(args, gen, aux_hand: bool) -> HakuTileCriticTorch:
    c = HakuTileCriticTorch(d_model=args.d_model, hidden=args.hidden, aux_hand=aux_hand)
    for lin in (c.t1, c.t2, c.fc1, c.fc2):
        _dense_init_(lin, gen)
    _dense_init_(c.out, gen, scale=0.01)
    _ln_init_(c.ln_t)
    _ln_init_(c.ln_c)
    if c.aux_hand is not None:
        _dense_init_(c.aux_hand, gen, scale=0.01)
    return c


def init_grp_fresh(gen) -> HakuGRPTorch:
    g = HakuGRPTorch()
    _dense_init_(g.l1, gen)
    _dense_init_(g.l2, gen)
    _dense_init_(g.l3, gen, scale=0.01)
    return g


def load_policy_pkl(path, label: str, device) -> tuple:
    """-> (HakuActorV4Torch, raw tree, info). Refuses oracle / MoE / v7-transformer / MLP checkpoints."""
    with open(path, "rb") as f:
        raw = pickle.load(f)
    if not isinstance(raw, dict) or "river_attn" not in raw:
        raise ValueError(f"{label}: {path} is not an attention (v2/v4) actor checkpoint")
    if ORACLE_MARKER_KEY in raw:
        raise ValueError(f"{label}: {path} is an OMNISCIENT oracle checkpoint; refused")
    if "v7_blocks" in raw:
        raise NotImplementedError(f"{label}: Tile-Transformer v7 actors are not supported by HakuActorV4Torch")
    if "aux_def" not in raw or "def_tile_gate" not in raw:
        raise NotImplementedError(f"{label}: only v4-layout actors (aux_def + defensive gates) are supported")
    model = HakuActorV4Torch.from_jax_pkl(raw, device=device)
    info = {"path": str(path), "sha256": sha256_file(path), "n_tc": model.n_tc, "n_gd": model.n_gd,
            "d_model": model.d_model, "n_blocks": model.n_blocks, "hidden": model.hidden,
            "drop_greedy_ukeire": DROP_UK_MARKER in raw,
            "params": int(sum(p.numel() for p in model.parameters()))}
    if model.n_tc > N_TC_V7 or model.n_gd > N_GD_V7:
        raise ValueError(f"{label}: obs dims ({model.n_tc}, {model.n_gd}) exceed obs v7 (63, 76)")
    return model, raw, info


def save_checkpoint(out_dir: Path, actor, critic, grp, grp_t, subdir: str = "") -> dict:
    """Atomically write the 4 JAX-compatible pickles (also into out_dir/subdir); -> {file: sha256} of out_dir."""
    targets = [out_dir] + ([out_dir / subdir] if subdir else [])
    trees = [actor.to_jax_pkl(), critic.to_jax_pkl(), grp.to_jax_pkl(), grp_t.to_jax_pkl()]
    from haku_engine.model_v7_torch import atomic_pickle_dump
    for tgt in targets:
        tgt.mkdir(parents=True, exist_ok=True)
        for name, tree in zip(CKPT_FILES, trees):
            atomic_pickle_dump(tree, tgt / name)
    return {name: sha256_file(out_dir / name) for name in CKPT_FILES}


# ======================================================================================================================
# PFSP snapshot pool (== phase2b_arm_bplus.SnapshotPool; snapshots are GPU state_dict clones)
# ======================================================================================================================
class SnapshotPool:
    def __init__(self, size, temp, ema, rng):
        self.size, self.temp, self.ema, self.rng = size, temp, ema, rng
        self.items = []

    def add(self, model: nn.Module, it: int):
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.items.append({"params": sd, "it": it, "r_ema": 0.0, "n_eps": 0})
        if len(self.items) > self.size:
            self.items.pop(0)

    def probs(self):
        r = np.array([x["r_ema"] for x in self.items], np.float64)
        z = -r / max(self.temp, 1e-6)
        p = np.exp(z - z.max())
        return p / p.sum()

    def sample(self):
        if not self.items:
            return None
        return int(self.rng.choice(len(self.items), p=self.probs()))

    def record(self, i, r_sum, n):
        if i is None or n <= 0:
            return
        x = self.items[i]
        r = r_sum / n
        x["r_ema"] = r if x["n_eps"] == 0 else (1 - self.ema) * x["r_ema"] + self.ema * r
        x["n_eps"] += int(n)

    def summary(self):
        p = self.probs() if self.items else []
        return [{"it": x["it"], "r_ema": round(x["r_ema"], 4), "n_eps": x["n_eps"], "p": round(float(q), 3)}
                for x, q in zip(self.items, p)]


# ======================================================================================================================
# Side half-game context pool + online GRP (== phase2d init_side / side_run / grp_train / grp_val_r2 / sample_contexts)
# ======================================================================================================================
class SideContextPool:
    def __init__(self, args, device, guard_mode, obs_dtype, gen):
        self.args = args
        self.dev = device
        self.gen = gen
        self.G = int(args.grp_buffer_games)
        Bs = int(args.side_envs)
        self.Bs = Bs
        self.env = HakuTorchVecEnv(Bs, device=str(device), obs_dtype=obs_dtype, round_mode="half", skip_forced=True,
                                   auto_reset=True, guard_mode=guard_mode, with_river_tokens=True,
                                   with_privileged=False)
        seeds = torch.randint(0, 2 ** 62, (Bs,), generator=gen, device=device, dtype=torch.int64)
        self.env.reset(seeds)
        self.slots = torch.zeros((Bs, MAX_SLOTS, CTX_DIM), dtype=torch.float32, device=device)
        self.slots[:, 0] = self.env.extract_context()
        self.nslot = torch.ones((Bs,), dtype=torch.long, device=device)
        G = self.G  # buffers carry one extra trash row (index G) for the masked scatter of non-done envs
        self.buf_ctx = torch.zeros((G + 1, MAX_SLOTS, CTX_DIM), dtype=torch.float32, device=device)
        self.buf_nslot = torch.ones((G + 1,), dtype=torch.long, device=device)
        self.buf_lab = torch.zeros((G + 1, NP, NP), dtype=torch.float32, device=device)
        self.count = torch.zeros((), dtype=torch.long, device=device)
        self.ar = torch.arange(Bs, device=device)

    @torch.no_grad()
    def run(self, policy_fn, steps: int):
        """`steps` learner-policy steps on the side half-game envs (all 4 seats = learner, guarded mask)."""
        env, G = self.env, self.G
        for _ in range(steps):
            ctx0 = env.extract_context()
            o = env.obs_dict()
            lg = policy_fn(o)
            a = gumbel_sample(masked_logits(lg, o["legal_mask"]), self.gen)
            _, rew, done = env.step(a)
            ctx1 = env.extract_context()
            newk = (~done) & ((ctx1[:, CTX_ROUND] != ctx0[:, CTX_ROUND]) | (ctx1[:, CTX_HONBA] != ctx0[:, CTX_HONBA]))
            newk = newk & (self.nslot < MAX_SLOTS)
            si = self.nslot.clamp(0, MAX_SLOTS - 1)
            cur = self.slots[self.ar, si]
            self.slots[self.ar, si] = torch.where(newk[:, None], ctx1, cur)
            self.nslot = self.nslot + newk.long()
            final_score = ctx0[:, CTX_SCORE:CTX_SCORE + NP] + rew  # score bookkeeping: st.score += every reward
            labels = rank_soft_labels(final_score)
            dl = done.long()
            wi = torch.remainder(self.count + torch.cumsum(dl, 0) - 1, G)
            wi = torch.where(done, wi, torch.full_like(wi, G))
            self.buf_ctx.index_put_((wi,), self.slots)
            self.buf_nslot.index_put_((wi,), self.nslot)
            self.buf_lab.index_put_((wi,), labels)
            self.count = self.count + dl.sum()
            fresh = torch.zeros_like(self.slots)
            fresh[:, 0] = ctx1
            self.slots = torch.where(done[:, None, None], fresh, self.slots)
            self.nslot = torch.where(done, torch.ones_like(self.nslot), self.nslot)

    def n_games(self) -> int:
        return int(self.count.item())

    def sample_contexts(self, n: int, late_frac: float, gen):
        """-> (scores_rel (n,4) int32 dealer-relative, round, honba, kyotaku (n,) int32)."""
        dev, G = self.dev, self.G
        nb = torch.clamp(self.count, max=G)
        u = torch.rand((4, n), generator=gen, device=dev)
        g = torch.clamp((u[0] * nb.clamp_min(1).float()).long(), max=G - 1)
        nsl = self.buf_nslot[g]
        s = torch.clamp(torch.floor(u[1] * nsl.float()).long(), 0, MAX_SLOTS - 1)
        ctx = self.buf_ctx[g, s]
        if late_frac > 0.0:
            ar_g = torch.arange(G, device=dev)
            valid = (ar_g[:, None] < nb) & (torch.arange(MAX_SLOTS, device=dev)[None, :] < self.buf_nslot[:G, None])
            late = (valid & (self.buf_ctx[:G, :, CTX_ROUND] >= LATE_ROUND)).reshape(-1)
            cdf = torch.cumsum(late.long(), 0)
            n_late = cdf[-1]
            r = torch.minimum((u[2] * n_late.clamp_min(1).float()).long(), n_late.clamp_min(1) - 1)
            li = torch.clamp(torch.searchsorted(cdf, r, right=True), 0, G * MAX_SLOTS - 1)
            use_late = (u[3] < late_frac) & (n_late > 0)
            ctx = torch.where(use_late[:, None], self.buf_ctx[:G].reshape(G * MAX_SLOTS, CTX_DIM)[li], ctx)
        default = torch.tensor([250, 250, 250, 250, 0, 0, 0, 0, 0, 1, 2, 3], dtype=torch.float32, device=dev)
        ctx = torch.where(nb > 0, ctx, default[None])
        dealer = ctx[:, CTX_DEALER].long()
        idx = (dealer[:, None] + torch.arange(NP, device=dev)[None]) % NP
        scores_rel = torch.gather(ctx[:, CTX_SCORE:CTX_SCORE + NP], 1, idx).to(torch.int32)
        return (scores_rel, ctx[:, CTX_ROUND].to(torch.int32), ctx[:, CTX_HONBA].to(torch.int32),
                ctx[:, CTX_KYOTAKU].to(torch.int32), ctx[:, CTX_ROUND] >= LATE_ROUND)

    def grp_sample(self, n: int, val: bool, gen):
        dev, G = self.dev, self.G
        nb = torch.clamp(self.count, max=G)
        u = torch.rand((3, n), generator=gen, device=dev)
        if val:
            g = 8 * (u[0] * torch.clamp((nb + 7) // 8, min=1).float()).long()
            w = (g < nb).float()
        else:
            g = (u[0] * nb.clamp_min(1).float()).long()
            w = ((g % 8 != 0) & (g < nb)).float()
        g = torch.clamp(g, 0, G - 1)
        s = torch.clamp(torch.floor(u[1] * self.buf_nslot[g].float()).long(), 0, MAX_SLOTS - 1)
        p = torch.clamp((u[2] * NP).long(), max=NP - 1)
        ar = torch.arange(n, device=dev)
        x = grp_features(self.buf_ctx[g, s])[ar, p]  # (n, 26) == grp_features(ctx, p)
        y = self.buf_lab[g, p]
        return x, y, w


def grp_train(grp: HakuGRPTorch, opt, side: SideContextPool, steps: int, batch: int, gen):
    losses = []
    for _ in range(steps):
        x, y, w = side.grp_sample(batch, val=False, gen=gen)
        ce = -(y * F.log_softmax(grp.grp_logits(x), -1)).sum(-1)
        loss = (ce * w).sum() / w.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean()


@torch.no_grad()
def grp_val_r2(grp: HakuGRPTorch, side: SideContextPool, seed: int = 12345):
    gen = torch.Generator(device=side.dev)
    gen.manual_seed(seed)
    x, y, w = side.grp_sample(8192, val=True, gen=gen)
    rr = torch.tensor(RANK_REWARD, dtype=torch.float32, device=side.dev)
    r_true = y @ rr
    r_pred = torch.softmax(grp.grp_logits(x), -1) @ rr
    ws = w.sum().clamp_min(1.0)
    mu = (w * r_true).sum() / ws
    sse = (w * torch.square(r_pred - r_true)).sum()
    sst = (w * torch.square(r_true - mu)).sum()
    return 1.0 - sse / sst.clamp_min(1e-8), w.sum()


@torch.no_grad()
def grp_ema_update(target: nn.Module, online: nn.Module, ema: float):
    for t, o in zip(target.parameters(), online.parameters()):
        t.mul_(ema).add_(o, alpha=1.0 - ema)


# ======================================================================================================================
# Trainer
# ======================================================================================================================
class PPOTrainerV7:
    def __init__(self, args):
        self.args = args
        assert torch.cuda.is_available(), "train_ppo_v7 requires a CUDA GPU"
        self.dev = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(args.seed))
        self.side_gen = torch.Generator(device=self.dev)
        self.side_gen.manual_seed(int(args.seed) + 2)
        self.grp_gen = torch.Generator(device=self.dev)
        self.grp_gen.manual_seed(int(args.seed) + 4)
        self.upd_gen = torch.Generator(device=self.dev)
        self.upd_gen.manual_seed(int(args.seed) + 5)
        self.cdt = torch.float16
        self.fast = bool(args.fast_fp16)
        self.guard_mode = args.train_call_shanten_guard
        self.obs_dtype = args.obs_dtype

        B, T = int(args.num_envs), int(args.rollout_len)
        self.B, self.T = B, T
        self.B_opp = 0 if args.disable_pfsp else int(round(B * args.pfsp_frac))
        self.B_self = B - self.B_opp
        self.use_dup = bool(args.duplicate_train) and self.B_opp > 0
        if self.use_dup and self.B_opp % NP != 0:
            raise ValueError(f"--duplicate-train needs B_opp = round(num_envs * pfsp_frac) = {self.B_opp} divisible by 4")

        # ---------------- models ----------------
        init_gen = torch.Generator()
        init_gen.manual_seed(int(args.seed) + 11)
        self.resume_info = None
        grp_t = None
        if args.resume_dir:
            rd = Path(args.resume_dir)
            actor, raw_actor, ainfo = load_policy_pkl(rd / CKPT_FILES[0], "resume actor", self.dev)
            if (actor.n_tc, actor.n_gd) != (N_TC_V7, N_GD_V7):
                raise ValueError(f"resume actor obs dims ({actor.n_tc}, {actor.n_gd}) != obs v7 (63, 76); the JAX "
                                 "--warm-start-v6-to-v7 path is not ported")
            exported = set(actor.to_jax_pkl().keys())
            extra = set(raw_actor.keys()) - exported
            if extra:
                raise ValueError(f"resume actor has keys the torch exporter would drop: {sorted(extra)}")
            with open(rd / CKPT_FILES[1], "rb") as f:
                raw_c = pickle.load(f)
            critic = HakuTileCriticTorch.from_jax_pkl(raw_c, device=self.dev)
            if critic.aux_hand is None and args.aux_hand_coef > 0.0:
                fresh = init_critic_fresh(args, init_gen, aux_hand=True)
                critic.aux_hand = fresh.aux_hand.to(self.dev)
            grp = HakuGRPTorch.from_jax_pkl(rd / CKPT_FILES[2], device=self.dev)
            if (rd / CKPT_FILES[3]).exists():
                grp_t = HakuGRPTorch.from_jax_pkl(rd / CKPT_FILES[3], device=self.dev)
            pb = actor.pi.bias.detach().float().cpu().numpy()
            self.resume_info = {"dir": str(rd), "grp_target_file": grp_t is not None, "actor": ainfo,
                                "pi_b_pass": float(pb[A_PASS - NON_TILE_ACTION_START]),
                                "pi_b_riichi": float(pb[A_RIICHI - NON_TILE_ACTION_START])}
        else:
            actor = init_actor_fresh(args, init_gen).to(self.dev)
            critic = init_critic_fresh(args, init_gen, aux_hand=args.aux_hand_coef > 0.0).to(self.dev)
            grp = init_grp_fresh(init_gen).to(self.dev)
        self.actor, self.critic, self.grp = actor, critic, grp
        self.grp_t_resume = grp_t
        self.grp_t = None  # set after the GRP warm-up (== JAX)
        self.opp_model = copy.deepcopy(actor).requires_grad_(False)

        # ---------------- anchor ----------------
        self.anchor, self.anchor_info = None, None
        if args.anchor_params:
            self.anchor, _, self.anchor_info = load_policy_pkl(args.anchor_params, "anchor", self.dev)
            self.anchor.requires_grad_(False)
        self.use_anchor = self.anchor is not None and self.B_opp > 0 and args.anchor_frac > 0.0
        self.use_self_def = self.B_opp > 0 and args.self_def_frac > 0.0
        self.use_self_sel_riichi = self.B_opp > 0 and args.self_sel_riichi_frac > 0.0
        self.use_self_yaku_call = self.B_opp > 0 and args.self_yaku_call_frac > 0.0
        self.use_any_anc = self.use_anchor or self.use_self_def or self.use_self_sel_riichi or self.use_self_yaku_call
        self.use_static_anc = bool(args.static_anchor_slice) and self.use_anchor
        if self.use_static_anc:
            if self.use_dup:
                B_anc = int(round(self.B_opp * args.anchor_frac / NP)) * NP
            else:
                B_anc = int(round(self.B_opp * args.anchor_frac))
            B_anc = min(max(B_anc, 0), self.B_opp)
            if self.use_dup:
                B_anc -= B_anc % NP
        else:
            B_anc = 0
        self.B_anc = B_anc
        self.B_opp_non = self.B_opp - B_anc

        # ---------------- envs ----------------
        self.env = HakuTorchVecEnv(B, device="cuda", obs_dtype=self.obs_dtype, round_mode="single",
                                   skip_forced=not args.no_skip_forced, auto_reset=False, guard_mode=self.guard_mode)
        self.side = SideContextPool(args, self.dev, self.guard_mode, self.obs_dtype, self.side_gen)
        self.sym = Sym18(self.dev)

        ar = torch.arange(B, device=self.dev)
        self.ar = ar
        self.opp_env = ar >= self.B_self
        if self.use_dup:
            self.dup_src = torch.where(self.opp_env, self.B_self + NP * torch.div(ar - self.B_self, NP,
                                                                                    rounding_mode="floor"), ar)
        else:
            self.dup_src = ar
        self.dup_seat = torch.remainder(ar - self.B_self, NP)
        self.ponchi = torch.zeros((NUM_ACTIONS,), dtype=torch.float32, device=self.dev)
        self.ponchi[list(PONCHI_ACTS)] = 1.0

        # ---------------- trajectory buffers ----------------
        dt_obs = torch.float16 if self.obs_dtype == "fp16" else torch.float32
        z = lambda *s, dtype: torch.zeros((T, B) + s, dtype=dtype, device=self.dev)  # noqa: E731
        self.tr = {
            "tf": z(NUM_TILE, N_TC_V7, dtype=dt_obs), "gf": z(N_GD_V7, dtype=dt_obs),
            "tok": z(96, 31, dtype=dt_obs), "tid": z(96, dtype=torch.int8), "tv": z(96, dtype=torch.bool),
            "sp": z(PRIV_DIM, dtype=dt_obs), "mask": z(NUM_ACTIONS, dtype=torch.bool),
            "a": z(dtype=torch.long), "logp": z(dtype=torch.float32), "cp": z(dtype=torch.int8),
            "val": z(dtype=torch.float32), "lrn": z(dtype=torch.bool), "r4": z(NP, dtype=torch.float32),
            "done": z(dtype=torch.bool), "skip": z(dtype=torch.bool),
        }

        # ---------------- optimisers ----------------
        # Actor / critic: fused AdamW / Adam driven by device-resident loss-scale state, so a PPO minibatch never
        # syncs with the host. `found_inf` (shared by both) makes the fused kernels skip the whole update -- params,
        # moments AND step count -- on a non-finite gradient (JAX semantics: skip BOTH optimisers); the actor LR
        # (linear decay over successful steps) is a device tensor updated in place.
        dev = self.dev
        self._lr_t = torch.tensor(float(args.lr), dtype=torch.float32, device=dev)
        self._ls_t = torch.tensor(float(args.loss_scale_init), dtype=torch.float32, device=dev)
        self._ls_good_t = torch.zeros((), dtype=torch.int64, device=dev)
        self._steps_t = torch.zeros((), dtype=torch.int64, device=dev)
        self._found_inf = torch.zeros((), dtype=torch.float32, device=dev)
        self.opt_a = torch.optim.AdamW(self.actor.parameters(), lr=self._lr_t, betas=(0.9, 0.999), eps=1e-8,
                                       weight_decay=1e-4, fused=True)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, betas=(0.9, 0.999), eps=1e-8,
                                      fused=True)
        self.opt_a.found_inf = self._found_inf  # read by torch.optim.Adam(W).step -> _fused_adam(found_inf=...)
        self.opt_c.found_inf = self._found_inf
        self.opt_g = torch.optim.Adam(self.grp.parameters(), lr=args.grp_lr, betas=(0.9, 0.999), eps=1e-8)
        # host mirrors of the device state, refreshed once per update() (logging / report only)
        self.loss_scale = float(args.loss_scale_init)
        self.ls_good = 0
        self.opt_steps = 0

        # ---------------- forwards (optionally torch.compile'd) ----------------
        fast = self.fast

        def actor_fwd(model):
            def f(tf, gf, tok, tid, tv):
                return model(tf, gf, tok, tid, tv, compute_dtype=torch.float16, fast_fp16=fast)
            return f

        def critic_fwd(h, x, sp):
            return self.critic(h, x, sp, compute_dtype=torch.float16, jax_exact=not fast)

        self._actor_fwd = actor_fwd(self.actor)
        self._opp_fwd = actor_fwd(self.opp_model)
        self._anc_fwd = actor_fwd(self.anchor) if self.anchor is not None else None
        self._critic_fwd = critic_fwd
        self._loss = self._ppo_loss
        if args.compile:
            import torch._dynamo as _dynamo  # (a bare `import torch._dynamo` would make `torch` function-local)
            _dynamo.config.cache_size_limit = max(64, _dynamo.config.cache_size_limit)
            mode = None if args.compile_mode == "default" else args.compile_mode
            self._actor_fwd = torch.compile(self._actor_fwd, dynamic=False, mode=mode)
            self._opp_fwd = torch.compile(self._opp_fwd, dynamic=False, mode=mode)
            if self._anc_fwd is not None:
                self._anc_fwd = torch.compile(self._anc_fwd, dynamic=False, mode=mode)
            self._critic_fwd = torch.compile(self._critic_fwd, dynamic=False, mode=mode)
            self._loss = torch.compile(self._ppo_loss, dynamic=True, mode=mode)

        self.pool = SnapshotPool(args.pool_size, args.pfsp_temp, args.pfsp_ema, np.random.default_rng(args.seed + 6))
        if args.resume_dir and not args.disable_pfsp:
            self.pool.add(self.actor, 0)  # PFSP diversity active from iteration 1 of a continuation run (== JAX)

    # ------------------------------------------------------------------------------------------------------------------
    # opponent codes / reset pool / carry
    # ------------------------------------------------------------------------------------------------------------------
    def _anc_codes(self, u, is_opp):
        a = self.args
        f1 = a.anchor_frac if self.use_anchor else 0.0
        f3 = a.self_def_frac if self.use_self_def else 0.0
        f4 = a.self_sel_riichi_frac if self.use_self_sel_riichi else 0.0
        f5 = a.self_yaku_call_frac if self.use_self_yaku_call else 0.0
        c1, c3 = f1, f1 + f3
        c4, c5 = c3 + f4, c3 + f4 + f5
        code = torch.where(u < c1, 1, torch.where(u < c3, 3, torch.where(u < c4, 4, torch.where(u < c5, 5, 0))))
        return torch.where(is_opp, code, torch.zeros_like(code)).long()

    def codes_for_envs(self, u, env_idx):
        is_opp = env_idx >= self.B_self
        if not self.use_static_anc:
            return self._anc_codes(u, is_opp)
        f1 = float(self.args.anchor_frac)
        code = self._anc_codes(f1 + (1.0 - f1) * u, is_opp)
        return torch.where(env_idx >= self.B - self.B_anc, torch.ones_like(code), code)

    def make_pool(self):
        """Per-collect reset pool (M, B): the k-th reset (k mod M) of every env in a duplicate 4-group shares deal
        seed, context and opponent code (== phase2d make_pool + dup_map)."""
        M, B, dev = int(self.args.reset_pool_mult), self.B, self.dev
        seeds = torch.randint(0, 2 ** 62, (M, B), generator=self.gen, device=dev, dtype=torch.int64)
        sc, rnd, hb, ky, late = self.side.sample_contexts(M * B, float(self.args.late_game_frac), self.gen)
        sc, rnd, hb, ky, late = sc.view(M, B, NP), rnd.view(M, B), hb.view(M, B), ky.view(M, B), late.view(M, B)
        codes = torch.zeros((M, B), dtype=torch.long, device=dev)
        if self.use_any_anc:
            u = torch.rand((M, B), generator=self.gen, device=dev)
            if self.use_dup:
                u = u[:, self.dup_src]
            codes = self.codes_for_envs(u, self.ar[None, :].expand(M, B))
        if self.use_dup:
            src = self.dup_src
            seeds, sc, rnd, hb, ky, late = seeds[:, src], sc[:, src], rnd[:, src], hb[:, src], ky[:, src], late[:, src]
        return {"seed": seeds, "sc": sc.contiguous(), "rnd": rnd, "hb": hb, "ky": ky, "late": late, "code": codes}

    def sample_anchor_codes(self):
        if not self.use_any_anc:
            return torch.zeros((self.B,), dtype=torch.long, device=self.dev)
        u = torch.rand((self.B,), generator=self.gen, device=self.dev)
        if self.use_dup:
            u = u[self.dup_src]
        return self.codes_for_envs(u, self.ar)

    def init_carry(self):
        B, dev = self.B, self.dev
        seeds = torch.randint(0, 2 ** 62, (B,), generator=self.gen, device=dev, dtype=torch.int64)
        lseat = torch.randint(0, NP, (B,), generator=self.gen, device=dev)
        if self.use_dup:
            seeds = seeds[self.dup_src]
            lseat = torch.where(self.opp_env, self.dup_seat, lseat)
        sc = torch.full((B, NP), 250, dtype=torch.int32, device=dev)
        zero = torch.zeros((B,), dtype=torch.int32, device=dev)
        self.env.reset_with_context(seeds, sc, zero, zero, zero)
        self.ctxb = self.env.extract_context().clone()
        self.lseat = lseat
        self.anc = self.sample_anchor_codes()

    # ------------------------------------------------------------------------------------------------------------------
    # rollout
    # ------------------------------------------------------------------------------------------------------------------
    def _opp_decode(self, lg, zt, zd, tf, gf, code, mask):
        a = self.args
        if self.use_self_def:
            lg = apply_deal_in_risk_torch(lg, zt, zd, gf, tf[:, :, TC_LAST_DRAW], alpha_sh2=a.self_def_alpha,
                                          alpha_sh1=a.self_def_alpha, alpha_tenpai=0.0,
                                          threat_thresh=SELF_DEF_THREAT_THRESH, row_mask=(code == 3))
        if self.use_self_sel_riichi:
            suppress = (code == 4) & (gf[:, GC_BAD_WAIT] > 0.5) & (gf[:, GC_HAS_NONRIICHI_YAKU] > 0.5)
            m2 = mask.clone()
            m2[:, A_RIICHI] = False
            lg = lg.clone()
            lg[:, A_RIICHI] = torch.where(suppress & m2.any(-1), torch.full_like(lg[:, A_RIICHI], -1e9), lg[:, A_RIICHI])
        if self.use_self_yaku_call:
            post_dora = (torch.round(gf[:, GC_OWN_DORA].float() * 8.0)
                         + (tf[:, :, TC_TARGET].float() * tf[:, :, TC_DORA].float()).sum(-1))
            dora_ok = post_dora >= float(a.self_yaku_call_min_dora) - 0.01
            boost = ((code == 5) & (gf[:, GC_CALL_CONFIRMS_YAKU] > 0.5) & dora_ok).float() * float(a.self_yaku_call_boost)
            lg = lg + boost[:, None] * self.ponchi[None, :]
        return lg

    def _anchor_inputs(self, tf, gf):
        info = self.anchor_info
        tfa = tf[..., :info["n_tc"]]
        if info["drop_greedy_ukeire"]:
            tfa = tfa.clone()
            tfa[..., TC_UKEIRE] = 0
            tfa[..., TC_MAX_UKEIRE_MIN_SHANTEN] = 0
        return tfa, gf[..., :info["n_gd"]]

    def _opp_actions(self, o, mask, anc, live: bool):
        """(B_opp,) opponent actions for envs [B_self, B)."""
        Bs, lo = self.B_self, self.B_self
        tf, gf, tok, tid, tv = o["tile_feat"], o["glob_feat"], o["tok_feat"], o["tok_tile_id"], o["tok_valid"]
        if self.use_static_anc:
            parts = []
            mid = Bs + self.B_opp_non
            if self.B_opp_non > 0:
                lg_o, _, _, _, zt, zd = self._opp_fwd(tf[lo:mid], gf[lo:mid], tok[lo:mid], tid[lo:mid], tv[lo:mid])
                lg_o = self._opp_decode(lg_o, zt, zd, tf[lo:mid], gf[lo:mid], anc[lo:mid], mask[lo:mid])
                parts.append(gumbel_sample(masked_logits(lg_o, mask[lo:mid]), self.gen))
            if self.B_anc > 0:
                tfa, gfa = self._anchor_inputs(tf[mid:], gf[mid:])
                lg_a = self._anc_fwd(tfa, gfa, tok[mid:], tid[mid:], tv[mid:])[0]
                parts.append(gumbel_sample(masked_logits(lg_a, mask[mid:]), self.gen))
            return parts[0] if len(parts) == 1 else torch.cat(parts, 0)
        lg_o, _, _, _, zt, zd = self._opp_fwd(tf[lo:], gf[lo:], tok[lo:], tid[lo:], tv[lo:])
        lg_o = self._opp_decode(lg_o, zt, zd, tf[lo:], gf[lo:], anc[lo:], mask[lo:])
        a_o = gumbel_sample(masked_logits(lg_o, mask[lo:]), self.gen)
        if self.use_anchor:
            tfa, gfa = self._anchor_inputs(tf[lo:], gf[lo:])
            lg_a = self._anc_fwd(tfa, gfa, tok[lo:], tid[lo:], tv[lo:])[0]
            a_a = gumbel_sample(masked_logits(lg_a, mask[lo:]), self.gen)
            a_o = torch.where(anc[lo:] == 1, a_a, a_o)
        return a_o

    @torch.no_grad()
    def collect(self, live: bool):
        B, T, env, tr = self.B, self.T, self.env, self.tr
        pool = self.make_pool()
        M = int(self.args.reset_pool_mult)
        uses = torch.zeros((B,), dtype=torch.long, device=self.dev)
        st = {k: torch.zeros((), dtype=torch.float32, device=self.dev) for k in (
            "episodes", "lrn_dec", "opp_r_sum", "opp_eps", "anchor_r_sum", "anchor_eps", "anchor_lrn_dec", "late_resets",
            "lrn_calls", "guard_empty_rows")}
        grp_t = self.grp_t
        for t in range(T):
            o = env.obs_dict()
            tf, gf, tok, tid, tv = o["tile_feat"], o["glob_feat"], o["tok_feat"], o["tok_tile_id"], o["tok_valid"]
            mask, sp = o["legal_mask"], o["priv_feat"]
            cpl = o["cur_player"].long()
            lg, _, h, x, _, _ = self._actor_fwd(tf, gf, tok, tid, tv)
            ml = masked_logits(lg, mask)
            a = gumbel_sample(ml, self.gen)
            val = self._critic_fwd(h, x, sp)
            learner = torch.ones((B,), dtype=torch.bool, device=self.dev)
            if self.B_opp > 0:
                a_o = self._opp_actions(o, mask, self.anc, live)
                code_o = self.anc[self.B_self:]
                is_seat = cpl[self.B_self:] == self.lseat[self.B_self:]
                if self.use_any_anc:
                    is_l = torch.where(code_o > 0, is_seat, is_seat | live)
                else:
                    is_l = is_seat | live
                a[self.B_self:] = torch.where(is_l, a[self.B_self:], a_o)
                learner[self.B_self:] = is_l
            logp = torch.gather(F.log_softmax(ml, -1), 1, a[:, None])[:, 0]
            skip = (~o["terminated"]) & (mask.sum(-1) == 1) if self.args.no_skip_forced else torch.zeros_like(learner)
            lrn_dec = learner & ~skip
            tr["tf"][t].copy_(tf)
            tr["gf"][t].copy_(gf)
            tr["tok"][t].copy_(tok)
            tr["tid"][t].copy_(tid)
            tr["tv"][t].copy_(tv > 0.5)
            tr["sp"][t].copy_(sp)
            tr["mask"][t].copy_(mask)
            tr["a"][t].copy_(a)
            tr["logp"][t].copy_(logp)
            tr["cp"][t].copy_(cpl)
            tr["val"][t].copy_(val)
            tr["lrn"][t].copy_(lrn_dec)
            tr["skip"][t].copy_(skip)
            is_call = (a >= A_PON) & (a <= A_CHI_R_RED)
            st["lrn_calls"] += (is_call & lrn_dec).sum()
            st["lrn_dec"] += lrn_dec.sum()
            st["guard_empty_rows"] += ((~o["terminated"]) & ~mask.any(-1)).sum()
            # ---- env step (no auto-reset) + potential reward on the terminal single-round state ----
            _, _, _, _ = env.step_only(a.to(torch.int32))
            done = env.done.clone()
            next_ctx, final_score, game_end = env.extract_phi_inputs()
            r4 = grp_t.phi_after(next_ctx, final_score, game_end) - grp_t.grp_value(self.ctxb)
            r4 = torch.where(done[:, None], r4, torch.zeros_like(r4))
            tr["r4"][t].copy_(r4)
            tr["done"][t].copy_(done)
            st["episodes"] += done.sum()
            is_any_anc = self.anc > 0
            r_l = torch.gather(r4, 1, self.lseat[:, None])[:, 0]
            pv = done & self.opp_env & (not live) & ~is_any_anc
            st["opp_r_sum"] += torch.where(pv, r_l, torch.zeros_like(r_l)).sum()
            st["opp_eps"] += pv.sum()
            av = done & is_any_anc
            st["anchor_r_sum"] += torch.where(av, r_l, torch.zeros_like(r_l)).sum()
            st["anchor_eps"] += av.sum()
            st["anchor_lrn_dec"] += (is_any_anc & lrn_dec).sum()
            # ---- masked context reset of the finished envs from the per-collect pool ----
            pidx = torch.remainder(uses, M)
            env.reset_with_context(pool["seed"][pidx, self.ar], pool["sc"][pidx, self.ar], pool["rnd"][pidx, self.ar],
                                   pool["hb"][pidx, self.ar], pool["ky"][pidx, self.ar], mask=done, observe=False)
            env.observe()
            st["late_resets"] += (done & pool["late"][pidx, self.ar]).sum()
            ctx_new = env.extract_context()
            self.ctxb = torch.where(done[:, None], ctx_new, self.ctxb)
            new_seat = torch.randint(0, NP, (B,), generator=self.gen, device=self.dev)
            if self.use_dup:
                new_seat = torch.where(self.opp_env, self.dup_seat, new_seat)
                new_anc = pool["code"][pidx, self.ar]
            else:
                new_anc = self.sample_anchor_codes()
            self.lseat = torch.where(done, new_seat, self.lseat)
            self.anc = torch.where(done, new_anc, self.anc)
            uses = uses + done.long()
        # ---- rollout-end bootstrap (--fix-boundary-ood: acting seat only) ----
        o = env.obs_dict()
        _, _, h, x, _, _ = self._actor_fwd(o["tile_feat"], o["glob_feat"], o["tok_feat"], o["tok_tile_id"],
                                           o["tok_valid"])
        v_end = self._critic_fwd(h, x, o["priv_feat"])
        end_cp = o["cur_player"].long()
        v4_last = F.one_hot(end_cp, NP).float() * v_end[:, None]
        st["late_ctx_frac"] = pool["late"].float().mean()
        st["learner_frac"] = st["lrn_dec"] / float(B * T)
        st["anchor_learner_frac"] = st["anchor_lrn_dec"] / st["lrn_dec"].clamp_min(1.0)
        return v4_last, end_cp, st

    # ------------------------------------------------------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------------------------------------------------------
    def _ppo_loss(self, tf, gf, tok, tid, tv, mask, a, logp_old, adv, ret, sp, ent_c, call_ent_c):
        args = self.args
        lg, vpub, h, x, z_ten, z_deal = self.actor(tf, gf, tok, tid, tv, compute_dtype=torch.float16,
                                                   fast_fp16=self.fast)
        ml = torch.where(mask, lg.float(), torch.full_like(lg, -1e9, dtype=torch.float32))
        lpa = F.log_softmax(ml, -1)
        nlp = torch.gather(lpa, 1, a[:, None])[:, 0]
        probs = torch.where(mask, torch.exp(lpa), torch.zeros_like(lpa))
        ent_per = -torch.where(mask, probs * lpa, torch.zeros_like(lpa)).sum(-1)
        ent = ent_per.mean()
        bkt = decision_bucket(mask)
        cw = (bkt == 1).float()
        call_ent = (cw * ent_per).sum() / cw.sum().clamp_min(1.0)
        dw = (bkt == 0).float()
        disc_sat = (dw * (probs.amax(-1) > 0.99).float()).sum() / dw.sum().clamp_min(1.0)
        lr_ = nlp - logp_old
        ratio = torch.exp(lr_)
        pg = -torch.minimum(ratio * adv, torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * adv).mean()
        vpub_loss = 0.5 * torch.square(vpub.float() - ret).mean()
        spf = sp.float()
        vpriv = self.critic(h.detach(), x.detach(), spf, compute_dtype=torch.float16, jax_exact=not self.fast)
        vpriv_loss = 0.5 * torch.square(vpriv - ret).mean()
        total = (pg - ent_c * ent - call_ent_c * call_ent + args.vf_coef * vpriv_loss + args.vpub_aux_coef * vpub_loss)
        ocw = spf[:, PC_OPP_CAN_WIN:PC_OPP_CAN_WIN + 3 * NUM_TILE].reshape(-1, 3, NUM_TILE) > 0.5
        bce = lambda z, y: F.binary_cross_entropy_with_logits(z.float(), y, reduction="none").mean(-1)  # noqa: E731
        aux_def = (bce(z_ten, ocw.any(-1).float()) + bce(z_deal, ocw.any(1).float())).mean()
        if args.aux_def_coef > 0.0:
            total = total + args.aux_def_coef * aux_def
        if args.aux_hand_coef > 0.0:
            ph = self.critic.aux_hand_apply(x)
            aux_hand = torch.square(ph - spf[:, PC_OPP_HAND:PC_OPP_HAND + 3 * NUM_TILE]).mean(-1).mean()
            total = total + args.aux_hand_coef * aux_hand
        else:
            aux_hand = torch.zeros((), device=tf.device)
        approx_kl = ((ratio - 1.0) - lr_).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_eps).float().mean()
        aux = torch.stack([pg, ent, call_ent, disc_sat, vpub_loss, vpriv_loss, aux_def, aux_hand, approx_kl, clipfrac])
        return total, aux

    AUX_KEYS = ("pg", "ent", "call_ent", "disc_sat_frac", "vpub_loss", "vpriv_loss", "aux_def_loss", "aux_hand_loss",
                "approx_kl", "clipfrac")

    def _lr_now(self) -> float:
        a = self.args
        frac = min(self.opt_steps, a.lr_decay_steps) / max(a.lr_decay_steps, 1)
        return a.lr + (a.lr * 0.3 - a.lr) * frac  # optax.linear_schedule(lr, 0.3 lr, lr_decay_steps)

    def _optim_step(self, total) -> torch.Tensor:
        """Dynamic loss scaling with JAX semantics: skip BOTH optimisers on any non-finite gradient.

        Entirely on-device (no host sync): returns the 0-dim bool `finite` tensor. The host mirrors
        (`loss_scale`, `ls_good`, `opt_steps`) are refreshed by `_sync_optim_host()`."""
        a = self.args
        self.opt_a.zero_grad(set_to_none=True)
        self.opt_c.zero_grad(set_to_none=True)
        (total * self._ls_t).backward()
        inv = torch.reciprocal(self._ls_t)
        ga = [p.grad for p in self.actor.parameters() if p.grad is not None]
        gc = [p.grad for p in self.critic.parameters() if p.grad is not None]
        if ga:
            torch._foreach_mul_(ga, inv)
        if gc:
            torch._foreach_mul_(gc, inv)
        na = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), a.max_grad_norm)
        nc = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), a.max_grad_norm)
        finite = torch.isfinite(na.float()) & torch.isfinite(nc.float())
        self._found_inf.copy_((~finite).float())
        # LR from the successful-step count BEFORE this step (== _lr_now() at the time of the step)
        dsteps = max(int(a.lr_decay_steps), 1)
        frac = torch.clamp(self._steps_t, max=max(int(a.lr_decay_steps), 0)).float() / dsteps
        self._lr_t.copy_(a.lr + (a.lr * 0.3 - a.lr) * frac)
        self.opt_a.step()  # fused kernels: no-op (incl. step count) when found_inf == 1
        self.opt_c.step()
        self._steps_t.add_(finite.long())
        good = torch.where(finite, self._ls_good_t + 1, torch.zeros_like(self._ls_good_t))
        grow = finite & (good >= int(a.loss_scale_window))
        ls = torch.where(finite, torch.where(grow, self._ls_t * 2.0, self._ls_t), self._ls_t * 0.5)
        self._ls_t.copy_(torch.clamp(ls, 1.0, 2.0 ** 16))
        self._ls_good_t.copy_(torch.where(grow, torch.zeros_like(good), good))
        return finite

    def _sync_optim_host(self, extra: list | None = None) -> list:
        """ONE host sync: refresh the host mirrors of the device optimiser state (+ optional extra 0-dim tensors)."""
        extra = extra or []
        vals = torch.stack([self._ls_t.double(), self._ls_good_t.double(), self._steps_t.double()]
                           + [torch.as_tensor(e, device=self.dev).double().reshape(()) for e in extra]).tolist()
        self.loss_scale, self.ls_good, self.opt_steps = float(vals[0]), int(vals[1]), int(vals[2])
        return vals[3:]

    def update(self, v4_last, end_cp, ent_c: float, call_ent_c: float):
        args, tr, T, B = self.args, self.tr, self.T, self.B
        adv, ret, keep = per_player_gae(tr["r4"], tr["val"], tr["done"], tr["cp"], v4_last, end_cp, args.gamma_single,
                                        args.gae_lambda, fix_boundary_ood=True,
                                        skip=tr["skip"] if args.no_skip_forced else None)
        Ntot = T * B
        w = (tr["lrn"] & keep).reshape(Ntot)
        idx = torch.nonzero(w, as_tuple=False)[:, 0]  # compact learner-only rows (one host sync)
        n_act = int(idx.numel())
        flat = {k: tr[k].reshape((Ntot,) + tr[k].shape[2:]) for k in ("tf", "gf", "tok", "tid", "tv", "sp", "mask",
                                                                      "a", "logp")}
        adv_c = adv.reshape(Ntot)[idx]
        ret_c = ret.reshape(Ntot)[idx]
        ones = torch.ones_like(adv_c)
        bkt = decision_bucket(flat["mask"][idx])
        if not args.disable_bucket_adv_norm:
            if args.bucket_sd_floor_global:
                adv_c, nstats = bucket_normalize_safe(adv_c, ones, bkt, float(args.bucket_min_samples), True)
            else:
                adv_c, nstats = bucket_normalize(adv_c, ones, bkt, float(args.bucket_min_samples))
        else:
            mu = adv_c.mean() if n_act else adv_c.sum()
            sd = torch.sqrt(torch.square(adv_c - mu).mean()) if n_act else adv_c.sum()
            adv_c = (adv_c - mu) / (sd + 1e-8)
            nstats = {"adv_raw_std": sd}
        nstats["valid_step_frac"] = keep.float().mean()
        nstats["upd_active_frac"] = torch.tensor(n_act / Ntot)
        n_mb = Ntot // int(args.minibatch_size)
        ent_t = torch.tensor(float(ent_c), device=self.dev)
        cent_t = torch.tensor(float(call_ent_c), device=self.dev)
        ep_auxs, halted, n_steps = [], False, 0
        n_skipped_t = torch.zeros((), dtype=torch.int64, device=self.dev)
        halt_t = None  # target-KL test of the LAST epoch, resolved in the single end-of-update sync
        for ep in range(args.ppo_epochs):
            perm = torch.randperm(n_act, generator=self.upd_gen, device=self.dev) if n_act else idx
            bounds = [(m * n_act) // n_mb for m in range(n_mb + 1)]
            mb_aux = []
            for m in range(n_mb):
                b0, b1 = bounds[m], bounds[m + 1]
                if b1 <= b0:
                    continue
                rows = perm[b0:b1]
                gi = idx[rows]
                tf, tid, a, mask, sp = flat["tf"][gi], flat["tid"][gi], flat["a"][gi], flat["mask"][gi], flat["sp"][gi]
                if not args.disable_sym18:
                    sym = torch.randint(0, NUM_SYM18, (gi.numel(),), generator=self.upd_gen, device=self.dev)
                    tf, tid, a, mask, sp = self.sym.apply(sym, tf, tid, a, mask, sp)
                total, aux = self._loss(tf, flat["gf"][gi], flat["tok"][gi], tid, flat["tv"][gi], mask, a,
                                        flat["logp"][gi], adv_c[rows], ret_c[rows], sp, ent_t, cent_t)
                ok = self._optim_step(total)  # no host sync
                n_steps += 1
                n_skipped_t += (~ok).long()
                mb_aux.append(aux.detach())
            if not mb_aux:
                break
            ep_aux = torch.stack(mb_aux).mean(0)
            ep_auxs.append(ep_aux)
            if args.target_kl > 0:
                kl_t = ep_aux[self.AUX_KEYS.index("approx_kl")]
                if ep < args.ppo_epochs - 1:
                    if float(kl_t) > args.target_kl:  # host sync only when another epoch could follow
                        halted = True
                        break
                else:
                    halt_t = kl_t > args.target_kl  # last epoch: nothing to stop; flag resolved below
        n_skipped, halt_last = self._sync_optim_host([n_skipped_t, halt_t if halt_t is not None else False])
        n_skipped = int(n_skipped)
        halted = halted or bool(halt_last)
        stats = {}
        if ep_auxs:
            mean_aux = torch.stack(ep_auxs).mean(0)
            stats = {k: mean_aux[i] for i, k in enumerate(self.AUX_KEYS)}
        else:
            stats = {k: float("nan") for k in self.AUX_KEYS}
        stats.update(nstats)
        stats.update({"epochs_run": float(len(ep_auxs)), "kl_halted": float(halted), "n_active": float(n_act),
                      "n_mb": float(n_mb), "opt_steps_iter": float(n_steps), "nonfinite_skips_iter": float(n_skipped),
                      "loss_scale": self.loss_scale, "lr_now": self._lr_now()})
        return stats

    # ------------------------------------------------------------------------------------------------------------------
    # side pool / GRP
    # ------------------------------------------------------------------------------------------------------------------
    def side_policy(self, o):
        return self._actor_fwd(o["tile_feat"], o["glob_feat"], o["tok_feat"], o["tok_tile_id"], o["tok_valid"])[0]

    def side_step(self, train_grp: bool):
        self.side.run(self.side_policy, int(self.args.side_steps))
        gl = None
        if train_grp:
            gl = grp_train(self.grp, self.opt_g, self.side, int(self.args.grp_steps), int(self.args.grp_batch),
                           self.grp_gen)
        return gl

    # ------------------------------------------------------------------------------------------------------------------
    # Duplicate vs_anchor evaluation (== phase2d build_eval 'actor' opponent + phase2c telemetry; argmax both sides)
    # ------------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def eval_vs_anchor(self):
        args = self.args
        S = int(args.eval_seeds)
        Bn = S * NP
        dev = self.dev
        env = HakuTorchVecEnv(Bn, device="cuda", obs_dtype="fp32", round_mode="half", skip_forced=True,
                              auto_reset=False, guard_mode=self.guard_mode, with_privileged=False)
        seeds = (torch.arange(S, device=dev, dtype=torch.int64) + int(args.eval_seed_base)).repeat_interleave(NP)
        env.reset(seeds)
        seat = torch.arange(NP, device=dev).repeat(S)
        raw_tf = torch.empty_like(env.tile_feat)
        raw_gf = torch.empty_like(env.glob_feat)
        raw_mask = torch.empty_like(env.legal_mask)
        term = torch.zeros((Bn,), dtype=torch.bool, device=dev)
        kc = torch.zeros((Bn,), dtype=torch.long, device=dev)
        cnt = torch.zeros((Bn, len(TELEMETRY_KEYS)), dtype=torch.long, device=dev)
        flag = torch.zeros((Bn, len(TELEMETRY_KEYS)), dtype=torch.bool, device=dev)
        n_steps = 0
        for i in range(int(args.eval_max_steps)):
            if i % 32 == 0 and bool(term.all().item()):
                break
            o = env.obs_dict()
            rc = env.lib.haku_gpu_observe_v7(Bn, 0, 0, env.states.data_ptr(), raw_tf.data_ptr(), raw_gf.data_ptr(),
                                             None, None, None, None, raw_mask.data_ptr(), None, None, env._stream_ptr())
            if rc != 0:
                raise RuntimeError(f"raw-mask observe failed: {rc}")
            tf, gf, tok, tid, tv = o["tile_feat"], o["glob_feat"], o["tok_feat"], o["tok_tile_id"], o["tok_valid"]
            lg = self.actor(tf, gf, tok, tid, tv, compute_dtype=torch.float32, fast_fp16=False)[0]
            ours = torch.argmax(masked_logits(lg, o["legal_mask"]), -1)
            tfa, gfa = self._anchor_inputs(tf, gf)
            la = self.anchor(tfa, gfa, tok, tid, tv, compute_dtype=torch.float32, fast_fp16=False)[0]
            theirs = torch.argmax(masked_logits(la, raw_mask), -1)
            cpl = o["cur_player"].long()
            is_me = cpl == seat
            a = torch.where(is_me, ours, theirs)
            lp_rel = torch.remainder(seat - cpl, NP)
            deal_src = torch.gather(gf[:, GC_LAST_PLAYER:GC_LAST_PLAYER + NP], 1, lp_rel[:, None])[:, 0] > 0.5
            ev = torch.stack([
                is_me & ((a == A_TSUMO) | (a == A_RON)),
                (~is_me) & (a == A_RON) & deal_src,
                is_me & (a == A_RIICHI),
                is_me & (a >= A_PON) & (a <= A_CHI_R_RED),
            ], -1) & (~term)[:, None]
            cnt = cnt + (ev & ~flag).long()
            flag = flag | ev
            ctx0 = env.extract_context()
            env.step(a.to(torch.int32))
            term = env.done.clone()
            ctx1 = env.extract_context()
            kch = (~term) & ((ctx1[:, CTX_ROUND] != ctx0[:, CTX_ROUND]) | (ctx1[:, CTX_HONBA] != ctx0[:, CTX_HONBA]))
            flag = flag & ~kch[:, None]
            kc = kc + kch.long()
            n_steps = i + 1
        scores = env.extract_context()[:, CTX_SCORE:CTX_SCORE + NP].cpu().numpy()
        res = summarize_duplicate(scores, term.cpu().numpy(), seat.cpu().numpy(), S)
        res["max_steps_used"] = int(n_steps)
        res["telemetry"] = summarize_telemetry((kc + 1).cpu().numpy(), cnt.cpu().numpy())
        res["seed_namespace"] = "haku_engine splitmix64 (NOT the ledger's Mahjax PRNGKey namespace)"
        res["eval_seed_base"] = int(args.eval_seed_base)
        res["eval_seeds"] = S
        del env
        return res

    def run_eval(self, label, train_sec):
        t_e = time.perf_counter()
        res = {"label": label, "train_sec": round(train_sec, 1)}
        if self.anchor is not None:
            res["vs_anchor"] = self.eval_vs_anchor()
        r2, nval = grp_val_r2(self.grp, self.side)
        r2t, _ = grp_val_r2(self.grp_t, self.side)
        res["grp_val_r2"], res["grp_target_val_r2"], res["grp_val_samples"] = _f(r2), _f(r2t), int(nval.item())
        res["eval_sec"] = round(time.perf_counter() - t_e, 1)
        if "vs_anchor" in res:
            va = res["vs_anchor"]
            msg = (f"vs_anchor: rank {va['mean_rank']['mean']:.3f} [{va['mean_rank']['ci95_low']:.3f},"
                   f"{va['mean_rank']['ci95_high']:.3f}] pt {va['tenhou_pt']['mean']:+.1f} "
                   f"win {va['telemetry']['win_rate']:.3f} dealin {va['telemetry']['deal_in_rate']:.3f} "
                   f"riichi {va['telemetry']['riichi_rate']:.3f} call {va['telemetry']['call_rate']:.3f} "
                   f"({va['n_completed']}/{va['n_games']} done)")
        else:
            msg = "vs_anchor: skipped (no --anchor-params)"
        print(f"{TAG} >>> EVAL[{label}] t_train={train_sec:.0f}s {msg} grp_r2={res['grp_val_r2']:.3f} "
              f"grp_t_r2={res['grp_target_val_r2']:.3f} ({res['eval_sec']}s)", flush=True)
        return res

    # ------------------------------------------------------------------------------------------------------------------
    # compile warm-up (excluded from the budget, == JAX JIT warm-up)
    # ------------------------------------------------------------------------------------------------------------------
    def warmup(self):
        t0 = time.perf_counter()
        if not self.args.compile:
            return 0.0
        o = self.env.obs_dict()
        with torch.no_grad():
            _, _, h, x, _, _ = self._actor_fwd(o["tile_feat"], o["glob_feat"], o["tok_feat"], o["tok_tile_id"],
                                               o["tok_valid"])
            self._critic_fwd(h, x, o["priv_feat"])
            if self.B_opp > 0:
                self._opp_actions(o, o["legal_mask"], self.anc, False)
            so = self.side.env.obs_dict()
            self.side_policy(so)
        # loss: two different minibatch sizes so the dynamic-shape graph is built before the clock starts.
        # The sizes bracket the real compact minibatch (learner rows / n_mb ~= 0.5-0.7 * mbs); warming up with
        # smaller sizes makes inductor specialise on a size-class guard (e.g. `6528*n < 5242880`) that the real
        # minibatches then fail -> a 20-40 s recompile inside the timed budget.
        mbs = int(self.args.minibatch_size)
        for nn_ in (mbs, max(8, int(0.6 * mbs))):
            # fresh index-gathered tensors (no `_base`), exactly like update()'s minibatches -> no guard-failure recompile
            gi = torch.arange(nn_, device=self.dev) % self.B
            mask = o["legal_mask"][gi]
            a = torch.argmax(masked_logits(torch.zeros((nn_, NUM_ACTIONS), device=self.dev), mask), -1)
            zf = torch.zeros((nn_,), device=self.dev)
            total, _ = self._loss(o["tile_feat"][gi], o["glob_feat"][gi], o["tok_feat"][gi],
                                  o["tok_tile_id"][gi].to(torch.int8), o["tok_valid"][gi] > 0.5, mask, a,
                                  zf.clone(), zf.clone(), zf.clone(), o["priv_feat"][gi],
                                  torch.tensor(0.0, device=self.dev), torch.tensor(0.0, device=self.dev))
            total.backward()
        self.opt_a.zero_grad(set_to_none=True)
        self.opt_c.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0


# ======================================================================================================================
# CLI
# ======================================================================================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    B = argparse.BooleanOptionalAction
    ap.add_argument("--train-seconds", type=float, default=7200.0,
                    help="training wall-clock budget (excl. compile warm-up / eval / save); <= 0 = no time limit "
                         "(requires --max-iters > 0)")
    ap.add_argument("--max-iters", type=int, default=0, help="stop after this many PPO iterations (0 = no limit)")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, required=True, help="training seed (register it in docs/SEED_LEDGER.md)")
    ap.add_argument("--resume-dir", type=str, default="")
    ap.add_argument("--anchor-params", type=str, default="")
    # ---- rollout / PPO ----
    ap.add_argument("--num-envs", type=int, default=256,
                    help="parallel tables (v7_exactv6cfg: 256; other values are recorded in features.deviations)")
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-decay-steps", type=int, default=20000)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--ent-coef-end", type=float, default=0.003, help="<0 = constant")
    ap.add_argument("--call-ent-coef", type=float, default=0.015)
    ap.add_argument("--call-ent-coef-end", type=float, default=0.01, help="<0 = constant")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--vpub-aux-coef", type=float, default=0.25)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--aux-def-coef", type=float, default=0.2)
    ap.add_argument("--aux-hand-coef", type=float, default=0.1)
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--gamma-single", type=float, default=1.0)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--loss-scale-init", type=float, default=2.0 ** 12)
    ap.add_argument("--loss-scale-window", type=int, default=500)
    ap.add_argument("--disable-sym18", action="store_true")
    ap.add_argument("--disable-bucket-adv-norm", action="store_true")
    ap.add_argument("--bucket-min-samples", type=int, default=16)
    ap.add_argument("--bucket-sd-floor-global", action=B, default=True)
    ap.add_argument("--fix-boundary-ood", action=B, default=True,
                    help="must stay on: the legacy 4-seat bootstrap needs observe_as (not available in the engine)")
    ap.add_argument("--no-skip-forced", action="store_true",
                    help="forced one-legal-action nodes become GAE pass-through rows (JAX recipe); default = engine "
                         "skip-forced step")
    # ---- PFSP / duplicate / anchor / opponent modes ----
    ap.add_argument("--disable-pfsp", action="store_true")
    ap.add_argument("--pfsp-frac", type=float, default=0.5)
    ap.add_argument("--pool-size", type=int, default=24)
    ap.add_argument("--snap-every", type=int, default=15)
    ap.add_argument("--pfsp-temp", type=float, default=0.1)
    ap.add_argument("--pfsp-ema", type=float, default=0.2)
    ap.add_argument("--duplicate-train", action=B, default=True)
    ap.add_argument("--reset-pool-mult", type=int, default=6)
    ap.add_argument("--anchor-frac", type=float, default=0.25)
    ap.add_argument("--static-anchor-slice", action=B, default=True)
    ap.add_argument("--self-def-frac", type=float, default=0.2)
    ap.add_argument("--self-def-alpha", type=float, default=60.0)
    ap.add_argument("--self-sel-riichi-frac", type=float, default=0.0)
    ap.add_argument("--self-yaku-call-frac", type=float, default=0.15)
    ap.add_argument("--self-yaku-call-boost", type=float, default=2.0)
    ap.add_argument("--self-yaku-call-min-dora", type=float, default=0.0)
    ap.add_argument("--train-call-shanten-guard", choices=sorted(GUARD_MODE_MAP), default="advance_normal_or_yakuhai")
    # ---- side pool / GRP ----
    ap.add_argument("--side-envs", type=int, default=256)
    ap.add_argument("--side-steps", type=int, default=64)
    ap.add_argument("--side-every", type=int, default=4)
    ap.add_argument("--grp-buffer-games", type=int, default=4096)
    ap.add_argument("--grp-warmup-games", type=int, default=256)
    ap.add_argument("--grp-steps", type=int, default=16)
    ap.add_argument("--grp-batch", type=int, default=2048)
    ap.add_argument("--grp-lr", type=float, default=1e-3)
    ap.add_argument("--grp-ema", type=float, default=0.99)
    ap.add_argument("--late-game-frac", type=float, default=0.15)
    # ---- fresh-init architecture (ignored on --resume-dir) ----
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-blocks", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--attn-heads", type=int, default=6)
    ap.add_argument("--attn-dk", type=int, default=16)
    ap.add_argument("--pass-init-bias", type=float, default=1.2)
    ap.add_argument("--riichi-init-bias", type=float, default=0.8)
    # ---- systems ----
    ap.add_argument("--compile", action=B, default=True)
    ap.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
                    default="default")
    ap.add_argument("--fast-fp16", action=B, default=False,
                    help="opt-in: pure-FP16 actor trunk (fast_fp16=True) + native FP16 critic GEMMs (jax_exact=False). "
                         "Default (off) = fp16 GEMM / fp32 accumulate matching JAX _dense16 (jax_exact=True)")
    ap.add_argument("--obs-dtype", choices=("fp16", "fp32"), default="fp16")
    # ---- eval / save / log ----
    ap.add_argument("--eval-seeds", type=int, default=64)
    ap.add_argument("--eval-every-sec", type=float, default=1800.0)
    ap.add_argument("--eval-max-steps", type=int, default=3000)
    ap.add_argument("--eval-seed-base", type=int, default=90_000_000)
    ap.add_argument("--save-every-sec", type=float, default=3600.0)
    ap.add_argument("--keep-periodic-ckpts", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args(argv)
    if args.train_seconds <= 0 and args.max_iters <= 0:
        raise ValueError("--train-seconds <= 0 requires --max-iters > 0")
    if args.max_iters < 0:
        raise ValueError("--max-iters must be >= 0")
    if not args.fix_boundary_ood:
        raise NotImplementedError("--no-fix-boundary-ood needs observe_as (4-seat bootstrap); not supported")
    if args.self_yaku_call_min_dora != 0.0:
        raise NotImplementedError("--self-yaku-call-min-dora > 0 needs the raw red-five target; not supported")
    if (args.num_envs * args.rollout_len) % args.minibatch_size != 0:
        raise ValueError("num_envs * rollout_len must be divisible by minibatch_size")
    if args.static_anchor_slice and args.anchor_params and not (0.0 < args.anchor_frac <= 1.0):
        raise ValueError("--static-anchor-slice requires 0 < --anchor-frac <= 1")
    tot = args.anchor_frac + args.self_def_frac + args.self_sel_riichi_frac + args.self_yaku_call_frac
    if not (0.0 <= tot <= 1.0):
        raise ValueError(f"opponent-mode fractions sum to {tot} > 1")
    assert 0.0 <= args.late_game_frac <= 1.0 and 0.0 <= args.grp_ema < 1.0
    assert 0.0 <= args.pfsp_frac < 1.0 and args.pool_size >= 1 and args.snap_every >= 1 and args.side_every >= 1
    return args


def module_hashes() -> dict:
    out = {}
    for p in sorted((ENGINE_ROOT / "haku_engine").glob("*.py")):
        out[f"haku_engine/{p.name}"] = sha256_file(p)
    for p in sorted((ENGINE_ROOT / "csrc").glob("*")):
        out[f"csrc/{p.name}"] = sha256_file(p)
    for nm in ("libhaku_engine.so", "haku_kernels.cubin", "haku_luts.bin"):
        out[f"build/{nm}"] = sha256_file(ENGINE_ROOT / "build" / nm)
    return out


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {"git_engine": git_provenance(ENGINE_ROOT), "git_mahjong_ai": git_provenance(MAHJONG_AI_DIR),
                  "script_sha256": sha256_file(__file__), "module_sha256s": module_hashes(),
                  "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                  "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "python": platform.python_version(),
                  "mahjax_version_reference": _pkg_version("mahjax"), "jax_version_reference": _pkg_version("jax"),
                  "lineage": lineage_provenance(args.resume_dir, 0.0),
                  "anchor_sha256": sha256_file(args.anchor_params) if args.anchor_params else None}
    print(f"{TAG} args={json.dumps(vars(args))}", flush=True)
    tr = PPOTrainerV7(args)
    print(f"{TAG} rollout split: B_self={tr.B_self} B_opp={tr.B_opp} (dup={'ON' if tr.use_dup else 'OFF'}, "
          f"{tr.B_opp // NP if tr.use_dup else 0} groups) static anchor slice B_anc={tr.B_anc} "
          f"(anchor={tr.anchor_info['path'] if tr.anchor_info else None}) self_def={tr.use_self_def} "
          f"yaku_call={tr.use_self_yaku_call} sel_riichi={tr.use_self_sel_riichi} compile={args.compile} "
          f"fast_fp16={args.fast_fp16}", flush=True)
    if tr.resume_info:
        print(f"{TAG} RESUMED from {tr.resume_info['dir']} (grp_target "
              f"{'loaded' if tr.resume_info['grp_target_file'] else 'MISSING -> copy of grp'}; pi.b PASS="
              f"{tr.resume_info['pi_b_pass']:+.4f} RIICHI={tr.resume_info['pi_b_riichi']:+.4f}; fresh optimisers)",
              flush=True)
    tr.init_carry()
    compile_sec = tr.warmup()
    print(f"{TAG} compile warm-up (excluded from budget): {compile_sec:.1f}s", flush=True)

    budget = float(args.train_seconds)
    has_budget = budget > 0

    def time_left(ts):
        return (not has_budget) or ts < budget

    # ---------------- GRP warm-up (budgeted, == JAX) ----------------
    train_sec = 0.0
    t0 = time.perf_counter()
    while tr.side.n_games() < args.grp_warmup_games and time_left(train_sec + (time.perf_counter() - t0)):
        tr.side_step(train_grp=not (args.resume_dir and args.side_every > 1))
    torch.cuda.synchronize()
    train_sec += time.perf_counter() - t0
    tr.grp_t = copy.deepcopy(tr.grp) if tr.grp_t_resume is None else tr.grp_t_resume
    tr.grp_t.requires_grad_(False)
    r2w, _ = grp_val_r2(tr.grp, tr.side)
    print(f"{TAG} GRP warm-up: {tr.side.n_games()} hanchans in {train_sec:.1f}s (budgeted) val_r2={float(r2w):.3f}",
          flush=True)

    history, evals_log = [], []
    it = 0
    tot = {"decisions": 0, "learner_decisions": 0, "episodes": 0, "side_hanchans": 0, "snapshots": 0, "anchor_eps": 0,
           "anchor_r_sum": 0.0, "late_resets": 0, "ckpt_saves": 0, "nonfinite_skips": 0, "opt_steps": 0}
    last_save = time.perf_counter()
    next_eval = args.eval_every_sec
    gl = float("nan")
    ckpt_sha = None
    sec_tot = {"side": 0.0, "collect": 0.0, "update": 0.0}
    while time_left(train_sec) and (args.max_iters <= 0 or it < args.max_iters):
        t_it = time.perf_counter()
        prog = (train_sec / budget) if has_budget else (it / max(args.max_iters, 1))
        prog = min(1.0, max(0.0, prog))
        ent_c = args.ent_coef if args.ent_coef_end < 0 else args.ent_coef + prog * (args.ent_coef_end - args.ent_coef)
        call_ent_c = (args.call_ent_coef if args.call_ent_coef_end < 0
                      else args.call_ent_coef + prog * (args.call_ent_coef_end - args.call_ent_coef))
        t_s = time.perf_counter()
        if it % args.side_every == 0:
            g = tr.side_step(train_grp=True)
            gl = float(g.item()) if g is not None else gl
            if args.grp_ema > 0.0:
                grp_ema_update(tr.grp_t, tr.grp, float(args.grp_ema))
            else:
                tr.grp_t.load_state_dict(tr.grp.state_dict())
        sec_side = time.perf_counter() - t_s
        oi = None if args.disable_pfsp else tr.pool.sample()
        live = oi is None
        with torch.no_grad():
            if live:
                tr.opp_model.load_state_dict(tr.actor.state_dict())
            else:
                tr.opp_model.load_state_dict(tr.pool.items[oi]["params"])
        t_c = time.perf_counter()
        v4_last, end_cp, cst = tr.collect(live)
        torch.cuda.synchronize()
        sec_collect = time.perf_counter() - t_c
        t_u = time.perf_counter()
        ust = tr.update(v4_last, end_cp, ent_c, call_ent_c)
        torch.cuda.synchronize()
        sec_update = time.perf_counter() - t_u
        cst_h = {k: _f(v) for k, v in cst.items()}
        tr.pool.record(oi, cst_h["opp_r_sum"], int(cst_h["opp_eps"]))
        it += 1
        if not args.disable_pfsp and it % args.snap_every == 0:
            tr.pool.add(tr.actor, it)
            tot["snapshots"] += 1
        dt_it = time.perf_counter() - t_it
        train_sec += dt_it
        sec_tot["side"] += sec_side
        sec_tot["collect"] += sec_collect
        sec_tot["update"] += sec_update
        tot["decisions"] += args.num_envs * args.rollout_len
        tot["learner_decisions"] += int(cst_h["lrn_dec"])
        tot["episodes"] += int(cst_h["episodes"])
        tot["side_hanchans"] = tr.side.n_games()
        tot["anchor_eps"] += int(cst_h["anchor_eps"])
        tot["anchor_r_sum"] += cst_h["anchor_r_sum"]
        tot["late_resets"] += int(cst_h["late_resets"])
        tot["nonfinite_skips"] += int(ust["nonfinite_skips_iter"])
        tot["opt_steps"] = tr.opt_steps
        if cst_h["guard_empty_rows"] != 0.0:
            raise RuntimeError("call-shanten guard removed every legal action of a live node")
        u_h = {k: _f(v) for k, v in ust.items()}
        for k in ("pg", "approx_kl", "vpriv_loss", "vpub_loss"):
            if not math.isfinite(u_h[k]) and u_h["n_active"] > 0:
                raise FloatingPointError(f"non-finite {k} at iter {it}: {u_h[k]}")
        if it % args.log_every == 0 or it == 1 or (args.max_iters and it == args.max_iters):
            row = {"iter": it, "train_sec": round(train_sec, 2), **tot, **u_h,
                   **{(f"it_{k}" if k in tot else k): v for k, v in cst_h.items()},
                   "ent_coef_now": round(ent_c, 6), "call_ent_coef_now": round(call_ent_c, 6),
                   "sec_iter": round(dt_it, 4), "sec_side": round(sec_side, 4), "sec_collect": round(sec_collect, 4),
                   "sec_update": round(sec_update, 4), "dec_per_sec_iter": round(args.num_envs * args.rollout_len / dt_it, 1),
                   "dec_per_sec_cum": round(tot["decisions"] / max(train_sec, 1e-9), 1),
                   "anchor_r_mean": round(tot["anchor_r_sum"] / max(tot["anchor_eps"], 1), 5),
                   "grp_ce": gl, "opp_snapshot_it": None if oi is None else tr.pool.items[oi]["it"],
                   "pool_size_now": len(tr.pool.items)}
            history.append(row)
            print(f"{TAG} it={it} t={train_sec:.0f}s dec={tot['decisions']:,} ({row['dec_per_sec_cum']:,.0f}/s, iter "
                  f"{row['dec_per_sec_iter']:,.0f}/s) ep={tot['episodes']:,} side_h={tot['side_hanchans']:,} "
                  f"pg={u_h['pg']:+.4f} ent={u_h['ent']:.3f} call_ent={u_h['call_ent']:.3f} kl={u_h['approx_kl']:.4f} "
                  f"clip={u_h['clipfrac']:.3f} vpriv={u_h['vpriv_loss']:.4f} vpub={u_h['vpub_loss']:.4f} "
                  f"aux_def={u_h['aux_def_loss']:.4f} aux_hand={u_h['aux_hand_loss']:.4f} grp_ce={gl:.4f} "
                  f"act={u_h['upd_active_frac']:.2f} lrn={cst_h['learner_frac']:.2f} opp={row['opp_snapshot_it']} "
                  f"pool={len(tr.pool.items)} ls={tr.loss_scale:.0f} late_pool={cst_h['late_ctx_frac']:.2f} "
                  f"[side {sec_side:.2f}s collect {sec_collect:.2f}s update {sec_update:.2f}s]", flush=True)
        if has_budget and train_sec >= next_eval and train_sec < budget:
            evals_log.append(tr.run_eval(f"it{it}", train_sec))
            next_eval += args.eval_every_sec
        if args.save_every_sec > 0 and time.perf_counter() - last_save >= args.save_every_sec:
            sub = f"ckpt_it{it}_{int(round(train_sec))}s" if args.keep_periodic_ckpts else ""
            ckpt_sha = save_checkpoint(out_dir, tr.actor, tr.critic, tr.grp, tr.grp_t, subdir=sub)
            last_save = time.perf_counter()
            tot["ckpt_saves"] += 1
            print(f"{TAG} [CKPT] it={it} t_train={train_sec:.0f}s -> {out_dir}{' (+' + sub + ')' if sub else ''}",
                  flush=True)

    ckpt_sha = save_checkpoint(out_dir, tr.actor, tr.critic, tr.grp, tr.grp_t)
    print(f"{TAG} checkpoint saved -> {out_dir}", flush=True)
    final = tr.run_eval("final", train_sec)
    evals_log.append(final)
    lineage = provenance["lineage"]
    lineage["cumulative_lineage_train_sec"] = round(lineage["parent_cumulative_train_sec"] + train_sec, 1)
    n_actor = int(sum(p.numel() for p in tr.actor.parameters()))
    n_critic = int(sum(p.numel() for p in tr.critic.parameters()))
    report = {
        "arm": "B++v4/v5 (HakuEngine torch)", "trainer_script": "haku_engine/train_ppo_v7.py",
        "args": vars(args),
        "features": {
            "obs_version": "v7", "tile_channels": N_TC_V7, "glob_dim": N_GD_V7,
            "actor_arch": {"d_model": tr.actor.d_model, "n_blocks": tr.actor.n_blocks, "hidden": tr.actor.hidden,
                           "n_tc": tr.actor.n_tc, "n_gd": tr.actor.n_gd},
            "B_self": tr.B_self, "B_opp": tr.B_opp, "B_anc": tr.B_anc, "B_opp_non": tr.B_opp_non,
            "duplicate_train": {"enabled": tr.use_dup, "groups": tr.B_opp // NP if tr.use_dup else 0},
            "anchor": {"enabled": tr.use_anchor, "info": tr.anchor_info, "frac": args.anchor_frac,
                       "static_slice": tr.use_static_anc, "episodes": tot["anchor_eps"],
                       "learner_r_mean": round(tot["anchor_r_sum"] / max(tot["anchor_eps"], 1), 5)},
            "opponent_modes": {"self_def": tr.use_self_def, "self_sel_riichi": tr.use_self_sel_riichi,
                               "self_yaku_call": tr.use_self_yaku_call},
            "stabilizers": {"bucket_sd_floor_global": bool(args.bucket_sd_floor_global),
                            "fix_boundary_ood": bool(args.fix_boundary_ood), "pool_size": args.pool_size,
                            "snap_every": args.snap_every, "rollout_len": args.rollout_len},
            "sym18": not args.disable_sym18, "compact_update": "learner-only rows (w > 0), zero padding",
            "train_call_shanten_guard": args.train_call_shanten_guard,
            "grp_ema": args.grp_ema, "late_game_frac": args.late_game_frac, "resume": tr.resume_info,
            "skip_forced": not args.no_skip_forced, "compile": bool(args.compile), "fast_fp16": bool(args.fast_fp16),
            "obs_dtype": args.obs_dtype,
            "deviations": [
                "walls/dealers from HakuEngine splitmix64 RNG (not jax.random); eval seeds are a different namespace",
                "fix_boundary_ood mandatory (no observe_as)",
                "skip_forced: fused skip-forced engine step (JAX recipe: --no-skip-forced; D-24 confound)"
                if not args.no_skip_forced else
                "no_skip_forced: pass-through rows kept, forced nodes detected on the GUARDED mask (JAX: raw mask)",
                ("fast_fp16=True: pure-FP16 actor trunk + native FP16 critic GEMMs (NOT JAX _dense16 numerics)"
                 if args.fast_fp16 else
                 "fast_fp16=False: fp16 GEMM / fp32 accumulate actor + jax_exact critic (== JAX _dense16)"),
                (f"num_envs={args.num_envs} (v7_exactv6cfg: 256; changes decisions per update and minibatches per "
                 f"iteration: D-24 confound)" if args.num_envs != 256 else "num_envs=256 (== v7_exactv6cfg)"),
                "self_def TSUMOGIRI risk from TC_LAST_DRAW one-hot (== raw last_draw where TSUMOGIRI is legal)",
                "empty compact minibatches skipped (JAX: zero-gradient AdamW step)",
                "eval: vs_anchor only (no vs_shanten / vs_v2); actor + anchor run fp32 forward on fp32 obs",
                "no lrn_nonadv_call telemetry (engine exposes only the guarded mask in training)",
            ],
        },
        "throughput": {"train_sec_used": round(train_sec, 1), "decisions": tot["decisions"],
                       "dec_per_sec": round(tot["decisions"] / max(train_sec, 1e-9), 1),
                       "learner_dec_per_sec": round(tot["learner_decisions"] / max(train_sec, 1e-9), 1),
                       "sec_side": round(sec_tot["side"], 2), "sec_collect": round(sec_tot["collect"], 2),
                       "sec_update": round(sec_tot["update"], 2)},
        "actor_params": n_actor, "critic_priv_aux_params": n_critic,
        "compile_sec_excluded": round(compile_sec, 1), "train_sec_used": round(train_sec, 1),
        "cumulative_lineage_train_sec": lineage["cumulative_lineage_train_sec"],
        "iterations": it, "totals": tot, "snapshot_pool": tr.pool.summary(),
        "checkpoint_sha256": ckpt_sha, "final": final, "evals": evals_log, "history": history,
        "provenance": provenance,
    }
    (out_dir / REPORT_NAME).write_text(json.dumps(report, indent=2, default=str))
    print(f"{TAG} DONE -> {out_dir / REPORT_NAME}", flush=True)
    return report


if __name__ == "__main__":
    main()
