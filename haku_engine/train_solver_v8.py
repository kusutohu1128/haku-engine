#!/usr/bin/env python3
"""HakuSolver v8 Trainer: Supervised Opponent Belief + GPU Shared-World Counterfactual Regret (Deep CFR / CRN).

Directly targets the 3 Mortal V4 gaps diagnosed on 4,000 Dev-1000 hanchans (`diag_mortal_breakdown.py`):
  1. Bad-wait Riichi over-declaration (58.2% vs 40.0%) & missing Damaten wins (0.82% vs 5.64%)
     -> Counterfactual CRN evaluates `RIICHI` vs `Damaten` on identical walls with `HakuGRPTorch.phi_after`.
  2. Post-call win-rate & EV deficit (-70.9 vs +534.3 net pts/call)
     -> `ExactMathFeat` provides exact post-call ukeire delta & yaku-verified EV + Open-Call CRN rollouts.
  3. Excess deal-ins into Open & Damaten opponents (+1.68%/kyoku)
     -> Zero-drift supervised `HakuBeliefNetTorch` + analytical furiten-suji/kabe masks.

Supports BOTH deployment modes simultaneously:
  - Stage 1 (`--distill-base-pkl`, default ON): Distills counterfactual regret improvements + belief aux heads directly
    into `actor_params_Bplusplus_v2.pkl` (100% drop-in compatible with `eval_vs_mortal_libriichi.py` & `riichilab_bot.py`).
  - Stage 2/3 (`hybrid_v8.pt` + `belief_v8.pt`): Saves full `HakuHybridActorV8Torch` + `HakuBeliefNetTorch` weights for
    `HakuCpuRealtimeSolver` (< 5.8 ms VPS CPU ExactMath + Belief-CRN search).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from haku_engine import (  # noqa: E402
    HakuBeliefNetTorch,
    HakuHybridActorV8Torch,
    HakuTorchVecEnv,
    compute_belief_supervised_loss,
    compute_gpu_counterfactual_regrets,
)
from haku_engine.model_v7_torch import HakuActorV4Torch, HakuGRPTorch  # noqa: E402


def sample_single_round_contexts(rng: np.random.Generator, num_envs: int, late_game_frac: float = 0.25):
    """Sample diverse single-round hanchan contexts with South / All-Last focus for rank-aware CFR."""
    scores = np.full((num_envs, 4), 250, dtype=np.int32)
    rounds = rng.integers(0, 8, size=(num_envs,), dtype=np.int32)
    n_late = int(num_envs * late_game_frac)
    if n_late > 0:
        rounds[:n_late] = rng.choice(np.array([6, 7, 7, 8], dtype=np.int32), size=(n_late,))
    # Realistic zero-sum score spread around 25,000 (sum = 1,000 in 100-pt units)
    raw_delta = rng.normal(0.0, 95.0, size=(num_envs, 4))
    raw_delta -= raw_delta.mean(axis=1, keepdims=True)
    sc = np.clip(np.round(250.0 + raw_delta), 20, 620).astype(np.int32)
    # Fix exact sum == 1000
    sc[:, 0] += 1000 - sc.sum(axis=1)
    scores[:] = sc
    honba = rng.choice(np.array([0, 0, 0, 1, 1, 2, 3], dtype=np.int32), size=(num_envs,))
    kyotaku = rng.choice(np.array([0, 0, 0, 0, 1, 2], dtype=np.int32), size=(num_envs,))
    # Subtract kyotaku * 10 from random seats so total table points == 1000
    scores[:, 3] = np.maximum(10, scores[:, 3] - kyotaku * 10)
    return scores, rounds, honba, kyotaku


def select_cfr_focus_rows(obs: dict[str, torch.Tensor], logits: torch.Tensor, max_roots: int) -> torch.Tensor:
    """Prioritize tactical forks (Riichi vs Damaten, Call vs Pass) & close-margin decisions for GPU CRN branching."""
    lm = obs["legal_mask"]
    n_legal = lm.sum(dim=-1)
    multi = n_legal >= 2
    masked = torch.where(lm, logits.float(), torch.full_like(logits.float(), -1e9))
    top2 = torch.topk(masked, k=2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]).clamp_min(0.0)

    is_riichi_fork = lm[:, 72]
    is_call_fork = lm[:, 84] & (lm[:, 75:84].any(dim=-1))
    score = torch.where(
        multi,
        1.0 / (0.25 + margin) + 3.0 * is_riichi_fork.float() + 2.5 * is_call_fork.float(),
        torch.full_like(margin, -1e9),
    )
    k = min(int(max_roots), int(multi.sum().item()))
    if k <= 0:
        return torch.zeros((0,), dtype=torch.long, device=logits.device)
    return torch.topk(score, k=k, dim=-1).indices


def run_trainer(args: argparse.Namespace) -> dict:
    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resume_dir = Path(args.resume_dir)
    actor_pkl = resume_dir / "actor_params_Bplusplus_v2.pkl"
    grp_pkl = resume_dir / "grp_target_params_Bplusplus_v2.pkl"
    if not grp_pkl.exists():
        grp_pkl = resume_dir / "grp_params_Bplusplus_v2.pkl"

    base_actor = HakuActorV4Torch.from_jax_pkl(actor_pkl, device="cuda")
    ref_actor = HakuActorV4Torch.from_jax_pkl(actor_pkl, device="cuda").eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)
    grp = HakuGRPTorch.from_jax_pkl(grp_pkl, device="cuda").eval()
    for p in grp.parameters():
        p.requires_grad_(False)

    belief = HakuBeliefNetTorch().cuda()
    hybrid = HakuHybridActorV8Torch(base_actor, belief).cuda()

    opt_belief = torch.optim.AdamW(belief.parameters(), lr=args.belief_lr, weight_decay=1e-4)
    actor_params = list(hybrid.base.parameters()) + list(hybrid.math_tile_mlp.parameters()) + list(hybrid.math_glob_mlp.parameters())
    opt_actor = torch.optim.AdamW(actor_params, lr=args.actor_lr, weight_decay=1e-4)

    B = int(args.num_envs)
    env = HakuTorchVecEnv(
        num_envs=B,
        obs_dtype="fp16",
        round_mode="single",
        skip_forced=True,
        auto_reset=False,
        guard_mode=args.guard_mode,
    )
    sc, rnd, hb, ky = sample_single_round_contexts(rng, B, late_game_frac=args.late_game_frac)
    seeds = rng.integers(1, 2**62, size=(B,), dtype=np.uint64)
    env.reset_with_context(seeds=seeds, scores_rel=sc, round_idx=rnd, honba=hb, kyotaku=ky)

    it = 0
    total_env_steps = 0
    total_cfr_roots = 0
    last_metrics = {}

    while True:
        elapsed = time.perf_counter() - t_start
        if args.max_iters > 0 and it >= args.max_iters:
            break
        if args.train_seconds > 0 and elapsed >= args.train_seconds:
            break
        it += 1

        # 1. Step environment `steps_per_iter` transitions while collecting on-policy states
        for _ in range(args.steps_per_iter):
            obs = env.obs_dict()
            tm, gm = env.exact_math()
            with torch.no_grad():
                if args.distill_base_pkl:
                    logits_step, _, _, _, _, _ = hybrid.base(
                        obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"]
                    )
                else:
                    logits_step, _, _ = hybrid(
                        obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"], tm, gm
                    )
                masked_l = torch.where(obs["legal_mask"], logits_step.float(), torch.full_like(logits_step.float(), -1e9))
                probs = torch.softmax(masked_l, dim=-1)
                acts = torch.multinomial(probs, num_samples=1).squeeze(-1).to(torch.int32)

            _, _, done = env.step(acts)
            total_env_steps += B
            if bool(done.any()):
                sc_n, rnd_n, hb_n, ky_n = sample_single_round_contexts(rng, B, late_game_frac=args.late_game_frac)
                sd_n = rng.integers(1, 2**62, size=(B,), dtype=np.uint64)
                env.reset_with_context(seeds=sd_n, scores_rel=sc_n, round_idx=rnd_n, honba=hb_n, kyotaku=ky_n, mask=done)

        # 2. Supervised Opponent Belief Update (100% zero-drift ground truth!)
        obs = env.obs_dict()
        tm, gm = env.exact_math()
        with torch.no_grad():
            _, _, h_det, x_det, _, _ = hybrid.base(
                obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"]
            )
        opt_belief.zero_grad(set_to_none=True)
        b_pred = belief(
            obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"],
            tm, gm, x_trunk=x_det, h_trunk=h_det,
        )
        loss_b, b_metrics = compute_belief_supervised_loss(b_pred, obs["priv_feat"])
        loss_b.backward()
        torch.nn.utils.clip_grad_norm_(belief.parameters(), 1.0)
        opt_belief.step()

        # 3. GPU Shared-World Counterfactual Regret (Deep CFR / Gumbel-CRN) Distillation on Tactical Forks!
        with torch.no_grad():
            logits_cur, _, _ = hybrid(
                obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"], tm, gm
            )
            focus_idx = select_cfr_focus_rows(obs, logits_cur, max_roots=args.cfr_roots)

        cfr_loss_val = 0.0
        kl_ref_val = 0.0
        mean_pos_regret = 0.0
        if focus_idx.numel() > 0:
            sub_states = env.states[focus_idx].contiguous()
            sub_cp = obs["cur_player"][focus_idx].contiguous()
            sub_lm = obs["legal_mask"][focus_idx].contiguous()
            sub_logits_det = logits_cur[focus_idx]

            cfr_out = compute_gpu_counterfactual_regrets(
                env,
                grp,
                sub_logits_det,
                sub_lm,
                top_k=args.cfr_top_k,
                num_worlds=args.cfr_worlds,
                max_steps=args.cfr_horizon,
                cfr_temp=args.cfr_temp,
                root_states=sub_states,
                cur_player=sub_cp,
            )
            total_cfr_roots += int(focus_idx.numel())
            mean_pos_regret = float(F.relu(cfr_out["regrets"]).amax(dim=-1).mean().item())

            # Forward trainable policy on focus states + anchor KL protection
            opt_actor.zero_grad(set_to_none=True)
            sub_tf = obs["tile_feat"][focus_idx]
            sub_gf = obs["glob_feat"][focus_idx]
            sub_kf = obs["tok_feat"][focus_idx]
            sub_ki = obs["tok_tile_id"][focus_idx]
            sub_kv = obs["tok_valid"][focus_idx]
            sub_tm = tm[focus_idx]
            sub_gm = gm[focus_idx]

            if args.distill_base_pkl:
                # Train base HakuActorV4Torch directly (plus aux_def calibration) so `.to_jax_pkl()` captures 100% of gains!
                train_logits, _, _, _, z_ten, z_deal = hybrid.base(sub_tf, sub_gf, sub_kf, sub_ki, sub_kv)
            else:
                train_logits, _, _ = hybrid(sub_tf, sub_gf, sub_kf, sub_ki, sub_kv, sub_tm, sub_gm)
                z_ten, z_deal = None, None

            log_pi = F.log_softmax(
                torch.where(sub_lm, train_logits.float(), torch.full_like(train_logits.float(), -1e9)), dim=-1
            )
            target_pi = cfr_out["target_dist_87"]
            loss_cfr = -(target_pi * log_pi).sum(dim=-1).mean()

            with torch.no_grad():
                ref_logits, _, _, _, _, _ = ref_actor(sub_tf, sub_gf, sub_kf, sub_ki, sub_kv)
                ref_log_pi = F.log_softmax(
                    torch.where(sub_lm, ref_logits.float(), torch.full_like(ref_logits.float(), -1e9)), dim=-1
                )
                ref_pi = torch.exp(ref_log_pi)
            kl_ref = (ref_pi * (ref_log_pi - log_pi)).sum(dim=-1).mean()

            loss_act = loss_cfr + args.anchor_kl_coef * kl_ref
            if z_ten is not None and z_deal is not None:
                # Calibrate base actor's built-in aux_def heads directly against privileged ground truth!
                sp_sub = obs["priv_feat"][focus_idx].float()
                gt_wait_sub = sp_sub[:, 102:204].view(-1, 3, 34)
                gt_tp_sub = (gt_wait_sub.amax(dim=-1) > 0.5).float()
                gt_any_deal_sub = (gt_wait_sub.amax(dim=1) > 0.5).float()
                loss_aux = F.binary_cross_entropy_with_logits(z_ten.float(), gt_tp_sub) + F.binary_cross_entropy_with_logits(
                    z_deal.float(), gt_any_deal_sub
                )
                loss_act = loss_act + 0.20 * loss_aux

            loss_act.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 0.5)
            opt_actor.step()

            cfr_loss_val = float(loss_cfr.detach().item())
            kl_ref_val = float(kl_ref.detach().item())

        last_metrics = {
            "it": it,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "env_steps": total_env_steps,
            "cfr_roots": total_cfr_roots,
            "cfr_rollouts": total_cfr_roots * args.cfr_top_k * args.cfr_worlds,
            "cfr_ce": round(cfr_loss_val, 4),
            "kl_ref": round(kl_ref_val, 5),
            "max_pos_regret_rank": round(mean_pos_regret, 5),
            **{k: round(v, 4) for k, v in b_metrics.items()},
        }
        if it == 1 or it % args.log_every == 0:
            print(
                f"[HakuSolver-v8] it={it} t={last_metrics['elapsed_sec']:.1f}s "
                f"roots={total_cfr_roots} rollouts={last_metrics['cfr_rollouts']:,} "
                f"regret={mean_pos_regret:.4f} cfr_ce={cfr_loss_val:.4f} kl={kl_ref_val:.5f} "
                f"belief_loss={b_metrics['belief_loss']:.4f} (tp={b_metrics['tenpai_bce']:.4f}, wait={b_metrics['wait_bce']:.4f})"
            )

    # Save Stage 1 (.pkl compatible with eval_vs_mortal_libriichi.py!) AND Stage 2/3 (.pt for HakuCpuRealtimeSolver)
    hybrid.base.to_jax_pkl(out_dir / "actor_params_Bplusplus_v2.pkl")
    torch.save(belief.state_dict(), out_dir / "belief_v8.pt")
    torch.save(hybrid.state_dict(), out_dir / "hybrid_v8.pt")
    report = {
        "trainer": "haku_engine/train_solver_v8.py",
        "args": vars(args),
        "final_metrics": last_metrics,
    }
    (out_dir / "solver_v8_report.json").write_text(json.dumps(report, indent=2))
    print(f"[HakuSolver-v8] Saved checkpoints & report -> {out_dir}")
    return report


def parse_args() -> argparse.Namespace:
    default_resume = ROOT / "runs" / "haku_v7_polish_2h"
    if not (default_resume / "actor_params_Bplusplus_v2.pkl").exists():
        default_resume = ROOT.parent / "colab_mahjax_v1" / "v7_exactv6cfg_cont_4h"

    ap = argparse.ArgumentParser(description="HakuSolver v8 Supervised Belief + GPU Shared-World CFR Trainer")
    ap.add_argument("--resume-dir", type=str, default=str(default_resume))
    ap.add_argument("--out-dir", type=str, default="/tmp/haku_v8_smoke")
    ap.add_argument("--seed", type=int, default=99000801)
    ap.add_argument("--train-seconds", type=float, default=0.0)
    ap.add_argument("--max-iters", type=int, default=20)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--steps-per-iter", type=int, default=4)
    ap.add_argument("--cfr-roots", type=int, default=128)
    ap.add_argument("--cfr-top-k", type=int, default=5)
    ap.add_argument("--cfr-worlds", type=int, default=16)
    ap.add_argument("--cfr-horizon", type=int, default=180)
    ap.add_argument("--cfr-temp", type=float, default=0.12)
    ap.add_argument("--actor-lr", type=float, default=3e-5)
    ap.add_argument("--belief-lr", type=float, default=1e-3)
    ap.add_argument("--anchor-kl-coef", type=float, default=0.35)
    ap.add_argument("--late-game-frac", type=float, default=0.25)
    ap.add_argument("--guard-mode", type=str, default="advance_normal_or_yakuhai")
    ap.add_argument("--distill-base-pkl", action="store_true", default=True)
    ap.add_argument("--hybrid-only", dest="distill_base_pkl", action="store_false")
    ap.add_argument("--log-every", type=int, default=5)
    return ap.parse_args()


if __name__ == "__main__":
    run_trainer(parse_args())
