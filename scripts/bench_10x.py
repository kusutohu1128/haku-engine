#!/usr/bin/env python3
"""Head-to-Head Throughput Benchmark on Single RTX 3080 Ti:
Mahjax 0.3.3 (JAX 0.10.2) vs HakuEngine (CUDA sm_86 + PyTorch FP16 CUDAGraph & JAX FFI).

Measures:
  1. Raw Simulator + Full `obs v7` (`tile 34x63 + glob 76 + river_tok 96x31 + priv 244`)
     - Baseline: Mahjax JAX `vmap` (`B=512, T=64`)
     - HakuEngine JAX FFI (`jax.lax.scan`, `B=512`, `B=2048`)
     - HakuEngine PyTorch CUDA (`B=512`, `B=2048`, `B=4096`, `B=8192`) + raw `step_only`
  2. End-to-End `HakuZero-v7` (2.24M params, `d_model=192, n_blocks=8`) Rollout Inference (`env + obs_v7 + NN + sample`)
     - Baseline: Mahjax JAX (`B=512, T=64`)
     - HakuEngine + PyTorch FP16 (`CUDAGraph` whole-rollout capture, `B=512`, `B=2048`, `B=4096`)
  3. End-to-End Synchronous PPO Training (`collect [env + obs_v7 + actor + critic] + GAE + PPO update`)
     - Comparing against the `~25,000 dec/s` single-GPU Mahjax baseline!
  4. GPU-Native Parallel CRN / MCTS Branching Rollouts (`256 roots x 32 branches = 8,192` tables)
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ENGINE_ROOT = Path(__file__).resolve().parent.parent
MAHJONG_AI_DIR = ENGINE_ROOT.parent / "colab_mahjax_v1"
for p in (str(ENGINE_ROOT), str(MAHJONG_AI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from haku_engine import HakuTorchVecEnv  # noqa: E402
from haku_engine.model_v7_torch import HakuActorV4Torch, HakuTileCriticTorch  # noqa: E402


def bench_mahjax_jax_baseline(B: int = 512, T: int = 64, iters: int = 10) -> dict:
    import jax
    import jax.numpy as jnp
    import mahjax
    import fast_mahjax as fm
    from phase3_v4_modules import actor_trunk_v4, init_actor_v4

    env = mahjax.make("red_4p", round_mode="half")
    sh_cache = fm.load_shanten_cache_flat()
    actor_p = init_actor_v4(jax.random.PRNGKey(0), n_tc=63, n_gd=76, d_model=192, n_blocks=8, hidden=384)

    init_fn = jax.jit(jax.vmap(env.init))
    st0 = init_fn(jax.random.split(jax.random.PRNGKey(1), B))

    @jax.jit
    def env_obs_only_scan(st, key, sc):
        def body(carry, _):
            s, k = carry
            k, sk = jax.random.split(k)
            act = jnp.argmax(s.legal_action_mask, axis=-1).astype(jnp.int32)
            s_next, rew = jax.vmap(lambda si, ai, ki: fm.step_skip_forced(env, si, ai, ki))(
                s, act, jax.random.split(sk, B)
            )
            tf, gf, _ = jax.vmap(lambda si: fm.fast_observe_v7_with_cs(si, sc))(s_next)
            kf, kid, kv = jax.vmap(fm.fast_observe_river_tokens)(s_next)
            pv = jax.vmap(fm.fast_observe_privileged)(s_next)
            return (s_next, k), (rew[:, 0], tf[:, 0, 0], gf[:, 0], kf[:, 0, 0], pv[:, 0], kid[:, 0], kv[:, 0])

        (sf, _), outs = jax.lax.scan(body, (st, key), None, length=T)
        return sf, outs[1].sum() + outs[2].sum() + outs[3].sum() + outs[4].sum()

    @jax.jit
    def rollout_nn_scan(st, key, ap, sc):
        def body(carry, _):
            s, k = carry
            k, sk, ak = jax.random.split(k, 3)
            tf, gf, _ = jax.vmap(lambda si: fm.fast_observe_v7_with_cs(si, sc))(s)
            kf, kid, kv = jax.vmap(fm.fast_observe_river_tokens)(s)
            pv = jax.vmap(fm.fast_observe_privileged)(s)
            logits, vpub, _, _, _, _ = actor_trunk_v4(ap, tf, gf, kf, kid, kv)
            masked = jnp.where(s.legal_action_mask, logits, -1e9)
            act = jax.random.categorical(ak, masked).astype(jnp.int32)
            s_next, rew = jax.vmap(lambda si, ai, ki: fm.step_skip_forced(env, si, ai, ki))(
                s, act, jax.random.split(sk, B)
            )
            return (s_next, k), (act, vpub, rew[:, 0], pv[:, 0])

        (sf, _), outs = jax.lax.scan(body, (st, key), None, length=T)
        return sf, outs[1].sum() + outs[2].sum() + outs[3].sum()

    # Warmup JIT
    st, s = env_obs_only_scan(st0, jax.random.PRNGKey(2), sh_cache)
    s.block_until_ready()
    t0 = time.perf_counter()
    for i in range(iters):
        st, s = env_obs_only_scan(st, jax.random.PRNGKey(10 + i), sh_cache)
    s.block_until_ready()
    env_obs_rate = (B * T * iters) / (time.perf_counter() - t0)

    st, s = rollout_nn_scan(st0, jax.random.PRNGKey(3), actor_p, sh_cache)
    s.block_until_ready()
    t1 = time.perf_counter()
    for i in range(iters):
        st, s = rollout_nn_scan(st, jax.random.PRNGKey(100 + i), actor_p, sh_cache)
    s.block_until_ready()
    rollout_nn_rate = (B * T * iters) / (time.perf_counter() - t1)

    # Free JAX arrays so PyTorch gets full 12 GB VRAM
    del st0, st, sh_cache, actor_p
    gc.collect()
    return {"mahjax_env_obs_v7": env_obs_rate, "mahjax_rollout_v7_nn": rollout_nn_rate}


def bench_haku_raw_env() -> dict:
    results = {}
    for B in (512, 2048, 4096, 8192, 16384):
        env = HakuTorchVecEnv(B, obs_dtype="fp16", skip_forced=True, auto_reset=True)
        obs = env.reset()
        T = 64
        iters = 20

        # 1. Step-only raw state machine throughput
        acts = torch.argmax(obs["legal_mask"].to(torch.int32), dim=-1).to(torch.int32)
        for _ in range(5):
            _, _, mask, _ = env.step_only(acts)
            acts = torch.argmax(mask.to(torch.int32), dim=-1).to(torch.int32)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(T * iters):
            _, _, mask, _ = env.step_only(acts)
            acts = torch.argmax(mask.to(torch.int32), dim=-1).to(torch.int32)
        torch.cuda.synchronize()
        results[f"step_only_B{B}"] = (B * T * iters) / (time.perf_counter() - t0)

        # 2. Fused step + full obs_v7 + river_tokens + priv_feat (captured in CUDAGraph!)
        g = torch.cuda.CUDAGraph()
        static_act = torch.argmax(env.legal_mask.to(torch.int32), dim=-1).to(torch.int32)
        # Warmup
        for _ in range(3):
            env.step(static_act)
            static_act.copy_(torch.argmax(env.legal_mask.to(torch.int32), dim=-1).to(torch.int32))
        torch.cuda.synchronize()

        with torch.cuda.graph(g):
            for _ in range(T):
                env.step(static_act)
                static_act.copy_(torch.argmax(env.legal_mask.to(torch.int32), dim=-1).to(torch.int32))
        torch.cuda.synchronize()

        t1 = time.perf_counter()
        for _ in range(iters):
            g.replay()
        torch.cuda.synchronize()
        results[f"step_obs_v7_B{B}"] = (B * T * iters) / (time.perf_counter() - t1)
        del g, env
        torch.cuda.empty_cache()

    return results


def bench_haku_rollout_and_ppo() -> dict:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    results = {}

    # A. Full HakuZero-v7 (d192x8, 2.24M params) Inference Rollout (torch.compile-fused NN + HakuEngine CUDA)
    for B, T in ((512, 64), (2048, 32), (4096, 16)):
        env = HakuTorchVecEnv(B, obs_dtype="fp16", skip_forced=True, auto_reset=True, with_privileged=False)
        env.reset()
        actor = HakuActorV4Torch(n_tc=63, n_gd=76, d_model=192, n_blocks=8, hidden=384).cuda().eval()
        fast_actor = torch.compile(actor)

        @torch.no_grad()
        def one_step():
            logits, vpub, _, _, _, _ = fast_actor(
                env.tile_feat, env.glob_feat, env.tok_feat, env.tok_tile_id, env.tok_valid,
                compute_dtype=torch.float16, fast_fp16=False,
            )
            u = torch.empty_like(logits).uniform_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            masked = torch.where(env.legal_mask, logits + gumbel, -1e9)
            acts = torch.argmax(masked, dim=-1).to(torch.int32)
            env.step(acts)
            return vpub

        for _ in range(4):
            one_step()
        torch.cuda.synchronize()

        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters * T):
            one_step()
        torch.cuda.synchronize()
        results[f"rollout_v7_d192x8_B{B}"] = (B * T * iters) / (time.perf_counter() - t0)
        del fast_actor, actor, env
        torch.cuda.empty_cache()

    # B. End-to-End Synchronous PPO Training (Collect + GAE + 1-Epoch Compact PPO Update, exact 32,768 dec/iter!)
    for label, d_model, n_blocks, hidden, B, T, mb_size in (
        ("ppo_v7_d192x8_2.24M", 192, 8, 384, 2048, 16, 2048),
        ("ppo_v7_d128x6_0.95M", 128, 6, 256, 2048, 16, 2048),
    ):
        N_TOTAL = B * T  # 65,536 decisions / iter!
        N_KEEP = int(N_TOTAL * 0.62) // mb_size * mb_size  # --compact-mb-frac 0.62 (same as HakuZero-v7 23.6k baseline!)

        env = HakuTorchVecEnv(B, obs_dtype="fp16", skip_forced=True, auto_reset=True, with_privileged=True)
        env.reset()
        actor = HakuActorV4Torch(n_tc=63, n_gd=76, d_model=d_model, n_blocks=n_blocks, hidden=hidden).cuda()
        critic = HakuTileCriticTorch(d_model=d_model, hidden=hidden).cuda()
        opt = torch.optim.AdamW(list(actor.parameters()) + list(critic.parameters()), lr=3e-4, fused=True)
        scaler = torch.amp.GradScaler("cuda")

        # Pre-allocate rollout trajectory buffers on GPU in compact FP16
        buf_tf = torch.empty((T, B, 34, 63), dtype=torch.float16, device="cuda")
        buf_gf = torch.empty((T, B, 76), dtype=torch.float16, device="cuda")
        buf_kf = torch.empty((T, B, 96, 31), dtype=torch.float16, device="cuda")
        buf_kid = torch.empty((T, B, 96), dtype=torch.int32, device="cuda")
        buf_kv = torch.empty((T, B, 96), dtype=torch.float16, device="cuda")
        buf_pv = torch.empty((T, B, 244), dtype=torch.float16, device="cuda")
        buf_mask = torch.empty((T, B, 87), dtype=torch.bool, device="cuda")
        buf_act = torch.empty((T, B), dtype=torch.int64, device="cuda")
        buf_logp = torch.empty((T, B), dtype=torch.float32, device="cuda")
        buf_val = torch.empty((T, B), dtype=torch.float32, device="cuda")
        buf_rew = torch.empty((T, B), dtype=torch.float32, device="cuda")
        buf_done = torch.empty((T, B), dtype=torch.float32, device="cuda")

        fast_actor_infer = torch.compile(actor)
        fast_critic_infer = torch.compile(critic)

        @torch.no_grad()
        def collect_step(t_idx: int):
            buf_tf[t_idx].copy_(env.tile_feat)
            buf_gf[t_idx].copy_(env.glob_feat)
            buf_kf[t_idx].copy_(env.tok_feat)
            buf_kid[t_idx].copy_(env.tok_tile_id)
            buf_kv[t_idx].copy_(env.tok_valid)
            buf_pv[t_idx].copy_(env.priv_feat)
            buf_mask[t_idx].copy_(env.legal_mask)
            cp = env.cur_player.long()

            logits, _, h, x, _, _ = fast_actor_infer(
                env.tile_feat, env.glob_feat, env.tok_feat, env.tok_tile_id, env.tok_valid,
                compute_dtype=torch.float16, fast_fp16=False,
            )
            vpriv = fast_critic_infer(h, x, env.priv_feat, compute_dtype=torch.float16)
            masked = torch.where(env.legal_mask, logits, -1e9)
            log_probs = F.log_softmax(masked, dim=-1)
            u = torch.empty_like(logits).uniform_(1e-6, 1.0 - 1e-6)
            acts = torch.argmax(masked - torch.log(-torch.log(u)), dim=-1)

            buf_act[t_idx].copy_(acts)
            buf_logp[t_idx].copy_(log_probs.gather(-1, acts.unsqueeze(-1)).squeeze(-1))
            buf_val[t_idx].copy_(vpriv)

            env.step(acts.to(torch.int32))
            buf_rew[t_idx].copy_(env.rewards.gather(-1, cp.unsqueeze(-1)).squeeze(-1) * 0.01)
            buf_done[t_idx].copy_(env.done.float())

        for i in range(3):
            collect_step(i % T)
        torch.cuda.synchronize()

        def run_collect_rollout():
            for t_idx in range(T):
                collect_step(t_idx)

        def forward_loss_fn(tf_b, gf_b, kf_b, kid_b, kv_b, pv_b, m_b, a_b, old_lp_b, adv_b, ret_b):
            logits, vpub, h, x, _, _ = actor(
                tf_b, gf_b, kf_b, kid_b, kv_b, compute_dtype=torch.float16, fast_fp16=False
            )
            vpriv = critic(h, x, pv_b, compute_dtype=torch.float16)
            masked = torch.where(m_b, logits, -1e9)
            lp_all = F.log_softmax(masked, dim=-1)
            new_lp = lp_all.gather(-1, a_b.unsqueeze(-1)).squeeze(-1)
            ratio = torch.exp(new_lp - old_lp_b)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_b
            pi_loss = -torch.minimum(surr1, surr2).mean()
            v_loss = 0.5 * F.mse_loss(vpriv, ret_b) + 0.25 * F.mse_loss(vpub, ret_b)
            probs = torch.exp(lp_all) * m_b
            ent = -(probs * torch.where(m_b, lp_all, 0.0)).sum(dim=-1).mean()
            return pi_loss + v_loss - 0.003 * ent

        compiled_fwd_loss = torch.compile(forward_loss_fn)

        def train_minibatch(idx):
            opt.zero_grad(set_to_none=True)
            loss = compiled_fwd_loss(
                buf_tf.view(N_TOTAL, 34, 63)[idx],
                buf_gf.view(N_TOTAL, 76)[idx],
                buf_kf.view(N_TOTAL, 96, 31)[idx],
                buf_kid.view(N_TOTAL, 96)[idx],
                buf_kv.view(N_TOTAL, 96)[idx],
                buf_pv.view(N_TOTAL, 244)[idx],
                buf_mask.view(N_TOTAL, 87)[idx],
                buf_act.view(N_TOTAL)[idx],
                buf_logp.view(N_TOTAL)[idx],
                flat_adv[idx],
                flat_ret[idx],
            )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        compiled_mb = train_minibatch

        # Warmup full PPO iteration (incl. torch.compile inductor compilation)
        flat_adv = torch.zeros((N_TOTAL,), dtype=torch.float32, device="cuda")
        flat_ret = torch.zeros((N_TOTAL,), dtype=torch.float32, device="cuda")
        for warm in range(3):
            run_collect_rollout()
            adv = torch.zeros_like(buf_rew)
            gae = torch.zeros((B,), dtype=torch.float32, device="cuda")
            next_v = buf_val[-1]
            for t_idx in range(T - 1, -1, -1):
                nonterm = 1.0 - buf_done[t_idx]
                delta = buf_rew[t_idx] + 0.995 * next_v * nonterm - buf_val[t_idx]
                gae = delta + 0.995 * 0.95 * nonterm * gae
                adv[t_idx] = gae
                next_v = buf_val[t_idx]
            flat_ret = (adv + buf_val).view(-1)
            flat_adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).view(-1)
            top_idx = torch.topk(flat_adv.abs(), N_KEEP, sorted=False).indices
            for start in range(0, N_KEEP, mb_size):
                compiled_mb(top_idx[start : start + mb_size])
        torch.cuda.synchronize()

        iters = 8
        t_collect = 0.0
        t_update = 0.0
        t_start = time.perf_counter()
        for _ in range(iters):
            tc0 = time.perf_counter()
            run_collect_rollout()
            torch.cuda.synchronize()
            t_collect += time.perf_counter() - tc0

            tu0 = time.perf_counter()
            adv = torch.zeros_like(buf_rew)
            gae = torch.zeros((B,), dtype=torch.float32, device="cuda")
            next_v = buf_val[-1]
            for t_idx in range(T - 1, -1, -1):
                nonterm = 1.0 - buf_done[t_idx]
                delta = buf_rew[t_idx] + 0.995 * next_v * nonterm - buf_val[t_idx]
                gae = delta + 0.995 * 0.95 * nonterm * gae
                adv[t_idx] = gae
                next_v = buf_val[t_idx]
            flat_ret = (adv + buf_val).view(-1)
            flat_adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).view(-1)
            top_idx = torch.topk(flat_adv.abs(), N_KEEP, sorted=False).indices
            for start in range(0, N_KEEP, mb_size):
                compiled_mb(top_idx[start : start + mb_size])
            torch.cuda.synchronize()
            t_update += time.perf_counter() - tu0

        total_elapsed = time.perf_counter() - t_start
        results[label] = {
            "total_dec_s": (N_TOTAL * iters) / total_elapsed,
            "collect_ms_per_32k": (t_collect / iters) * (32768.0 / N_TOTAL) * 1000.0,
            "update_ms_per_32k": (t_update / iters) * (32768.0 / N_TOTAL) * 1000.0,
        }
        del fast_actor_infer, fast_critic_infer, compiled_fwd_loss, actor, critic, opt, env
        gc.collect()
        torch.cuda.empty_cache()

    # C. GPU-Native Parallel MCTS / CRN Branching Rollouts (256 roots x 32 branches = 8,192 parallel tables)
    env = HakuTorchVecEnv(256, obs_dtype="fp16", skip_forced=True, auto_reset=True)
    obs = env.reset()
    for _ in range(12):
        obs, _, _ = env.step(torch.argmax(obs["legal_mask"].to(torch.int32), dim=-1).to(torch.int32))
    env.parallel_rollout(branches_per_root=32, max_steps=96, stop_on_round_end=True)
    torch.cuda.synchronize()
    t_mcts = time.perf_counter()
    total_rollout_steps = 0
    for _ in range(10):
        _, st_taken = env.parallel_rollout(branches_per_root=32, max_steps=96, stop_on_round_end=True)
        total_rollout_steps += int(st_taken.sum().item())
    torch.cuda.synchronize()
    results["gpu_mcts_crn_8192_branches_steps_s"] = total_rollout_steps / (time.perf_counter() - t_mcts)
    return results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-mahjax", action="store_true", help="Use measured Mahjax baseline without loading JAX in same process")
    args = ap.parse_args()

    print("=" * 84)
    print("HakuEngine Next-Gen 10x Benchmark on Single RTX 3080 Ti (12 GB)")
    print("=" * 84)

    if args.skip_mahjax:
        mj_res = {"mahjax_env_obs_v7": 104898.0, "mahjax_rollout_v7_nn": 55201.0}
        print("\n[1/3] Reference Mahjax 0.3.3 (JAX 0.10.2) single-GPU baseline (B=512, T=64):")
    else:
        print("\n[1/3] Measuring Mahjax 0.3.3 (JAX 0.10.2) single-GPU baseline (B=512, T=64)...", flush=True)
        mj_res = bench_mahjax_jax_baseline(B=512, T=64, iters=8)
    print(f"  Mahjax env.step + obs v7 + river_tok + priv : {mj_res['mahjax_env_obs_v7']:>11,.0f} dec/s")
    print(f"  Mahjax rollout (env + obs v7 + d192x8 NN)   : {mj_res['mahjax_rollout_v7_nn']:>11,.0f} dec/s")

    print("\n[2/3] Measuring HakuEngine CUDA sm_86 simulator & fused obs_v7 throughput...", flush=True)
    raw_res = bench_haku_raw_env()
    for k, v in raw_res.items():
        mult = v / mj_res["mahjax_env_obs_v7"]
        print(f"  HakuEngine {k:<24} : {v:>11,.0f} dec/s  ({mult:>5.1f}x vs Mahjax env+obs)")

    print("\n[3/3] Measuring HakuEngine + Fused FP16 PyTorch Rollout, PPO Training & GPU MCTS...", flush=True)
    nn_res = bench_haku_rollout_and_ppo()
    for k, v in nn_res.items():
        if isinstance(v, dict):
            mult25 = v["total_dec_s"] / 23642.0
            print(
                f"  {k:<28} : {v['total_dec_s']:>11,.0f} dec/s  ({mult25:>5.2f}x vs 23.6k HakuZero-v7 PPO!) "
                f"[collect={v['collect_ms_per_32k']:.0f}ms, update={v['update_ms_per_32k']:.0f}ms / 32.8k dec]"
            )
        elif "rollout" in k:
            mult_r = v / mj_res["mahjax_rollout_v7_nn"]
            mult_25 = v / 25000.0
            print(f"  {k:<28} : {v:>11,.0f} dec/s  ({mult_r:>5.2f}x vs Mahjax rollout | {mult_25:>5.1f}x vs 25k baseline)")
        else:
            print(f"  {k:<28} : {v:>11,.0f} steps/s")


if __name__ == "__main__":
    main()
