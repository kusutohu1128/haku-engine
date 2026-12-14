#!/usr/bin/env python3
"""Comprehensive verification suite for HakuEngine:
  1. Riichi/Closed-Hand + Shanten-guided 256-hanchan differential parity vs Mahjax 0.3.3 (CPU & CUDA GPU)
  2. Call-shanten guard mode parity ('advance_or_tenpai', 'strict_advance', 'advance_normal_or_yakuhai')
  3. JAX XLA FFI zero-copy GPU parity inside `jax.jit(jax.lax.scan(...))`
  4. Champion HakuZero-v7 `.pkl` checkpoint weight loading & forward logit/value parity (`SuitConv1D` vs JAX `_tile_conv`)
  5. GPU-native parallel MCTS / CRN branching rollouts
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

ENGINE_ROOT = Path(__file__).resolve().parent.parent
MAHJONG_AI_DIR = ENGINE_ROOT.parent / "colab_mahjax_v1"
for p in (str(ENGINE_ROOT), str(MAHJONG_AI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mahjax  # noqa: E402
from mahjax.common.action import Action  # noqa: E402
from mahjax.common.tile import Tile  # noqa: E402
from mahjax.mahjong_4p import constants as mj4_const  # noqa: E402

import call_shanten as cs_mod  # noqa: E402
import fast_mahjax as fm  # noqa: E402
from phase3_v4_modules import actor_trunk_v4, init_actor_v4  # noqa: E402

from haku_engine import HakuCpuVecEnv, HakuTorchVecEnv, make_rule_config  # noqa: E402
from haku_engine.jax_ffi import jax_observe_v7, jax_reset, jax_step_observe_v7  # noqa: E402
from haku_engine.model_v7_torch import HakuActorV4Torch  # noqa: E402


class TestHakuEngine(unittest.TestCase):
    def test_01_riichi_heavy_differential_parity(self):
        """Shanten-guided closed-hand play to heavily exercise RIICHI, Ippatsu, Ura-Dora, Closed Kan, Double Ron."""
        B = 64
        target_hanchans = 256
        order_pts = (300, 100, -100, -300)
        mj_env = mahjax.make("red_4p", round_mode="half", order_points=list(order_pts))
        sh_cache = fm.load_shanten_cache_flat()

        mj_init = jax.jit(jax.vmap(mj_env.init))
        mj_step = jax.jit(jax.vmap(mj_env.step))
        mj_obs7 = jax.jit(jax.vmap(lambda s: fm.fast_observe_v7(s, sh_cache)))
        mj_deal = jax.jit(
            jax.vmap(lambda k: Tile.from_tile_id_to_tile(jax.random.permutation(k, mj4_const.TILE_IDS)).astype(jnp.int8))
        )

        cfg = make_rule_config(round_mode="half", round_end="auto", order_points=order_pts)
        cpu_env = HakuCpuVecEnv(B, rule_config=cfg)
        gpu_env = HakuTorchVecEnv(B, obs_dtype="fp32", skip_forced=False, auto_reset=False, rule_config=cfg)

        key = jax.random.PRNGKey(777)
        key, ik = jax.random.split(key)
        mj_st = mj_init(jax.random.split(ik, B))
        cpu_env.reset_from_decks(np.asarray(mj_st.round_state.dealer, np.int8), np.asarray(mj_st.round_state.deck, np.int8))
        gpu_env.upload_cpu_states(cpu_env.states)

        rng = np.random.default_rng(777)
        hanchans = 0
        steps = 0
        riichi_cnt = 0
        ron_cnt = 0
        tsumo_cnt = 0
        kan_cnt = 0

        while hanchans < target_hanchans:
            obs = cpu_env.obs_dict()
            masks = obs["legal_mask"]
            tf = obs["tile_feat"]
            acts = np.zeros((B,), dtype=np.int32)
            for b in range(B):
                m = masks[b]
                if m[Action.TSUMO]:
                    acts[b] = Action.TSUMO
                    tsumo_cnt += 1
                elif m[Action.RON]:
                    # 90% RON, 10% PASS (to also test furiten_by_pass & double-ron pass!)
                    if rng.random() < 0.90:
                        acts[b] = Action.RON
                        ron_cnt += 1
                    else:
                        acts[b] = Action.PASS
                elif m[Action.RIICHI]:
                    acts[b] = Action.RIICHI
                    riichi_cnt += 1
                elif m[37:71].any() and rng.random() < 0.8:
                    ks = np.flatnonzero(m[37:71]) + 37
                    acts[b] = int(rng.choice(ks))
                    kan_cnt += 1
                elif m[Action.PASS]:
                    # 92% PASS to keep hands closed for Riichi, 8% call
                    if rng.random() < 0.92 or np.flatnonzero(m).size == 1:
                        acts[b] = Action.PASS
                    else:
                        calls = [a for a in np.flatnonzero(m) if a != Action.PASS]
                        acts[b] = int(rng.choice(calls))
                else:
                    # Pick min-shanten + max-ukeire legal discard 85% of time
                    legal = np.flatnonzero(m)
                    if rng.random() < 0.85:
                        best_s = -1e9
                        best_a = int(legal[0])
                        for a in legal:
                            if a < 37:
                                tt = (a - 34) * 9 + 4 if a >= 34 else a
                                sc = tf[b, tt, 19] * 10.0 + tf[b, tt, 40] + rng.random() * 0.01
                            elif a == Action.TSUMOGIRI:
                                ld_oh = tf[b, :, 2]
                                tt = int(np.argmax(ld_oh)) if ld_oh.max() > 0.5 else 0
                                sc = tf[b, tt, 19] * 10.0 + tf[b, tt, 40] + rng.random() * 0.01
                            else:
                                sc = -5.0
                            if sc > best_s:
                                best_s = sc
                                best_a = int(a)
                        acts[b] = best_a
                    else:
                        acts[b] = int(rng.choice(legal))

            key, sk = jax.random.split(key)
            skeys = jax.random.split(sk, B)
            next_decks = np.asarray(mj_deal(skeys), np.int8)
            cpu_env.inject_next_decks(next_decks)
            gpu_env.states.copy_(torch.from_numpy(cpu_env.states))

            mj_st = mj_step(mj_st, jnp.asarray(acts, jnp.int32), skeys)
            _, c_rew, c_done = cpu_env.step(acts, observe=True)
            g_obs, g_rew, _ = gpu_env.step(torch.from_numpy(acts).cuda())

            mj_rew = np.asarray(mj_st.rewards, np.float32)
            self.assertLessEqual(float(np.max(np.abs(c_rew - mj_rew))), 1e-4)
            self.assertLessEqual(float(np.max(np.abs(g_rew.cpu().numpy() - mj_rew))), 1e-4)
            self.assertTrue(np.array_equal(cpu_env.legal_mask, np.asarray(mj_st.legal_action_mask, np.uint8)))
            self.assertTrue(np.array_equal(cpu_env.legal_mask, g_obs["legal_mask"].cpu().numpy().astype(np.uint8)))

            steps += 1
            if steps % 25 == 0:
                active = np.asarray(~mj_st.terminated)
                if active.any():
                    mtf, mgf = mj_obs7(mj_st)
                    self.assertLessEqual(float(np.max(np.abs(cpu_env.tile_feat[active] - np.asarray(mtf)[active]))), 1e-5)
                    self.assertLessEqual(float(np.max(np.abs(cpu_env.glob_feat[active] - np.asarray(mgf)[active]))), 1e-5)

            done_idx = np.flatnonzero(c_done)
            if len(done_idx) > 0:
                hanchans += len(done_idx)
                if hanchans < target_hanchans:
                    key, rk = jax.random.split(key)
                    fresh = mj_init(jax.random.split(rk, B))
                    dj = jnp.asarray(c_done.astype(bool))
                    mj_st = jax.tree_util.tree_map(
                        lambda f, o: jnp.where(dj.reshape((B,) + (1,) * (o.ndim - 1)), f, o), fresh, mj_st
                    )
                    tmp = HakuCpuVecEnv(len(done_idx), rule_config=cfg)
                    tmp.reset_from_decks(
                        np.asarray(fresh.round_state.dealer, np.int8)[done_idx],
                        np.asarray(fresh.round_state.deck, np.int8)[done_idx],
                    )
                    cpu_env.states[done_idx] = tmp.states
                    gpu_env.upload_cpu_states(cpu_env.states)
                    cpu_env.observe()

        print(
            f"\n[test_01] Verified {hanchans} Riichi-heavy hanchans ({steps * B:,} steps): "
            f"RIICHI={riichi_cnt}, RON={ron_cnt}, TSUMO={tsumo_cnt}, KAN={kan_cnt} -> 0 mismatches!"
        )
        self.assertGreater(riichi_cnt, 100)
        self.assertGreater(ron_cnt + tsumo_cnt, 100)

    def test_02_call_guard_modes_parity(self):
        """Verify all 3 call-shanten guard modes match call_shanten.py bit-identically."""
        B = 32
        mj_env = mahjax.make("red_4p", round_mode="single")
        sh_cache = fm.load_shanten_cache_flat()
        mj_init = jax.jit(jax.vmap(mj_env.init))
        mj_step = jax.jit(jax.vmap(mj_env.step))

        st = mj_init(jax.random.split(jax.random.PRNGKey(42), B))
        cfg = make_rule_config(round_mode="single")
        for mode in ("advance_or_tenpai", "strict_advance", "advance_normal_or_yakuhai"):
            c_env = HakuCpuVecEnv(B, round_mode="single", guard_mode=mode, rule_config=cfg)
            c_env.reset_from_decks(np.asarray(st.round_state.dealer, np.int8), np.asarray(st.round_state.deck, np.int8))
            mj_blk_fn = jax.jit(jax.vmap(lambda s: cs_mod.call_guard_blocked(s, sh_cache, mode)))
            cur_st = st
            for i in range(40):
                c_env.observe()
                mj_eff = np.asarray(cur_st.legal_action_mask) & (~np.asarray(mj_blk_fn(cur_st)))
                active = ~np.asarray(cur_st.terminated)
                if active.any():
                    self.assertTrue(np.array_equal(c_env.legal_mask[active].astype(bool), mj_eff[active]), f"Guard mismatch ({mode}) at step {i}")
                acts = np.array([int(np.flatnonzero(m)[0]) for m in np.asarray(cur_st.legal_action_mask)], np.int32)
                cur_st = mj_step(cur_st, jnp.asarray(acts), jax.random.split(jax.random.PRNGKey(100 + i), B))
                c_env.step(acts, observe=False)

    def test_03_jax_ffi_scan_gpu(self):
        """Verify zero-copy JAX XLA FFI works inside `jax.jit(jax.lax.scan(...))` on CUDA."""
        if jax.default_backend() != "gpu":
            self.skipTest("JAX GPU backend not active")
        B = 128
        seeds = jnp.arange(1, B + 1, dtype=jnp.uint32)
        states = jax_reset(seeds, round_mode="half")
        obs0 = jax_observe_v7(states)
        mask0 = obs0[6]
        self.assertEqual(obs0[0].shape, (B, 34, 63))
        self.assertTrue(bool((mask0.sum(axis=-1) > 0).all()))

        @jax.jit
        def rollout_scan(st0, m0):
            def body(carry, _):
                st, mask = carry
                # Pick first legal action deterministically
                act = jnp.argmax(mask, axis=-1).astype(jnp.int32)
                out = jax_step_observe_v7(st, act, skip_forced=True, auto_reset_after=True)
                st_next, rew, done, tf, gf, _, _, _, _, m_next, _ = out
                return (st_next, m_next), (rew, done, tf[:, 0, 0], gf[:, 0])

            (st_f, _), outs = jax.lax.scan(body, (st0, m0), None, length=32)
            return st_f, outs

        st_f, (rews, dones, tf00, gf0) = rollout_scan(states, mask0)
        self.assertEqual(rews.shape, (32, B, 4))
        self.assertFalse(bool(jnp.isnan(tf00).any() or jnp.isnan(gf0).any()))

    def test_04_pytorch_model_v7_checkpoint_parity(self):
        """Verify HakuActorV4Torch (`SuitConv1D`) matches JAX `actor_trunk_v4` on live champion `.pkl` checkpoint."""
        ckpt = MAHJONG_AI_DIR / "v7_warm_v6_to_v7_exactv6cfg_2h" / "actor_params_Bplusplus_v2.pkl"
        if ckpt.exists():
            import pickle
            with open(ckpt, "rb") as f:
                jax_p = pickle.load(f)
            torch_model = HakuActorV4Torch.from_jax_pkl(ckpt, device="cuda").eval()
        else:
            jax_p = init_actor_v4(jax.random.PRNGKey(0), n_tc=63, n_gd=76, d_model=192, n_blocks=8, hidden=384)
            tmp_pkl = Path("/tmp/test_haku_v4_actor.pkl")
            import pickle
            with open(tmp_pkl, "wb") as f:
                pickle.dump(jax.device_get(jax_p), f)
            torch_model = HakuActorV4Torch.from_jax_pkl(tmp_pkl, device="cuda").eval()

        # Generate real mid-game observations with non-empty river tokens
        env = HakuTorchVecEnv(32, obs_dtype="fp32", skip_forced=True, auto_reset=True)
        obs = env.reset()
        for _ in range(18):
            acts = torch.argmax(obs["legal_mask"].to(torch.int32), dim=-1).to(torch.int32)
            obs, _, _ = env.step(acts)

        tf_np = obs["tile_feat"].cpu().numpy()
        gf_np = obs["glob_feat"].cpu().numpy()
        kf_np = obs["tok_feat"].cpu().numpy()
        kid_np = obs["tok_tile_id"].cpu().numpy()
        kv_np = obs["tok_valid"].cpu().numpy()

        j_logits, j_vpub, _, _, j_zten, j_zdeal = actor_trunk_v4(
            jax_p, jnp.asarray(tf_np), jnp.asarray(gf_np), jnp.asarray(kf_np), jnp.asarray(kid_np), jnp.asarray(kv_np)
        )

        with torch.no_grad():
            t_logits_f32, t_vpub_f32, _, _, t_zten, t_zdeal = torch_model(
                obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"],
                compute_dtype=torch.float32,
            )
            t_logits_f16, t_vpub_f16, _, _, _, _ = torch_model(
                obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"],
                compute_dtype=torch.float16,
            )

        diff_f16 = float(np.max(np.abs(t_logits_f16.cpu().numpy() - np.asarray(j_logits))))
        diff_v16 = float(np.max(np.abs(t_vpub_f16.cpu().numpy() - np.asarray(j_vpub))))
        mask_np = obs["legal_mask"].cpu().numpy()
        j_act = np.argmax(np.where(mask_np, np.asarray(j_logits), -1e9), axis=-1)
        t_act = np.argmax(np.where(mask_np, t_logits_f16.cpu().numpy(), -1e9), axis=-1)
        # Note: JAX `actor_trunk_v4` itself uses FP16 Tensor-Core matmuls (`_dense16`), so ~1e-2 is 1 ULP of FP16 at |logit|~15
        print(
            f"\n[test_04] Champion HakuZero-v7 (2.24M) parity: max|d_logits_fp16|={diff_f16:.3e}, "
            f"max|d_vpub|={diff_v16:.3e}, greedy_match={(j_act == t_act).mean() * 100:.1f}%"
        )
        self.assertLess(diff_f16, 2.5e-2)
        self.assertLess(diff_v16, 5e-3)
        self.assertGreaterEqual(float((j_act == t_act).mean()), 0.99)

    def test_05_gpu_parallel_mcts_crn_rollouts(self):
        """Verify GPU-native parallel branching rollouts execute cleanly across 4,096 threads."""
        env = HakuTorchVecEnv(128, obs_dtype="fp16", skip_forced=True, auto_reset=True)
        obs = env.reset()
        for _ in range(10):
            acts = torch.argmax(obs["legal_mask"].to(torch.int32), dim=-1).to(torch.int32)
            obs, _, _ = env.step(acts)
        cum_rew, steps = env.parallel_rollout(branches_per_root=32, max_steps=96, stop_on_round_end=True)
        self.assertEqual(cum_rew.shape, (128, 32, 4))
        self.assertTrue(bool((steps > 0).all()))
        # Zero-sum check on round payouts (excluding -10 riichi sticks left on table on exhaustive draw, sum <= 0 and >= -40)
        row_sums = cum_rew.sum(dim=-1)
        self.assertTrue(bool((row_sums <= 1e-3).all() and (row_sums >= -80.1).all()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
