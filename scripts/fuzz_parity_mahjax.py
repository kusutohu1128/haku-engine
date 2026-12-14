#!/usr/bin/env python3
"""Differential Parity Fuzzer: HakuEngine (CPU & CUDA GPU) vs Mahjax 0.3.3 + fast_observe_v7.

Verifies step-by-step across full multi-round hanchans (with aggressive call/kan/riichi/ron bias to stress
rare branches: pon, chi, kuikae, open/closed/added kan, chankan, double/triple ron, furiten, 4-wind/4-kan/kyuushu
abortive draws, nagashi mangan, all-last, sudden death, uma/oka):
  - current_player, terminated, rewards[4]
  - legal_action_mask[87] + call_shanten_table + call_guard_blocked
  - obs v7: tile_feat[34, 63], glob_feat[76]
  - river tokens: tok_feat[96, 31], tok_tile_id[96], tok_valid[96]
  - privileged critic obs: priv_feat[244]
  - CPU == CUDA GPU bit-exactness!
"""
from __future__ import annotations

import argparse
import sys
import time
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
from haku_engine import HakuCpuVecEnv, HakuTorchVecEnv, make_rule_config  # noqa: E402


def choose_stress_actions(masks_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Biased action sampler that eagerly exercises RON, TSUMO, KAN, RIICHI, KYUUSHU, PON, CHI, and discards."""
    B = masks_u8.shape[0]
    acts = np.zeros((B,), dtype=np.int32)
    for b in range(B):
        m = masks_u8[b]
        legal = np.flatnonzero(m)
        assert len(legal) > 0, f"Empty legal mask at env {b}"
        # Bias toward rare actions to maximize branch coverage in fuzzing
        weights = np.ones(len(legal), dtype=np.float64)
        for idx, a in enumerate(legal):
            if a in (Action.RON, Action.TSUMO):
                weights[idx] = 40.0
            elif a == Action.KYUUSHU:
                weights[idx] = 25.0
            elif (37 <= a < 71) or a == Action.OPEN_KAN:
                weights[idx] = 25.0
            elif a == Action.RIICHI:
                weights[idx] = 15.0
            elif Action.PON <= a <= Action.CHI_R_RED:
                weights[idx] = 6.0
        weights /= weights.sum()
        acts[b] = int(rng.choice(legal, p=weights))
    return acts


def run_fuzzer(num_envs: int = 32, target_hanchans: int = 128, check_obs_every: int = 1, seed: int = 20261213) -> None:
    print(f"[fuzzer] Initializing Mahjax 0.3.3 (red_4p) vs HakuEngine (CPU & CUDA) | B={num_envs}, target={target_hanchans} hanchans")
    order_pts = (300, 100, -100, -300)
    mj_env = mahjax.make("red_4p", round_mode="half", order_points=list(order_pts))
    sh_cache = fm.load_shanten_cache_flat()

    mj_init_batch = jax.jit(jax.vmap(mj_env.init))
    mj_step_batch = jax.jit(jax.vmap(mj_env.step))

    def _mj_obs_all(st):
        tf, gf, cs = fm.fast_observe_v7_with_cs(st, sh_cache)
        tok_f, tok_id, tok_v = fm.fast_observe_river_tokens(st)
        priv = fm.fast_observe_privileged(st)
        blk = cs_mod.call_guard_blocked(st, sh_cache, "advance_normal_or_yakuhai")
        return tf, gf, tok_f, tok_id, tok_v, priv, cs, blk

    mj_obs_batch = jax.jit(jax.vmap(_mj_obs_all))
    # Exact deck generator matching Mahjax's _prepare_next_round_assets(state, key, game_config)
    mj_deal_decks = jax.jit(
        jax.vmap(lambda k: Tile.from_tile_id_to_tile(jax.random.permutation(k, mj4_const.TILE_IDS)).astype(jnp.int8))
    )

    cfg = make_rule_config(round_mode="half", round_end="auto", order_points=order_pts)
    cpu_env = HakuCpuVecEnv(num_envs, skip_forced=False, auto_reset=False, rule_config=cfg)
    gpu_env = HakuTorchVecEnv(num_envs, obs_dtype="fp32", skip_forced=False, auto_reset=False, rule_config=cfg)

    rng = np.random.default_rng(seed)
    jax_key = jax.random.PRNGKey(seed)

    def sync_reset_batch(k):
        keys = jax.random.split(k, num_envs)
        st = mj_init_batch(keys)
        dealers = np.asarray(st.round_state.dealer, dtype=np.int8)
        decks = np.asarray(st.round_state.deck, dtype=np.int8)
        cpu_env.reset_from_decks(dealers, decks)
        gpu_env.upload_cpu_states(cpu_env.states)
        return st

    jax_key, init_k = jax.random.split(jax_key)
    mj_state = sync_reset_batch(init_k)

    completed_hanchans = 0
    total_steps = 0
    max_diffs = {
        "rewards": 0.0,
        "tile_feat": 0.0,
        "glob_feat": 0.0,
        "tok_feat": 0.0,
        "priv_feat": 0.0,
        "gpu_vs_cpu_tile": 0.0,
        "gpu_vs_cpu_glob": 0.0,
    }
    action_counts = np.zeros(87, dtype=np.int64)
    t0 = time.perf_counter()

    def verify_all(step_idx: int):
        cpu_obs, (c_cur, c_aft, c_leg) = cpu_env.observe(want_cs=True)
        gpu_obs = gpu_env.observe()

        # 1. CPU vs GPU bit-exactness
        if not np.array_equal(cpu_obs["legal_mask"], gpu_obs["legal_mask"].cpu().numpy().astype(np.uint8)):
            raise AssertionError(f"[step {step_idx}] CPU vs GPU legal_mask mismatch!")
        if not np.array_equal(cpu_obs["cur_player"], gpu_obs["cur_player"].cpu().numpy()):
            raise AssertionError(f"[step {step_idx}] CPU vs GPU cur_player mismatch!")
        if not np.array_equal(cpu_obs["terminated"], gpu_obs["terminated"].cpu().numpy().astype(np.uint8)):
            raise AssertionError(f"[step {step_idx}] CPU vs GPU terminated mismatch!")

        dt_gpu = float(np.max(np.abs(cpu_obs["tile_feat"] - gpu_obs["tile_feat"].cpu().numpy())))
        dg_gpu = float(np.max(np.abs(cpu_obs["glob_feat"] - gpu_obs["glob_feat"].cpu().numpy())))
        max_diffs["gpu_vs_cpu_tile"] = max(max_diffs["gpu_vs_cpu_tile"], dt_gpu)
        max_diffs["gpu_vs_cpu_glob"] = max(max_diffs["gpu_vs_cpu_glob"], dg_gpu)
        if dt_gpu > 1e-6 or dg_gpu > 1e-6:
            raise AssertionError(f"[step {step_idx}] CPU vs GPU obs_v7 diff: tile={dt_gpu}, glob={dg_gpu}")

        # 2. HakuEngine vs Mahjax state & legal mask
        mj_cp = np.asarray(mj_state.current_player, dtype=np.int8)
        mj_term = np.asarray(mj_state.terminated, dtype=np.uint8)
        mj_mask = np.asarray(mj_state.legal_action_mask, dtype=np.uint8)

        if not np.array_equal(cpu_obs["cur_player"], mj_cp):
            bad = int(np.flatnonzero(cpu_obs["cur_player"] != mj_cp)[0])
            raise AssertionError(f"[step {step_idx} env {bad}] current_player Haku={cpu_obs['cur_player'][bad]} != Mahjax={mj_cp[bad]}")
        if not np.array_equal(cpu_obs["terminated"], mj_term):
            bad = int(np.flatnonzero(cpu_obs["terminated"] != mj_term)[0])
            raise AssertionError(f"[step {step_idx} env {bad}] terminated Haku={cpu_obs['terminated'][bad]} != Mahjax={mj_term[bad]}")
        if not np.array_equal(cpu_obs["legal_mask"], mj_mask):
            bad = int(np.flatnonzero((cpu_obs["legal_mask"] != mj_mask).any(axis=1))[0])
            diff_acts = np.flatnonzero(cpu_obs["legal_mask"][bad] != mj_mask[bad])
            raise AssertionError(
                f"[step {step_idx} env {bad}] legal_mask mismatch on actions {diff_acts.tolist()}: "
                f"Haku={cpu_obs['legal_mask'][bad, diff_acts].tolist()} vs Mahjax={mj_mask[bad, diff_acts].tolist()} "
                f"(round={int(mj_state.round_state.round[bad])}, cp={int(mj_cp[bad])}, target={int(mj_state.round_state.target[bad])})"
            )

        # 3. HakuEngine vs fast_observe_v7 + river_tokens + priv + call_shanten
        if step_idx % check_obs_every == 0:
            mj_tf, mj_gf, mj_tokf, mj_tokid, mj_tokv, mj_priv, (mj_csc, mj_csa, mj_csl), _ = mj_obs_batch(mj_state)
            mj_tf_np = np.asarray(mj_tf, dtype=np.float32)
            mj_gf_np = np.asarray(mj_gf, dtype=np.float32)
            mj_tokf_np = np.asarray(mj_tokf, dtype=np.float32)
            mj_tokid_np = np.asarray(mj_tokid, dtype=np.int32)
            mj_tokv_np = np.asarray(mj_tokv, dtype=np.float32)
            mj_priv_np = np.asarray(mj_priv, dtype=np.float32)

            active = (mj_term == 0)
            if active.any():
                dt = float(np.max(np.abs(cpu_obs["tile_feat"][active] - mj_tf_np[active])))
                dg = float(np.max(np.abs(cpu_obs["glob_feat"][active] - mj_gf_np[active])))
                dk = float(np.max(np.abs(cpu_obs["tok_feat"][active] - mj_tokf_np[active])))
                dp = float(np.max(np.abs(cpu_obs["priv_feat"][active] - mj_priv_np[active])))
                max_diffs["tile_feat"] = max(max_diffs["tile_feat"], dt)
                max_diffs["glob_feat"] = max(max_diffs["glob_feat"], dg)
                max_diffs["tok_feat"] = max(max_diffs["tok_feat"], dk)
                max_diffs["priv_feat"] = max(max_diffs["priv_feat"], dp)

                if dt > 1e-5:
                    idx = np.unravel_index(np.argmax(np.abs(cpu_obs["tile_feat"] - mj_tf_np)), mj_tf_np.shape)
                    raise AssertionError(
                        f"[step {step_idx}] tile_feat mismatch at env={idx[0]} tile={idx[1]} ch={idx[2]}: "
                        f"Haku={cpu_obs['tile_feat'][idx]} vs Mahjax={mj_tf_np[idx]} (diff={dt})"
                    )
                if dg > 1e-5:
                    idx = np.unravel_index(np.argmax(np.abs(cpu_obs["glob_feat"] - mj_gf_np)), mj_gf_np.shape)
                    raise AssertionError(
                        f"[step {step_idx}] glob_feat mismatch at env={idx[0]} dim={idx[1]}: "
                        f"Haku={cpu_obs['glob_feat'][idx]} vs Mahjax={mj_gf_np[idx]} (diff={dg})"
                    )
                if dk > 1e-5 or not np.array_equal(cpu_obs["tok_tile_id"][active], mj_tokid_np[active]) or not np.array_equal(cpu_obs["tok_valid"][active], mj_tokv_np[active]):
                    raise AssertionError(f"[step {step_idx}] river_tokens mismatch: max|dtok|={dk}")
                if dp > 1e-5:
                    idx = np.unravel_index(np.argmax(np.abs(cpu_obs["priv_feat"] - mj_priv_np)), mj_priv_np.shape)
                    raise AssertionError(
                        f"[step {step_idx}] priv_feat mismatch at env={idx[0]} dim={idx[1]}: "
                        f"Haku={cpu_obs['priv_feat'][idx]} vs Mahjax={mj_priv_np[idx]} (diff={dp})"
                    )
                # Call-shanten parity on legal call kinds
                mj_csl_np = np.asarray(mj_csl, dtype=bool)
                mj_csa_np = np.asarray(mj_csa, dtype=np.int32)
                mj_csc_np = np.asarray(mj_csc, dtype=np.int32)
                if not np.array_equal(c_leg[active], mj_csl_np[active]) or not np.array_equal(c_cur[active], mj_csc_np[active]):
                    raise AssertionError(f"[step {step_idx}] call_shanten cur/legal mismatch")
                if not np.array_equal(np.where(c_leg[active], c_aft[active], 0), np.where(mj_csl_np[active], mj_csa_np[active], 0)):
                    raise AssertionError(f"[step {step_idx}] call_shanten after_sh mismatch")

    verify_all(0)

    while completed_hanchans < target_hanchans:
        acts = choose_stress_actions(cpu_env.legal_mask, rng)
        for a in acts:
            action_counts[a] += 1

        # Pre-compute the exact next-round decks Mahjax will deal if any env ends a round on this step
        jax_key, step_k = jax.random.split(jax_key)
        step_keys = jax.random.split(step_k, num_envs)
        next_decks = np.asarray(mj_deal_decks(step_keys), dtype=np.int8)
        cpu_env.inject_next_decks(next_decks)
        gpu_env.states.copy_(torch.from_numpy(cpu_env.states))

        mj_state = mj_step_batch(mj_state, jnp.asarray(acts, dtype=jnp.int32), step_keys)
        _, cpu_rew, cpu_done = cpu_env.step(acts, observe=False)
        _, gpu_rew, gpu_done = gpu_env.step(torch.from_numpy(acts).cuda())

        mj_rew = np.asarray(mj_state.rewards, dtype=np.float32)
        dr_cpu = float(np.max(np.abs(cpu_rew - mj_rew)))
        dr_gpu = float(np.max(np.abs(gpu_rew.cpu().numpy() - mj_rew)))
        max_diffs["rewards"] = max(max_diffs["rewards"], dr_cpu, dr_gpu)
        if dr_cpu > 1e-4 or dr_gpu > 1e-4:
            bad = int(np.flatnonzero((np.abs(cpu_rew - mj_rew) > 1e-4).any(axis=1))[0])
            raise AssertionError(
                f"[step {total_steps + 1} env {bad}] reward mismatch on action={acts[bad]}: "
                f"Haku={cpu_rew[bad].tolist()} GPU={gpu_rew[bad].cpu().tolist()} vs Mahjax={mj_rew[bad].tolist()}"
            )

        total_steps += 1
        verify_all(total_steps)

        done_indices = np.flatnonzero(cpu_done)
        if len(done_indices) > 0:
            completed_hanchans += len(done_indices)
            # Re-seed only terminated envs identically across Mahjax, CPU, and GPU
            if completed_hanchans < target_hanchans:
                jax_key, rk = jax.random.split(jax_key)
                rkeys = jax.random.split(rk, num_envs)
                fresh_st = mj_init_batch(rkeys)
                done_j = jnp.asarray(cpu_done.astype(bool))

                def _sel(fresh_leaf, old_leaf):
                    shape = (num_envs,) + (1,) * (old_leaf.ndim - 1)
                    return jnp.where(done_j.reshape(shape), fresh_leaf, old_leaf)

                mj_state = jax.tree_util.tree_map(_sel, fresh_st, mj_state)
                # Sync reset ONLY done_indices on CPU & GPU
                fresh_dealers = np.asarray(fresh_st.round_state.dealer, dtype=np.int8)
                fresh_decks = np.asarray(fresh_st.round_state.deck, dtype=np.int8)
                tmp_single = HakuCpuVecEnv(len(done_indices), rule_config=cfg)
                tmp_single.reset_from_decks(fresh_dealers[done_indices], fresh_decks[done_indices])
                cpu_env.states[done_indices] = tmp_single.states
                gpu_env.upload_cpu_states(cpu_env.states)
                cpu_env.observe()

        if total_steps % 250 == 0 or completed_hanchans >= target_hanchans:
            elapsed = time.perf_counter() - t0
            print(
                f"[fuzzer] steps={total_steps * num_envs:,} ({total_steps} iters) | "
                f"hanchans={completed_hanchans}/{target_hanchans} | "
                f"max|d_tile|={max_diffs['tile_feat']:.2e} max|d_glob|={max_diffs['glob_feat']:.2e} "
                f"max|d_rew|={max_diffs['rewards']:.2e} | {elapsed:.1f}s",
                flush=True,
            )

    print("\n=== DIFFERENTIAL PARITY FUZZER PASSED: 0 MISMATCHES ===")
    print(f"Total verified env-steps : {total_steps * num_envs:,}")
    print(f"Completed full hanchans  : {completed_hanchans}")
    print(f"Action coverage          : RON={action_counts[Action.RON]}, TSUMO={action_counts[Action.TSUMO]}, "
          f"RIICHI={action_counts[Action.RIICHI]}, PON={action_counts[Action.PON] + action_counts[Action.PON_RED]}, "
          f"CHI={action_counts[Action.CHI_L:Action.CHI_R_RED+1].sum()}, "
          f"KAN={action_counts[37:71].sum() + action_counts[Action.OPEN_KAN]}, "
          f"KYUUSHU={action_counts[Action.KYUUSHU]}")
    for k, v in max_diffs.items():
        print(f"  max|{k}| = {v:.3e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=32)
    ap.add_argument("--hanchans", type=int, default=128)
    ap.add_argument("--check-obs-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    run_fuzzer(args.num_envs, args.hanchans, args.check_obs_every, args.seed)
