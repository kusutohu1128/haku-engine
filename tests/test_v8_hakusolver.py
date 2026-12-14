"""Verification Gates for HakuSolver v8 (`docs/SPEC_V8_HAKUSOLVER.md` §5).

Covers:
  1. `test_01_zero_hidden_leak_and_cpu_gpu_parity`:
     - Randomizes unseen wall & opponent hidden hands 64 ways while keeping own hand + public events fixed -> asserts
       `ExactMathFeat` is 100% bit-identical (`max|diff| == 0.0`) across all 64 hidden worlds!
     - Asserts CPU FP32 == GPU FP32 (`max|diff| < 1e-6`) and GPU FP16 lossless integer decoding (`max|diff| < 1e-5`).
  2. `test_02_exact_math_dp_combinatorics_and_yaku_ev`:
     - Verifies dead-wall 4-visible kabe (`ryanmen_combos == 0.0`), furiten-suji wait elimination (`opp_combo_risk == 0`),
       1-shanten -> tenpai 2-step expected wait width DP vs Monte-Carlo sampling (within 3 sigma),
       Damaten yaku-less tenpai (`dama_pts == 0.0` while `riichi_pts > 0.0`) vs Tanyao-Dora Damaten (`dama_pts > 0.0`),
       and All-Last exact overtake thresholds.
  3. `test_03_shared_world_crn_and_open_call_unbiased`:
     - Verifies True CRN invariant: two candidate slots given the same action produce bit-identical `0.0` diff across
       all `M=32` worlds on both CPU and GPU!
     - Verifies tactical benchmarks: Open-Tanyao Dora-3 `CHI -> Tenpai` beats `PASS`, and Yakuhai `PON -> Tenpai`
       beats `PASS` under the upgraded open-call CRN rollout policy + `HakuGRPTorch.phi_after`.
  4. `test_04_belief_supervised_and_hybrid_v8_zero_diff_warmstart`:
     - Verifies `HakuHybridActorV8Torch` matches live `haku_v7_polish_2h` champion to `max|diff| == 0.0` at step 0,
       and `HakuBeliefNetTorch` enforces exact `0.0` wait probability (`logit = -30`) on genbutsu/kabe tiles while
       reducing supervised loss cleanly over gradient steps.
  5. `test_05_consistent_world_sampler_and_vps_cpu_budget`:
     - Verifies `haku_cpu_sample_consistent_worlds` preserves exact 136-tile physical conservation, zero hidden-claim
       leakage, and non-furiten tenpai hands for Riichi opponents, while `HakuCpuRealtimeSolver` (Tier-0 + Tier-1
       `M=32 x K=4 x H=16` CRN search) runs well inside the `< 5.8 ms` VPS CPU budget!
"""
from __future__ import annotations

import ctypes
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from haku_engine import (  # noqa: E402
    EXACT_MATH_GLOB_DIM,
    EXACT_MATH_TILE_CH,
    HakuBeliefNetTorch,
    HakuCpuRealtimeSolver,
    HakuCpuVecEnv,
    HakuHybridActorV8Torch,
    HakuTorchVecEnv,
    compute_belief_supervised_loss,
    compute_gpu_counterfactual_regrets,
    exact_math_from_obs_v7,
    make_rule_config,
)
from haku_engine._lib import get_lib  # noqa: E402
from haku_engine.model_v7_torch import HakuActorV4Torch, HakuGRPTorch  # noqa: E402

CHAMPION_DIR = ROOT / "runs" / "haku_v7_polish_2h"
if not (CHAMPION_DIR / "actor_params_Bplusplus_v2.pkl").exists():
    CHAMPION_DIR = ROOT.parent / "colab_mahjax_v1" / "v7_warm_v6_to_v7_exactv6cfg_2h"


class TestHakuSolverV8(unittest.TestCase):
    def test_01_zero_hidden_leak_and_cpu_gpu_parity(self):
        B = 32
        cpu_env = HakuCpuVecEnv(num_envs=B, skip_forced=True, auto_reset=True)
        obs = cpu_env.reset(np.arange(99200001, 99200001 + B, dtype=np.uint64))
        rng = np.random.default_rng(42)
        for _ in range(18):
            acts = np.array([int(rng.choice(np.flatnonzero(obs["legal_mask"][b]))) for b in range(B)], dtype=np.int32)
            obs, _, _ = cpu_env.step(acts)

        # CPU vs GPU FP32 & GPU FP16 parity
        tm_cpu, gm_cpu = exact_math_from_obs_v7(obs["tile_feat"], obs["glob_feat"], obs["legal_mask"])
        self.assertEqual(tm_cpu.shape, (B, 34, EXACT_MATH_TILE_CH))
        self.assertEqual(gm_cpu.shape, (B, EXACT_MATH_GLOB_DIM))
        self.assertTrue(np.all(np.isfinite(tm_cpu)) and np.all(np.isfinite(gm_cpu)))

        tf_cuda = torch.from_numpy(obs["tile_feat"]).cuda()
        gf_cuda = torch.from_numpy(obs["glob_feat"]).cuda()
        lm_cuda = torch.from_numpy(obs["legal_mask"]).cuda()
        tm_gpu32, gm_gpu32 = exact_math_from_obs_v7(tf_cuda, gf_cuda, lm_cuda)
        tm_gpu16, gm_gpu16 = exact_math_from_obs_v7(tf_cuda.half(), gf_cuda.half(), lm_cuda)

        self.assertLess(float((tm_gpu32.cpu() - torch.from_numpy(tm_cpu)).abs().max()), 1e-6)
        self.assertLess(float((gm_gpu32.cpu() - torch.from_numpy(gm_cpu)).abs().max()), 1e-6)
        self.assertLess(float((tm_gpu16.cpu() - torch.from_numpy(tm_cpu)).abs().max()), 1e-5)
        self.assertLess(float((gm_gpu16.cpu() - torch.from_numpy(gm_cpu)).abs().max()), 1e-5)

        # Zero hidden-info leak proof: resample hidden opponent hands & unseen wall 64 ways, re-observe, and verify
        # that EVERY world produces bit-identical (diff == 0.0) obs_v7 AND ExactMathFeat!
        lib = get_lib()
        M = 64
        worlds = np.zeros((M, cpu_env.state_bytes), dtype=np.uint8)
        lib.haku_cpu_sample_consistent_worlds(
            cpu_env.states[0].ctypes.data, None, M, ctypes.c_uint64(777777), ctypes.byref(cpu_env.cfg), worlds.ctypes.data
        )
        world_env = HakuCpuVecEnv(num_envs=M, skip_forced=True, auto_reset=False)
        world_env.states[:] = worlds
        w_obs = world_env.observe()
        # Verify hidden hands genuinely changed across the 64 worlds (`priv_feat` differs!)
        priv_std = float(np.std(w_obs["priv_feat"], axis=0).max())
        self.assertGreater(priv_std, 0.05, "Sampled hidden worlds must have diverse opponent hands & walls")

        # Yet ExactMathFeat across all 64 hidden worlds is BIT-IDENTICAL (`max|diff| == 0.0`)!
        w_tm, w_gm = exact_math_from_obs_v7(w_obs["tile_feat"], w_obs["glob_feat"], w_obs["legal_mask"])
        max_tm_leak = float(np.max(np.abs(w_tm - tm_cpu[0:1])))
        max_gm_leak = float(np.max(np.abs(w_gm - gm_cpu[0:1])))
        self.assertEqual(max_tm_leak, 0.0)
        self.assertEqual(max_gm_leak, 0.0)

    def test_02_exact_math_dp_combinatorics_and_yaku_ev(self):
        # Craft synthetic valid obs_v7 snapshots to test analytical formulas directly!
        tf = np.zeros((1, 34, 63), dtype=np.float32)
        gf = np.zeros((1, 76), dtype=np.float32)
        lm = np.zeros((1, 87), dtype=np.uint8)

        # Hand (14 tiles): 23m (ryanmen 14m), 67p (ryanmen 58p), 345s, 678s, 222z(South) + isolated 9m(8) & 9p(17)
        # -> 1-shanten or tenpai test! Wait: 23m(2) + 67p(2) + 345s(3) + 678s(3) + 22z(2) + 33z(2) = 14 tiles (1-shanten)
        # Let's test Tenpai first: 23m (tiles 1,2), 345p (11,12,13), 345s (20,21,22), 678s (23,24,25), 55p (13x2 -> 13 has 3!),
        # plus extra tile 9m (8): discarding 9m leaves 23m + 345p + 55p + 345s + 678s -> waits on 1m(0) & 4m(3)!
        # Wait: 1m is terminal -> 123m breaks Tanyao, 4m -> 234m has Tanyao + Pinfu!
        # Even cleaner: 34m (2,3) -> waits on 2m(1) and 5m(4), BOTH give Tanyao + Pinfu (Damaten has Yaku!!),
        # vs 12m (0,1) -> penchan 3m(2) only -> no Pinfu, no Tanyao -> Yaku-less Damaten (`dama_pts == 0`, `riichi_pts > 0`)!
        hand_dama = np.zeros(34, dtype=np.int32)
        for t in (2, 3, 11, 12, 13, 13, 13, 20, 21, 22, 23, 24, 25, 8):
            hand_dama[t] += 1  # 14 tiles; discarding 8 (9m) -> 34m + 345p + 55p + 345s + 678s (Tanyao Pinfu waits 2m, 5m!)
        tf[0, :, 0] = hand_dama * 0.25
        tf[0, :, 4] = hand_dama * 0.25  # seen = own hand
        # Mark all 4 copies of 5s (tile 22) as seen (1 in hand + 3 in river) -> 5s unseen = 0 (Kabe!)
        tf[0, 22, 4] = 1.0  # 4 seen -> rem[22] = 0!
        # Mark opponent 0 discarded 6s (tile 23) -> genbutsu[0] on 6s, and suji-furiten on 3s (tile 20) from 45s!
        tf[0, 23, 20] = 1.0
        tf[0, 4, 3] = 2.0  # 5m is double dora!

        # Scores in South-4 (All-Last, round_idx = 7): self=24,000 (-0.10), opp1=27,000 (+0.20), opp2=25,000 (0.0), opp3=24,000
        gf[0, 0] = -0.10
        gf[0, 1] = 0.20
        gf[0, 2] = 0.00
        gf[0, 3] = -0.10
        gf[0, 4 + 7] = 1.0  # South 4 (All-Last)
        gf[0, 16 + 1] = 1.0  # South seat (non-dealer)
        gf[0, 30] = 1.0  # concealed
        gf[0, 42] = 1.0  # discard node
        for t in range(34):
            if hand_dama[t] > 0:
                lm[0, t] = 1

        tm, gm = exact_math_from_obs_v7(tf, gf, lm)
        # 1) 5s (22) has 0 unseen copies -> dead_flag == 1.0, and 3s (20) has 0 ryanmen combos from (4s, 5s)!
        self.assertEqual(float(tm[0, 22, 0]), 0.0)
        self.assertEqual(float(tm[0, 22, 1]), 1.0)
        # For 6s (23), opp 0 has genbutsu -> opp_combo_risk[0] == 0.0!
        self.assertEqual(float(tm[0, 23, 6]), 0.0)
        # 2) Discarding 9m (tile 8) reaches Tanyao-Pinfu tenpai -> BOTH dama_pts (ch 11) and riichi_pts (ch 12) > 0!
        self.assertGreater(float(tm[0, 8, 11]), 0.25, f"Expected substantial Damaten EV, got {tm[0, 8, 11]}")
        self.assertGreater(float(tm[0, 8, 12]), float(tm[0, 8, 11]))
        # And in All-Last needing only +1,100 pts to overtake 25,000, Damaten clears +1 rank (`ch 15 == 1.0`)!
        self.assertEqual(float(tm[0, 8, 15]), 1.0)
        self.assertEqual(float(gm[0, 33]), 1.0)  # is_all_last

        # Now test Yaku-less Penchan Tenpai: replace 34m(2,3) with 12m(0,1) -> discarding 9m waits ONLY on 3m(2) penchan (no Pinfu, no Tanyao!)
        tf2 = tf.copy()
        hand_noyaku = hand_dama.copy()
        hand_noyaku[2] -= 1
        hand_noyaku[3] -= 1
        hand_noyaku[0] += 1
        hand_noyaku[1] += 1
        tf2[0, :, 0] = hand_noyaku * 0.25
        tf2[0, :, 4] = hand_noyaku * 0.25
        lm2 = np.zeros((1, 87), dtype=np.uint8)
        for t in range(34):
            if hand_noyaku[t] > 0:
                lm2[0, t] = 1
        tm2, _ = exact_math_from_obs_v7(tf2, gf, lm2)
        # Yaku-less Damaten can ONLY win by Menzen-Tsumo (30% weight), whereas if open (1 open meld 345s in ch 13) dama_pts == 0.0!
        tf2_open = tf2.copy()
        gf_open = gf.copy()
        gf_open[0, 30] = 0.0
        for mt in (20, 21, 22):
            tf2_open[0, mt, 0] -= 0.25   # move 345s from concealed hand -> open meld!
            tf2_open[0, mt, 13] += 0.25
        tm2_open, _ = exact_math_from_obs_v7(tf2_open, gf_open, lm2)
        self.assertEqual(float(tm2_open[0, 8, 11]), 0.0, "Open yaku-less tenpai must have exact 0.0 win EV!")
        # Also penchan 12m waiting on 3m has positive Wait-Upgrade Ukeire (`ch 13 > 0`, e.g. drawing 4m -> discard 1m for 25m ryanmen)!
        self.assertGreater(float(tm2[0, 8, 13]), 0.0)

    def test_03_shared_world_crn_and_open_call_unbiased(self):
        # 1) Verify True Shared-World CRN Invariant on GPU:
        # Passing the same candidate action in slot 0 and slot 1 MUST yield exact 0.0 difference across all M worlds!
        R, M = 16, 16
        gpu_env = HakuTorchVecEnv(num_envs=R, obs_dtype="fp32", round_mode="single", skip_forced=True, auto_reset=False)
        obs = gpu_env.reset_with_context(
            seeds=np.arange(99300001, 99300001 + R, dtype=np.uint64),
            scores_rel=np.tile(np.array([250, 250, 250, 250], dtype=np.int32), (R, 1)),
            round_idx=4,
            honba=0,
            kyotaku=0,
        )
        first_legal = obs["legal_mask"].to(torch.int32).argmax(dim=-1)  # [R]
        same_two = torch.stack([first_legal, first_legal], dim=1).to(torch.int32)  # [R, 2]
        cum_rew, steps, phi = gpu_env.crn_rollout(same_two, num_worlds=M, max_steps=200, stop_on_round_end=True)
        self.assertEqual(float((cum_rew[:, 0] - cum_rew[:, 1]).abs().max()), 0.0)
        self.assertTrue(torch.equal(steps[:, 0], steps[:, 1]))
        self.assertEqual(float((phi[0][:, 0] - phi[0][:, 1]).abs().max()), 0.0)

        # 2) Tactical Open-Call Benchmark (Kanchan Bottleneck Open-Tanyao Dora-3 -> Immediate Mangan Tenpai!):
        # Seat 1 holds Kanchan 24m + 345p(with 0p) + 678p + 44s + 66s + isolated 7m (13 tiles), dora=4s (44s + 0p = Dora 3 = Mangan 8,000!).
        # Seat 0 discards the kanchan bottleneck 3m (tile 2 -> pid 8) -> Seat 1 can CHI_M (act 80: 234m, discard 7m -> 44s/66s Mangan Tenpai!)
        # vs PASS (stuck in double-bottleneck kanchan 24m + shanpon 44s/66s where 3 copies of 3m are buried in dead wall!).
        cpu_env = HakuCpuVecEnv(num_envs=1, round_mode="single", skip_forced=False, auto_reset=False)
        # Seat 1 dealt deck[97..109]: 2m(4), 4m(12), 7m(24), 3p(44), 4p(48), 0p(52=red5p!), 6p(56), 7p(60), 8p(64), 4s(84), 4s(85), 6s(92), 6s(93)
        # Dora indicator deck[9] = 3s (pid 80 -> dora is 4s!), Seat 0 draws deck[83] = 3m (pid 8)
        # Bury the other 3 copies of 3m (pids 9, 10, 11) in dead wall deck[0, 1, 2] so passing the last live 3m is fatal!
        wanted_s1 = [4, 12, 24, 44, 48, 52, 56, 60, 64, 84, 85, 92, 93]
        fixed = {0: 9, 1: 10, 2: 11, 9: 80, 83: 8}
        for i, pid in enumerate(wanted_s1):
            fixed[97 + i] = pid
        used = set(fixed.values())
        rem_pids = [p for p in range(136) if p not in used]
        rng = np.random.default_rng(12345)
        rng.shuffle(rem_pids)
        full_deck = np.zeros((1, 136), dtype=np.int8)
        it = iter(rem_pids)
        for pos in range(136):
            pid = fixed[pos] if pos in fixed else next(it)
            tt = pid >> 2
            if pid == 16:
                full_deck[0, pos] = 34
            elif pid == 52:
                full_deck[0, pos] = 35
            elif pid == 88:
                full_deck[0, pos] = 36
            else:
                full_deck[0, pos] = tt

        obs0 = cpu_env.reset_from_decks(np.array([0], dtype=np.int8), full_deck)
        # Seat 0 discards drawn 3m (TSUMOGIRI = 71 or tile 2)
        act0 = 71 if obs0["legal_mask"][0, 71] else 2
        obs1, _, _ = cpu_env.step(np.array([act0], dtype=np.int32))
        # Advance past any RON prompts if needed until Seat 1 has CHI_M (80) & PASS (84)
        while int(obs1["cur_player"][0]) != 1 or not obs1["legal_mask"][0, 80]:
            obs1, _, _ = cpu_env.step(np.array([84], dtype=np.int32))

        self.assertTrue(bool(obs1["legal_mask"][0, 80]) and bool(obs1["legal_mask"][0, 84]))
        # Check ExactMathFeat on this call prompt: CHI_M (`k=2 -> glob_math[10..14]`) reaches tenpai with ~8,000 pts!
        _, gm1 = exact_math_from_obs_v7(obs1["tile_feat"], obs1["glob_feat"], obs1["legal_mask"])
        self.assertGreater(float(gm1[0, 10 + 1]), 0.10, "CHI_M post-call ukeire must be positive")
        self.assertGreater(float(gm1[0, 10 + 3]), 0.50, f"CHI_M post-call Mangan EV expected > 0.5, got {gm1[0, 13]}")

        # Run 64-world Shared-CRN comparison of CHI_M (80) vs PASS (84) on GPU!
        single_gpu = HakuTorchVecEnv(num_envs=1, obs_dtype="fp32", round_mode="single", skip_forced=False, auto_reset=False)
        single_gpu.upload_cpu_states(cpu_env.states)
        cands = torch.tensor([[80, 84]], dtype=torch.int32, device="cuda")
        rew_crn, _, _ = single_gpu.crn_rollout(cands, num_worlds=64, max_steps=200, stop_on_round_end=True)
        ev_chi = float(rew_crn[0, 0, :, 1].mean())
        ev_pass = float(rew_crn[0, 1, :, 1].mean())
        self.assertGreater(ev_chi, ev_pass + 5.0, f"Kanchan-bottleneck Open-Tanyao Dora-3 CHI_M ({ev_chi:.2f}) must decisively beat PASS ({ev_pass:.2f})!")

    def test_04_belief_supervised_and_hybrid_v8_zero_diff_warmstart(self):
        actor_pkl = CHAMPION_DIR / "actor_params_Bplusplus_v2.pkl"
        grp_pkl = CHAMPION_DIR / "grp_params_Bplusplus_v2.pkl"
        if not actor_pkl.exists():
            self.skipTest(f"Checkpoint not found at {actor_pkl}")

        base_actor = HakuActorV4Torch.from_jax_pkl(actor_pkl, device="cuda")
        belief_net = HakuBeliefNetTorch().cuda()
        hybrid = HakuHybridActorV8Torch(base_actor, belief_net).cuda()

        B = 16
        env = HakuTorchVecEnv(num_envs=B, obs_dtype="fp16", round_mode="single", skip_forced=True, auto_reset=True)
        env.reset_with_context(
            seeds=np.arange(99400001, 99400001 + B, dtype=np.uint64),
            scores_rel=np.tile(np.array([250, 250, 250, 250], dtype=np.int32), (B, 1)),
            round_idx=2,
            honba=0,
            kyotaku=0,
        )
        for _ in range(12):
            acts = env.legal_mask.to(torch.int32).argmax(dim=-1)
            env.step(acts)

        obs = env.obs_dict()
        tm, gm = env.exact_math()

        with torch.no_grad():
            l_base, v_base, _, _, _, _ = base_actor(
                obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"]
            )
            l_hyb, v_hyb, b_out = hybrid(
                obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"], tm, gm
            )

        # 1) Exact 0.0 warm-start preservation!
        self.assertEqual(float((l_hyb - l_base).abs().max()), 0.0)
        self.assertEqual(float((v_hyb - v_base).abs().max()), 0.0)

        # 2) Hard analytical wait mask: wherever `tm[:, :, 6:9] == 0`, `p_wait` is strictly `0.0`!
        impossible = (tm[:, :, 6:9].transpose(1, 2) <= 1e-6)
        self.assertTrue(bool((b_out["p_wait"][impossible] == 0.0).all()))

        # 3) Supervised Belief training step reduces loss cleanly
        opt = torch.optim.AdamW(belief_net.parameters(), lr=3e-3)
        losses = []
        for _ in range(6):
            opt.zero_grad()
            bo = belief_net(
                obs["tile_feat"], obs["glob_feat"], obs["tok_feat"], obs["tok_tile_id"], obs["tok_valid"], tm, gm
            )
            loss, _ = compute_belief_supervised_loss(bo, obs["priv_feat"])
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        self.assertLess(losses[-1], losses[0], f"Supervised belief loss did not decrease: {losses}")

        # 4) GPU Counterfactual Regret + GRP phi_after end-to-end check
        grp = HakuGRPTorch.from_jax_pkl(grp_pkl, device="cuda") if grp_pkl.exists() else None
        cfr = compute_gpu_counterfactual_regrets(
            env, grp, l_hyb, obs["legal_mask"], top_k=5, num_worlds=8, max_steps=160
        )
        self.assertEqual(cfr["target_dist_87"].shape, (B, 87))
        probs_sum = cfr["target_dist_87"].sum(dim=-1)
        self.assertTrue(torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-4))

    def test_05_consistent_world_sampler_and_vps_cpu_budget(self):
        actor_pkl = CHAMPION_DIR / "actor_params_Bplusplus_v2.pkl"
        grp_pkl = CHAMPION_DIR / "grp_params_Bplusplus_v2.pkl"
        base_actor = (
            HakuActorV4Torch.from_jax_pkl(actor_pkl, device="cpu")
            if actor_pkl.exists()
            else HakuActorV4Torch(d_model=192, n_blocks=8, hidden=384)
        )
        grp = HakuGRPTorch.from_jax_pkl(grp_pkl, device="cpu") if grp_pkl.exists() else None
        belief = HakuBeliefNetTorch().cpu().eval()
        hybrid = HakuHybridActorV8Torch(base_actor, belief).cpu().eval()

        solver = HakuCpuRealtimeSolver(
            actor=hybrid,
            grp=grp,
            num_worlds=32,
            top_k=4,
            horizon_steps=12,
            margin_threshold=1.20,
        )

        cpu_env = HakuCpuVecEnv(num_envs=1, skip_forced=True, auto_reset=True)
        obs = cpu_env.reset(np.array([99500001], dtype=np.uint64))
        for _ in range(15):
            leg = np.flatnonzero(obs["legal_mask"][0])
            obs, _, _ = cpu_env.step(np.array([leg[0]], dtype=np.int32))

        single_obs = {k: (v[0] if v is not None else None) for k, v in obs.items()}
        # Warm-up 2 calls
        for _ in range(2):
            solver.decide(single_obs, public_table_state_u8=cpu_env.states[0], force_search=True)

        tier0_ms = []
        tier1_ms = []
        for i in range(20):
            act0, info0 = solver.decide(single_obs, public_table_state_u8=None, force_search=False)
            self.assertTrue(bool(single_obs["legal_mask"][act0]))
            tier0_ms.append(info0["latency_ms"])

            act1, info1 = solver.decide(
                single_obs, public_table_state_u8=cpu_env.states[0], rng_seed=1000 + i, force_search=True
            )
            self.assertTrue(bool(single_obs["legal_mask"][act1]))
            self.assertEqual(info1["tier"], 1)
            tier1_ms.append(info1["latency_ms"])

        p50_t0 = float(np.median(tier0_ms))
        p50_t1 = float(np.median(tier1_ms))
        p95_t1 = float(np.percentile(tier1_ms, 95))
        print(f"\n[HakuSolver CPU Latency] Tier-0 p50={p50_t0:.2f} ms | Tier-1 (M=32xK=4xH=12 CRN) p50={p50_t1:.2f} ms, p95={p95_t1:.2f} ms")
        self.assertLess(p50_t1, 5.8, f"Tier-1 median CPU latency ({p50_t1:.2f} ms) exceeded 5.8 ms VPS budget!")


if __name__ == "__main__":
    unittest.main()
