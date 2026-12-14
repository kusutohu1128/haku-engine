#!/usr/bin/env python3
"""Phase 1B test suite for `haku_engine/train_ppo_v7.py` (native PyTorch PPO trainer on HakuEngine).

  1. 18x symmetry: GPU torch relabeling vs `fast_mahjax.apply_sym18` / `apply_sym18_priv` / `sym18_tok_tile_id` for all
     18 group elements on real engine observations AND dense random tensors (tile_feat, tok_tile_id, action, legal_mask,
     s_priv): max|diff| == 0.0; permutation tables identical to fast_mahjax's SYM18_* arrays.
  2. Numerical parity vs the JAX trainer (max|diff| < 1e-5): `bucket_normalize_safe` (sd floor on / off) + legacy
     `bucket_normalize` + `decision_bucket`; per-player GAE (`--fix-boundary-ood`, with / without pass-through rows,
     gamma 1.0 and 0.97) vs `phase2d_arm_bplusplus_v2.build(args)['per_player_gae']`; opponent self_def decode vs
     `risk_decode.apply_deal_in_risk`; `summarize_duplicate` vs `phase2_ab_trainer.summarize_duplicate`.
  3. Engine bookkeeping the side pool relies on: score_after == score_before + reward for every step (half game).
  4. End-to-end 3-iteration GPU smoke run (--no-compile) resuming `v7_exactv6cfg_cont_4h` with the HakuZero-v6 anchor:
     finite losses / KL, the exported actor loads in JAX `actor_trunk_v4` with finite logits (and matches the torch
     forward), the parent tree structure is preserved, and the final Duplicate `vs_anchor` eval yields valid metrics.
     Plus a 1-iteration torch.compile'd smoke run on the default numerics (fast_fp16=False / jax_exact=True).
  5. Defaults + device-resident optimiser step: --fast-fp16 off / --num-envs 256 by default and recorded in
     `features.deviations`; the sync-free fused AdamW/Adam step skips BOTH optimisers (params, moments, step count)
     on a non-finite gradient and reproduces the host loss-scale / LR schedule.

Run: python tests/test_train_ppo_v7.py
Seeds: smoke training seed 99000021 and eval seed base 99,100,000 lie outside every docs/SEED_LEDGER.md range.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")  # JAX references on CPU; torch owns the GPU

import json  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ENGINE_ROOT = Path(__file__).resolve().parent.parent
MAHJONG_AI_DIR = ENGINE_ROOT.parent / "colab_mahjax_v1"
for _p in (str(ENGINE_ROOT), str(MAHJONG_AI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fast_mahjax as fm  # noqa: E402
import risk_decode  # noqa: E402
from mahjax.common.action import Action  # noqa: E402
from phase2_ab_trainer import summarize_duplicate as jax_summarize_duplicate  # noqa: E402
from phase2c_arm_bplusplus import bucket_normalize as jax_bucket_normalize  # noqa: E402
from phase2c_arm_bplusplus import decision_bucket as jax_decision_bucket  # noqa: E402
from phase3_v4_modules import actor_trunk_v4  # noqa: E402
from phase3_v4_modules import bucket_normalize_safe as jax_bucket_normalize_safe  # noqa: E402

from haku_engine import HakuCpuVecEnv, HakuTorchVecEnv  # noqa: E402
from haku_engine import train_ppo_v7 as T  # noqa: E402
from haku_engine.model_v7_torch import HakuActorV4Torch  # noqa: E402

JCPU = jax.devices("cpu")[0]
DEV = torch.device("cuda")
CKPT_DIR = MAHJONG_AI_DIR / "v7_exactv6cfg_cont_4h"
ANCHOR_PKL = MAHJONG_AI_DIR / "t2b_treat_v6_guardv2_crn_2h" / "actor_params_Bplusplus_v2.pkl"
SMOKE_SEED = 99000021
SMOKE_EVAL_BASE = 99_100_000
PARITY_TOL = 1e-5


def _np(x):
    return np.asarray(x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x)


def _maxdiff(a, b) -> float:
    a, b = _np(a).astype(np.float64), _np(b).astype(np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _random_legal_actions(mask: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    logits = torch.zeros(mask.shape, device=mask.device)
    return T.gumbel_sample(T.masked_logits(logits, mask), gen)


def _engine_obs(B: int, steps: int, seed: int, obs_dtype: str = "fp32") -> dict:
    """Real obs v7 after `steps` random legal steps (half game, skip-forced, auto-reset)."""
    env = HakuTorchVecEnv(B, obs_dtype=obs_dtype, round_mode="half", skip_forced=True, auto_reset=True,
                          guard_mode="advance_normal_or_yakuhai")
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    env.reset(torch.arange(B, device=DEV, dtype=torch.int64) + seed)
    for _ in range(steps):
        env.step(_random_legal_actions(env.legal_mask, gen))
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in env.obs_dict().items()}


# ======================================================================================================================
# Test 1: 18x symmetry
# ======================================================================================================================
class Test1Sym18(unittest.TestCase):
    def test_tables_identical(self):
        t = T.build_sym18_tables()
        for k, ref in (("tile_perms", fm.SYM18_TILE_PERMS), ("action_perms", fm.SYM18_ACTION_PERMS),
                       ("tile_inv", fm.SYM18_TILE_INV), ("action_inv", fm.SYM18_ACTION_INV),
                       ("priv_inv", fm.SYM18_PRIV_INV)):
            self.assertTrue(np.array_equal(t[k], np.asarray(ref)), k)
        self.assertEqual(T.NUM_SYM18, fm.NUM_SYM18)

    def _check(self, tf, tid, a, mask, sp, label):
        B = tf.shape[0]
        sym = torch.arange(B, device=DEV) % T.NUM_SYM18
        s = T.Sym18(DEV)
        tf_t, tid_t, a_t, m_t, sp_t = s.apply(sym, tf, tid, a, mask, sp)
        with jax.default_device(JCPU):
            sj = jnp.asarray(_np(sym).astype(np.int32))
            tf_j, a_j, m_j = jax.vmap(fm.apply_sym18)(jnp.asarray(_np(tf)), jnp.asarray(_np(a).astype(np.int32)),
                                                      jnp.asarray(_np(mask)), sj)
            sp_j = jax.vmap(fm.apply_sym18_priv)(jnp.asarray(_np(sp)), sj)
            tid_j = jax.vmap(fm.sym18_tok_tile_id)(jnp.asarray(_np(tid).astype(np.int32)), sj)
        diffs = {"tile_feat": _maxdiff(tf_t.float(), np.asarray(tf_j, np.float32)),
                 "tok_tile_id": _maxdiff(tid_t.long(), np.asarray(tid_j)),
                 "action": _maxdiff(a_t, np.asarray(a_j)),
                 "legal_mask": _maxdiff(m_t.long(), np.asarray(m_j).astype(np.int64)),
                 "s_priv": _maxdiff(sp_t.float(), np.asarray(sp_j, np.float32))}
        print(f"  [sym18/{label}] B={B} all 18 syms: " + " ".join(f"{k}={v}" for k, v in diffs.items()), flush=True)
        for k, v in diffs.items():
            self.assertEqual(v, 0.0, f"{label}: {k} max|diff|={v}")
        # dtypes preserved (trainer stores tid as int8, mask as bool, tf / sp as fp16)
        self.assertEqual(tid_t.dtype, tid.dtype)
        self.assertEqual(m_t.dtype, torch.bool)
        # relabeled action must stay legal under the relabeled mask
        self.assertTrue(bool(torch.gather(m_t, 1, a_t[:, None]).all()) or not bool(torch.gather(mask, 1, a[:, None]).all()))

    def test_real_engine_obs(self):
        o = _engine_obs(72, 40, seed=SMOKE_SEED + 1, obs_dtype="fp16")
        gen = torch.Generator(device=DEV)
        gen.manual_seed(1)
        a = _random_legal_actions(o["legal_mask"], gen)
        self._check(o["tile_feat"], o["tok_tile_id"].to(torch.int8), a, o["legal_mask"], o["priv_feat"], "engine-fp16")

    def test_dense_random(self):
        g = torch.Generator(device=DEV)
        g.manual_seed(2)
        B = 18 * 8
        tf = torch.randn((B, 34, 63), generator=g, device=DEV)
        tid = torch.randint(-1, 34, (B, 96), generator=g, device=DEV).to(torch.int32)
        mask = torch.rand((B, 87), generator=g, device=DEV) < 0.5
        mask[:, 0] = True
        a = torch.randint(0, 87, (B,), generator=g, device=DEV)
        sp = torch.randn((B, 244), generator=g, device=DEV)
        self._check(tf, tid, a, mask, sp, "dense-random-fp32")


# ======================================================================================================================
# Test 2: advantage plumbing / decode / summary parity
# ======================================================================================================================
def _jax_build_fns(gamma: float):
    import phase2d_arm_bplusplus_v2 as p2d
    args = p2d.parse_args(["--num-envs", "16", "--rollout-len", "32", "--minibatch-size", "16", "--use-v4-actor",
                           "--use-tile-critic", "--obs-version", "v7", "--fix-boundary-ood", "--bucket-sd-floor-global",
                           "--gamma-single", str(gamma), "--gae-lambda", "0.95", "--disable-pfsp"])
    with jax.default_device(JCPU):
        return p2d.build(args)


class Test2Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fns = {g: _jax_build_fns(g) for g in (1.0, 0.97)}

    def _random_masks(self, rng, N):
        m = rng.random((N, 87)) < 0.08
        kind = rng.integers(0, 6, N)
        m[kind == 0, Action.RIICHI] = True
        m[kind == 1, Action.PASS] = True
        m[kind == 2, Action.PON] = True
        m[kind == 3, Action.TSUMO] = True
        m[:, 0] |= kind >= 4
        return m

    def test_decision_bucket_and_bucket_norm(self):
        rng = np.random.default_rng(3)
        for N, rare in ((4096, False), (512, True)):
            m = self._random_masks(rng, N)
            if rare:  # starve the call bucket below min_samples -> global-stat fallback path
                calls = np.where(T.decision_bucket(torch.as_tensor(m)).numpy() == 1)[0]
                m[calls[5:], Action.PASS] = False
                m[calls[5:], 75:84] = False
            adv = rng.normal(0.0, 1.0, N).astype(np.float32) * rng.choice([0.05, 1.0, 3.0], N).astype(np.float32)
            for w in ((rng.random(N) < 0.6).astype(np.float32), rng.random(N).astype(np.float32)):
                with jax.default_device(JCPU):
                    bj = jax_decision_bucket(jnp.asarray(m))
                bt = T.decision_bucket(torch.as_tensor(m, device=DEV))
                self.assertEqual(_maxdiff(bt, np.asarray(bj)), 0.0)
                for floor in (True, False):
                    with jax.default_device(JCPU):
                        oj, sj = jax_bucket_normalize_safe(jnp.asarray(adv), jnp.asarray(w), bj, 16.0,
                                                           sd_floor_global=floor)
                    ot, st = T.bucket_normalize_safe(torch.as_tensor(adv, device=DEV), torch.as_tensor(w, device=DEV),
                                                     bt, 16.0, sd_floor_global=floor)
                    d = _maxdiff(ot, np.asarray(oj))
                    ds = max(_maxdiff(st[k], np.asarray(sj[k])) for k in sj)
                    print(f"  [bucket_normalize_safe] N={N} rare={rare} floor={floor} max|d_adv|={d:.3g} "
                          f"max|d_stats|={ds:.3g}", flush=True)
                    self.assertLess(d, PARITY_TOL)
                    self.assertLess(ds, PARITY_TOL)
                with jax.default_device(JCPU):
                    oj, sj = jax_bucket_normalize(jnp.asarray(adv), jnp.asarray(w), bj, 16.0)
                ot, st = T.bucket_normalize(torch.as_tensor(adv, device=DEV), torch.as_tensor(w, device=DEV), bt, 16.0)
                self.assertLess(_maxdiff(ot, np.asarray(oj)), PARITY_TOL)
                self.assertLess(max(_maxdiff(st[k], np.asarray(sj[k])) for k in sj), PARITY_TOL)

    def test_per_player_gae(self):
        rng = np.random.default_rng(4)
        Tn, B = 32, 16
        for gamma, fns in self.fns.items():
            for with_skip in (False, True):
                done = rng.random((Tn, B)) < 0.06
                cp = rng.integers(0, 4, (Tn, B)).astype(np.int32)
                val = rng.normal(0, 0.5, (Tn, B)).astype(np.float32)
                r4 = np.where(done[..., None], rng.normal(0, 1, (Tn, B, 4)), 0.0).astype(np.float32)
                end_cp = rng.integers(0, 4, B).astype(np.int32)
                v_end = rng.normal(0, 0.5, B).astype(np.float32)
                v4_last = (np.eye(4, dtype=np.float32)[end_cp] * v_end[:, None]).astype(np.float32)
                skip = (rng.random((Tn, B)) < 0.1) if with_skip else np.zeros((Tn, B), bool)
                traj = {"r4": jnp.asarray(r4), "val": jnp.asarray(val), "done": jnp.asarray(done),
                        "cp": jnp.asarray(cp), "end_cp": jnp.asarray(end_cp)}
                if with_skip:
                    traj["skip"] = jnp.asarray(skip)
                with jax.default_device(JCPU):
                    aj, rj, kj = fns["per_player_gae"](traj, jnp.asarray(v4_last))
                at, rt, kt = T.per_player_gae(
                    torch.as_tensor(r4, device=DEV), torch.as_tensor(val, device=DEV), torch.as_tensor(done, device=DEV),
                    torch.as_tensor(cp, device=DEV).to(torch.int8), torch.as_tensor(v4_last, device=DEV),
                    torch.as_tensor(end_cp, device=DEV), gamma, 0.95, fix_boundary_ood=True,
                    skip=torch.as_tensor(skip, device=DEV) if with_skip else None)
                da, dr = _maxdiff(at, np.asarray(aj)), _maxdiff(rt, np.asarray(rj))
                dk = _maxdiff(kt.long(), np.asarray(kj).astype(np.int64))
                print(f"  [per_player_gae] gamma={gamma} skip={with_skip} max|d_adv|={da:.3g} max|d_ret|={dr:.3g} "
                      f"keep_mismatch={dk} keep_frac={float(np.asarray(kj).mean()):.3f}", flush=True)
                self.assertLess(da, PARITY_TOL)
                self.assertLess(dr, PARITY_TOL)
                self.assertEqual(dk, 0.0)

    def test_self_def_decode(self):
        rng = np.random.default_rng(5)
        B = 256
        lg = rng.normal(0, 2, (B, 87)).astype(np.float32)
        zt = rng.normal(0, 2, (B, 3)).astype(np.float32)
        zd = rng.normal(0, 2, (B, 34)).astype(np.float32)
        gf = np.zeros((B, 76), np.float32)
        gf[:, T.GC_CUR_SHANTEN] = rng.integers(0, 5, B) / 8.0
        last_draw = rng.integers(-1, 37, B).astype(np.int32)
        ld34 = np.where(last_draw >= 34, (last_draw - 34) * 9 + 4, np.clip(last_draw, 0, 33))
        ld_oh = np.eye(34, dtype=np.float32)[ld34] * (last_draw >= 0)[:, None]
        row = rng.random(B) < 0.5
        with jax.default_device(JCPU):
            ref = risk_decode.apply_deal_in_risk(jnp.asarray(lg), jnp.asarray(zt), jnp.asarray(zd), jnp.asarray(gf),
                                                 jnp.asarray(last_draw), alpha_sh2=60.0, alpha_sh1=60.0,
                                                 alpha_tenpai=0.0, threat_thresh=T.SELF_DEF_THREAT_THRESH,
                                                 row_mask=jnp.asarray(row))
        got = T.apply_deal_in_risk_torch(torch.as_tensor(lg, device=DEV), torch.as_tensor(zt, device=DEV),
                                         torch.as_tensor(zd, device=DEV), torch.as_tensor(gf, device=DEV),
                                         torch.as_tensor(ld_oh, device=DEV), alpha_sh2=60.0, alpha_sh1=60.0,
                                         alpha_tenpai=0.0, threat_thresh=T.SELF_DEF_THREAT_THRESH,
                                         row_mask=torch.as_tensor(row, device=DEV))
        d = _maxdiff(got, np.asarray(ref))
        print(f"  [self_def decode] max|diff|={d:.3g}", flush=True)
        self.assertLess(d, PARITY_TOL)

    def test_layout_constants(self):
        self.assertEqual((T.A_TSUMOGIRI, T.A_RIICHI, T.A_TSUMO, T.A_RON, T.A_PON, T.A_PASS, T.A_CHI_R_RED),
                         (int(Action.TSUMOGIRI), int(Action.RIICHI), int(Action.TSUMO), int(Action.RON),
                          int(Action.PON), int(Action.PASS), int(Action.CHI_R_RED)))
        for k in ("TC_LAST_DRAW", "TC_DORA", "TC_TARGET", "TC_UKEIRE", "TC_MAX_UKEIRE_MIN_SHANTEN", "GC_LAST_PLAYER",
                  "GC_CUR_SHANTEN", "GC_OWN_DORA", "GC_BAD_WAIT", "GC_HAS_NONRIICHI_YAKU", "GC_CALL_CONFIRMS_YAKU",
                  "PC_OPP_HAND", "PC_OPP_CAN_WIN", "PC_OPP_FAN", "PC_DECK"):
            self.assertEqual(getattr(T, k), getattr(fm, k), k)
        self.assertEqual((T.N_TC_V7, T.N_GD_V7, T.PRIV_DIM), (fm.FAST_TILE_CHANNELS_V7, fm.FAST_GLOB_DIM_V7, fm.PRIV_DIM))

    def test_summarize_duplicate(self):
        rng = np.random.default_rng(6)
        S = 16
        scores = rng.integers(-100, 700, (S * 4, 4)).astype(np.float32)
        scores[::7, 1] = scores[::7, 0]  # ties
        term = rng.random(S * 4) < 0.9
        seat = np.tile(np.arange(4), S)
        ref = jax_summarize_duplicate(scores, term, seat, S)
        got = T.summarize_duplicate(scores, term, seat, S)
        self.assertEqual(json.dumps(ref, sort_keys=True), json.dumps(got, sort_keys=True))


# ======================================================================================================================
# Test 3: engine score bookkeeping (side pool final scores = ctx_before + accumulated rewards)
# ======================================================================================================================
class Test3ScoreBookkeeping(unittest.TestCase):
    def test_score_after_eq_before_plus_reward(self):
        B = 128
        env = HakuTorchVecEnv(B, obs_dtype="fp16", round_mode="half", skip_forced=True, auto_reset=False,
                              guard_mode="off", with_privileged=False)
        env.reset(torch.arange(B, device=DEV, dtype=torch.int64) + SMOKE_SEED)
        gen = torch.Generator(device=DEV)
        gen.manual_seed(7)
        term = torch.zeros(B, dtype=torch.bool, device=DEV)
        n_done = 0
        max_err = 0.0
        for _ in range(3000):
            ctx0 = env.extract_context()
            env.step(_random_legal_actions(env.legal_mask, gen))
            ctx1 = env.extract_context()
            live = ~term
            err = (ctx1[:, :4] - (ctx0[:, :4] + env.rewards)).abs().amax(-1)
            max_err = max(max_err, float(err[live].max()) if bool(live.any()) else 0.0)
            new_done = env.done & live
            n_done += int(new_done.sum())
            term = term | env.done
            if bool(term.all()):
                break
        print(f"  [score bookkeeping] hanchans finished={n_done}/{B} max|score_after-(score_before+rew)|={max_err}",
              flush=True)
        self.assertEqual(max_err, 0.0)
        self.assertGreater(n_done, B // 2)


# ======================================================================================================================
# Test 4: end-to-end smoke run
# ======================================================================================================================
class Test4EndToEndSmoke(unittest.TestCase):
    def test_smoke_resume_3_iters(self):
        self.assertTrue((CKPT_DIR / T.CKPT_FILES[0]).exists() and ANCHOR_PKL.exists())
        with tempfile.TemporaryDirectory(prefix="haku_ppo_v7_smoke_") as td:
            out = Path(td)
            argv = ["--no-compile", "--train-seconds", "0", "--max-iters", "3", "--num-envs", "64", "--rollout-len",
                    "32", "--minibatch-size", "256", "--side-envs", "32", "--grp-warmup-games", "16", "--eval-seeds",
                    "4", "--resume-dir", str(CKPT_DIR), "--anchor-params", str(ANCHOR_PKL), "--out-dir", str(out),
                    "--seed", str(SMOKE_SEED), "--eval-seed-base", str(SMOKE_EVAL_BASE), "--log-every", "1",
                    "--save-every-sec", "0"]
            t0 = time.perf_counter()
            rep = T.main(argv)
            print(f"  [smoke] main() wall {time.perf_counter() - t0:.1f}s", flush=True)

            # ---- defaults recorded in the report ----
            feats0 = rep["features"]
            self.assertFalse(feats0["fast_fp16"])
            devs = "\n".join(feats0["deviations"])
            self.assertIn("skip_forced", devs)
            self.assertIn("fast_fp16=False", devs)
            self.assertIn("num_envs=64", devs)  # != 256 -> flagged as a D-24 confound

            # ---- training numerics ----
            self.assertEqual(rep["iterations"], 3)
            self.assertEqual(len(rep["history"]), 3)
            for row in rep["history"]:
                for k in ("pg", "ent", "call_ent", "approx_kl", "clipfrac", "vpub_loss", "vpriv_loss", "aux_def_loss",
                          "aux_hand_loss", "adv_raw_std", "grp_ce"):
                    self.assertTrue(math.isfinite(row[k]), f"iter {row['iter']}: {k}={row[k]}")
                self.assertGreater(row["n_active"], 0)
                self.assertGreater(row["opt_steps_iter"], 0)
                self.assertEqual(row["nonfinite_skips_iter"], 0.0)
                self.assertLess(row["approx_kl"], 0.5)
                print(f"  [smoke] it={row['iter']} pg={row['pg']:+.4f} kl={row['approx_kl']:.5f} "
                      f"vpriv={row['vpriv_loss']:.4f} aux_def={row['aux_def_loss']:.4f} "
                      f"aux_hand={row['aux_hand_loss']:.4f} act={row['upd_active_frac']:.3f} "
                      f"lrn={row['learner_frac']:.3f} ep={row['it_episodes']:.0f} opp={row['opp_snapshot_it']}",
                      flush=True)
            feats = rep["features"]
            self.assertEqual((feats["B_self"], feats["B_opp"], feats["B_anc"]), (32, 32, 8))
            self.assertTrue(feats["duplicate_train"]["enabled"])
            self.assertEqual(feats["anchor"]["info"]["n_tc"], 42)  # HakuZero-v6 anchor on the obs v7 prefix
            for name in T.CKPT_FILES:
                self.assertTrue((out / name).is_file(), name)
                self.assertEqual(rep["checkpoint_sha256"][name], T.sha256_file(out / name))
            self.assertTrue((out / T.REPORT_NAME).is_file())
            json.loads((out / T.REPORT_NAME).read_text())

            # ---- exported actor: structure preserved, finite, trained, loads in JAX actor_trunk_v4 ----
            with open(CKPT_DIR / T.CKPT_FILES[0], "rb") as f:
                parent = pickle.load(f)
            with open(out / T.CKPT_FILES[0], "rb") as f:
                child = pickle.load(f)
            self.assertEqual(jax.tree_util.tree_structure(parent), jax.tree_util.tree_structure(child))
            moved = 0.0
            for pl, cl in zip(jax.tree_util.tree_leaves(parent), jax.tree_util.tree_leaves(child)):
                self.assertEqual(np.shape(pl), np.shape(cl))
                self.assertEqual(np.asarray(cl).dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(cl)))
                moved = max(moved, float(np.max(np.abs(np.asarray(pl, np.float64) - np.asarray(cl, np.float64)))))
            self.assertGreater(moved, 0.0, "actor parameters did not change")
            with open(out / T.CKPT_FILES[1], "rb") as f:
                critic = pickle.load(f)
            self.assertIn("aux_hand", critic)

            cenv = HakuCpuVecEnv(24, round_mode="half", skip_forced=True, auto_reset=True,
                                 guard_mode="advance_normal_or_yakuhai")
            cenv.reset(np.arange(24, dtype=np.uint64) + SMOKE_SEED)
            rng = np.random.default_rng(8)
            for _ in range(30):
                m = cenv.legal_mask.astype(bool)
                a = np.array([rng.choice(np.flatnonzero(r)) for r in m], np.int32)
                cenv.step(a)
            o = cenv.obs_dict()
            with jax.default_device(JCPU):
                lg_j, vp_j, _, _, zt_j, zd_j = jax.jit(actor_trunk_v4)(
                    jax.tree_util.tree_map(jnp.asarray, child), jnp.asarray(o["tile_feat"]), jnp.asarray(o["glob_feat"]),
                    jnp.asarray(o["tok_feat"]), jnp.asarray(o["tok_tile_id"]), jnp.asarray(o["tok_valid"]))
            lg_j = np.asarray(lg_j)
            self.assertTrue(np.all(np.isfinite(lg_j)) and np.all(np.isfinite(np.asarray(vp_j))))
            self.assertTrue(np.all(np.isfinite(np.asarray(zt_j))) and np.all(np.isfinite(np.asarray(zd_j))))
            mt = HakuActorV4Torch.from_jax_pkl(child, device="cuda")
            with torch.no_grad():
                lg_t = mt(*(torch.as_tensor(o[k], device=DEV) for k in ("tile_feat", "glob_feat", "tok_feat",
                                                                       "tok_tile_id", "tok_valid")),
                          compute_dtype=torch.float32, fast_fp16=False)[0]
            m = o["legal_mask"].astype(bool)
            ml_j = np.where(m, lg_j, -1e9)
            ml_t = np.where(m, _np(lg_t), -1e9)
            agree = float(np.mean(ml_j.argmax(-1) == ml_t.argmax(-1)))
            dmax = float(np.max(np.abs(np.where(m, lg_j - _np(lg_t), 0.0))))
            print(f"  [smoke] exported actor in JAX actor_trunk_v4: finite, legal-logit max|jax-torch|={dmax:.3g} "
                  f"greedy agreement={agree:.3f}", flush=True)
            self.assertLess(dmax, 1e-2)
            self.assertGreaterEqual(agree, 0.95)

            # ---- vs_anchor Duplicate eval ----
            va = rep["final"]["vs_anchor"]
            self.assertEqual(va["n_games"], 16)
            self.assertGreater(va["n_completed"], 0)
            mr, pt = va["mean_rank"], va["tenhou_pt"]
            self.assertTrue(1.0 <= mr["mean"] <= 4.0, mr)
            self.assertTrue(math.isfinite(pt["mean"]) and -135.0 <= pt["mean"] <= 90.0, pt)
            if va["n_completed"] == 16:
                self.assertTrue(math.isfinite(mr["ci95_low"]) and math.isfinite(mr["ci95_high"]))
            tel = va["telemetry"]
            self.assertGreater(tel["kyoku"], 0)
            for k in ("win_rate", "deal_in_rate", "riichi_rate", "call_rate"):
                self.assertTrue(0.0 <= tel[k] <= 1.0, (k, tel[k]))
            print(f"  [smoke] vs_anchor: rank {mr['mean']:.3f} [{mr['ci95_low']}, {mr['ci95_high']}] "
                  f"pt {pt['mean']:+.1f} completed {va['n_completed']}/16 kyoku={tel['kyoku']} "
                  f"win={tel['win_rate']:.3f} dealin={tel['deal_in_rate']:.3f} riichi={tel['riichi_rate']:.3f} "
                  f"call={tel['call_rate']:.3f} steps={va['max_steps_used']}", flush=True)
            print(f"  [smoke] throughput: {rep['throughput']}", flush=True)

    def test_smoke_compile_1_iter_default_numerics(self):
        """1-iteration torch.compile'd run with the DEFAULT numerics (fast_fp16=False actor, jax_exact=True critic)."""
        self.assertTrue((CKPT_DIR / T.CKPT_FILES[0]).exists() and ANCHOR_PKL.exists())
        with tempfile.TemporaryDirectory(prefix="haku_ppo_v7_csmoke_") as td:
            out = Path(td)
            argv = ["--compile", "--train-seconds", "0", "--max-iters", "1", "--num-envs", "64", "--rollout-len",
                    "32", "--minibatch-size", "256", "--side-envs", "32", "--grp-warmup-games", "16", "--eval-seeds",
                    "4", "--resume-dir", str(CKPT_DIR), "--anchor-params", str(ANCHOR_PKL), "--out-dir", str(out),
                    "--seed", str(SMOKE_SEED), "--eval-seed-base", str(SMOKE_EVAL_BASE), "--log-every", "1",
                    "--save-every-sec", "0"]
            self.assertFalse(T.parse_args(argv).fast_fp16)
            t0 = time.perf_counter()
            rep = T.main(argv)
            print(f"  [compile smoke] main() wall {time.perf_counter() - t0:.1f}s compile_sec="
                  f"{rep['compile_sec_excluded']}", flush=True)
            self.assertEqual(rep["iterations"], 1)
            self.assertTrue(rep["features"]["compile"])
            self.assertFalse(rep["features"]["fast_fp16"])
            row = rep["history"][0]
            for k in ("pg", "ent", "call_ent", "approx_kl", "clipfrac", "vpub_loss", "vpriv_loss", "aux_def_loss",
                      "aux_hand_loss"):
                self.assertTrue(math.isfinite(row[k]), f"{k}={row[k]}")
            self.assertGreater(row["opt_steps_iter"], 0)
            self.assertEqual(row["nonfinite_skips_iter"], 0.0)
            self.assertEqual(row["opt_steps"], row["opt_steps_iter"])
            self.assertLess(row["approx_kl"], 0.5)
            print(f"  [compile smoke] pg={row['pg']:+.4f} kl={row['approx_kl']:.5f} vpriv={row['vpriv_loss']:.4f} "
                  f"steps={row['opt_steps']} ls={row['loss_scale']} lr={row['lr_now']:.3g}", flush=True)


# ======================================================================================================================
# Test 5: defaults + sync-free optimiser step
# ======================================================================================================================
class Test5DefaultsAndOptimStep(unittest.TestCase):
    def test_defaults(self):
        base = ["--seed", "1", "--out-dir", "/nonexistent/unused"]  # parse only
        a = T.parse_args(base)
        self.assertFalse(a.fast_fp16)
        self.assertEqual(a.num_envs, 256)
        self.assertEqual(a.minibatch_size, 2048)
        self.assertTrue(T.parse_args(base + ["--fast-fp16"]).fast_fp16)
        self.assertEqual(T.parse_args(base + ["--num-envs", "1024", "--minibatch-size", "4096"]).num_envs, 1024)

    def _fake_trainer(self, ls_init=4.0, window=3, lr=1e-3, decay=5):
        from types import SimpleNamespace
        torch.manual_seed(0)
        actor = torch.nn.Linear(6, 3).to(DEV)
        critic = torch.nn.Linear(6, 1).to(DEV)
        args = SimpleNamespace(max_grad_norm=1.0, lr=lr, lr_decay_steps=decay, loss_scale_window=window,
                               loss_scale_init=ls_init)
        f = SimpleNamespace(args=args, actor=actor, critic=critic, dev=DEV)
        f._lr_t = torch.tensor(lr, device=DEV)
        f._ls_t = torch.tensor(ls_init, device=DEV)
        f._ls_good_t = torch.zeros((), dtype=torch.int64, device=DEV)
        f._steps_t = torch.zeros((), dtype=torch.int64, device=DEV)
        f._found_inf = torch.zeros((), device=DEV)
        f.opt_a = torch.optim.AdamW(actor.parameters(), lr=f._lr_t, eps=1e-8, weight_decay=1e-4, fused=True)
        f.opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4, eps=1e-8, fused=True)
        f.opt_a.found_inf = f._found_inf
        f.opt_c.found_inf = f._found_inf
        f.loss_scale, f.ls_good, f.opt_steps = ls_init, 0, 0
        return f

    def test_nonfinite_skips_both_and_loss_scale_schedule(self):
        f = self._fake_trainer()
        x = torch.randn(16, 6, device=DEV)
        step = lambda total: T.PPOTrainerV7._optim_step(f, total)  # noqa: E731
        sync = lambda extra=None: T.PPOTrainerV7._sync_optim_host(f, extra)  # noqa: E731
        lr_now = lambda: T.PPOTrainerV7._lr_now(f)  # noqa: E731

        # host reference of the original (synchronous) schedule
        ref_ls, ref_good, ref_steps, ref_lrs = 4.0, 0, 0, []
        pattern = [True, True, False, True, True, True, True, False, True, True, True, True]
        for i, ok in enumerate(pattern):
            pa = [p.detach().clone() for p in f.actor.parameters()]
            pc = [p.detach().clone() for p in f.critic.parameters()]
            st_a = {k: v.clone() for k, v in f.opt_a.state[f.actor.weight].items()} if f.opt_a.state else None
            total = f.actor(x).square().mean() + f.critic(x).square().mean()
            if not ok:
                total = total * float("inf")
            lr_expected = f.args.lr + (f.args.lr * 0.3 - f.args.lr) * min(ref_steps, 5) / 5
            fin = step(total)
            self.assertEqual(bool(fin), ok)
            self.assertAlmostEqual(float(f._lr_t), lr_expected, places=9)
            moved_a = any(not torch.equal(a, b) for a, b in zip(pa, f.actor.parameters()))
            moved_c = any(not torch.equal(a, b) for a, b in zip(pc, f.critic.parameters()))
            self.assertEqual(moved_a, ok, f"step {i}")
            self.assertEqual(moved_c, ok, f"step {i}")
            if not ok and st_a is not None:
                for k, v in f.opt_a.state[f.actor.weight].items():
                    self.assertTrue(torch.equal(v, st_a[k]), f"step {i}: optimiser state {k} changed on a skip")
            # reference schedule
            if ok:
                ref_steps += 1
                ref_good += 1
                if ref_good >= 3:
                    ref_ls *= 2.0
                    ref_good = 0
            else:
                ref_ls *= 0.5
                ref_good = 0
            ref_ls = float(min(max(ref_ls, 1.0), 2.0 ** 16))
            (extra,) = sync([~fin])
            self.assertEqual((f.loss_scale, f.ls_good, f.opt_steps), (ref_ls, ref_good, ref_steps), f"step {i}")
            self.assertEqual(bool(extra), not ok)
            self.assertEqual(float(f.opt_a.state[f.actor.weight]["step"]), float(ref_steps))
            self.assertEqual(float(f.opt_c.state[f.critic.weight]["step"]), float(ref_steps))
        self.assertAlmostEqual(lr_now(), f.args.lr * 0.3, places=12)  # decay finished (10 successful steps >= 5)

    def test_amax_tie_even(self):
        """Recompute-safe max-pool: forward bit-identical to amax, eager grad bit-identical (ties split evenly ==
        JAX max VJP), finite under torch.compile."""
        from haku_engine.model_v7_torch import _amax_tie_even
        g = torch.Generator(device="cpu").manual_seed(3)
        x = torch.randn(8, 34, 16, generator=g).to(DEV)
        x[:, 5, :] = x[:, 9, :] = x.amax(1) + 0.5  # exact ties (count 2) in every column
        x[0, :, 0] = 1.25  # all-34 tie
        w = torch.randn(8, 16, generator=g).to(DEV)
        xa = x.clone().requires_grad_(True)
        xb = x.clone().requires_grad_(True)
        ya, yb = xa.amax(1), _amax_tie_even(xb, 1)
        self.assertTrue(torch.equal(ya, yb))
        (ya * w).sum().backward()
        (yb * w).sum().backward()
        self.assertTrue(torch.equal(xa.grad, xb.grad))
        self.assertAlmostEqual(float(xb.grad[1, 5, 3]), float(w[1, 3]) / 2, places=6)
        xc = x.clone().requires_grad_(True)
        f = torch.compile(lambda t: (torch.nn.functional.gelu(t * 1.0001, approximate="tanh").amax(1) * 0
                                     + _amax_tie_even(t, 1)) * w, dynamic=False)
        f(xc).sum().backward()
        self.assertTrue(bool(torch.isfinite(xc.grad).all()))
        self.assertLess(float((xc.grad - xa.grad).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
