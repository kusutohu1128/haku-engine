#!/usr/bin/env python3
"""Phase 1A parity suite: HakuEngine <-> colab_mahjax_v1 PyTorch Production Trainer bridge.

  1. `HakuActorV4Torch.from_jax_pkl` -> `.to_jax_pkl` round-trip on the real `v7_exactv6cfg_cont_4h` actor:
     every leaf bit-exact (max|diff| == 0.0, identical float32 bit patterns, identical tree structure).
  2. `HakuTileCriticTorch` (+ `aux_hand`) and `HakuGRPTorch` (grp + grp_target) round-trips (bit-exact) AND forward
     parity (max|diff| < 1e-4) vs JAX `tile_critic_apply`, `aux_hand_apply_v2`, `grp_value`, `phi_after`.
  3. `reset_with_context` + `extract_context`: exact parity vs Mahjax `init_single_ctx` (init_single_with_context +
     init_wind override) + `ctx_of` across East 1 .. South 4 / West, honba 0..4, kyotaku 0..3, varied scores (incl.
     RIICHI affordability re-gating) with lockstep single-round rollouts; CPU == CUDA bit-identical states; masked
     partial reset leaves unmasked envs byte-for-byte untouched.

JAX references run on the JAX CPU backend (exact f32 matmuls, no TF32) unless noted.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import functools  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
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

import mahjax  # noqa: E402
from mahjax.common import logic as mj_logic  # noqa: E402
from mahjax.common.action import Action  # noqa: E402
from mahjax.common.tile import Tile  # noqa: E402
from mahjax.mahjong_4p import constants as mj4_const  # noqa: E402

import fast_mahjax as fm  # noqa: E402
from fast_mahjax import init_single_with_context  # noqa: E402
from phase2_ab_trainer import ctx_of, grp_value, phi_after  # noqa: E402
from phase2d_arm_bplusplus_v2 import aux_hand_apply_v2  # noqa: E402
from phase3_v4_modules import actor_trunk_v4, tile_critic_apply  # noqa: E402

from haku_engine import HakuCpuVecEnv, HakuTorchVecEnv, make_rule_config  # noqa: E402
from haku_engine.model_v7_torch import HakuActorV4Torch, HakuGRPTorch, HakuTileCriticTorch  # noqa: E402

CKPT_DIR = MAHJONG_AI_DIR / "v7_exactv6cfg_cont_4h"
ACTOR_PKL = CKPT_DIR / "actor_params_Bplusplus_v2.pkl"
CRITIC_PKL = CKPT_DIR / "critic_params_Bplusplus_v2.pkl"
GRP_PKL = CKPT_DIR / "grp_params_Bplusplus_v2.pkl"
GRP_T_PKL = CKPT_DIR / "grp_target_params_Bplusplus_v2.pkl"

JCPU = jax.devices("cpu")[0]
NP = 4
FWD_TOL = 1e-4
SEED = 20261214  # smoke/debug seed: engine-local, not a training / holdout seed range


def _load(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def assert_tree_bit_exact(tc: unittest.TestCase, ref, got, prefix: str = "") -> int:
    """Recursively assert identical structure and bit-identical float32 leaves. Returns #leaves checked."""
    if isinstance(ref, dict):
        tc.assertIsInstance(got, dict, prefix)
        tc.assertEqual(sorted(ref.keys()), sorted(got.keys()), f"key mismatch at {prefix or '/'}")
        return sum(assert_tree_bit_exact(tc, ref[k], got[k], f"{prefix}/{k}") for k in ref)
    if isinstance(ref, (list, tuple)):
        tc.assertIsInstance(got, type(ref), prefix)
        tc.assertEqual(len(ref), len(got), prefix)
        return sum(assert_tree_bit_exact(tc, r, g, f"{prefix}[{i}]") for i, (r, g) in enumerate(zip(ref, got)))
    r = np.asarray(ref)
    tc.assertIsInstance(got, np.ndarray, prefix)
    tc.assertEqual(got.dtype, np.float32, prefix)
    tc.assertEqual(r.dtype, got.dtype, prefix)
    tc.assertEqual(r.shape, got.shape, prefix)
    max_diff = float(np.max(np.abs(r.astype(np.float64) - got.astype(np.float64)))) if r.size else 0.0
    tc.assertEqual(max_diff, 0.0, f"{prefix}: max|diff|={max_diff}")
    tc.assertTrue(np.array_equal(r.view(np.uint32), got.view(np.uint32)), f"{prefix}: float32 bit pattern differs")
    return 1


# TableState byte layout (sizeof == 2928, x86-64 / sm_86); checked by `live_state_bytes`.
_TS_SIZE = 2928
_TS_MASK87_BASES = (8, 24, 40, 56, 72)  # legal_mask, player_masks[0..3]: lo u64 + hi u32 + 4 B tail padding
_TS_HAS_INJ, _TS_INJ_DECK = 1147, 1148  # has_injected_next_deck u8, injected_next_deck i8[136]
_TS_PUB_EV, _TS_N_PUB_EV = 2512, 2912  # pub_ev_packed u16[200], n_pub_ev u16


def live_state_bytes(states: np.ndarray) -> np.ndarray:
    """Copy of [B, 2928] TableState bytes with semantically dead bytes zeroed:
    Mask87 tail padding (GPU struct copies may write indeterminate bytes there), pub_ev_packed slots >= n_pub_ev and
    injected_next_deck while has_injected_next_deck == 0 (stale leftovers `reset_table` never reads). Every other
    byte -- all live fields and remaining padding -- is kept for bit-for-bit comparison."""
    assert states.shape[1] == _TS_SIZE, f"TableState layout changed ({states.shape[1]} B): update offsets"
    out = states.copy()
    for base in _TS_MASK87_BASES:
        out[:, base + 12:base + 16] = 0
    n_ev = out[:, _TS_N_PUB_EV:_TS_N_PUB_EV + 2].copy().view(np.uint16)[:, 0]
    for b in range(out.shape[0]):
        out[b, _TS_PUB_EV + 2 * int(n_ev[b]):_TS_N_PUB_EV] = 0
        if out[b, _TS_HAS_INJ] == 0:
            out[b, _TS_INJ_DECK:_TS_INJ_DECK + 136] = 0
    return out


def expected_ctx_np(dealer, scores_rel, rnd, honba, kyo) -> np.ndarray:
    """numpy reference of ctx_of(init_single_ctx(...)) given the dealt dealer."""
    B = dealer.shape[0]
    out = np.zeros((B, 12), np.float32)
    for b in range(B):
        d = int(dealer[b])
        j = (np.arange(NP) - d) % NP
        out[b, 0:4] = scores_rel[b][j]
        out[b, 4], out[b, 5], out[b, 6], out[b, 7] = rnd[b], honba[b], kyo[b], d
        out[b, 8:12] = (rnd[b] + j) % NP
    return out


def sample_contexts(rng: np.random.Generator, B: int):
    """Diverse single-round contexts: East 1 .. South 4 / West 1..4, honba 0..4, kyotaku 0..3, varied scores."""
    rnd = (np.arange(B) % 12).astype(np.int32)
    honba = (np.arange(B) % 5).astype(np.int32)
    kyo = ((np.arange(B) // 5) % 4).astype(np.int32)
    scores = rng.integers(-30, 620, size=(B, NP)).astype(np.int32)
    scores[::7, 0] = rng.integers(0, 10, size=scores[::7, 0].shape)  # dealer cannot afford riichi
    scores[3::11] = 250
    return scores, rnd, honba, kyo


def choose_actions(masks_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random legal actions biased toward RON / TSUMO / RIICHI / KAN / calls (branch coverage)."""
    acts = np.zeros((masks_u8.shape[0],), np.int32)
    for b, m in enumerate(masks_u8):
        legal = np.flatnonzero(m)
        w = np.ones(len(legal))
        for i, a in enumerate(legal):
            if a in (Action.RON, Action.TSUMO):
                w[i] = 40.0
            elif a == Action.RIICHI:
                w[i] = 15.0
            elif (37 <= a < 71) or a == Action.OPEN_KAN or a == Action.KYUUSHU:
                w[i] = 10.0
            elif Action.PON <= a <= Action.CHI_R_RED:
                w[i] = 4.0
        acts[b] = int(rng.choice(legal, p=w / w.sum()))
    return acts


@functools.lru_cache(maxsize=None)
def mahjax_single_lockstep():
    """Mahjax `init_single_ctx` contexts vs HakuEngine `reset_from_decks_with_context`, then lockstep single-round
    rollouts to termination. Every step checks current_player / terminated / legal_mask / rewards and obs_v7.
    Returns a dict of results (asserted in test_3) plus the final states (used for phi_after in test_2)."""
    B = 96
    rng = np.random.default_rng(SEED)
    env_single = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    sh_cache = fm.load_shanten_cache_flat()

    def init_single_ctx(key, scores_rel, rnd, honba, kyo):  # verbatim phase2_ab_trainer / phase2d trainer logic
        d = env_single.init(key).round_state.dealer.astype(jnp.int32)
        j = (jnp.arange(NP) - d) % NP
        st = init_single_with_context(env_single, key, scores_rel[j], rnd, honba, kyo)
        iw = ((rnd + j) % NP).astype(jnp.int8)
        return st.replace(round_state=st.round_state.replace(init_wind=iw))

    init_v = jax.jit(jax.vmap(init_single_ctx))
    plain_init_v = jax.jit(jax.vmap(env_single.init))
    step_v = jax.jit(jax.vmap(env_single.step))
    ctx_v = jax.jit(jax.vmap(ctx_of))

    def _obs(st):
        tf, gf = fm.fast_observe_v7(st, sh_cache)
        tok_f, tok_id, tok_v = fm.fast_observe_river_tokens(st)
        return tf, gf, tok_f, tok_id, tok_v, fm.fast_observe_privileged(st)

    obs_v = jax.jit(jax.vmap(_obs))
    # KYUUSHU (abortive draw) deals a new kyoku inside the same single-mode episode: inject Mahjax's exact next wall
    # (same as scripts/fuzz_parity_mahjax.py) so the RNG-dealt walls agree.
    deal_v = jax.jit(jax.vmap(
        lambda k: Tile.from_tile_id_to_tile(jax.random.permutation(k, mj4_const.TILE_IDS)).astype(jnp.int8)))

    # Pick keys so that some dealers can declare (double) RIICHI on the first draw -> exercises affordability gating.
    cand = jax.random.split(jax.random.PRNGKey(SEED), 16384)
    riichi_ok = np.asarray(plain_init_v(cand).legal_action_mask[:, Action.RIICHI])
    r_idx = np.flatnonzero(riichi_ok)[:12]
    n_idx = np.flatnonzero(~riichi_ok)[: B - len(r_idx)]
    keys = cand[np.concatenate([r_idx, n_idx])]
    scores, rnd, honba, kyo = sample_contexts(rng, B)
    n_r = len(r_idx)
    scores[:n_r:2, 0] = 5  # half of the riichi-able dealers cannot afford the stick
    scores[1:n_r:2, 0] = 250

    mj = init_v(keys, jnp.asarray(scores), jnp.asarray(rnd), jnp.asarray(honba), jnp.asarray(kyo))
    dealers = np.asarray(mj.round_state.dealer, np.int8)
    decks = np.asarray(mj.round_state.deck, np.int8)

    cfg = make_rule_config(round_mode="single", round_end="auto", order_points=(0, 0, 0, 0))
    cpu = HakuCpuVecEnv(B, skip_forced=False, auto_reset=False, rule_config=cfg)
    cpu.reset_from_decks_with_context(dealers, decks, scores, rnd, honba, kyo)

    res = {
        "B": B, "n_riichi_keys": n_r, "init_ctx_haku": cpu.extract_context(),
        "init_ctx_mj": np.asarray(ctx_v(mj), np.float32),
        "init_ctx_expected": expected_ctx_np(dealers, scores, rnd, honba, kyo),
        "riichi_gated": int(np.sum(np.asarray(plain_init_v(keys).legal_action_mask[:, Action.RIICHI])
                                   & ~np.asarray(mj.legal_action_mask[:, Action.RIICHI]))),
        "init_riichi_mask_equal": bool(np.array_equal(cpu.legal_mask[:, Action.RIICHI],
                                                      np.asarray(mj.legal_action_mask[:, Action.RIICHI], np.uint8))),
        "max_obs_diff": 0.0, "mismatches": [], "steps": 0, "ron": 0, "tsumo": 0, "riichi": 0, "kyuushu": 0,
    }

    def verify(step_idx):
        mj_mask = np.asarray(mj.legal_action_mask, np.uint8)
        mj_cp = np.asarray(mj.current_player, np.int8)
        mj_term = np.asarray(mj.terminated, np.uint8)
        if not np.array_equal(cpu.legal_mask, mj_mask):
            res["mismatches"].append((step_idx, "legal_mask"))
        if not np.array_equal(cpu.cur_player, mj_cp):
            res["mismatches"].append((step_idx, "current_player"))
        if not np.array_equal(cpu.terminated, mj_term):
            res["mismatches"].append((step_idx, "terminated"))
        act = mj_term == 0
        if act.any():
            tf, gf, tokf, tokid, tokv, priv = (np.asarray(z) for z in obs_v(mj))
            d = max(
                float(np.max(np.abs(cpu.tile_feat[act] - tf[act]))),
                float(np.max(np.abs(cpu.glob_feat[act] - gf[act]))),
                float(np.max(np.abs(cpu.tok_feat[act] - tokf[act]))),
                float(np.max(np.abs(cpu.priv_feat[act] - priv[act]))),
            )
            res["max_obs_diff"] = max(res["max_obs_diff"], d)
            if d > 1e-5 or not np.array_equal(cpu.tok_tile_id[act], tokid[act]) or not np.array_equal(
                    cpu.tok_valid[act], tokv[act]):
                res["mismatches"].append((step_idx, f"obs_v7 (max diff {d})"))
        # round_state context must stay identical through the whole kyoku (riichi sticks / payments included)
        if not np.array_equal(cpu.extract_context(), np.asarray(ctx_v(mj), np.float32)):
            res["mismatches"].append((step_idx, "ctx_of"))

    verify(0)
    key = jax.random.PRNGKey(SEED + 1)
    while not bool(np.all(cpu.terminated)) and res["steps"] < 2000:
        acts = choose_actions(cpu.legal_mask, rng)
        live = cpu.terminated == 0
        res["ron"] += int(np.sum(live & (acts == Action.RON)))
        res["tsumo"] += int(np.sum(live & (acts == Action.TSUMO)))
        res["riichi"] += int(np.sum(live & (acts == Action.RIICHI)))
        res["kyuushu"] += int(np.sum(live & (acts == Action.KYUUSHU)))
        key, sk = jax.random.split(key)
        step_keys = jax.random.split(sk, B)
        cpu.inject_next_decks(np.asarray(deal_v(step_keys), np.int8))
        mj = step_v(mj, jnp.asarray(acts), step_keys)
        _, rew, _ = cpu.step(acts, observe=True)
        if float(np.max(np.abs(rew - np.asarray(mj.rewards, np.float32)))) > 1e-4:
            res["mismatches"].append((res["steps"] + 1, "rewards"))
        res["steps"] += 1
        verify(res["steps"])

    res["all_terminated"] = bool(np.all(cpu.terminated))
    res["final_mj_state"] = jax.device_put(mj, JCPU)
    res["final_cpu_states"] = cpu.states.copy()
    res["cfg"] = cfg
    return res


class TestPhase1ABridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for p in (ACTOR_PKL, CRITIC_PKL, GRP_PKL, GRP_T_PKL):
            if not p.exists():
                raise unittest.SkipTest(f"missing checkpoint {p}")
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="haku_phase1a_")

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    # ------------------------------------------------------------------------------------------------------------
    def test_1_actor_pkl_roundtrip_bit_exact(self):
        ref = _load(ACTOR_PKL)
        model = HakuActorV4Torch.from_jax_pkl(ACTOR_PKL, device="cuda")
        out_path = Path(self.tmpdir.name) / "actor_params_Bplusplus_v2.pkl"
        tree = model.to_jax_pkl(out_path)
        n1 = assert_tree_bit_exact(self, ref, tree)
        n2 = assert_tree_bit_exact(self, ref, _load(out_path))  # atomic file write round-trip
        # second generation: torch -> pkl -> torch -> pkl stays bit-exact
        n3 = assert_tree_bit_exact(self, ref, HakuActorV4Torch.from_jax_pkl(out_path, device="cpu").to_jax_pkl())
        self.assertFalse(any(p.name.endswith(".tmp") for p in Path(self.tmpdir.name).iterdir()))
        n_params = sum(int(np.asarray(v).size) for v in jax.tree_util.tree_leaves(ref))
        print(f"\n[test_1] actor round-trip: {n1} leaves / {n_params:,} params bit-exact "
              f"(dict, file, 2nd-gen: {n1}/{n2}/{n3}), max|diff| = 0.0")

    # ------------------------------------------------------------------------------------------------------------
    def test_2_critic_grp_roundtrip_and_forward_parity(self):
        cp, gp, gtp = _load(CRITIC_PKL), _load(GRP_PKL), _load(GRP_T_PKL)
        self.assertIn("aux_hand", cp)

        # ---- round-trips (bit-exact) ----
        critic = HakuTileCriticTorch.from_jax_pkl(CRITIC_PKL, device="cuda").eval()
        self.assertIsNotNone(critic.aux_hand)
        n_c = assert_tree_bit_exact(self, cp, critic.to_jax_pkl(Path(self.tmpdir.name) / "critic.pkl"))
        assert_tree_bit_exact(self, cp, _load(Path(self.tmpdir.name) / "critic.pkl"))
        grp = HakuGRPTorch.from_jax_pkl(GRP_PKL, device="cuda").eval()
        grp_t = HakuGRPTorch.from_jax_pkl(GRP_T_PKL, device="cuda").eval()
        n_g = assert_tree_bit_exact(self, gp, grp.to_jax_pkl(Path(self.tmpdir.name) / "grp.pkl"))
        n_gt = assert_tree_bit_exact(self, gtp, grp_t.to_jax_pkl(Path(self.tmpdir.name) / "grp_t.pkl"))
        assert_tree_bit_exact(self, gp, _load(Path(self.tmpdir.name) / "grp.pkl"))
        assert_tree_bit_exact(self, gtp, _load(Path(self.tmpdir.name) / "grp_t.pkl"))

        # ---- real mid-game observations (half mode) -> JAX actor h, x ----
        B = 64
        rng = np.random.default_rng(SEED + 2)
        env = HakuCpuVecEnv(B, round_mode="half", skip_forced=True, auto_reset=True)
        env.reset(seeds=rng.integers(1, 2**63, size=B, dtype=np.uint64))
        for _ in range(int(rng.integers(20, 40))):
            env.step(choose_actions(env.legal_mask, rng))
        ap = _load(ACTOR_PKL)
        with jax.default_device(JCPU):
            _, _, j_h, j_x, _, _ = jax.jit(actor_trunk_v4)(
                ap, env.tile_feat, env.glob_feat, env.tok_feat, env.tok_tile_id, env.tok_valid)
            h_np, x_np = np.array(j_h, np.float32), np.array(j_x, np.float32)
            j_v = np.asarray(jax.jit(tile_critic_apply)(cp, h_np, x_np, env.priv_feat))
            j_aux = np.asarray(jax.jit(aux_hand_apply_v2)(cp["aux_hand"], x_np))
        h_t, x_t, sp_t = (torch.from_numpy(z).cuda() for z in (h_np, x_np, env.priv_feat))
        with torch.no_grad():
            t_v = critic(h_t, x_t, sp_t, compute_dtype=torch.float16).cpu().numpy()
            t_v_fast = critic(h_t, x_t, sp_t, compute_dtype=torch.float16, jax_exact=False).cpu().numpy()
            t_aux = critic.aux_hand_apply(x_t).cpu().numpy()
        d_v = float(np.max(np.abs(t_v - j_v)))
        d_v_fast = float(np.max(np.abs(t_v_fast - j_v)))
        d_aux = float(np.max(np.abs(t_aux - j_aux)))
        self.assertEqual(t_aux.shape, (B, 102))
        self.assertLess(d_v, FWD_TOL)
        self.assertLess(d_aux, FWD_TOL)

        # ---- GRP grp_value on random + real kyoku-start contexts ----
        lk = mahjax_single_lockstep()
        n_rand = 512
        ctx_r = np.zeros((n_rand, 12), np.float32)
        ctx_r[:, 0:4] = rng.integers(-60, 700, size=(n_rand, 4))
        ctx_r[:, 4] = rng.integers(0, 12, size=n_rand)
        ctx_r[:, 5] = rng.integers(0, 8, size=n_rand)
        ctx_r[:, 6] = rng.integers(0, 5, size=n_rand)
        ctx_r[:, 7] = rng.integers(0, 4, size=n_rand)
        ctx_r[:, 8:12] = np.stack([rng.permutation(4) for _ in range(n_rand)])
        ctx_all = np.concatenate([ctx_r, lk["init_ctx_haku"]], axis=0)
        grp_v = jax.jit(jax.vmap(grp_value, in_axes=(None, 0)))
        d_grp = {}
        for name, params, mod in (("grp", gp, grp), ("grp_target", gtp, grp_t)):
            with jax.default_device(JCPU):
                j_val = np.asarray(grp_v(params, ctx_all))
            with torch.no_grad():
                t_val = mod.grp_value(torch.from_numpy(ctx_all).cuda()).cpu().numpy()
            d_grp[name] = float(np.max(np.abs(t_val - j_val)))
            self.assertLess(d_grp[name], FWD_TOL, name)

        # ---- phi_after on real terminal single-mode states (Mahjax lockstep rollouts) ----
        self.assertTrue(lk["all_terminated"])
        mj_fin = lk["final_mj_state"]

        def _parts(st):
            wc = mj_logic._will_dealer_continue(st)
            return ctx_of(mj_logic._carry_over(st, wc)), mj_logic._final_score(st), mj_logic._is_game_end(st, wc)

        with jax.default_device(JCPU):
            j_next, j_final, j_end = (np.asarray(z) for z in jax.jit(jax.vmap(_parts))(mj_fin))
            phi_v = jax.jit(jax.vmap(phi_after, in_axes=(None, 0)))
            j_phi = {n: np.asarray(phi_v(p, mj_fin)) for n, p in (("grp", gp), ("grp_target", gtp))}

        cpu_env = HakuCpuVecEnv(lk["B"], skip_forced=False, auto_reset=False, rule_config=lk["cfg"])
        cpu_env.states[:] = lk["final_cpu_states"]
        gpu_env = HakuTorchVecEnv(lk["B"], obs_dtype="fp32", skip_forced=False, auto_reset=False, rule_config=lk["cfg"])
        gpu_env.upload_cpu_states(cpu_env.states)
        c_next, c_final, c_end = cpu_env.extract_phi_inputs()
        g_next, g_final, g_end = gpu_env.extract_phi_inputs()
        self.assertTrue(np.array_equal(c_next, g_next.cpu().numpy()))
        self.assertTrue(np.array_equal(c_final, g_final.cpu().numpy()))
        self.assertTrue(np.array_equal(c_end, g_end.cpu().numpy()))
        self.assertTrue(np.array_equal(c_next, j_next.astype(np.float32)), "next_ctx != ctx_of(_carry_over)")
        self.assertTrue(np.array_equal(c_final, j_final.astype(np.float32)), "final_score != _final_score")
        self.assertTrue(np.array_equal(c_end, j_end.astype(bool)), "game_end != _is_game_end")
        n_end = int(c_end.sum())
        self.assertGreater(n_end, 0)
        self.assertLess(n_end, lk["B"])
        d_phi = {}
        for name, mod in (("grp", grp), ("grp_target", grp_t)):
            with torch.no_grad():
                t_phi = mod.phi_after(g_next, g_final, g_end).cpu().numpy()
            d_phi[name] = float(np.max(np.abs(t_phi - j_phi[name])))
            self.assertLess(d_phi[name], FWD_TOL, name)

        print(f"\n[test_2] round-trip bit-exact leaves: critic={n_c} (incl. aux_hand), grp={n_g}, grp_target={n_gt}")
        print(f"[test_2] tile_critic max|dV|={d_v:.3e} (jax_exact fp16) / {d_v_fast:.3e} (native fp16 GEMM, info), "
              f"aux_hand max|d|={d_aux:.3e}  [B={B}, |V| max={float(np.max(np.abs(j_v))):.3f}]")
        print(f"[test_2] grp_value max|d|: grp={d_grp['grp']:.3e} grp_target={d_grp['grp_target']:.3e} "
              f"[{len(ctx_all)} ctx]; phi_after max|d|: grp={d_phi['grp']:.3e} grp_target={d_phi['grp_target']:.3e} "
              f"[{lk['B']} terminal states, game_end={n_end}]; phi inputs exact == Mahjax")

    # ------------------------------------------------------------------------------------------------------------
    def test_3a_reset_with_context_mahjax_parity(self):
        lk = mahjax_single_lockstep()
        self.assertTrue(np.array_equal(lk["init_ctx_haku"], lk["init_ctx_mj"]), "extract_context != Mahjax ctx_of")
        self.assertTrue(np.array_equal(lk["init_ctx_haku"], lk["init_ctx_expected"]))
        self.assertTrue(lk["init_riichi_mask_equal"])
        self.assertGreater(lk["n_riichi_keys"], 0)
        self.assertGreater(lk["riichi_gated"], 0, "RIICHI affordability gating path not exercised")
        self.assertEqual(lk["mismatches"], [], f"first mismatches: {lk['mismatches'][:5]}")
        self.assertTrue(lk["all_terminated"])
        rounds = set(lk["init_ctx_haku"][:, 4].astype(int).tolist())
        self.assertEqual(rounds, set(range(12)))
        print(f"\n[test_3a] Mahjax init_single_ctx parity: B={lk['B']} contexts (rounds {sorted(rounds)}, honba 0..4, "
              f"kyotaku 0..3), riichi-gated dealers={lk['riichi_gated']}, lockstep steps={lk['steps']} "
              f"(RON={lk['ron']} TSUMO={lk['tsumo']} RIICHI={lk['riichi']} KYUUSHU={lk['kyuushu']}), max|d_obs|={lk['max_obs_diff']:.1e}, "
              f"mismatches=0")

    def test_3b_cpu_gpu_bit_identical_and_masked_reset(self):
        B = 256
        rng = np.random.default_rng(SEED + 3)
        cfg = make_rule_config(round_mode="single", round_end="auto")
        cpu = HakuCpuVecEnv(B, skip_forced=False, auto_reset=False, rule_config=cfg)
        gpu = HakuTorchVecEnv(B, obs_dtype="fp32", skip_forced=False, auto_reset=False, rule_config=cfg)
        n_raw_diff = [0]

        def assert_cpu_gpu_equal(tag):
            torch.cuda.synchronize()
            g_states = gpu.states.cpu().numpy()
            bad = np.flatnonzero((live_state_bytes(cpu.states) != live_state_bytes(g_states)).any(axis=0))
            self.assertEqual(bad.tolist(), [], f"{tag}: CPU vs GPU live TableState bytes differ at offsets {bad[:16]}")
            n_raw_diff[0] = max(n_raw_diff[0], int((cpu.states != g_states).any(axis=0).sum()))
            self.assertTrue(np.array_equal(cpu.extract_context(), gpu.extract_context().cpu().numpy()), tag)
            co, go = cpu.observe(), gpu.observe()
            for k in ("tile_feat", "glob_feat", "tok_feat", "priv_feat", "tok_tile_id", "tok_valid"):
                self.assertTrue(np.array_equal(co[k], go[k].cpu().numpy()), f"{tag}: {k}")
            self.assertTrue(np.array_equal(co["legal_mask"], go["legal_mask"].cpu().numpy().astype(np.uint8)), tag)

        # full reset (uint64 seeds incl. >= 2^63)
        seeds = rng.integers(0, 2**64 - 1, size=B, dtype=np.uint64)
        seeds[:8] |= np.uint64(1 << 63)
        scores, rnd, honba, kyo = sample_contexts(rng, B)
        cpu.reset_with_context(seeds, scores, rnd, honba, kyo)
        gpu.reset_with_context(seeds, scores, rnd, honba, kyo)
        assert_cpu_gpu_equal("full reset")
        torch.cuda.synchronize()
        self.assertTrue(np.array_equal(cpu.states, gpu.states.cpu().numpy()), "fresh reset: all bytes incl. padding")
        dealers = cpu.extract_context()[:, 7].astype(np.int64)
        self.assertTrue(np.array_equal(cpu.extract_context(), expected_ctx_np(dealers, scores, rnd, honba, kyo)))
        self.assertTrue(np.all(cpu.legal_mask[scores[np.arange(B), 0] < 10, Action.RIICHI] == 0))
        self.assertEqual(len(set(dealers.tolist())), 4)
        # glob_feat carries the round one-hot / honba / kyotaku of the injected context
        self.assertTrue(np.all(cpu.glob_feat[np.arange(B), 4 + rnd] == 1.0))

        # skip_forced=True is a no-op at the dealer's first decision (never forced) -> identical tables
        cpu_sf = HakuCpuVecEnv(B, skip_forced=True, auto_reset=False, rule_config=cfg)
        cpu_sf.reset_with_context(seeds, scores, rnd, honba, kyo)
        self.assertTrue(np.array_equal(cpu_sf.states, cpu.states))

        # advance both a few steps with identical actions -> diverse mid-kyoku states
        for _ in range(int(rng.integers(12, 25))):
            acts = choose_actions(cpu.legal_mask, rng)
            cpu.step(acts)
            gpu.step(torch.from_numpy(acts).cuda())
        assert_cpu_gpu_equal("after steps")
        snap = cpu.states.copy()
        snap_ctx = cpu.extract_context()

        # masked partial reset (torch-tensor inputs on the GPU side, numpy on the CPU side)
        mask = rng.random(B) < 0.5
        seeds2 = rng.integers(0, 2**63, size=B, dtype=np.uint64)
        scores2, rnd2, honba2, kyo2 = sample_contexts(rng, B)
        rnd2 = rnd2[::-1].copy()
        cpu.reset_with_context(seeds2, scores2, rnd2, honba2, kyo2, mask=mask)
        gpu.reset_with_context(
            torch.from_numpy(seeds2.view(np.int64)).cuda(), torch.from_numpy(scores2).cuda(),
            torch.from_numpy(rnd2).cuda(), torch.from_numpy(honba2).cuda(), torch.from_numpy(kyo2).cuda(),
            mask=torch.from_numpy(mask).cuda())
        assert_cpu_gpu_equal("masked reset")
        self.assertTrue(np.array_equal(cpu.states[~mask], snap[~mask]), "unmasked envs were modified")
        self.assertTrue(np.array_equal(cpu.extract_context()[~mask], snap_ctx[~mask]))
        fresh = HakuCpuVecEnv(B, skip_forced=False, auto_reset=False, rule_config=cfg)
        fresh.reset_with_context(seeds2, scores2, rnd2, honba2, kyo2)
        self.assertTrue(np.array_equal(live_state_bytes(cpu.states[mask]), live_state_bytes(fresh.states[mask])),
                        "masked envs != fresh reset")
        fo = fresh.observe()
        for k_ in ("tile_feat", "glob_feat", "tok_feat", "tok_tile_id", "tok_valid", "priv_feat", "legal_mask"):
            self.assertTrue(np.array_equal(cpu.observe()[k_][mask], fo[k_][mask]), k_)
        d2 = fresh.extract_context()[:, 7].astype(np.int64)
        self.assertTrue(np.array_equal(cpu.extract_context()[mask],
                                       expected_ctx_np(d2, scores2, rnd2, honba2, kyo2)[mask]))

        with self.assertRaises(ValueError):
            HakuCpuVecEnv(4, round_mode="half").reset_with_context(None, scores[:4], 0, 0, 0)
        print(f"\n[test_3b] CPU == CUDA: fresh reset_with_context all {cpu.state_bytes} B x {B} bit-identical; after "
              f"steps / masked reset all live bytes identical (raw differing byte offsets={n_raw_diff[0]}); "
              f"masked reset {int(mask.sum())}/{B} == fresh reset, {int((~mask).sum())} unmasked untouched byte-for-byte")


if __name__ == "__main__":
    unittest.main(verbosity=2)
