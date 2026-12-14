"""Zero-copy PyTorch CUDA GPU VecEnv and OpenMP CPU VecEnv for HakuEngine."""
from __future__ import annotations

import ctypes
from typing import Optional

import numpy as np

from ._lib import GUARD_MODE_MAP, CRuleConfig, get_lib, make_rule_config, sizeof_table_state

CTX_DIM = 12  # [score x4 (abs), round, honba, kyotaku, dealer, init_wind x4 (abs)] == phase2_ab_trainer.ctx_of


def _np_ctx_args(num_envs: int, scores_rel, round_idx, honba, kyotaku, mask):
    """Normalise single-round context args to contiguous host arrays (scalars broadcast to [B])."""
    B = int(num_envs)
    sc = np.ascontiguousarray(np.broadcast_to(np.asarray(scores_rel, dtype=np.int32), (B, 4)))
    rnd = np.ascontiguousarray(np.broadcast_to(np.asarray(round_idx, dtype=np.int32), (B,)))
    hb = np.ascontiguousarray(np.broadcast_to(np.asarray(honba, dtype=np.int32), (B,)))
    ky = np.ascontiguousarray(np.broadcast_to(np.asarray(kyotaku, dtype=np.int32), (B,)))
    mk = None
    if mask is not None:
        mk = np.ascontiguousarray(np.asarray(mask).astype(np.uint8).reshape(-1))
        if mk.shape != (B,):
            raise ValueError(f"mask must have shape ({B},), got {np.asarray(mask).shape}")
    return sc, rnd, hb, ky, mk


def _require_single_mode(cfg: CRuleConfig) -> None:
    if int(cfg.round_mode) != 0:
        raise ValueError(
            "reset_with_context reproduces Mahjax `init_single_with_context` and requires round_mode='single' "
            f"(got round_mode={int(cfg.round_mode)})"
        )


class HakuCpuVecEnv:
    """OpenMP multi-core CPU VecEnv (exact bit-for-bit twin of the CUDA GPU kernel)."""

    def __init__(
        self,
        num_envs: int,
        round_mode: str = "half",
        round_end: str = "auto",
        skip_forced: bool = False,
        auto_reset: bool = False,
        guard_mode: str = "off",
        with_river_tokens: bool = True,
        with_privileged: bool = True,
        rule_config: Optional[CRuleConfig] = None,
    ):
        self.lib = get_lib()
        self.num_envs = int(num_envs)
        self.state_bytes = sizeof_table_state()
        self.cfg = rule_config if rule_config is not None else make_rule_config(round_mode=round_mode, round_end=round_end)
        self.skip_forced = int(bool(skip_forced))
        self.auto_reset = int(bool(auto_reset))
        self.guard_id = GUARD_MODE_MAP[guard_mode] if isinstance(guard_mode, str) else int(guard_mode)
        self.with_river_tokens = bool(with_river_tokens)
        self.with_privileged = bool(with_privileged)

        self.states = np.zeros((self.num_envs, self.state_bytes), dtype=np.uint8)
        self.tile_feat = np.zeros((self.num_envs, 34, 63), dtype=np.float32)
        self.glob_feat = np.zeros((self.num_envs, 76), dtype=np.float32)
        self.tok_feat = np.zeros((self.num_envs, 96, 31), dtype=np.float32) if self.with_river_tokens else None
        self.tok_tile_id = np.full((self.num_envs, 96), -1, dtype=np.int32) if self.with_river_tokens else None
        self.tok_valid = np.zeros((self.num_envs, 96), dtype=np.float32) if self.with_river_tokens else None
        self.priv_feat = np.zeros((self.num_envs, 244), dtype=np.float32) if self.with_privileged else None
        self.legal_mask = np.zeros((self.num_envs, 87), dtype=np.uint8)
        self.cur_player = np.zeros((self.num_envs,), dtype=np.int8)
        self.terminated = np.zeros((self.num_envs,), dtype=np.uint8)
        self.rewards = np.zeros((self.num_envs, 4), dtype=np.float32)
        self.done = np.zeros((self.num_envs,), dtype=np.uint8)

    def reset(self, seeds: Optional[np.ndarray] = None):
        sd_ptr = None
        if seeds is not None:
            seeds_u64 = np.ascontiguousarray(seeds, dtype=np.uint64)
            assert seeds_u64.shape == (self.num_envs,)
            sd_ptr = seeds_u64.ctypes.data
        self.lib.haku_cpu_reset(self.num_envs, ctypes.byref(self.cfg), self.states.ctypes.data, sd_ptr)
        return self.observe()

    def reset_from_decks(self, dealers: np.ndarray, decks136: np.ndarray):
        d_i8 = np.ascontiguousarray(dealers, dtype=np.int8)
        dk_i8 = np.ascontiguousarray(decks136, dtype=np.int8)
        assert d_i8.shape == (self.num_envs,) and dk_i8.shape == (self.num_envs, 136)
        self.lib.haku_cpu_reset_from_decks(
            self.num_envs, ctypes.byref(self.cfg), self.states.ctypes.data, d_i8.ctypes.data, dk_i8.ctypes.data
        )
        return self.observe()

    def inject_next_decks(self, decks136: np.ndarray) -> None:
        dk_i8 = np.ascontiguousarray(decks136, dtype=np.int8)
        assert dk_i8.shape == (self.num_envs, 136)
        self.lib.haku_cpu_inject_next_decks(self.num_envs, self.states.ctypes.data, dk_i8.ctypes.data)

    def reset_with_context(
        self,
        seeds,
        scores_rel,
        round_idx,
        honba,
        kyotaku,
        mask=None,
        skip_forced: Optional[bool] = None,
    ):
        """Single-round context reset == colab_mahjax_v1 `init_single_ctx` (Mahjax `init_single_with_context`).

        seeds [B] uint64 (None -> default per-env seeds), scores_rel [B, 4] int (100-pt units, index 0 = dealer),
        round_idx / honba / kyotaku [B] int (scalars broadcast), mask [B] bool/uint8 (None -> all envs).
        Envs with mask == 0 are left untouched. Returns the refreshed observation dict.
        """
        _require_single_mode(self.cfg)
        sd_ptr = None
        if seeds is not None:
            seeds_u64 = np.ascontiguousarray(np.asarray(seeds).astype(np.uint64).reshape(-1))
            assert seeds_u64.shape == (self.num_envs,), seeds_u64.shape
            sd_ptr = seeds_u64.ctypes.data
        sc, rnd, hb, ky, mk = _np_ctx_args(self.num_envs, scores_rel, round_idx, honba, kyotaku, mask)
        sf = self.skip_forced if skip_forced is None else int(bool(skip_forced))
        self.lib.haku_cpu_reset_with_context(
            self.num_envs, ctypes.byref(self.cfg), sf, self.states.ctypes.data, sd_ptr,
            sc.ctypes.data, rnd.ctypes.data, hb.ctypes.data, ky.ctypes.data,
            mk.ctypes.data if mk is not None else None,
        )
        return self.observe()

    def reset_from_decks_with_context(
        self,
        dealers,
        decks136,
        scores_rel,
        round_idx,
        honba,
        kyotaku,
        mask=None,
        skip_forced: Optional[bool] = None,
    ):
        """Deterministic-deck twin of `reset_with_context` (dealer + 136-tile wall given; for Mahjax parity)."""
        _require_single_mode(self.cfg)
        d_i8 = np.ascontiguousarray(dealers, dtype=np.int8)
        dk_i8 = np.ascontiguousarray(decks136, dtype=np.int8)
        assert d_i8.shape == (self.num_envs,) and dk_i8.shape == (self.num_envs, 136)
        sc, rnd, hb, ky, mk = _np_ctx_args(self.num_envs, scores_rel, round_idx, honba, kyotaku, mask)
        sf = self.skip_forced if skip_forced is None else int(bool(skip_forced))
        self.lib.haku_cpu_reset_from_decks_with_context(
            self.num_envs, ctypes.byref(self.cfg), sf, self.states.ctypes.data,
            d_i8.ctypes.data, dk_i8.ctypes.data,
            sc.ctypes.data, rnd.ctypes.data, hb.ctypes.data, ky.ctypes.data,
            mk.ctypes.data if mk is not None else None,
        )
        return self.observe()

    def extract_context(self) -> np.ndarray:
        """[B, 12] float32 == phase2_ab_trainer.ctx_of(state) for every env."""
        out = np.empty((self.num_envs, CTX_DIM), dtype=np.float32)
        self.lib.haku_cpu_extract_context(self.num_envs, self.states.ctypes.data, out.ctypes.data)
        return out

    def extract_phi_inputs(self):
        """Inputs of phase2_ab_trainer.phi_after for envs whose single-mode kyoku just ended.

        Returns (next_ctx [B, 12] f32 = ctx_of(_carry_over(st, wc)), final_score [B, 4] f32 = _final_score(st),
        game_end [B] bool = _is_game_end(st, wc)). Feed to `HakuGRPTorch.phi_after`.
        """
        B = self.num_envs
        next_ctx = np.empty((B, CTX_DIM), dtype=np.float32)
        final_score = np.empty((B, 4), dtype=np.float32)
        game_end = np.empty((B,), dtype=np.uint8)
        self.lib.haku_cpu_extract_phi_inputs(
            B, self.states.ctypes.data, next_ctx.ctypes.data, final_score.ctypes.data, game_end.ctypes.data
        )
        return next_ctx, final_score, game_end.astype(bool)

    def observe(self, want_cs: bool = False):
        cs_cur = np.zeros((self.num_envs,), dtype=np.int32) if want_cs else None
        cs_aft = np.zeros((self.num_envs, 5), dtype=np.int32) if want_cs else None
        cs_leg = np.zeros((self.num_envs, 5), dtype=np.uint8) if want_cs else None
        self.lib.haku_cpu_observe_v7(
            self.num_envs,
            self.guard_id,
            self.states.ctypes.data,
            self.tile_feat.ctypes.data,
            self.glob_feat.ctypes.data,
            self.tok_feat.ctypes.data if self.tok_feat is not None else None,
            self.tok_tile_id.ctypes.data if self.tok_tile_id is not None else None,
            self.tok_valid.ctypes.data if self.tok_valid is not None else None,
            self.priv_feat.ctypes.data if self.priv_feat is not None else None,
            self.legal_mask.ctypes.data,
            self.cur_player.ctypes.data,
            self.terminated.ctypes.data,
            cs_cur.ctypes.data if cs_cur is not None else None,
            cs_aft.ctypes.data if cs_aft is not None else None,
            cs_leg.ctypes.data if cs_leg is not None else None,
        )
        if want_cs:
            return self.obs_dict(), (cs_cur, cs_aft, cs_leg.astype(bool))
        return self.obs_dict()

    def step(self, actions: np.ndarray, observe: bool = True):
        act_i32 = np.ascontiguousarray(actions, dtype=np.int32)
        assert act_i32.shape == (self.num_envs,)
        self.lib.haku_cpu_step(
            self.num_envs,
            ctypes.byref(self.cfg),
            self.skip_forced,
            self.auto_reset,
            self.states.ctypes.data,
            act_i32.ctypes.data,
            self.rewards.ctypes.data,
            self.done.ctypes.data,
            None if observe else self.legal_mask.ctypes.data,
            None if observe else self.cur_player.ctypes.data,
        )
        if observe:
            self.observe()
        return self.obs_dict(), self.rewards, self.done

    def obs_dict(self) -> dict:
        return {
            "tile_feat": self.tile_feat,
            "glob_feat": self.glob_feat,
            "tok_feat": self.tok_feat,
            "tok_tile_id": self.tok_tile_id,
            "tok_valid": self.tok_valid,
            "priv_feat": self.priv_feat,
            "legal_mask": self.legal_mask,
            "cur_player": self.cur_player,
            "terminated": self.terminated,
        }


class HakuTorchVecEnv:
    """Zero-copy GPU-resident PyTorch VecEnv (100% CUDAGraph & torch.compile compatible)."""

    def __init__(
        self,
        num_envs: int,
        device: str = "cuda",
        obs_dtype: str = "fp16",
        round_mode: str = "half",
        round_end: str = "auto",
        skip_forced: bool = True,
        auto_reset: bool = True,
        guard_mode: str = "off",
        with_river_tokens: bool = True,
        with_privileged: bool = True,
        rule_config: Optional[CRuleConfig] = None,
    ):
        import torch

        self.torch = torch
        self.lib = get_lib()
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        assert self.device.type == "cuda", "HakuTorchVecEnv requires a CUDA device"
        self.use_fp16 = 1 if obs_dtype in ("fp16", "float16", "f16", torch.float16) else 0
        dt = torch.float16 if self.use_fp16 else torch.float32
        self.dtype = dt

        self.state_bytes = sizeof_table_state()
        self.cfg = rule_config if rule_config is not None else make_rule_config(round_mode=round_mode, round_end=round_end)
        self.skip_forced = int(bool(skip_forced))
        self.auto_reset = int(bool(auto_reset))
        self.guard_id = GUARD_MODE_MAP[guard_mode] if isinstance(guard_mode, str) else int(guard_mode)
        self.with_river_tokens = bool(with_river_tokens)
        self.with_privileged = bool(with_privileged)

        # Static pre-allocated GPU buffers -> zero per-step allocations, CUDAGraph-safe!
        self.states = torch.zeros((self.num_envs, self.state_bytes), dtype=torch.uint8, device=self.device)
        self.tile_feat = torch.zeros((self.num_envs, 34, 63), dtype=dt, device=self.device)
        self.glob_feat = torch.zeros((self.num_envs, 76), dtype=dt, device=self.device)
        self.tok_feat = torch.zeros((self.num_envs, 96, 31), dtype=dt, device=self.device) if self.with_river_tokens else None
        self.tok_tile_id = torch.full((self.num_envs, 96), -1, dtype=torch.int32, device=self.device) if self.with_river_tokens else None
        self.tok_valid = torch.zeros((self.num_envs, 96), dtype=dt, device=self.device) if self.with_river_tokens else None
        self.priv_feat = torch.zeros((self.num_envs, 244), dtype=dt, device=self.device) if self.with_privileged else None
        self.legal_mask = torch.zeros((self.num_envs, 87), dtype=torch.bool, device=self.device)
        self.cur_player = torch.zeros((self.num_envs,), dtype=torch.int8, device=self.device)
        self.terminated = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.rewards = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self.done = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)

    def _stream_ptr(self) -> int:
        return int(self.torch.cuda.current_stream(self.device).cuda_stream)

    def reset(self, seeds=None):
        torch = self.torch
        sd_ptr = None
        if seeds is not None:
            if not isinstance(seeds, torch.Tensor):
                seeds = torch.as_tensor(np.asarray(seeds, dtype=np.int64), device=self.device)
            seeds = seeds.to(device=self.device, dtype=torch.int64).contiguous()
            sd_ptr = seeds.data_ptr()
        rc = self.lib.haku_gpu_reset(
            self.num_envs, ctypes.byref(self.cfg), self.states.data_ptr(), sd_ptr, self._stream_ptr()
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_reset failed: {rc}")
        return self.observe()

    def _dev_i32(self, x, shape):
        torch = self.torch
        t = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x, dtype=np.int32))
        return t.to(device=self.device, dtype=torch.int32).expand(shape).contiguous()

    def reset_with_context(
        self,
        seeds,
        scores_rel,
        round_idx,
        honba,
        kyotaku,
        mask=None,
        skip_forced: Optional[bool] = None,
        observe: bool = True,
    ):
        """GPU single-round context reset == Mahjax `init_single_ctx` (see `HakuCpuVecEnv.reset_with_context`).

        Accepts torch tensors (any device) or numpy arrays / scalars. Envs with mask == 0 are untouched.
        observe=False skips the trailing full-batch obs_v7 emission (returns None); the caller must call `observe()`
        before reading the obs buffers (used by the PPO trainer's per-step masked reset: step_only -> reset -> observe).
        """
        torch = self.torch
        _require_single_mode(self.cfg)
        B = self.num_envs
        sd = None
        if seeds is not None:
            if isinstance(seeds, torch.Tensor):
                sd = seeds.to(device=self.device, dtype=torch.int64).reshape(-1).contiguous()
            else:
                u64 = np.ascontiguousarray(np.asarray(seeds).astype(np.uint64).reshape(-1))
                sd = torch.from_numpy(u64.view(np.int64)).to(self.device)
            assert tuple(sd.shape) == (B,), tuple(sd.shape)
        sc = self._dev_i32(scores_rel, (B, 4))
        rnd = self._dev_i32(round_idx, (B,))
        hb = self._dev_i32(honba, (B,))
        ky = self._dev_i32(kyotaku, (B,))
        mk = None
        if mask is not None:
            m = mask if isinstance(mask, torch.Tensor) else torch.as_tensor(np.asarray(mask).astype(np.uint8))
            mk = m.to(device=self.device).reshape(-1).to(torch.uint8).contiguous()
            assert tuple(mk.shape) == (B,), tuple(mk.shape)
        sf = self.skip_forced if skip_forced is None else int(bool(skip_forced))
        rc = self.lib.haku_gpu_reset_with_context(
            B, ctypes.byref(self.cfg), sf, self.states.data_ptr(),
            sd.data_ptr() if sd is not None else None,
            sc.data_ptr(), rnd.data_ptr(), hb.data_ptr(), ky.data_ptr(),
            mk.data_ptr() if mk is not None else None,
            self._stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_reset_with_context failed: {rc}")
        return self.observe() if observe else None

    def extract_context(self, out=None):
        """[B, 12] float32 CUDA tensor == phase2_ab_trainer.ctx_of(state) (optionally into a preallocated `out`)."""
        torch = self.torch
        if out is None:
            out = torch.empty((self.num_envs, CTX_DIM), dtype=torch.float32, device=self.device)
        assert out.dtype == torch.float32 and out.is_contiguous() and tuple(out.shape) == (self.num_envs, CTX_DIM)
        rc = self.lib.haku_gpu_extract_context(self.num_envs, self.states.data_ptr(), out.data_ptr(), self._stream_ptr())
        if rc != 0:
            raise RuntimeError(f"haku_gpu_extract_context failed: {rc}")
        return out

    def extract_phi_inputs(self):
        """(next_ctx [B, 12] f32, final_score [B, 4] f32, game_end [B] bool) CUDA tensors for `HakuGRPTorch.phi_after`."""
        torch = self.torch
        B = self.num_envs
        next_ctx = torch.empty((B, CTX_DIM), dtype=torch.float32, device=self.device)
        final_score = torch.empty((B, 4), dtype=torch.float32, device=self.device)
        game_end = torch.empty((B,), dtype=torch.bool, device=self.device)
        rc = self.lib.haku_gpu_extract_phi_inputs(
            B, self.states.data_ptr(), next_ctx.data_ptr(), final_score.data_ptr(), game_end.data_ptr(),
            self._stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_extract_phi_inputs failed: {rc}")
        return next_ctx, final_score, game_end

    def upload_cpu_states(self, cpu_states_u8: np.ndarray):
        """Copy deterministic CPU states (e.g., from reset_from_decks) straight to GPU for parity tests."""
        assert cpu_states_u8.shape == (self.num_envs, self.state_bytes)
        self.states.copy_(self.torch.from_numpy(cpu_states_u8))
        return self.observe()

    def observe(self) -> dict:
        rc = self.lib.haku_gpu_observe_v7(
            self.num_envs,
            self.use_fp16,
            self.guard_id,
            self.states.data_ptr(),
            self.tile_feat.data_ptr(),
            self.glob_feat.data_ptr(),
            self.tok_feat.data_ptr() if self.tok_feat is not None else None,
            self.tok_tile_id.data_ptr() if self.tok_tile_id is not None else None,
            self.tok_valid.data_ptr() if self.tok_valid is not None else None,
            self.priv_feat.data_ptr() if self.priv_feat is not None else None,
            self.legal_mask.data_ptr(),
            self.cur_player.data_ptr(),
            self.terminated.data_ptr(),
            self._stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_observe_v7 failed: {rc}")
        return self.obs_dict()

    def step(self, actions):
        """Fused 1-kernel step + optional auto-reset + obs_v7 emission."""
        act = actions if (actions.dtype == self.torch.int32 and actions.is_contiguous()) else actions.to(self.torch.int32).contiguous()
        rc = self.lib.haku_gpu_step_and_observe_v7(
            self.num_envs,
            self.use_fp16,
            ctypes.byref(self.cfg),
            self.skip_forced,
            self.auto_reset,
            self.guard_id,
            self.states.data_ptr(),
            act.data_ptr(),
            self.rewards.data_ptr(),
            self.done.data_ptr(),
            self.tile_feat.data_ptr(),
            self.glob_feat.data_ptr(),
            self.tok_feat.data_ptr() if self.tok_feat is not None else None,
            self.tok_tile_id.data_ptr() if self.tok_tile_id is not None else None,
            self.tok_valid.data_ptr() if self.tok_valid is not None else None,
            self.priv_feat.data_ptr() if self.priv_feat is not None else None,
            self.legal_mask.data_ptr(),
            self.cur_player.data_ptr(),
            self._stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_step_and_observe_v7 failed: {rc}")
        return self.obs_dict(), self.rewards, self.done

    def step_only(self, actions):
        """Step state machine on GPU without computing obs_v7."""
        act = actions if (actions.dtype == self.torch.int32 and actions.is_contiguous()) else actions.to(self.torch.int32).contiguous()
        rc = self.lib.haku_gpu_step_only(
            self.num_envs,
            ctypes.byref(self.cfg),
            self.skip_forced,
            self.auto_reset,
            self.states.data_ptr(),
            act.data_ptr(),
            self.rewards.data_ptr(),
            self.done.data_ptr(),
            self.legal_mask.data_ptr(),
            self.cur_player.data_ptr(),
            self._stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_step_only failed: {rc}")
        return self.rewards, self.done, self.legal_mask, self.cur_player

    def parallel_rollout(
        self,
        branches_per_root: int = 16,
        max_steps: int = 128,
        first_actions=None,
        stop_on_round_end: bool = True,
        root_states=None,
    ):
        """GPU-native MCTS / CRN branching rollouts across num_roots * branches_per_root threads."""
        torch = self.torch
        roots = self.states if root_states is None else root_states
        num_roots = int(roots.shape[0])
        total = num_roots * int(branches_per_root)
        fa_ptr = None
        if first_actions is not None:
            fa = first_actions.to(device=self.device, dtype=torch.int32).contiguous()
            assert fa.numel() == total
            fa_ptr = fa.data_ptr()
        cum_rew = torch.empty((num_roots, branches_per_root, 4), dtype=torch.float32, device=self.device)
        steps = torch.empty((num_roots, branches_per_root), dtype=torch.int32, device=self.device)
        rc = self.lib.haku_gpu_parallel_rollout(
            num_roots,
            int(branches_per_root),
            int(max_steps),
            int(bool(stop_on_round_end)),
            ctypes.byref(self.cfg),
            roots.data_ptr(),
            fa_ptr,
            cum_rew.data_ptr(),
            steps.data_ptr(),
            self._stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_parallel_rollout failed: {rc}")
        return cum_rew, steps

    def exact_math(self, out_tile_math=None, out_glob_math=None):
        """Compute zero-leakage ExactMathFeat ([B, 34, 16] f32, [B, 36] f32) on GPU from current obs_v7 buffers."""
        torch = self.torch
        B = self.num_envs
        if out_tile_math is None:
            out_tile_math = torch.empty((B, 34, 16), dtype=torch.float32, device=self.device)
        if out_glob_math is None:
            out_glob_math = torch.empty((B, 36), dtype=torch.float32, device=self.device)
        rc = self.lib.haku_gpu_exact_math_from_obs_v7(
            B,
            self.use_fp16,
            self.tile_feat.data_ptr(),
            self.glob_feat.data_ptr(),
            self.legal_mask.data_ptr(),
            out_tile_math.data_ptr(),
            out_glob_math.data_ptr(),
            self._stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_exact_math_from_obs_v7 failed: {rc}")
        return out_tile_math, out_glob_math

    def crn_rollout(
        self,
        candidate_actions,
        num_worlds: int = 16,
        max_steps: int = 200,
        stop_on_round_end: bool = True,
        root_states=None,
        want_phi_inputs: bool = True,
    ):
        """True shared-world Counterfactual Regret / CRN GPU rollouts across [R, K, M].

        All K candidate actions `candidate_actions [R, K]` are evaluated on the EXACT SAME M shuffled walls.
        Returns `(cum_rew [R, K, M, 4], steps [R, K, M], phi_tuple)` where `phi_tuple` is
        `(next_ctx [R, K, M, 12], final_score [R, K, M, 4], game_end [R, K, M])` if `want_phi_inputs` else None.
        """
        torch = self.torch
        roots = self.states if root_states is None else root_states
        R = int(roots.shape[0])
        ca = candidate_actions.to(device=self.device, dtype=torch.int32).contiguous()
        assert ca.dim() == 2 and int(ca.shape[0]) == R, (ca.shape, R)
        K = int(ca.shape[1])
        M = int(num_worlds)

        cum_rew = torch.empty((R, K, M, 4), dtype=torch.float32, device=self.device)
        steps = torch.empty((R, K, M), dtype=torch.int32, device=self.device)
        next_ctx = torch.empty((R, K, M, CTX_DIM), dtype=torch.float32, device=self.device) if want_phi_inputs else None
        final_score = torch.empty((R, K, M, 4), dtype=torch.float32, device=self.device) if want_phi_inputs else None
        game_end = torch.empty((R, K, M), dtype=torch.bool, device=self.device) if want_phi_inputs else None

        rc = self.lib.haku_gpu_crn_rollout(
            R,
            K,
            M,
            int(max_steps),
            int(bool(stop_on_round_end)),
            ctypes.byref(self.cfg),
            roots.data_ptr(),
            ca.data_ptr(),
            cum_rew.data_ptr(),
            steps.data_ptr(),
            next_ctx.data_ptr() if next_ctx is not None else None,
            final_score.data_ptr() if final_score is not None else None,
            game_end.data_ptr() if game_end is not None else None,
            self._stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"haku_gpu_crn_rollout failed: {rc}")
        phi = (next_ctx, final_score, game_end) if want_phi_inputs else None
        return cum_rew, steps, phi

    def obs_dict(self) -> dict:
        return {
            "tile_feat": self.tile_feat,
            "glob_feat": self.glob_feat,
            "tok_feat": self.tok_feat,
            "tok_tile_id": self.tok_tile_id,
            "tok_valid": self.tok_valid,
            "priv_feat": self.priv_feat,
            "legal_mask": self.legal_mask,
            "cur_player": self.cur_player,
            "terminated": self.terminated,
        }
