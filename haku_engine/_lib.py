"""Low-level ctypes C ABI loader for libhaku_engine.so."""
from __future__ import annotations

import ctypes
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT_DIR / "build"
SO_PATH = BUILD_DIR / "libhaku_engine.so"
LUTS_PATH = BUILD_DIR / "haku_luts.bin"
CUBIN_PATH = BUILD_DIR / "haku_kernels.cubin"

GUARD_MODE_MAP = {
    "off": 0,
    "advance_or_tenpai": 1,
    "strict_advance": 2,
    "advance_normal_or_yakuhai": 3,
}
ROUND_MODE_MAP = {
    "single": 0,
    "east": 1,
    "half": 2,
}


class CRuleConfig(ctypes.Structure):
    _fields_ = [
        ("order_points", ctypes.c_int32 * 4),
        ("round_mode", ctypes.c_uint8),
        ("round_end", ctypes.c_uint8),
        ("use_red_fives", ctypes.c_uint8),
        ("allow_double_ron", ctypes.c_uint8),
        ("enable_special_abortive_draw", ctypes.c_uint8),
        ("enable_pao", ctypes.c_uint8),
        ("enable_ippatsu", ctypes.c_uint8),
        ("enable_kan_dora", ctypes.c_uint8),
        ("enable_ura_dora", ctypes.c_uint8),
        ("enable_nagashi_mangan", ctypes.c_uint8),
        ("auto_reset_on_terminate", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 5),
    ]


_LIB = None
_STATE_SIZE = 0


def get_lib() -> ctypes.CDLL:
    global _LIB, _STATE_SIZE
    if _LIB is not None:
        return _LIB
    if not SO_PATH.exists():
        raise FileNotFoundError(f"libhaku_engine.so not built yet at {SO_PATH}; run scripts/build.py")

    lib = ctypes.CDLL(str(SO_PATH), mode=ctypes.RTLD_GLOBAL)

    lib.haku_sizeof_table_state.argtypes = []
    lib.haku_sizeof_table_state.restype = ctypes.c_size_t
    lib.haku_sizeof_rule_config.argtypes = []
    lib.haku_sizeof_rule_config.restype = ctypes.c_size_t
    lib.haku_default_rule_config.argtypes = [ctypes.POINTER(CRuleConfig), ctypes.c_int, ctypes.c_int]
    lib.haku_default_rule_config.restype = None

    lib.haku_init_assets.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.haku_init_assets.restype = ctypes.c_int

    vp = ctypes.c_void_p
    ci = ctypes.c_int

    lib.haku_cpu_reset.argtypes = [ci, ctypes.POINTER(CRuleConfig), vp, vp]
    lib.haku_cpu_reset.restype = None
    lib.haku_cpu_reset_from_decks.argtypes = [ci, ctypes.POINTER(CRuleConfig), vp, vp, vp]
    lib.haku_cpu_reset_from_decks.restype = None
    lib.haku_cpu_inject_next_decks.argtypes = [ci, vp, vp]
    lib.haku_cpu_inject_next_decks.restype = None
    lib.haku_cpu_step.argtypes = [ci, ctypes.POINTER(CRuleConfig), ci, ci, vp, vp, vp, vp, vp, vp]
    lib.haku_cpu_step.restype = None
    lib.haku_cpu_observe_v7.argtypes = [ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.haku_cpu_observe_v7.restype = None

    lib.haku_gpu_reset.argtypes = [ci, ctypes.POINTER(CRuleConfig), vp, vp, vp]
    lib.haku_gpu_reset.restype = ci
    lib.haku_gpu_observe_v7.argtypes = [ci, ci, ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.haku_gpu_observe_v7.restype = ci
    lib.haku_gpu_step_only.argtypes = [ci, ctypes.POINTER(CRuleConfig), ci, ci, vp, vp, vp, vp, vp, vp, vp]
    lib.haku_gpu_step_only.restype = ci
    lib.haku_gpu_step_and_observe_v7.argtypes = [
        ci, ci, ctypes.POINTER(CRuleConfig), ci, ci, ci,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.haku_gpu_step_and_observe_v7.restype = ci
    lib.haku_gpu_parallel_rollout.argtypes = [
        ci, ci, ci, ci, ctypes.POINTER(CRuleConfig), vp, vp, vp, vp, vp,
    ]
    lib.haku_gpu_parallel_rollout.restype = ci

    # Single-round context injection / extraction (Phase 1A trainer bridge)
    lib.haku_cpu_reset_with_context.argtypes = [ci, ctypes.POINTER(CRuleConfig), ci, vp, vp, vp, vp, vp, vp, vp]
    lib.haku_cpu_reset_with_context.restype = None
    lib.haku_cpu_reset_from_decks_with_context.argtypes = [
        ci, ctypes.POINTER(CRuleConfig), ci, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.haku_cpu_reset_from_decks_with_context.restype = None
    lib.haku_cpu_extract_context.argtypes = [ci, vp, vp]
    lib.haku_cpu_extract_context.restype = None
    lib.haku_cpu_extract_phi_inputs.argtypes = [ci, vp, vp, vp, vp]
    lib.haku_cpu_extract_phi_inputs.restype = None
    lib.haku_gpu_reset_with_context.argtypes = [ci, ctypes.POINTER(CRuleConfig), ci, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.haku_gpu_reset_with_context.restype = ci
    lib.haku_gpu_extract_context.argtypes = [ci, vp, vp, vp]
    lib.haku_gpu_extract_context.restype = ci
    lib.haku_gpu_extract_phi_inputs.argtypes = [ci, vp, vp, vp, vp, vp]
    lib.haku_gpu_extract_phi_inputs.restype = ci

    # HakuSolver v8: Exact Math DP + Shared-World CRN Rollouts + Consistent World Particle Sampler
    lib.haku_cpu_exact_math_from_obs_v7.argtypes = [ci, vp, vp, vp, vp, vp]
    lib.haku_cpu_exact_math_from_obs_v7.restype = None
    lib.haku_gpu_exact_math_from_obs_v7.argtypes = [ci, ci, vp, vp, vp, vp, vp, vp]
    lib.haku_gpu_exact_math_from_obs_v7.restype = ci
    lib.haku_gpu_crn_rollout.argtypes = [
        ci, ci, ci, ci, ci, ctypes.POINTER(CRuleConfig),
        vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.haku_gpu_crn_rollout.restype = ci
    lib.haku_cpu_sample_consistent_worlds.argtypes = [
        vp, vp, ci, ctypes.c_uint64, ctypes.POINTER(CRuleConfig), vp,
    ]
    lib.haku_cpu_sample_consistent_worlds.restype = None
    lib.haku_cpu_crn_evaluate_candidates.argtypes = [
        ci, ci, vp, ci, ci, ctypes.POINTER(CRuleConfig),
        vp, vp, vp, vp, vp,
    ]
    lib.haku_cpu_crn_evaluate_candidates.restype = None
    lib.haku_cpu_reconstruct_public_tables.argtypes = [
        ci, ctypes.POINTER(CRuleConfig),
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.haku_cpu_reconstruct_public_tables.restype = None

    assert ctypes.sizeof(CRuleConfig) == lib.haku_sizeof_rule_config(), (
        ctypes.sizeof(CRuleConfig),
        lib.haku_sizeof_rule_config(),
    )

    cubin_arg = str(CUBIN_PATH).encode("utf-8") if CUBIN_PATH.exists() else b""
    rc = lib.haku_init_assets(str(LUTS_PATH).encode("utf-8"), cubin_arg)
    if rc != 0:
        raise RuntimeError(f"haku_init_assets failed with code {rc}")

    _STATE_SIZE = int(lib.haku_sizeof_table_state())
    _LIB = lib
    return lib


def sizeof_table_state() -> int:
    get_lib()
    return _STATE_SIZE


def make_rule_config(
    round_mode: str = "half",
    round_end: str = "auto",
    order_points: tuple[int, int, int, int] = (0, 0, 0, 0),
    use_red_fives: bool = True,
    allow_double_ron: bool = True,
    enable_special_abortive_draw: bool = True,
    enable_pao: bool = True,
    enable_ippatsu: bool = True,
    enable_kan_dora: bool = True,
    enable_ura_dora: bool = True,
    enable_nagashi_mangan: bool = True,
) -> CRuleConfig:
    lib = get_lib()
    cfg = CRuleConfig()
    rm = ROUND_MODE_MAP[round_mode] if isinstance(round_mode, str) else int(round_mode)
    re = 0 if round_end == "auto" else 1
    lib.haku_default_rule_config(ctypes.byref(cfg), rm, re)
    for i in range(4):
        cfg.order_points[i] = int(order_points[i])
    cfg.use_red_fives = int(bool(use_red_fives))
    cfg.allow_double_ron = int(bool(allow_double_ron))
    cfg.enable_special_abortive_draw = int(bool(enable_special_abortive_draw))
    cfg.enable_pao = int(bool(enable_pao))
    cfg.enable_ippatsu = int(bool(enable_ippatsu))
    cfg.enable_kan_dora = int(bool(enable_kan_dora))
    cfg.enable_ura_dora = int(bool(enable_ura_dora))
    cfg.enable_nagashi_mangan = int(bool(enable_nagashi_mangan))
    return cfg
