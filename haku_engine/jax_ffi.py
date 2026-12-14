"""Zero-copy JAX XLA FFI GPU bindings for HakuEngine (`jax.jit` & `jax.lax.scan` compatible)."""
from __future__ import annotations

import ctypes

import jax
import jax.ffi
import jax.numpy as jnp

from ._lib import GUARD_MODE_MAP, ROUND_MODE_MAP, get_lib, sizeof_table_state

_REGISTERED = False


def ensure_jax_ffi_registered() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    lib = get_lib()
    for sym_name, target_name in (
        ("haku_jax_ffi_reset", "haku_reset"),
        ("haku_jax_ffi_observe_v7", "haku_observe_v7"),
        ("haku_jax_ffi_step_observe_v7", "haku_step_observe_v7"),
    ):
        fn_ptr = ctypes.cast(getattr(lib, sym_name), ctypes.c_void_p).value
        jax.ffi.register_ffi_target(target_name, jax.ffi.pycapsule(fn_ptr), platform="CUDA")
    _REGISTERED = True


def jax_reset(seeds: jax.Array, round_mode: str = "half") -> jax.Array:
    """Initialize B GPU tables from JAX PRNGKeys uint32[B, 2] or integer seeds uint32[B] -> uint8[B, S]."""
    ensure_jax_ffi_registered()
    s = jnp.asarray(seeds, dtype=jnp.uint32)
    if s.ndim == 1:
        s = jnp.stack([s, s ^ jnp.uint32(0x9E3779B9)], axis=-1)
    assert s.ndim == 2 and s.shape[1] == 2, f"Expected seeds shape (B,) or (B, 2), got {s.shape}"
    B = s.shape[0]
    S = sizeof_table_state()
    rm = ROUND_MODE_MAP[round_mode] if isinstance(round_mode, str) else int(round_mode)
    call = jax.ffi.ffi_call(
        "haku_reset",
        jax.ShapeDtypeStruct((B, S), jnp.uint8),
    )
    return call(s, round_mode=rm)


def jax_observe_v7(states: jax.Array, guard_mode: str = "off"):
    """Compute obs_v7 + river_tokens + priv_feat + legal_mask on GPU from states uint8[B, S]."""
    ensure_jax_ffi_registered()
    B = states.shape[0]
    gm = GUARD_MODE_MAP[guard_mode] if isinstance(guard_mode, str) else int(guard_mode)
    out_types = (
        jax.ShapeDtypeStruct((B, 34, 63), jnp.float32),
        jax.ShapeDtypeStruct((B, 76), jnp.float32),
        jax.ShapeDtypeStruct((B, 96, 31), jnp.float32),
        jax.ShapeDtypeStruct((B, 96), jnp.int32),
        jax.ShapeDtypeStruct((B, 96), jnp.float32),
        jax.ShapeDtypeStruct((B, 244), jnp.float32),
        jax.ShapeDtypeStruct((B, 87), jnp.uint8),
        jax.ShapeDtypeStruct((B,), jnp.int8),
        jax.ShapeDtypeStruct((B,), jnp.uint8),
    )
    return jax.ffi.ffi_call("haku_observe_v7", out_types)(states, guard_mode=gm)


def jax_step_observe_v7(
    states: jax.Array,
    actions: jax.Array,
    round_mode: str = "half",
    skip_forced: bool = True,
    auto_reset_after: bool = True,
    guard_mode: str = "off",
):
    """Fused in-place step + optional auto-reset + obs_v7 inside XLA (`input_output_aliases={0: 0}`)."""
    ensure_jax_ffi_registered()
    actions = jnp.asarray(actions, dtype=jnp.int32)
    B, S = states.shape
    rm = ROUND_MODE_MAP[round_mode] if isinstance(round_mode, str) else int(round_mode)
    gm = GUARD_MODE_MAP[guard_mode] if isinstance(guard_mode, str) else int(guard_mode)
    out_types = (
        jax.ShapeDtypeStruct((B, S), jnp.uint8),
        jax.ShapeDtypeStruct((B, 4), jnp.float32),
        jax.ShapeDtypeStruct((B,), jnp.uint8),
        jax.ShapeDtypeStruct((B, 34, 63), jnp.float32),
        jax.ShapeDtypeStruct((B, 76), jnp.float32),
        jax.ShapeDtypeStruct((B, 96, 31), jnp.float32),
        jax.ShapeDtypeStruct((B, 96), jnp.int32),
        jax.ShapeDtypeStruct((B, 96), jnp.float32),
        jax.ShapeDtypeStruct((B, 244), jnp.float32),
        jax.ShapeDtypeStruct((B, 87), jnp.uint8),
        jax.ShapeDtypeStruct((B,), jnp.int8),
    )
    call = jax.ffi.ffi_call("haku_step_observe_v7", out_types, input_output_aliases={0: 0})
    return call(
        states,
        actions,
        round_mode=rm,
        skip_forced=int(bool(skip_forced)),
        auto_reset_after=int(bool(auto_reset_after)),
        guard_mode=gm,
    )
