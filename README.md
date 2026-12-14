# HakuEngine (`haku_engine`)

GPU-native C++17 / CUDA (`sm_86`+) Bitboard Riichi Mahjong RL Engine with zero-copy **PyTorch** (`CUDAGraph` / `torch.compile`) and **JAX XLA FFI** (`jax.jit` / `jax.lax.scan`) bindings.

## Key Features

- **100% Bit-Exact `Mahjax 0.3.3 (red_4p)` & `obs v7` Parity**:
  - Verified step-by-step against Mahjax across hundreds of full hanchans (`0` state, legal-mask, yaku, fu, score, furiten, kuikae, `obs v7` `(34, 63)` / `(76,)`, `river_tokens` `(96, 31)`, `privileged` `(244,)`, and `call_shanten` mismatches).
  - Configurable `CRuleConfig` toggles (`round_mode`, `order_points`, `use_red_fives`, `allow_double_ron`, `enable_special_abortive_draw`, `enable_pao`, `enable_ippatsu`, `enable_kan_dora`, `enable_ura_dora`, `enable_nagashi_mangan`).
- **L2-Resident 18-Bit Packed Shanten & Sparse Cross-Suit Ukeire**:
  - Compresses Mahjax's 73.1 MB `shanten_cache` by **9×** into an 8.1 MB `uint32` array (`<2.5 MB` active L2 working set) and cuts `obs v7` LUT loads by **68×–78×**.
- **O(1) Incremental Bitboard History**:
  - Eliminates 200-step `action_history` matrix scans by maintaining 64-bit `genbutsu`, `passed_after_riichi`, discard ordinals, `tedashi`/`tsumogiri` counters, and 16-bit packed public event tokens incrementally on state transition.
- **Unified CPU (OpenMP) + CUDA Driver API + Dual Bindings**:
  - Single header-only `__host__ __device__` core compiles to both OpenMP multi-core CPU and native CUDA SASS `.cubin`.
  - Dynamic `libcuda.so.1` launcher avoids `libcudart` version conflicts between JAX (CUDA 12) and PyTorch (CUDA 13).
- **Checkpoint-Compatible Fused PyTorch `HakuZero-v7` (`SuitConv1D`) & GPU MCTS/CRN Rollouts**:
  - `HakuActorV4Torch.from_jax_pkl(...)` loads existing `actor_params_Bplusplus_v2.pkl` checkpoints directly while eliminating `[B, 34, 3*D]` padded-concat VRAM traffic.
  - `env.parallel_rollout(...)` forks thousands of parallel determinized CRN / MCTS rollouts completely inside the GPU.

## Quick Start

```bash
# 1. Build LUTs, sm_86 CUDA cubin, and libhaku_engine.so
python scripts/build.py

# 2. Run unit, Riichi-heavy parity, JAX FFI, and champion checkpoint tests
XLA_PYTHON_CLIENT_PREALLOCATE=false python tests/test_haku_engine.py

# 3. Run differential parity fuzzer vs Mahjax 0.3.3
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/fuzz_parity_mahjax.py --num-envs 64 --hanchans 256

# 4. Run 10x single-GPU benchmark on RTX 3080 Ti
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/bench_10x.py
```
