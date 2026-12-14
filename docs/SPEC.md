# HakuEngine: Next-Gen GPU-Native Mahjong RL Engine Specification (10×+ Throughput)

> **Status**: Active Implementation (`Track A: CUDA C++17 Bitboard Engine + Thin C ABI + PyTorch & JAX FFI`)
> **Origin**: Refined from `next_gen_engine_spec.md` for single consumer GPU (RTX 3080 Ti 12 GB, `sm_86`) and multi-GPU scaling.

---

## 1. Baseline & Bottleneck Analysis (`HakuZero-v7` on Single RTX 3080 Ti)

Measured on `HakuZero-v7` (`v4_actor` / `v6net`, 2.24M params, `d_model=192`, `n_blocks=8`, `obs v7` `(34, 63)` + `(76,)` + `96` river tokens, `B=512`, `T=64`, `32,768` dec/iter):

| Component | Baseline Time (`32,768` dec) | Share | Root Hardware Bottleneck |
|---|---:|---:|---|
| `mahjax env.step` + `obs v7` | `~0.35s` | **27%** | `jax.vmap` evaluates all 10 action branches + 2 wall shuffles per step; 73.1 MB `uint32` shanten LUT thrashes 6 MB L2 cache; O(200×34) history matmuls |
| `collect` NN forwards (`ap + opp + anc`) | `~0.33s` | **26%** | Small-batch XLA kernel launch overhead + 3× padded `[xl, x, xr]` VRAM materialization in every `_tile_conv` |
| `update` PPO backprop (`1 epoch`) | `~0.60s` | **47%** | Activation/grad VRAM traffic across 17 un-fused conv layers |
| **Total** | **`~1.28s`** | **100%** | **`~25,000 dec/s` (`~93,000 dec/s` env-only ceiling)** |

---

## 2. HakuEngine (`Track A`) Architectural Breakthroughs

1. **True Per-Table SIMT Execution (`1 CUDA Thread = 1 Mahjong Table`)**:
   - Eliminates `jax.lax.switch` branch waste: a discard step executes *only* `_discard`; wall shuffling runs *only* on the `<1.5%` of steps that cross a round boundary.
   - `Mask87` (`uint64_t lo + uint32_t hi`) bitboard legal-action representation reduces claim arbitration (`_claims_open_to`), priority resolution, and forced-move detection (`popcount == 1`, `ffs`) to 2–4 register instructions.
2. **18-Bit Packed L2-Resident Shanten LUT (`73.1 MB -> 7.75 MB`, `<2.5 MB` active L2 footprint)**:
   - All 9 marginal columns of Mahjax's `(2,031,250, 9)` shanten table take values in `{0, 1, 2, 3}` (2 bits each = **18 bits/row**).
   - Packing each row into a single `uint32_t` shrinks memory footprint by **9×** and turns 9 global loads into **1 L2-cached `__ldg` load**.
   - Sparse held-tile + cross-suit reuse reduces shanten LUT loads in `obs v7` from `10,746` `uint32` loads/step down to `~158` `uint32` loads/step (**68× reduction**).
3. **O(1) Incremental Bitboard History & Direct `obs v7` GPU Tensor Emission**:
   - `TableState` (~1.6 KB/table) maintains 64-bit bitboards for `genbutsu`, `passed_after_riichi`, discard ordinals, `tedashi`/`tsumogiri` counts, and 16-bit packed public event tokens (`pub_ev_packed[200]`) incrementally on state transition.
   - `haku_observe_v7_kernel` writes `(tile_feat [B,34,63], glob_feat [B,76], tok_feat [B,96,31], tok_tile_id [B,96], tok_valid [B,96], priv_feat [B,244], call_shanten)` directly into FP32 or FP16 GPU tensors—zero intermediate buffers, zero CPU↔GPU copies.
4. **Unified `__host__ __device__` C++17 Core + Dual PyTorch & JAX FFI ABI**:
   - Single C++17 header core compiles identically to **native `sm_86` CUDA cubin** (launched via CUDA Driver API `libcuda.so.1` on any `CUstream`, 100% compatible with CUDA Graphs, PyTorch, and JAX without `libcudart` version conflicts) and **OpenMP multi-core CPU** (`g++ -O3 -march=native -fopenmp`).
   - Exposes a thin C ABI (`libhaku_engine.so`), zero-copy **PyTorch GPU VecEnv** (`haku_engine.torch_env`), and zero-copy **JAX XLA FFI** (`haku_engine.jax_ffi`).
5. **Fused PyTorch `HakuZero-v7` (`v6net` Checkpoint-Compatible) + GPU MCTS/CRN Branching**:
   - Native FP16 Tensor-Core `conv1d` formulation avoids `[B, 34, 3*D]` concat materialization and pairs with `torch.compile` / CUDA Graphs to break the NN wall alongside the simulator wall.
   - Native `clone_states` + `rollout` kernels unlock GPU-resident CRN / MCTS parallel rollouts in microseconds.

---

## 3. Rule Scope & Mandatory Verification Gate

- **Default Preset (`RuleConfig::mahjax_red_4p`)**: 100% bit-exact parity with `Mahjax 0.3.3 (red_4p)` + `fast_observe_v7` + `fast_observe_river_tokens` + `fast_observe_privileged` + `call_shanten_table`.
- **Extensible Flags (`RuleConfig::libriichi_4p`)**: Configurable toggles for red fives, double/triple ron, special abortive draws (`suufon renda`, `suucha riichi`, `suukaikan`, `kyuushu kyuuhai`), `pao`, `ippatsu`, `kan/ura dora`, `nagashi mangan`, `agariyame`, `tobi`, and custom `order_points` (Tenhou/MJS uma).
- **Verification Gate**: Automated differential fuzzer (`scripts/fuzz_parity_mahjax.py`) verifying **0 state/mask/score/yaku/furiten/kuikae/obs_v7 mismatches** across thousands of full hanchans on both CPU and CUDA GPU.
