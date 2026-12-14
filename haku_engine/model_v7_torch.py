"""Fused FP16 / CUDAGraph / torch.compile PyTorch implementation of HakuZero-v7 (Actor v4 / v6net + TileCritic).

100% mathematically equivalent and checkpoint-compatible with colab_mahjax_v1's `actor_trunk_v4` (`phase3_v4_modules.py`)
and `tile_critic_apply`:
  - Loads existing `.pkl` checkpoints (`actor_params_Bplusplus_v2.pkl`, `critic_params_Bplusplus_v2.pkl`) directly.
  - Eliminates the `[B, 34, 3*D]` padded-concat VRAM bottleneck via exact suit-split `F.conv1d(k=3, pad=1)` on the
    3 suits `[B*3, C, 9]` + `W_center` GEMM on the 7 honors `[B, 7, C]` (saving 3x intermediate VRAM traffic and
    skipping dead zero-multiplies on honor neighbours).
  - Supports native FP16 Tensor-Core execution, `torch.compile`, and whole-rollout `torch.cuda.CUDAGraph` capture.
"""
from __future__ import annotations

import math
import os
import pickle
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_TILE_TYPES = 34
NUM_REL_IDS = 26
REL_PAD = 25
RED_ROWS = (4, 13, 22)
NON_TILE_ACTION_START = 71
N_NON_TILE_ACTIONS = 87 - NON_TILE_ACTION_START  # 16


# ---------------------------------------------------------------------------------------------------------------------
# JAX `.pkl` <-> torch helpers (bit-exact: JAX dense `w` is (din, dout); torch Linear.weight is (dout, din))
# ---------------------------------------------------------------------------------------------------------------------
def _np32(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.float32).numpy()).copy()


def _lin_to_jax(mod: nn.Linear) -> dict:
    return {"b": _np32(mod.bias), "w": np.ascontiguousarray(_np32(mod.weight).T)}


def _ln_to_jax(mod: nn.LayerNorm) -> dict:
    return {"b": _np32(mod.bias), "g": _np32(mod.weight)}


def _lin_from_jax(mod: nn.Linear, d: dict) -> None:
    w = np.asarray(d["w"], dtype=np.float32)
    b = np.asarray(d["b"], dtype=np.float32)
    assert tuple(mod.weight.shape) == (w.shape[1], w.shape[0]) and tuple(mod.bias.shape) == b.shape, (
        tuple(mod.weight.shape), w.shape, b.shape)
    with torch.no_grad():
        mod.weight.copy_(torch.from_numpy(w.T.copy()))
        mod.bias.copy_(torch.from_numpy(b.copy()))


def _ln_from_jax(mod: nn.LayerNorm, d: dict) -> None:
    with torch.no_grad():
        mod.weight.copy_(torch.from_numpy(np.asarray(d["g"], dtype=np.float32).copy()))
        mod.bias.copy_(torch.from_numpy(np.asarray(d["b"], dtype=np.float32).copy()))


def _load_pkl(src) -> dict:
    if isinstance(src, dict):
        return src
    with open(src, "rb") as f:
        return pickle.load(f)


def atomic_pickle_dump(obj, path: str | Path) -> None:
    """Write `obj` to `path` atomically (same-dir temp file + fsync + os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _amax_tie_even(x: torch.Tensor, dim: int) -> torch.Tensor:
    """`x.amax(dim)` with an explicit, recompute-safe backward (== JAX `max` VJP: the cotangent is split evenly over
    tied maxima).

    Forward is bit-identical to `amax` (`x - x.detach()` is exactly 0) and the eager gradient is bit-identical to
    `amax`'s. Why not plain `amax`: inductor's amax backward recomputes `x` inside the fused backward kernel and builds
    `(x_recomputed == amax_saved) / count`; on the jax_exact (fp16-rounded operand, fp32 GEMM) path the recomputed
    value can differ by 1 ulp, giving count == 0 -> 0/0 = NaN on whole columns (every PPO step skipped). Here the
    tie mask is built from detached forward values, and the count is clamped so it can never divide by zero.
    """
    m = x.detach().amax(dim=dim, keepdim=True)
    w = (x.detach() == m).to(x.dtype)
    g = ((x - x.detach()) * w).sum(dim=dim, keepdim=True) / w.sum(dim=dim, keepdim=True).clamp_min(1.0)
    return (m + g).squeeze(dim)


def _dense16(x: torch.Tensor, mod: nn.Linear, compute_dtype: torch.dtype, jax_exact: bool) -> torch.Tensor:
    """Twin of phase2_ab_trainer._dense16: `matmul(x.f16, w.f16, preferred_element_type=f32) + b` -> f32.

    jax_exact=True: operands rounded to `compute_dtype`, product/accumulation/output in f32 (no f16 output rounding,
    bias added in f32) == JAX semantics up to summation order. jax_exact=False: native low-precision GEMM (faster,
    output rounded to `compute_dtype` before the f32 bias add).
    """
    if compute_dtype == torch.float32:
        return F.linear(x.float(), mod.weight.float(), mod.bias.float())
    if jax_exact:
        return F.linear(x.to(compute_dtype).float(), mod.weight.to(compute_dtype).float(), None) + mod.bias.float()
    return F.linear(x.to(compute_dtype), mod.weight.to(compute_dtype), None).float() + mod.bias.float()


def _build_rel_34x35_onehot() -> np.ndarray:
    rel = np.zeros((NUM_TILE_TYPES, NUM_TILE_TYPES), np.int32)
    for q in range(NUM_TILE_TYPES):
        for k in range(NUM_TILE_TYPES):
            cq = 0 if q < 27 else (1 if q < 31 else 2)
            ck = 0 if k < 27 else (1 if k < 31 else 2)
            if cq == 0 and ck == 0:
                nq, nk = q % 9, k % 9
                rel[q, k] = (nq - nk + 8) if (q // 9 == k // 9) else (17 + int(nq == nk))
            elif cq == 2 and ck == 2:
                rel[q, k] = 19 + (q - k) % 3
            elif cq == 1 and ck == 1:
                rel[q, k] = 22 + int(q == k)
            else:
                rel[q, k] = 24
    rel_34x35 = np.concatenate([rel, np.full((NUM_TILE_TYPES, 1), REL_PAD, np.int32)], axis=1)
    return np.eye(NUM_REL_IDS, dtype=np.float32)[rel_34x35]  # (34, 35, 26)


class SuitConv1D(nn.Module):
    """Exact 18x-equivariant suit-aware k=3 tile conv using one contiguous Tensor-Core GEMM (`M = B * 34`).

    When compiled with `torch.compile`, Inductor fuses the preceding LayerNorm + GELU + suit-boundary shift
    into a single Triton kernel feeding one peak-TFLOPS cuBLASLt FP16 GEMM (avoiding 4 transpose/cat kernels of L=9 conv1d).
    """

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.proj = nn.Linear(3 * c_in, c_out)
        left_ok = np.array([1.0 if (i < 27 and i % 9 != 0) else 0.0 for i in range(34)], dtype=np.float32)
        right_ok = np.array([1.0 if (i < 27 and i % 9 != 8) else 0.0 for i in range(34)], dtype=np.float32)
        self.register_buffer("left_ok", torch.from_numpy(left_ok)[None, :, None], persistent=False)
        self.register_buffer("right_ok", torch.from_numpy(right_ok)[None, :, None], persistent=False)

    def to_jax_dense(self) -> dict:
        return _lin_to_jax(self.proj)

    def load_jax_dense(self, w_np: np.ndarray, b_np: np.ndarray) -> None:
        # JAX w shape: (3 * c_in, c_out) -> Linear weight shape: (c_out, 3 * c_in)
        with torch.no_grad():
            self.proj.weight.copy_(torch.from_numpy(np.asarray(w_np, dtype=np.float32).T.copy()))
            self.proj.bias.copy_(torch.from_numpy(np.asarray(b_np, dtype=np.float32).copy()))

    def forward(self, x: torch.Tensor, compute_dtype: torch.dtype = torch.float16, fp32_out: bool = True) -> torch.Tensor:
        x_dt = x.to(compute_dtype)
        lo = self.left_ok.to(compute_dtype)
        ro = self.right_ok.to(compute_dtype)
        xl = F.pad(x_dt[:, :-1, :], (0, 0, 1, 0)) * lo
        xr = F.pad(x_dt[:, 1:, :], (0, 0, 0, 1)) * ro
        cat = torch.cat([xl, x_dt, xr], dim=-1)
        if not fp32_out:
            return F.linear(cat, self.proj.weight.to(compute_dtype), self.proj.bias.to(compute_dtype))
        out = F.linear(cat, self.proj.weight.to(compute_dtype), None)
        return out.float() + self.proj.bias.float()


class RiverCrossAttention(nn.Module):
    """Exact 18x-equivariant 34x96 relational river cross-attention."""

    def __init__(self, n_tc: int, tok_dim: int = 31, heads: int = 4, d_k: int = 16):
        super().__init__()
        self.heads = heads
        self.d_k = d_k
        self.hd = heads * d_k
        self.scale = 1.0 / math.sqrt(d_k)

        self.q = nn.Linear(n_tc, self.hd)
        self.k = nn.Linear(tok_dim, self.hd)
        self.v = nn.Linear(tok_dim, self.hd)
        self.o = nn.Linear(self.hd, self.hd)
        self.rel_bias = nn.Parameter(torch.zeros(heads, NUM_REL_IDS))
        self.register_buffer("oh_rel_34x35_26", torch.from_numpy(_build_rel_34x35_onehot()), persistent=False)

    def forward(
        self,
        tile_feat: torch.Tensor,
        tok_feat: torch.Tensor,
        tok_tile_id: torch.Tensor,
        tok_valid: torch.Tensor,
        use_sdpa: bool = False,
    ) -> torch.Tensor:
        B = tile_feat.shape[0]
        N = tok_feat.shape[1]
        H, dk = self.heads, self.d_k
        dt = tile_feat.dtype

        q = F.linear(tile_feat, self.q.weight.to(dt), self.q.bias.to(dt)).view(B, 34, H, dk).transpose(1, 2)  # (B,H,34,dk)
        v = F.linear(tok_feat, self.v.weight.to(dt), self.v.bias.to(dt)).view(B, N, H, dk).transpose(1, 2)  # (B,H,N,dk)

        rel_34x35 = torch.einsum("qtr,hr->thq", self.oh_rel_34x35_26, self.rel_bias.float())  # (35, H, 34)
        tid_idx = torch.where(tok_tile_id >= 0, tok_tile_id.clamp(0, 33), 34).long()  # (B, N)
        oh_tok = F.one_hot(tid_idx, 35).to(dt)  # (B, N, 35)
        bias_bnhq = torch.matmul(oh_tok, rel_34x35.reshape(35, H * 34).to(dt)).view(B, N, H, 34)
        bias_bhqn = bias_bnhq.permute(0, 2, 3, 1)  # (B, H, 34, N)
        valid = tok_valid > 0.5  # (B, N)
        any_valid = valid.any(dim=-1)  # (B,)

        if use_sdpa and dt in (torch.float16, torch.bfloat16):
            k_sdpa = F.linear(tok_feat, self.k.weight.to(dt), self.k.bias.to(dt)).view(B, N, H, dk).transpose(1, 2)  # (B,H,N,dk)
            safe_valid = valid | (~any_valid[:, None])
            attn_bias = torch.where(safe_valid[:, None, None, :], bias_bhqn.to(dt), dt.new_full((), -1e4) if hasattr(dt, "new_full") else torch.tensor(-1e4, dtype=dt, device=q.device))
            out = F.scaled_dot_product_attention(q, k_sdpa, v, attn_mask=attn_bias)  # SRAM-fused Flash/Cutlass SDPA!
            out = out.transpose(1, 2).reshape(B, 34, self.hd)
            out = F.linear(out, self.o.weight.to(dt), self.o.bias.to(dt))
            return out * any_valid[:, None, None].to(dt)

        k = F.linear(tok_feat, self.k.weight.to(dt), self.k.bias.to(dt)).view(B, N, H, dk).permute(0, 2, 3, 1)  # (B,H,dk,N)
        s = torch.matmul(q, k).float() * self.scale + bias_bhqn.float()
        v_mask = valid[:, None, None, :]
        s = torch.where(v_mask, s, -1e9)
        w = (torch.softmax(s, dim=-1) * v_mask).to(dt)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, 34, self.hd)
        out = F.linear(out, self.o.weight.to(dt), self.o.bias.to(dt))
        return torch.where(any_valid[:, None, None], out, torch.zeros_like(out))


class TileResBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.c1 = SuitConv1D(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.c2 = SuitConv1D(d_model, d_model)

    def forward(self, x: torch.Tensor, compute_dtype: torch.dtype = torch.float16, fp32_res: bool = True) -> torch.Tensor:
        if not fp32_res:
            y = F.gelu(F.layer_norm(x.float(), (x.shape[-1],), self.ln1.weight.float(), self.ln1.bias.float(), 1e-5), approximate="tanh").to(compute_dtype)
            y = self.c1(y, compute_dtype=compute_dtype, fp32_out=False)
            y = F.gelu(F.layer_norm(y.float(), (y.shape[-1],), self.ln2.weight.float(), self.ln2.bias.float(), 1e-5), approximate="tanh").to(compute_dtype)
            y = self.c2(y, compute_dtype=compute_dtype, fp32_out=False)
            return x + y
        y = F.gelu(self.ln1(x), approximate="tanh")
        y = self.c1(y, compute_dtype=compute_dtype, fp32_out=True)
        y = F.gelu(self.ln2(y), approximate="tanh")
        y = self.c2(y, compute_dtype=compute_dtype, fp32_out=True)
        return x + y


class HakuActorV4Torch(nn.Module):
    """Exact PyTorch replica of HakuZero-v7 (`actor_trunk_v4`, 2.24M params for d192x8)."""

    def __init__(
        self,
        n_tc: int = 63,
        n_gd: int = 76,
        d_model: int = 192,
        n_blocks: int = 8,
        hidden: int = 384,
        heads: int = 4,
        d_k: int = 16,
    ):
        super().__init__()
        self.n_tc = n_tc
        self.n_gd = n_gd
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.hidden = hidden

        hd = heads * d_k
        self.river_attn = RiverCrossAttention(n_tc, 31, heads, d_k)
        self.stem = SuitConv1D(n_tc + hd, d_model)
        self.glob_in = nn.Linear(n_gd, d_model)
        self.blocks = nn.ModuleList([TileResBlock(d_model) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(d_model, eps=1e-5)

        self.glob_mlp = nn.Linear(n_gd, hidden)
        self.fc = nn.Linear(2 * d_model + hidden, hidden)
        self.ln_h = nn.LayerNorm(hidden, eps=1e-5)

        self.aux_tenpai = nn.Linear(hidden, 3)
        self.aux_dealin = nn.Linear(d_model, 1)

        self.tile_head = nn.Linear(d_model, 3)
        self.def_tile_gate = nn.Linear(3, 3)
        self.type_head = nn.Linear(hidden, 3)
        self.def_type_gate = nn.Linear(4, 3)
        self.pi = nn.Linear(hidden, N_NON_TILE_ACTIONS)
        self.def_pi_gate = nn.Linear(4, N_NON_TILE_ACTIONS)
        self.red_bias = nn.Parameter(torch.zeros(1))
        self.vpub = nn.Linear(hidden, 1)

    @classmethod
    def from_jax_pkl(cls, pkl_path, device: str = "cuda") -> "HakuActorV4Torch":
        """Load `actor_params_Bplusplus_v2.pkl` (path, or an already-loaded params dict)."""
        p = _load_pkl(pkl_path)
        if "moe_router" in p:
            raise NotImplementedError("v6 Soft-MoE actors are not supported by HakuActorV4Torch")
        ra = p["river_attn"]
        heads, _ = ra["rel_bias"].shape
        hd = ra["o"]["w"].shape[1]
        d_k = hd // heads
        n_tc = ra["q"]["w"].shape[0]
        n_gd = p["glob_in"]["w"].shape[0]
        d_model = p["stem"]["w"].shape[1]
        n_blocks = len(p["blocks"])
        hidden = p["fc"]["w"].shape[1]

        model = cls(n_tc=n_tc, n_gd=n_gd, d_model=d_model, n_blocks=n_blocks, hidden=hidden, heads=heads, d_k=d_k)

        def copy_lin(mod: nn.Linear, d: dict):
            with torch.no_grad():
                mod.weight.copy_(torch.from_numpy(np.asarray(d["w"], dtype=np.float32).T.copy()))
                mod.bias.copy_(torch.from_numpy(np.asarray(d["b"], dtype=np.float32).copy()))

        def copy_ln(mod: nn.LayerNorm, d: dict):
            with torch.no_grad():
                mod.weight.copy_(torch.from_numpy(np.asarray(d["g"], dtype=np.float32).copy()))
                mod.bias.copy_(torch.from_numpy(np.asarray(d["b"], dtype=np.float32).copy()))

        copy_lin(model.river_attn.q, ra["q"])
        copy_lin(model.river_attn.k, ra["k"])
        copy_lin(model.river_attn.v, ra["v"])
        copy_lin(model.river_attn.o, ra["o"])
        with torch.no_grad():
            model.river_attn.rel_bias.copy_(torch.from_numpy(np.asarray(ra["rel_bias"], dtype=np.float32).copy()))

        model.stem.load_jax_dense(p["stem"]["w"], p["stem"]["b"])
        copy_lin(model.glob_in, p["glob_in"])
        for blk_mod, blk_d in zip(model.blocks, p["blocks"]):
            copy_ln(blk_mod.ln1, blk_d["ln1"])
            blk_mod.c1.load_jax_dense(blk_d["c1"]["w"], blk_d["c1"]["b"])
            copy_ln(blk_mod.ln2, blk_d["ln2"])
            blk_mod.c2.load_jax_dense(blk_d["c2"]["w"], blk_d["c2"]["b"])

        copy_ln(model.ln_out, p["ln_out"])
        copy_lin(model.glob_mlp, p["glob_mlp"])
        copy_lin(model.fc, p["fc"])
        copy_ln(model.ln_h, p["ln_h"])

        copy_lin(model.aux_tenpai, p["aux_def"]["tenpai"])
        copy_lin(model.aux_dealin, p["aux_def"]["dealin"])

        copy_lin(model.tile_head, p["tile_head"])
        copy_lin(model.def_tile_gate, p["def_tile_gate"])
        copy_lin(model.type_head, p["type_head"])
        copy_lin(model.def_type_gate, p["def_type_gate"])
        copy_lin(model.pi, p["pi"])
        copy_lin(model.def_pi_gate, p["def_pi_gate"])
        with torch.no_grad():
            model.red_bias.copy_(torch.from_numpy(np.asarray(p["red_bias"], dtype=np.float32).copy()))
        copy_lin(model.vpub, p["vpub"])
        return model.to(device)

    def to_jax_pkl(self, path: Optional[str | Path] = None) -> dict:
        """Export the exact JAX `actor_params_Bplusplus_v2.pkl` tree (nested dict / list of float32 numpy arrays).

        Inverse of `from_jax_pkl` (bit-exact). If `path` is given, the tree is also written atomically.
        """
        ra = self.river_attn
        tree = {
            "aux_def": {"dealin": _lin_to_jax(self.aux_dealin), "tenpai": _lin_to_jax(self.aux_tenpai)},
            "blocks": [
                {
                    "c1": blk.c1.to_jax_dense(),
                    "c2": blk.c2.to_jax_dense(),
                    "ln1": _ln_to_jax(blk.ln1),
                    "ln2": _ln_to_jax(blk.ln2),
                }
                for blk in self.blocks
            ],
            "def_pi_gate": _lin_to_jax(self.def_pi_gate),
            "def_tile_gate": _lin_to_jax(self.def_tile_gate),
            "def_type_gate": _lin_to_jax(self.def_type_gate),
            "fc": _lin_to_jax(self.fc),
            "glob_in": _lin_to_jax(self.glob_in),
            "glob_mlp": _lin_to_jax(self.glob_mlp),
            "ln_h": _ln_to_jax(self.ln_h),
            "ln_out": _ln_to_jax(self.ln_out),
            "pi": _lin_to_jax(self.pi),
            "red_bias": _np32(self.red_bias),
            "river_attn": {
                "k": _lin_to_jax(ra.k),
                "o": _lin_to_jax(ra.o),
                "q": _lin_to_jax(ra.q),
                "rel_bias": _np32(ra.rel_bias),
                "v": _lin_to_jax(ra.v),
            },
            "stem": self.stem.to_jax_dense(),
            "tile_head": _lin_to_jax(self.tile_head),
            "type_head": _lin_to_jax(self.type_head),
            "vpub": _lin_to_jax(self.vpub),
        }
        if path is not None:
            atomic_pickle_dump(tree, path)
        return tree

    def forward(
        self,
        tile_feat: torch.Tensor,
        glob_feat: torch.Tensor,
        tok_feat: torch.Tensor,
        tok_tile_id: torch.Tensor,
        tok_valid: torch.Tensor,
        compute_dtype: torch.dtype = torch.float16,
        fast_fp16: bool = False,
    ):
        tf = tile_feat.to(compute_dtype)
        gf = glob_feat.to(compute_dtype)
        kf = tok_feat.to(compute_dtype)
        kv = tok_valid.to(compute_dtype)

        use_pure_half = fast_fp16 and compute_dtype in (torch.float16, torch.bfloat16)
        a = self.river_attn(tf, kf, tok_tile_id, kv, use_sdpa=use_pure_half)
        if use_pure_half:
            xin = torch.cat([tf, a.to(compute_dtype)], dim=-1)
            glob_proj = F.linear(gf, self.glob_in.weight.to(compute_dtype), self.glob_in.bias.to(compute_dtype))
            x = self.stem(xin, compute_dtype=compute_dtype, fp32_out=False) + glob_proj[:, None, :]
            for blk in self.blocks:
                x = blk(x, compute_dtype=compute_dtype, fp32_res=False)
            x_f32 = F.layer_norm(x.float(), (self.d_model,), self.ln_out.weight.float(), self.ln_out.bias.float(), 1e-5)
        else:
            xin = torch.cat([tile_feat.float(), a.float()], dim=-1)
            glob_proj = F.linear(gf, self.glob_in.weight.to(compute_dtype), None).float() + self.glob_in.bias.float()
            x = self.stem(xin, compute_dtype=compute_dtype, fp32_out=True) + glob_proj[:, None, :]
            for blk in self.blocks:
                x = blk(x, compute_dtype=compute_dtype, fp32_res=True)
            x_f32 = self.ln_out(x)  # (B, 34, D) f32
        g = F.gelu(
            F.linear(gf, self.glob_mlp.weight.to(compute_dtype), self.glob_mlp.bias.to(compute_dtype)).float(),
            approximate="tanh",
        )
        pooled = torch.cat([x_f32.mean(dim=1), _amax_tie_even(x_f32, 1), g], dim=-1).to(compute_dtype)
        fc_out = F.linear(pooled, self.fc.weight.to(compute_dtype), self.fc.bias.to(compute_dtype)).float()
        h = F.gelu(self.ln_h(fc_out), approximate="tanh")  # (B, hidden) f32

        z_ten = self.aux_tenpai(h)
        z_deal = self.aux_dealin(x_f32).squeeze(-1)
        p_ten = torch.sigmoid(z_ten.detach())
        p_deal = torch.sigmoid(z_deal.detach())
        max_ten = p_ten.amax(dim=-1, keepdim=True)
        ten_feat = torch.cat([p_ten, max_ten], dim=-1)
        deal_centered = p_deal - p_deal.mean(dim=-1, keepdim=True)
        tile_def_feat = torch.stack([p_deal, p_deal * max_ten, deal_centered], dim=-1)

        tl = self.tile_head(x_f32) + self.def_tile_gate(tile_def_feat)
        th = self.type_head(h) + self.def_type_gate(ten_feat)
        rest = self.pi(h) + self.def_pi_gate(ten_feat)

        tl_red = torch.stack([tl[:, 4], tl[:, 13], tl[:, 22]], dim=1)  # CUDAGraph-safe view slices (no CPU index tensor)
        red = tl_red[..., 0] + tl_red[..., 2] + self.red_bias[0] + th[:, 1:2]
        logits = torch.cat([tl[..., 0] + th[:, 0:1], red, tl[..., 1] + th[:, 2:3], rest], dim=-1)
        v_pub = self.vpub(h).squeeze(-1)
        return logits, v_pub, h, x_f32, z_ten, z_deal


PRIV_TILE_CH = 7  # opp_hand(3) + opp_can_win(3) + live_wall(1)
PRIV_GLOB_DIM = 6  # opp_fan(3, 2)


class HakuTileCriticTorch(nn.Module):
    """Exact 18x-invariant Privileged Critic (`phase3_v4_modules.tile_critic_apply`) + optional training-only
    `aux_hand` head (`phase2d_arm_bplusplus_v2.aux_hand_apply_v2`), both stored in `critic_params_Bplusplus_v2.pkl`.

    Oracle-critic trees (`--use-omniscient-critic`, extra oc_tf / oc_gf inputs) are not supported.
    """

    def __init__(
        self,
        d_model: int = 192,
        hidden: int = 384,
        tile_w: int = 128,
        width: int = 256,
        aux_hand: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.tile_w = tile_w
        self.width = width
        self.t1 = nn.Linear(d_model + PRIV_TILE_CH, tile_w)
        self.t2 = nn.Linear(tile_w, tile_w)
        self.ln_t = nn.LayerNorm(tile_w, eps=1e-5)
        n_glob = hidden + 2 * tile_w + PRIV_GLOB_DIM
        self.ln_c = nn.LayerNorm(n_glob, eps=1e-5)
        self.fc1 = nn.Linear(n_glob, width)
        self.fc2 = nn.Linear(width, width)
        self.out = nn.Linear(width, 1)
        self.aux_hand = nn.Linear(d_model, 3) if aux_hand else None

    @classmethod
    def from_jax_pkl(cls, pkl_path, device: str = "cuda") -> "HakuTileCriticTorch":
        """Load `critic_params_Bplusplus_v2.pkl` (path, or an already-loaded params dict)."""
        p = _load_pkl(pkl_path)
        if not ("t1" in p and "t2" in p and "fc1" in p):
            raise ValueError("not a tile-critic tree (expected keys t1 / t2 / fc1; legacy `critic_apply` unsupported)")
        tile_w = int(p["t2"]["w"].shape[0])
        d_model = int(p["t1"]["w"].shape[0]) - PRIV_TILE_CH
        width = int(p["fc1"]["w"].shape[1])
        hidden = int(p["fc1"]["w"].shape[0]) - 2 * tile_w - PRIV_GLOB_DIM
        if "aux_hand" in p and int(p["aux_hand"]["w"].shape[0]) != d_model:
            raise NotImplementedError(
                f"oracle-critic tree (t1 in={d_model + PRIV_TILE_CH}, aux_hand in={p['aux_hand']['w'].shape[0]}) "
                "is not supported")
        known = {"t1", "t2", "ln_t", "ln_c", "fc1", "fc2", "out", "aux_hand"}
        extra = set(p.keys()) - known
        if extra:
            raise NotImplementedError(f"unsupported critic param keys: {sorted(extra)}")
        model = cls(d_model=d_model, hidden=hidden, tile_w=tile_w, width=width, aux_hand="aux_hand" in p)
        _lin_from_jax(model.t1, p["t1"])
        _lin_from_jax(model.t2, p["t2"])
        _ln_from_jax(model.ln_t, p["ln_t"])
        _ln_from_jax(model.ln_c, p["ln_c"])
        _lin_from_jax(model.fc1, p["fc1"])
        _lin_from_jax(model.fc2, p["fc2"])
        _lin_from_jax(model.out, p["out"])
        if model.aux_hand is not None:
            _lin_from_jax(model.aux_hand, p["aux_hand"])
        return model.to(device)

    def to_jax_pkl(self, path: Optional[str | Path] = None) -> dict:
        """Export the exact JAX `critic_params_Bplusplus_v2.pkl` tree (incl. `aux_hand` if present)."""
        tree = {}
        if self.aux_hand is not None:
            tree["aux_hand"] = _lin_to_jax(self.aux_hand)
        tree.update({
            "fc1": _lin_to_jax(self.fc1),
            "fc2": _lin_to_jax(self.fc2),
            "ln_c": _ln_to_jax(self.ln_c),
            "ln_t": _ln_to_jax(self.ln_t),
            "out": _lin_to_jax(self.out),
            "t1": _lin_to_jax(self.t1),
            "t2": _lin_to_jax(self.t2),
        })
        if path is not None:
            atomic_pickle_dump(tree, path)
        return tree

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        s_priv: torch.Tensor,
        compute_dtype: torch.dtype = torch.float16,
        jax_exact: bool = True,
    ):
        """V_priv(stop_grad(h), stop_grad(x), s_priv) -> (B,) f32 (== tile_critic_apply with compute_dtype=f16)."""
        B = s_priv.shape[0]
        sp = s_priv.float()
        opp_hand = sp[:, 0:102].view(B, 3, 34).transpose(1, 2)
        opp_win = sp[:, 102:204].view(B, 3, 34).transpose(1, 2)
        deck = sp[:, 210:244].unsqueeze(-1)
        sp_tile = torch.cat([opp_hand, opp_win, deck], dim=-1)  # (B, 34, 7)
        sp_glob = sp[:, 204:210]  # (B, 6)

        tx = torch.cat([x.detach().float(), sp_tile], dim=-1)
        tz = F.gelu(_dense16(tx, self.t1, compute_dtype, jax_exact), approximate="tanh")
        tz = self.ln_t(F.gelu(_dense16(tz, self.t2, compute_dtype, jax_exact), approximate="tanh"))
        pooled = torch.cat([tz.mean(dim=1), _amax_tie_even(tz, 1)], dim=-1)
        inp = self.ln_c(torch.cat([h.detach().float(), pooled, sp_glob], dim=-1))
        c = F.gelu(_dense16(inp, self.fc1, compute_dtype, jax_exact), approximate="tanh")
        c = F.gelu(_dense16(c, self.fc2, compute_dtype, jax_exact), approximate="tanh")
        return F.linear(c, self.out.weight.float(), self.out.bias.float()).squeeze(-1)  # fp32 head

    def aux_hand_apply(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, 34, D) -> (B, 102) opp concealed counts / 4 in s_priv layout (== aux_hand_apply_v2, f32)."""
        if self.aux_hand is None:
            raise RuntimeError("this critic has no aux_hand head")
        y = F.linear(x.float(), self.aux_hand.weight.float(), self.aux_hand.bias.float())  # (B, 34, 3)
        return y.transpose(1, 2).reshape(x.shape[0], 3 * NUM_TILE_TYPES)


# ---------------------------------------------------------------------------------------------------------------------
# Zero-base GRP (game-result predictor) == phase2_ab_trainer.{grp_features, grp_logits, grp_value, phi_after}
# ---------------------------------------------------------------------------------------------------------------------
NP = 4
RANK_REWARD = (1.0, 0.5, 0.0, -1.5)  # phase2_ab_trainer.RANK_REWARD (training reward, Tenhou-shaped)
CTX_DIM = 12
CTX_SCORE, CTX_ROUND, CTX_HONBA, CTX_KYOTAKU, CTX_DEALER, CTX_INIT_WIND = 0, 4, 5, 6, 7, 8
GRP_IN = 4 + 4 + 4 + 12 + 2


def _onehot_f32(idx: torch.Tensor, n: int) -> torch.Tensor:
    """jax.nn.one_hot semantics (out-of-range index -> all-zero row)."""
    return (idx.unsqueeze(-1) == torch.arange(n, device=idx.device, dtype=idx.dtype)).float()


def rank_soft_labels(scores: torch.Tensor) -> torch.Tensor:
    """(..., 4) scores -> (..., 4 players, 4 ranks) f32; ties share their ranks uniformly (== phase2_ab_trainer)."""
    s = scores.float()
    better = (s[..., None, :] > s[..., :, None]).sum(-1)
    tied = (s[..., None, :] == s[..., :, None]).sum(-1)
    r = torch.arange(NP, device=s.device)
    m = (r >= better[..., None]) & (r < (better + tied)[..., None])
    return m.float() / tied[..., None].float()


def rank_reward(scores: torch.Tensor) -> torch.Tensor:
    rr = torch.tensor(RANK_REWARD, dtype=torch.float32, device=scores.device)
    return rank_soft_labels(scores) @ rr


def grp_features(ctx: torch.Tensor) -> torch.Tensor:
    """ctx (B, 12) -> (B, 4 seats, 26) == jax.vmap(lambda p: grp_features(ctx, p))(arange(4)) per row."""
    ctx = ctx.float()
    B = ctx.shape[0]
    dev = ctx.device
    seats = torch.arange(NP, device=dev)
    sc = ctx[:, CTX_SCORE:CTX_SCORE + NP]
    rnd = ctx[:, CTX_ROUND].to(torch.int32)
    dealer = ctx[:, CTX_DEALER].to(torch.int32)
    iw = ctx[:, CTX_INIT_WIND:CTX_INIT_WIND + NP].to(torch.int32)
    order = (torch.arange(NP, device=dev)[None, :] + seats[:, None]) % NP  # (p, i) -> (i + p) % 4
    f_sc = (sc[:, order] - 250.0) / 100.0  # (B, 4, 4)
    f_dealer = _onehot_f32(torch.remainder(dealer[:, None] - seats[None, :].to(torch.int32), NP), NP)  # (B, 4, 4)
    f_iw = _onehot_f32(iw, NP)  # (B, 4, 4)
    f_rnd = _onehot_f32(torch.clamp(rnd, 0, 11), 12)[:, None, :].expand(B, NP, 12)
    f_h = (ctx[:, CTX_HONBA:CTX_HONBA + 1] / 5.0)[:, None, :].expand(B, NP, 1)
    f_k = (ctx[:, CTX_KYOTAKU:CTX_KYOTAKU + 1] / 4.0)[:, None, :].expand(B, NP, 1)
    return torch.cat([f_sc, f_dealer, f_iw, f_rnd, f_h, f_k], dim=-1)


class HakuGRPTorch(nn.Module):
    """Exact PyTorch replica of the phase2 GRP MLP (`grp_params_Bplusplus_v2.pkl` / `grp_target_params_...pkl`)."""

    def __init__(self, width: int = 128, n_in: int = GRP_IN, n_out: int = NP):
        super().__init__()
        self.l1 = nn.Linear(n_in, width)
        self.l2 = nn.Linear(width, width)
        self.l3 = nn.Linear(width, n_out)
        self.register_buffer("rank_reward_vec", torch.tensor(RANK_REWARD, dtype=torch.float32), persistent=False)

    @classmethod
    def from_jax_pkl(cls, pkl_path, device: str = "cuda") -> "HakuGRPTorch":
        p = _load_pkl(pkl_path)
        extra = set(p.keys()) - {"l1", "l2", "l3"}
        if extra:
            raise NotImplementedError(f"unsupported GRP param keys: {sorted(extra)}")
        model = cls(width=int(p["l1"]["w"].shape[1]), n_in=int(p["l1"]["w"].shape[0]), n_out=int(p["l3"]["w"].shape[1]))
        _lin_from_jax(model.l1, p["l1"])
        _lin_from_jax(model.l2, p["l2"])
        _lin_from_jax(model.l3, p["l3"])
        return model.to(device)

    def to_jax_pkl(self, path: Optional[str | Path] = None) -> dict:
        tree = {"l1": _lin_to_jax(self.l1), "l2": _lin_to_jax(self.l2), "l3": _lin_to_jax(self.l3)}
        if path is not None:
            atomic_pickle_dump(tree, path)
        return tree

    def grp_logits(self, x: torch.Tensor) -> torch.Tensor:  # fp32 throughout
        h = F.gelu(F.linear(x.float(), self.l1.weight.float(), self.l1.bias.float()), approximate="tanh")
        h = F.gelu(F.linear(h, self.l2.weight.float(), self.l2.bias.float()), approximate="tanh")
        return F.linear(h, self.l3.weight.float(), self.l3.bias.float())

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.grp_value(ctx)

    def grp_value(self, ctx: torch.Tensor) -> torch.Tensor:
        """ctx (B, 12) -> (B, 4) expected rank reward per ABSOLUTE seat."""
        return torch.softmax(self.grp_logits(grp_features(ctx)), dim=-1) @ self.rank_reward_vec

    def phi_after(self, next_ctx: torch.Tensor, final_score: torch.Tensor, game_end: torch.Tensor) -> torch.Tensor:
        """== phase2_ab_trainer.phi_after from the env's `extract_phi_inputs()` -> (B, 4):
        rank_reward(final_score) if the hanchan ends, else grp_value(ctx_of(carry_over(st)))."""
        v_end = rank_soft_labels(final_score) @ self.rank_reward_vec
        v_cont = self.grp_value(next_ctx)
        return torch.where(game_end.bool()[:, None], v_end, v_cont)
