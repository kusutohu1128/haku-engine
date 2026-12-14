"""HakuEngine: Next-Gen GPU-Native Mahjong RL Engine & HakuSolver v8 (Exact Math + Belief + CFR/CRN)."""
from ._lib import CRuleConfig, make_rule_config, sizeof_table_state
from .solver_v8 import (
    EXACT_MATH_GLOB_DIM,
    EXACT_MATH_TILE_CH,
    ChampionBeliefCrnSearcher,
    HakuBeliefNetTorch,
    HakuCpuRealtimeSolver,
    HakuHybridActorV8Torch,
    compute_belief_supervised_loss,
    compute_gpu_counterfactual_regrets,
    exact_math_from_obs_v7,
    reconstruct_public_tables_from_pubs,
    select_counterfactual_candidates,
)
from .torch_env import HakuCpuVecEnv, HakuTorchVecEnv

__all__ = [
    "CRuleConfig",
    "ChampionBeliefCrnSearcher",
    "EXACT_MATH_GLOB_DIM",
    "EXACT_MATH_TILE_CH",
    "HakuBeliefNetTorch",
    "HakuCpuRealtimeSolver",
    "HakuCpuVecEnv",
    "HakuHybridActorV8Torch",
    "HakuTorchVecEnv",
    "compute_belief_supervised_loss",
    "compute_gpu_counterfactual_regrets",
    "exact_math_from_obs_v7",
    "make_rule_config",
    "reconstruct_public_tables_from_pubs",
    "select_counterfactual_candidates",
    "sizeof_table_state",
]
