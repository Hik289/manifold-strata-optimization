"""STRATA: Nested Multi-Timescale Subspaces for Memory-Efficient Adaptive Optimization.

Modules:
- geometry: flag-manifold primitives (projectors, horizontal gradient, retraction, Procrustes, Nyström)
- strata_adamw: the STRATA-AdamW optimizer (paper Algorithm 1)
- baselines: GaLore / Single-Grassmann / Independent-Grassmann
- diagnostics: diagnostic quantities for training logs (principal angles, nesting gap, level energy, reconstruction error)
"""

from . import geometry  # noqa: F401

from .strata_adamw import STRATAAdamW
from .baselines import SingleGrassmannAdamW, GaLoreAdamW, IndependentGrassmannAdamW

__all__ = ["STRATAAdamW", "SingleGrassmannAdamW", "GaLoreAdamW", "IndependentGrassmannAdamW", "geometry"]
