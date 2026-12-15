"""P3a Stage-A experiment runner scaffolding (R2.2.1).

Full thr sweeps / ablations require separate P3a authorization.
This package provides runners, dev-data loaders, and smoke/integration hooks only.
"""

from .runner import P3aExperimentPlan, P3aRunner

__all__ = ["P3aExperimentPlan", "P3aRunner"]
