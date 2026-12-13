"""Offline temporal evaluation toolkit for Critical View of Safety (CVS) surgical AI."""

from .metrics import (
    global_auroc,
    same_time_auroc,
    decompose_global_delta,
    within_case_interval_ranking,
)
from .bootstrap import cluster_bootstrap_paired
from .alerts import wilson_ci, late_window_alert_rate, consecutive_persistence_alerts
from .windows import pre_clip_window_sensitivity, kendall_tau_b

__all__ = [
    "global_auroc",
    "same_time_auroc",
    "decompose_global_delta",
    "within_case_interval_ranking",
    "cluster_bootstrap_paired",
    "wilson_ci",
    "late_window_alert_rate",
    "consecutive_persistence_alerts",
    "pre_clip_window_sensitivity",
    "kendall_tau_b",
]
__version__ = "1.0.0"
