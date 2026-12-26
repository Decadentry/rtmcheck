"""rtmcheck: measurement-error and regression-to-the-mean checks for predicting a thresholded change.

Research and education use only. Not a medical device.
"""
from .analysis import (
    analyse_change,
    auroc,
    blomqvist_slope,
    error_sd_from_replicates,
    oldham,
)
from .model import (
    ChangeModel,
    auc_replicate,
    auc_x1,
    ceiling_auc,
    from_summary,
    null_auc_x1,
    outcome_misclassification,
)

__version__ = "1.0.0"
__all__ = [
    "ChangeModel",
    "analyse_change",
    "auc_replicate",
    "auc_x1",
    "auroc",
    "blomqvist_slope",
    "ceiling_auc",
    "error_sd_from_replicates",
    "from_summary",
    "null_auc_x1",
    "oldham",
    "outcome_misclassification",
]
