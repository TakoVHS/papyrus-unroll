Papyrus Unroll A2 package: independent held-out ink detection validation.

from .evaluate import (
    SurfaceResult,
    block_bootstrap,
    edge_rms_and_area_mae,
    evaluate_surface,
    metrics_at_threshold,
    pr_auc,
    summarize,
    write_results,
)

__all__ = [
    "SurfaceResult",
    "block_bootstrap",
    "edge_rms_and_area_mae",
    "evaluate_surface",
    "metrics_at_threshold",
    "pr_auc",
    "summarize",
    "write_results",
]
