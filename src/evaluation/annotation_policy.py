"""Annotation incompleteness helpers (N3)."""

POLICY = {
    "match_annotated_gt_only": True,
    "count_unmatched_pred_as_hard_background": False,
    "pseudo_unknown_mining": False,
}


def unmatched_pred_is_confirmed_fp() -> bool:
    """Per N3 policy: unmatched preds are NOT confirmed background FPs for OSOD claims."""
    return False
