"""Run all geometry unit and synthetic tests (works with or without pytest)."""

from __future__ import annotations

from .test_flame_and_contract import (
    test_fit_npz_schema_contract,
    test_flame_topology_and_plus_x_convention,
)
from .test_oval_outline import (
    test_oval_active_sides_and_mouth,
    test_snap_oval_targets_agree_drop_and_far_silhouette,
    test_synthetic_outline_improves_jaw,
)
from .test_profile_refine import (
    test_normal_backoff_preserves_smooth_refinement,
    test_quality_gate_rejects_bad_or_conflicting_contours,
    test_synthetic_profile_alignment_and_nose_refinement,
)
from .test_synthetic_fit import (
    test_mouth_excluded_from_shape_solve,
    test_synthetic_multiview_recovery,
)
from .test_video_selection import (
    test_real_photo_simulated_video_selection_and_pipeline,
    test_synthetic_multiview_with_video_frames,
    test_yaw_binning_and_sharpest_selection,
)


ALL_TESTS = [
    test_flame_topology_and_plus_x_convention,
    test_fit_npz_schema_contract,
    test_synthetic_multiview_recovery,
    test_mouth_excluded_from_shape_solve,
    test_oval_active_sides_and_mouth,
    test_snap_oval_targets_agree_drop_and_far_silhouette,
    test_synthetic_outline_improves_jaw,
    test_synthetic_profile_alignment_and_nose_refinement,
    test_quality_gate_rejects_bad_or_conflicting_contours,
    test_normal_backoff_preserves_smooth_refinement,
    test_yaw_binning_and_sharpest_selection,
    test_synthetic_multiview_with_video_frames,
    test_real_photo_simulated_video_selection_and_pipeline,
]


def main() -> None:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(ALL_TESTS)} GEOMETRY TESTS PASSED.")


if __name__ == "__main__":
    main()
