"""Standalone test runner: `python -m nosetools.tests.run_all` (also pytest-compatible)."""

from __future__ import annotations

import time

from . import test_js_parity, test_s18_runtime, test_tools


def main() -> None:
    tests = [
        ("contract_schema_and_mirror", test_tools.test_contract_schema_and_mirror_involution),
        ("T1_precision", test_tools.test_t1_precision),
        ("T2_composition_additivity", test_tools.test_t2_composition_additivity),
        ("T3_zero_state_bit_exact", test_tools.test_t3_zero_state_bit_exact),
        ("T4_symmetry", test_tools.test_t4_symmetry),
        ("T5_no_artifacts_extremes_and_subjects", test_tools.test_t5_no_artifacts_at_extremes_and_fitted_heads),
        ("T6_boundary_and_pinned_regions", test_tools.test_t6_boundary_and_pinned_regions),
        ("T7_python_js_live_parity", test_js_parity.test_t7_python_js_parity_and_uv_seam_continuity),
        ("T8_clinical_hump_on_subjects", test_tools.test_t8_clinical_hump_on_subjects),
        ("T9_supratip_smooth_break", test_tools.test_t9_supratip_smooth_break),
        ("S18_mode_resolution", test_s18_runtime.test_s18_mode_resolution),
        ("S18_local_warmup_and_tools_check", test_s18_runtime.test_s18_local_warmup_and_tools_json_check),
        ("S18_cli_discovery_and_changes_json", test_s18_runtime.test_s18_cli_discovery_and_changes_json),
        ("S18_cli_end_to_end_safe_and_quality", test_s18_runtime.test_s18_cli_end_to_end_safe_and_quality_modes),
        ("S18_fastapi_health_mode_and_tools", test_s18_runtime.test_s18_fastapi_health_reports_mode_and_tools),
    ]
    t0 = time.perf_counter()
    for name, fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS  {name:42s} ({(time.perf_counter() - ts)*1000:6.1f} ms)")
    print(f"\nALL {len(tests)}/{len(tests)} TESTS PASSED in {(time.perf_counter() - t0):.2f} s")


if __name__ == "__main__":
    main()
