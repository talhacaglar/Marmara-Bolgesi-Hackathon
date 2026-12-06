"""Automated T1-T6 verification suite for S12 nose deformation tools (`web/tools.json`)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from nosetools.build_tools import build_tools_spec
from nosetools.deform import apply_tools, evaluate_mesh_artifacts, load_tools_spec
from nosetools.geometry_ops import DEFAULT_ASSETS_DIR, REPO_ROOT, load_flame_template
from nosetools.landmarks import ALAR_RIM_L, ALAR_RIM_R, COLUMELLA_CHAIN, LANDMARKS, compute_metrics

TOOLS_JSON_PATH = REPO_ROOT / "web" / "tools.json"
VALID_VIEWS = {"front", "right45", "left45", "right90", "left90", "bottom"}


def _get_spec() -> dict:
    if TOOLS_JSON_PATH.exists():
        return load_tools_spec(TOOLS_JSON_PATH)
    return build_tools_spec(DEFAULT_ASSETS_DIR, include_extra=True)


def _measure_tool_response(base_m: np.ndarray, cur_m: np.ndarray, tool: dict, spec: dict) -> float:
    """Measure the exact clinical/geometric quantity controlled by `tool`."""
    kind = tool["kind"]
    if kind == "linear":
        if "anchor_pair" in tool:
            al, ar = tool["anchor_pair"]
            # Total lateral width change (mm)
            w0 = float(base_m[al, 0] - base_m[ar, 0]) * 1000.0
            w1 = float(cur_m[al, 0] - cur_m[ar, 0]) * 1000.0
            return w1 - w0
        anchor = int(tool["anchor"])
        d = np.asarray(tool["direction"], dtype=np.float64)
        d = d / np.linalg.norm(d)
        return float(np.dot(cur_m[anchor] - base_m[anchor], d)) * 1000.0

    if kind == "rotation":
        m0 = compute_metrics(base_m, spec["landmarks"])
        m1 = compute_metrics(cur_m, spec["landmarks"])
        assert m0["nasolabialDeg"] is not None and m1["nasolabialDeg"] is not None
        return float(m1["nasolabialDeg"] - m0["nasolabialDeg"])

    if kind == "deviation":
        # Measure % reduction of pronasale midline offset
        lm = spec["landmarks"]
        mid_x0 = float(np.mean([base_m[lm[k], 0] for k in ("glabella", "nasion", "labrale_superius")]))
        mid_x1 = float(np.mean([cur_m[lm[k], 0] for k in ("glabella", "nasion", "labrale_superius")]))
        prn = int(lm["pronasale"])
        off0 = abs(float(base_m[prn, 0] - mid_x0))
        off1 = abs(float(cur_m[prn, 0] - mid_x1))
        if off0 < 1e-7:
            return 0.0
        return (1.0 - off1 / off0) * 100.0

    raise ValueError(f"Unknown tool kind: {kind}")


def test_contract_schema_and_mirror_involution() -> None:
    """Verify SOZLESME.md §3 schema, 5023-vertex exact mirror involution, and valid camera views."""
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()

    assert spec["version"] == 1
    mirror = np.asarray(spec["mirror"], dtype=np.int64)
    assert mirror.shape == (5023,)
    assert np.all(mirror[mirror] == np.arange(5023)), "mirror must be an exact involution across all 5023 verts"

    # Nose mask must be closed under mirror involution (379/379)
    nose = tmpl.masks["nose"]
    nose_set = set(nose.tolist())
    assert all(int(mirror[int(v)]) in nose_set for v in nose)

    # Required 8 landmarks
    expected_lm = {
        "nasion",
        "rhinion",
        "pronasale",
        "subnasale",
        "alar_crease_l",
        "alar_crease_r",
        "glabella",
        "labrale_superius",
    }
    assert expected_lm.issubset(set(spec["landmarks"].keys()))
    # Check +x = person's left convention on alar crease landmarks
    al_l = int(spec["landmarks"]["alar_crease_l"])
    al_r = int(spec["landmarks"]["alar_crease_r"])
    assert tmpl.verts[al_l, 0] > tmpl.midline_x and tmpl.verts[al_r, 0] < tmpl.midline_x
    assert int(mirror[al_l]) == al_r

    tools = spec["tools"]
    core = [t for t in tools if t["level"] == "temel"]
    assert len(core) == 6, f"Expected 6 core tools, got {len(core)}"
    for t in tools:
        assert t["view"] in VALID_VIEWS, f"Invalid camera view {t['view']} for {t['id']}"
        assert len(t["idx"]) > 0
        if t["kind"] == "linear":
            assert len(t["disp"]) == len(t["idx"])
        else:
            assert len(t["w"]) == len(t["idx"])


def test_t1_precision() -> None:
    """T1: Every tool moves its anchor/clinical measure by exact slider value at min, max, and 5 random values."""
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()
    rng = np.random.default_rng(42)

    # Deviated head fixture for testing deviation tool precision
    dev_base = tmpl.verts.copy()
    nose = tmpl.masks["nose"]
    dev_base[nose, 0] += 0.003  # +3.0 mm lateral nasal deviation

    for tool in spec["tools"]:
        tid = tool["id"]
        vmin, vmax = float(tool["min"]), float(tool["max"])
        test_vals = [vmin, vmax] + [float(x) for x in rng.uniform(vmin, vmax, size=5)]
        base = dev_base if tool["kind"] == "deviation" else tmpl.verts

        for s in test_vals:
            if tool["kind"] == "deviation" and abs(s) < 1e-6:
                continue
            cur = apply_tools(base, spec, {tid: s})
            measured = _measure_tool_response(base, cur, tool, spec)
            tol = 1e-3 if tool["kind"] in ("rotation", "deviation") else 1e-4
            err = abs(measured - s)
            assert err < tol, f"T1 FAIL [{tid}] s={s:.4f}: measured={measured:.6f}, err={err:.6f} >= {tol}"

    # Verify clinical metric links for core tools on template
    # 1. tip_projection +3.0 mm -> Goode projectionMm +3.0000 mm
    m0 = compute_metrics(tmpl.verts, spec["landmarks"])
    m_proj = compute_metrics(apply_tools(tmpl.verts, spec, {"tip_projection": 3.0}), spec["landmarks"])
    assert abs((m_proj["projectionMm"] - m0["projectionMm"]) - 3.0) < 1e-4

    # 2. tip_rotation +15.0 deg -> nasolabialDeg +15.000 deg (tip rotates UP)
    m_rot = compute_metrics(apply_tools(tmpl.verts, spec, {"tip_rotation": 15.0}), spec["landmarks"])
    assert abs((m_rot["nasolabialDeg"] - m0["nasolabialDeg"]) - 15.0) < 1e-3

    # 3. nose_length (if present) +4.0 mm -> lengthMm +4.000 mm
    tool_ids = {t["id"] for t in spec["tools"]}
    if "nose_length" in tool_ids:
        m_len = compute_metrics(apply_tools(tmpl.verts, spec, {"nose_length": 4.0}), spec["landmarks"])
        assert abs((m_len["lengthMm"] - m0["lengthMm"]) - 4.0) < 5e-3


def test_t2_composition_additivity() -> None:
    """T2: Changing a single linear slider by delta inside a random multi-slider vector shifts its anchor by exact delta."""
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()
    rng = np.random.default_rng(123)

    linear_tools = [t for t in spec["tools"] if t["kind"] == "linear"]
    for _ in range(5):
        base_vals = {t["id"]: float(rng.uniform(t["min"] * 0.5, t["max"] * 0.5)) for t in linear_tools}
        v_before = apply_tools(tmpl.verts, spec, base_vals)
        for t in linear_tools:
            delta = float(rng.uniform(-0.8, 0.8))
            next_vals = dict(base_vals)
            next_vals[t["id"]] = base_vals[t["id"]] + delta
            v_after = apply_tools(tmpl.verts, spec, next_vals)
            measured_delta = _measure_tool_response(v_before, v_after, t, spec)
            assert abs(measured_delta - delta) < 1e-4, (
                f"T2 FAIL [{t['id']}] delta={delta:.4f}: measured={measured_delta:.6f}"
            )


def test_t3_zero_state_bit_exact() -> None:
    """T3: All sliders at 0 must return bit-exact base vertices."""
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()

    zero_vals = {t["id"]: 0.0 for t in spec["tools"]}
    out = apply_tools(tmpl.verts, spec, zero_vals)
    assert np.array_equal(out, tmpl.verts), "T3 FAIL: zero sliders did not return bit-exact base mesh"


def test_t4_symmetry() -> None:
    """T4: Every non-deviation tool preserves exact bilateral symmetry (error <= base_asymmetry + 1e-6)."""
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()
    mirror = np.asarray(spec["mirror"], dtype=np.int64)
    cx = tmpl.midline_x

    # Build a perfectly symmetrized reference head to verify exact symmetry of all tools to 1e-6
    ref = tmpl.verts.copy()
    ref[:, 0] = 2.0 * cx - ref[:, 0]
    sym_head = 0.5 * (tmpl.verts + ref[mirror])

    def asym(v: np.ndarray) -> float:
        r = v.copy()
        r[:, 0] = 2.0 * cx - r[:, 0]
        return float(np.max(np.linalg.norm(r[mirror] - v, axis=1)))

    base_asym_sym = asym(sym_head)
    base_asym_tmpl = asym(tmpl.verts)
    assert base_asym_sym < 1e-12

    for tool in spec["tools"]:
        if tool["kind"] == "deviation":
            continue
        tid = tool["id"]
        for s in (float(tool["min"]), float(tool["max"])):
            out_sym = apply_tools(sym_head, spec, {tid: s})
            assert asym(out_sym) <= base_asym_sym + 1e-6, f"T4 FAIL (sym head) [{tid}] s={s}: asym={asym(out_sym):.2e}"

            out_tmpl = apply_tools(tmpl.verts, spec, {tid: s})
            assert asym(out_tmpl) <= base_asym_tmpl + 1e-6, (
                f"T4 FAIL (template) [{tid}] s={s}: asym={asym(out_tmpl):.6f} vs base={base_asym_tmpl:.6f}"
            )


def test_t5_no_artifacts_at_extremes_and_fitted_heads() -> None:
    """T5: Zero flipped faces, max normal delta < 35 deg, area ratio in [0.6, 1.6], no midline crossing, clearance > 1 mm."""
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()
    mirror = np.asarray(spec["mirror"], dtype=np.int64)

    # Test on FLAME template + 3 diverse synthetic fitted subjects (random FLAME shape coeffs)
    rng = np.random.default_rng(7)
    heads: list[tuple[str, np.ndarray]] = [("template", tmpl.verts)]
    for k in range(3):
        beta = rng.normal(0.0, 1.2, size=(300,)).astype(np.float32)
        beta[20:] *= 0.25
        v_sub = tmpl.verts + np.tensordot(tmpl.shape_dirs, beta, axes=([2], [0])).astype(np.float64)
        heads.append((f"subject_{k}", v_sub))

    for hname, head_v in heads:
        for tool in spec["tools"]:
            tid = tool["id"]
            test_vals = [float(tool["min"]), float(tool["max"])]
            if tool["kind"] == "deviation":
                # Test deviation on an artificially deviated nose (+3 mm)
                test_head = head_v.copy()
                test_head[tmpl.masks["nose"], 0] += 0.003
                test_vals = [100.0]
            else:
                test_head = head_v

            for s in test_vals:
                cur = apply_tools(test_head, spec, {tid: s})
                stats = evaluate_mesh_artifacts(
                    test_head,
                    cur,
                    tmpl.faces,
                    mirror,
                    active_idx=np.asarray(tool["idx"], dtype=np.int64),
                    alar_rim_l=ALAR_RIM_L,
                    alar_rim_r=ALAR_RIM_R,
                    columella_ids=COLUMELLA_CHAIN,
                )
                assert stats["flipped_faces"] == 0, f"T5 FAIL [{hname}/{tid} s={s}]: flipped={stats['flipped_faces']}"
                assert stats["max_normal_deg"] < 35.0, (
                    f"T5 FAIL [{hname}/{tid} s={s}]: max_normal_deg={stats['max_normal_deg']:.2f}"
                )
                assert 0.6 <= stats["min_area_ratio"] and stats["max_area_ratio"] <= 1.6, (
                    f"T5 FAIL [{hname}/{tid} s={s}]: area_ratio=[{stats['min_area_ratio']:.3f}, {stats['max_area_ratio']:.3f}]"
                )
                assert stats["midline_crossings"] == 0, (
                    f"T5 FAIL [{hname}/{tid} s={s}]: midline_crossings={stats['midline_crossings']}"
                )
                assert stats["min_alar_columella_mm"] > 1.0, (
                    f"T5 FAIL [{hname}/{tid} s={s}]: alar_col_mm={stats['min_alar_columella_mm']:.2f}"
                )

    # Also test realistic combined clinical edit on template (hump -3, proj +2, rot +10, tip_width -2, alar_base -2)
    combo = {
        "dorsal_hump": -3.0,
        "tip_projection": 2.0,
        "tip_rotation": 10.0,
        "tip_width": -2.0,
        "alar_base_width": -2.0,
    }
    cur_combo = apply_tools(tmpl.verts, spec, combo)
    stats_c = evaluate_mesh_artifacts(
        tmpl.verts,
        cur_combo,
        tmpl.faces,
        mirror,
        alar_rim_l=ALAR_RIM_L,
        alar_rim_r=ALAR_RIM_R,
        columella_ids=COLUMELLA_CHAIN,
    )
    assert stats_c["flipped_faces"] == 0
    assert stats_c["max_normal_deg"] < 35.0
    assert 0.6 <= stats_c["min_area_ratio"] and stats_c["max_area_ratio"] <= 1.6
    assert stats_c["midline_crossings"] == 0
    assert stats_c["min_alar_columella_mm"] > 1.0


def test_t6_boundary_and_pinned_regions() -> None:
    """T6: Zero displacement outside each tool's outer support ring and on eyes/eyeballs/lips/ears/scalp."""
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()

    for tool in spec["tools"]:
        tid = tool["id"]
        idx_set = set(int(i) for i in tool["idx"])
        outside = np.array([i for i in range(len(tmpl.verts)) if i not in idx_set], dtype=np.int64)
        base = tmpl.verts.copy()
        if tool["kind"] == "deviation":
            base[tmpl.masks["nose"], 0] += 0.003

        for s in (float(tool["min"]), float(tool["max"])):
            cur = apply_tools(base, spec, {tid: s})
            # Strict 0.0 outside support
            assert np.all(cur[outside] == base[outside]), f"T6 FAIL [{tid}]: motion outside support idx"
            # Strict 0.0 on hard-pinned anatomical regions (eyes, eyeballs, lips, ears, scalp, neck)
            pinned = np.where(tmpl.hard_pin_mask)[0]
            assert np.all(cur[pinned] == base[pinned]), f"T6 FAIL [{tid}]: hard-pinned region moved!"


def _vault_drop_mm(base_m: np.ndarray, cur_m: np.ndarray, mirror: np.ndarray, nose: np.ndarray) -> float:
    """Mean outward motion of the midline dorsum at 25-75 % of the person's own nasion-pronasale chord.

    This is the bony-cartilaginous vault where a dorsal hump sits. The window is wider than the tool's
    w = 1 plateau, so tapering neighbours count too and the check does not just restate the anchors.
    """
    from nosetools.landmarks import sagittal_chord_normal

    n, p = base_m[LANDMARKS["nasion"]], base_m[LANDMARKS["pronasale"]]
    nrm = sagittal_chord_normal(n, p)
    chord = p - n
    l2 = float(chord @ chord)
    vault = [
        i
        for i in nose
        if mirror[i] == i and 0.25 < float((base_m[i] - n) @ chord) / l2 < 0.75 and base_m[i, 2] > p[2] - 0.03
    ]
    assert vault, "T8: no midline dorsum vertices found in the 25-75 % chord window"
    return 1000.0 * float(np.mean([(cur_m[i] - base_m[i]) @ nrm for i in vault]))


_PROFILE_PINS = ("nasion", "pronasale", "alar_crease_l", "alar_crease_r")


def _profile_turns_deg(verts_m: np.ndarray) -> np.ndarray:
    """Signed turning angle (sagittal y-z plane) at each inner vertex of the midline profile chain."""
    from nosetools.landmarks import PROFILE_CHAIN

    pts = verts_m[PROFILE_CHAIN][:, 1:]
    a = pts[1:-1] - pts[:-2]
    b = pts[2:] - pts[1:-1]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return np.degrees(np.arctan2(cross, np.sum(a * b, axis=1)))


def test_t8_clinical_hump_on_subjects() -> None:
    """T8: dorsal_hump lowers the vault by the slider value and keeps the profile smooth (no notch, no tip beak).

    - vault drop within 15 % of the slider (rhinion alone dropped the profile only ~1 mm at -4 mm);
    - no profile vertex turns sharper by more than 20 deg at -4 mm (the full-ridge anchor down to the
      supratip made the pinned tip pop out by 25-31 deg).
    """
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()
    mirror = np.asarray(spec["mirror"], dtype=np.int64)
    nose = np.asarray(tmpl.masks["nose"], dtype=np.int64)
    rng = np.random.default_rng(11)
    heads = [tmpl.verts.astype(np.float64)]
    for _ in range(4):
        beta = rng.normal(0.0, 2.0, size=(300,))
        beta[30:] *= 0.3
        heads.append(tmpl.verts + np.tensordot(tmpl.shape_dirs, beta, axes=([2], [0])).astype(np.float64))
    pins = [LANDMARKS[k] for k in _PROFILE_PINS]
    for k, head in enumerate(heads):
        turns0 = _profile_turns_deg(head)
        for s in (-4.0, -2.0, 2.0):
            cur = apply_tools(head, spec, {"dorsal_hump": s})
            assert np.all(cur[pins] == head[pins]), f"T8 FAIL head{k} s={s}: nasion/tip/alar base moved"
            drop = _vault_drop_mm(head, cur, mirror, nose)
            err = abs(drop - s) / abs(s)
            assert err <= 0.15, f"T8 FAIL head{k} s={s}: vault moved {drop:.2f} mm (err {err:.0%})"
            kink = float(np.max(np.abs(_profile_turns_deg(cur) - turns0))) * abs(4.0 / s)
            assert kink <= 20.0, f"T8 FAIL head{k} s={s}: profile kink {kink:.1f} deg per 4 mm (limit 20)"


def test_t9_supratip_smooth_break() -> None:
    """T9: supratip forms a soft break above the tip, not a pit: profile kink <= 20 deg per 2 mm, tip pinned.

    Anchoring the vertex 4 mm above the pinned pronasale folded the profile by ~40 deg per 2 mm.
    """
    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = _get_spec()
    tool = next(t for t in spec["tools"] if t["id"] == "supratip")
    d = np.asarray(tool["direction"], dtype=np.float64)
    rng = np.random.default_rng(11)
    heads = [tmpl.verts.astype(np.float64)]
    for _ in range(4):
        beta = rng.normal(0.0, 2.0, size=(300,))
        beta[30:] *= 0.3
        heads.append(tmpl.verts + np.tensordot(tmpl.shape_dirs, beta, axes=([2], [0])).astype(np.float64))
    pins = [LANDMARKS[k] for k in _PROFILE_PINS]
    a = int(tool["anchor"])
    for k, head in enumerate(heads):
        turns0 = _profile_turns_deg(head)
        for s in (-2.0, -1.0, 2.0):
            cur = apply_tools(head, spec, {"supratip": s})
            assert np.all(cur[pins] == head[pins]), f"T9 FAIL head{k} s={s}: nasion/tip/alar base moved"
            moved = 1000.0 * float((cur[a] - head[a]) @ d)
            assert abs(moved - s) <= 0.01, f"T9 FAIL head{k} s={s}: anchor moved {moved:.3f} mm"
            kink = float(np.max(np.abs(_profile_turns_deg(cur) - turns0))) * abs(2.0 / s)
            assert kink <= 20.0, f"T9 FAIL head{k} s={s}: profile kink {kink:.1f} deg per 2 mm (limit 20)"
