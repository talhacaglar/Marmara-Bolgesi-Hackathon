"""T7 Python <-> JS parity test executing real `web/js/deformer.js` in Node.js ESM."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from nosetools.build_tools import build_tools_spec
from nosetools.deform import apply_tools, load_tools_spec
from nosetools.geometry_ops import DEFAULT_ASSETS_DIR, REPO_ROOT, load_flame_template
from nosetools.landmarks import compute_metrics

TOOLS_JSON_PATH = REPO_ROOT / "web" / "tools.json"
DEFORMER_JS_PATH = REPO_ROOT / "web" / "js" / "deformer.js"


NODE_HARNESS = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [,, deformerPath, payloadPath, outPath] = process.argv;
const { FlameDeformer } = await import(pathToFileURL(deformerPath).href);
const payload = JSON.parse(fs.readFileSync(payloadPath, 'utf8'));

function makeAttr(arr, itemSize) {
  return {
    array: arr,
    itemSize,
    count: Math.floor(arr.length / itemSize),
    needsUpdate: false,
    constructor: function(newArr, sz) {
      return makeAttr(newArr, sz);
    },
  };
}

function makeMesh(posArr, flameIdsArr, indexArr) {
  const attrs = {
    position: makeAttr(new Float32Array(posArr), 3),
    _flame_id: makeAttr(new Float32Array(flameIdsArr), 1),
  };
  return {
    geometry: {
      attributes: attrs,
      index: { array: new Uint32Array(indexArr) },
      setAttribute(name, attr) { attrs[name] = attr; },
    },
  };
}

const beforeMesh = makeMesh(payload.pos, payload.flameIds, payload.indices);
const afterMesh = makeMesh(payload.pos, payload.flameIds, payload.indices);

const deformer = new FlameDeformer();
deformer.setSpec(payload.spec);
deformer.attachMeshes(beforeMesh, afterMesh, { metersToMesh: 1.0, meshToMeters: 1.0 });

const results = [];
for (const vec of payload.vectors) {
  const res = deformer.applyValues(vec);
  // Check seam-split vertices share identical deformed positions and normals
  const posArr = afterMesh.geometry.attributes.position.array;
  const normArr = afterMesh.geometry.attributes.normal.array;
  const fids = payload.flameIds;
  let maxSeamPosDiff = 0;
  let maxSeamNormDiff = 0;
  const firstSeen = new Map();
  for (let i = 0; i < fids.length; i += 1) {
    const fid = fids[i];
    if (!firstSeen.has(fid)) {
      firstSeen.set(fid, i);
    } else {
      const j = firstSeen.get(fid);
      for (let c = 0; c < 3; c += 1) {
        const dp = Math.abs(posArr[i * 3 + c] - posArr[j * 3 + c]);
        const dn = Math.abs(normArr[i * 3 + c] - normArr[j * 3 + c]);
        if (dp > maxSeamPosDiff) maxSeamPosDiff = dp;
        if (dn > maxSeamNormDiff) maxSeamNormDiff = dn;
      }
    }
  }
  results.push({
    topo: Array.from(deformer.curTopo),
    metrics: res.metrics,
    elapsedMs: res.elapsedMs,
    maxSeamPosDiff,
    maxSeamNormDiff,
  });
}

fs.writeFileSync(outPath, JSON.stringify({ results }), 'utf8');
"""


def test_t7_python_js_parity_and_uv_seam_continuity() -> None:
    """T7: Real web/js/deformer.js matches Python apply_tools within 1e-5 m and has 0.0 seam split."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required for T7 live JS parity verification"

    tmpl = load_flame_template(DEFAULT_ASSETS_DIR)
    spec = load_tools_spec(TOOLS_JSON_PATH) if TOOLS_JSON_PATH.exists() else build_tools_spec(DEFAULT_ASSETS_DIR)

    # Create a deviated test mesh with simulated split UV seam vertices on 80 nose vertices
    base_topo = tmpl.verts.copy()
    base_topo[tmpl.masks["nose"], 0] += 0.0025  # +2.5 mm deviation so deviation tool is also exercised

    seam_verts = tmpl.masks["nose"][:80].tolist()
    flame_ids = list(range(len(base_topo))) + seam_verts
    split_pos = np.vstack([base_topo, base_topo[seam_verts]]).astype(np.float32)

    rng = np.random.default_rng(2026)
    vectors: list[dict[str, float]] = [
        # 1. Exact zero state
        {t["id"]: 0.0 for t in spec["tools"]},
        # 2. Realistic combined core edit
        {
            "dorsal_hump": -2.5,
            "tip_projection": 2.0,
            "tip_rotation": 10.5,
            "tip_width": -1.8,
            "alar_base_width": -2.2,
            "dorsal_width": -1.2,
        },
    ]
    # 3..7. Five random full-tool vectors (including rotation + deviation + all linear tools)
    for _ in range(5):
        vec = {}
        for t in spec["tools"]:
            vec[t["id"]] = round(float(rng.uniform(t["min"], t["max"])), 2)
        vectors.append(vec)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        harness_path = tmp / "run_parity.mjs"
        payload_path = tmp / "payload.json"
        out_path = tmp / "out.json"

        harness_path.write_text(NODE_HARNESS, encoding="utf-8")
        payload = {
            "spec": spec,
            "pos": split_pos.ravel().tolist(),
            "flameIds": flame_ids,
            "indices": tmpl.faces.ravel().tolist(),
            "vectors": vectors,
        }
        payload_path.write_text(json.dumps(payload), encoding="utf-8")

        proc = subprocess.run(
            [node_bin, str(harness_path), str(DEFORMER_JS_PATH), str(payload_path), str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Node harness failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        js_out = json.loads(out_path.read_text(encoding="utf-8"))["results"]

    assert len(js_out) == len(vectors)
    for idx, (vec, js_res) in enumerate(zip(vectors, js_out)):
        py_topo = apply_tools(base_topo.astype(np.float32), spec, vec)
        js_topo = np.asarray(js_res["topo"], dtype=np.float64).reshape(5023, 3)

        max_diff_m = float(np.max(np.abs(py_topo - js_topo)))
        assert max_diff_m < 1e-5, f"T7 FAIL vector #{idx}: max_diff_m={max_diff_m:.2e} >= 1e-5"

        # Zero UV seam separation in position and seam-aware normals
        assert js_res["maxSeamPosDiff"] == 0.0, f"T7 FAIL seam pos split: {js_res['maxSeamPosDiff']}"
        assert js_res["maxSeamNormDiff"] == 0.0, f"T7 FAIL seam normal crease: {js_res['maxSeamNormDiff']}"

        # Clinical metrics parity
        py_metrics = compute_metrics(py_topo, spec["landmarks"])
        js_metrics = js_res["metrics"]
        for k in ("lengthMm", "projectionMm", "goodeRatio", "nasofrontalDeg", "nasolabialDeg"):
            assert abs(float(py_metrics[k]) - float(js_metrics[k])) < 1e-3, (
                f"T7 FAIL metric {k} vec #{idx}: py={py_metrics[k]} vs js={js_metrics[k]}"
            )
