const DEGREES_TO_RADIANS = Math.PI / 180;

export function prepareDeformations(original, flameIds, definitions) {
  const offsetsById = new Map();
  for (let vertex = 0; vertex < flameIds.count; vertex++) {
    const id = flameIds.getX(vertex);
    if (!offsetsById.has(id)) offsetsById.set(id, []);
    offsetsById.get(id).push(vertex * 3);
  }

  return definitions.map((tool) => {
    const offsets = tool.vertices.map((id) => offsetsById.get(id) ?? []);
    if (tool.kind === "translate") return { ...tool, offsets };

    const axisLength = Math.hypot(...tool.axis);
    if (!axisLength) throw new Error("Dönme ekseni sıfır olamaz.");
    const axis = tool.axis.map((component) => component / axisLength);
    const pivotOffset = offsetsById.get(tool.pivot)?.[0];
    if (!Array.isArray(tool.pivot) && pivotOffset === undefined) {
      throw new Error("Dönme merkezi modelde bulunamadı.");
    }
    const pivot = Array.isArray(tool.pivot) ? tool.pivot : original.slice(pivotOffset, pivotOffset + 3);
    return { ...tool, offsets, axis, pivot };
  });
}

export function deformPositions(target, original, tools, values) {
  target.set(original);
  for (const [index, tool] of tools.entries()) {
    const value = values[index];
    if (!value) continue;
    for (const [entry, offsets] of tool.offsets.entries()) {
      const weightedValue = value * tool.weights[entry];
      for (const offset of offsets) {
        if (tool.kind === "translate") {
          const direction = tool.direction[entry];
          target[offset] += weightedValue * direction[0];
          target[offset + 1] += weightedValue * direction[1];
          target[offset + 2] += weightedValue * direction[2];
          continue;
        }

        const [px, py, pz] = tool.pivot;
        const [ax, ay, az] = tool.axis;
        const x = original[offset] - px;
        const y = original[offset + 1] - py;
        const z = original[offset + 2] - pz;
        const angle = weightedValue * DEGREES_TO_RADIANS;
        const sine = Math.sin(angle);
        const cosine = Math.cos(angle);
        const axial = (ax * x + ay * y + az * z) * (1 - cosine);

        // Rodrigues dönüşünü orijinal konumda hesapla, yalnız farkını biriktir.
        target[offset] += x * (cosine - 1) + (ay * z - az * y) * sine + ax * axial;
        target[offset + 1] += y * (cosine - 1) + (az * x - ax * z) * sine + ay * axial;
        target[offset + 2] += z * (cosine - 1) + (ax * y - ay * x) * sine + az * axial;
      }
    }
  }
}
