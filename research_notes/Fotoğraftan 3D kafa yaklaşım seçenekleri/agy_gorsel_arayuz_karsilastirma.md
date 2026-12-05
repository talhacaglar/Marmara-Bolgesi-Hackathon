# Visual & Interactive 3D Research Notes — Photo-Based 3D Nose Simulation (Dec 2026)

> Scope: Web 3D stack, real-time nose deformation & export, dual-view/curtain before-after comparison, photographic texture realism, clinical overlays & sheet export, doctor-patient UX, and a 4–5h implementation architecture (as of Dec 6, 2026). All npm versions, licenses, and Three.js source internals below were verified directly against the npm registry and GitHub source trees on Dec 6, 2026.

---

## 1. Web 3D Stack Choice (Late 2026)

### Ecosystem Snapshot (Verified Dec 2026)

| Engine / Library | Latest Version (Release Date) | License | Primary Source | 6h Build Feasibility |
| :--- | :--- | :--- | :--- | :--- |
| **Three.js** (`three`) | `0.187.0` (2026-10-30) | MIT | https://github.com/mrdoob/three.js/releases/tag/r187 | **High (Recommended)** |
| **React Three Fiber + Drei** (`@react-three/fiber`, `@react-three/drei`) | `9.8.2` (2026-10-14) / `10.7.9` (2026-09-25) | MIT | https://github.com/pmndrs/react-three-fiber | **Medium** (adds abstraction friction for custom scissor & snapshot passes) |
| **Babylon.js** (`@babylonjs/core`) | `9.38.1` (2026-12-01) | Apache-2.0 | https://github.com/BabylonJS/Babylon.js/releases/tag/9.38.1 | **Medium** (heavier API surface; slower for single-dev 5h sprint unless already known) |
| **Google `<model-viewer>`** (`@google/model-viewer`) | `4.4.0` (2026-10-09) | Apache-2.0 | https://github.com/google/model-viewer/releases/tag/v4.4.0 | **Not Feasible** (lacks interactive morph-weight API, scissor split, custom heatmap) |
| **PlayCanvas** (`playcanvas`) | `2.24.3` (2026-11-23) | MIT | https://github.com/playcanvas/engine | **Low–Medium** (game-engine ergonomics, smaller clinical/tool snippet ecosystem) |
| **Filament.js** (`filament`) | `1.53.4` (npm stale: 2024-08-09) | Apache-2.0 | https://github.com/google/filament | **Low** (WASM C++ bindings, custom material compiler `matc`, slow iteration) |

### Key Technical Evaluation

- **Three.js `0.187.0` (Vanilla engine inside React UI shell) vs. R3F:**
  - **Pros (Vanilla Three.js + React):** Direct imperative control over `renderer.setScissor()` / `setViewport()`, zero React reconciliation inside `requestAnimationFrame`, deterministic synchronous 12-pass offscreen rendering for the 6-view sheet export, native access to `GLTFExporter`, `RoomEnvironment`, `Line2`, `NeutralToneMapping`, and r187's EON rough diffuse BRDF (`MeshPhysicalMaterial.diffuseRoughness`) ([Three.js r187](https://github.com/mrdoob/three.js/releases/tag/r187), [MeshPhysicalMaterial.js](https://github.com/mrdoob/three.js/blob/r187/src/materials/MeshPhysicalMaterial.js)).
  - **Cons (Vanilla Three.js):** Manual `ResizeObserver` and `.dispose()` lifecycle management (~30 lines of boilerplate).
  - **R3F + Drei pitfalls for this exact app:** Drei `<View>` manages DOM-tracked scissors via React portals, which adds friction for a dynamic pixel-accurate curtain wipe, synchronised twin-camera side-by-side rendering, and synchronous multi-camera PNG export; putting high-frequency slider or curtain coordinates into React state causes frame drops ([Drei docs](https://github.com/pmndrs/drei)).
- **Why `<model-viewer>` `4.4.0` is disqualified:** Inspecting `packages/model-viewer/src/features/scene-graph/model.ts` and `animation.ts` confirms its public Scene Graph API does **not** expose direct `morphTargetInfluences` manipulation, arbitrary scissor-based dual-scene comparison sharing one camera, or custom per-vertex heatmap shaders ([model-viewer scene-graph](https://github.com/google/model-viewer/blob/master/packages/model-viewer/src/features/scene-graph/model.ts)).
- **Why Babylon.js `9.38.1` is second place:** Strong Apache-2.0 commercial license, native WebGPU, Inspector v2, and OpenUSD support ([Babylon.js What's New](https://doc.babylonjs.com/whats-new)), but its larger API surface, Babylon-specific coordinate conventions (left-handed by default unless `useRightHandedSystem = true`), and lack of a lightweight drop-in equivalent to Three.js's `webgl_multiple_scenes_comparison` + `camera-controls` slow down a 4–5h build.

### WebGL2 vs. WebGPU on Laptops (Dec 2026)

From the W3C `gpuweb` Implementation Status matrix ([gpuweb Implementation Status](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status)):
- **Chromium (Chrome/Edge):** Default-enabled on Windows x64, macOS, ChromeOS (since Chrome 113). On **Linux**, enabled by default only for **Intel Gen12+ (Chrome 144)** and **NVIDIA driver 535.183.01+ on Wayland (Chrome 147)**; **X11, AMD, and older drivers still require command-line flags** (`--enable-unsafe-webgpu --use-angle=vulkan`).
- **Firefox:** Default-enabled on Windows (141) and Apple Silicon macOS (145/147). **Linux remains Nightly-only** (not enabled in Stable/Beta as of late 2026).
- **Safari:** Default-enabled on macOS 26 / iOS 26+.
- **Verdict — Use `THREE.WebGLRenderer` (WebGL2), NOT `WebGPURenderer`:**
  - Development machines are **Linux + RTX 4060**, and judges' laptops may run Linux X11, Firefox, or older Windows/Intel drivers. `WebGLRenderer` (WebGL2) has ~99% laptop coverage, zero async device-init edge cases, mature `GLTFExporter` / `Line2` / `DataArrayTexture` morph target support, and handles 5k–80k vertex single-head scenes at locked 60–120 FPS effortlessly on integrated GPUs and RTX 4060 alike.
- **Known Three.js `0.187.0` Pitfalls:**
  - **r187 breaking change:** `WebGLRenderer.setViewport()` and `setScissor()` no longer multiply by `pixelRatio` when a `WebGLRenderTarget` is bound (`getTargetPixelRatio()` returns `_currentRenderTarget === null ? _pixelRatio : 1`) ([Three.js Migration Guide 186→187](https://github.com/mrdoob/three.js/wiki/Migration-Guide#186--187), [WebGLRenderer.js](https://github.com/mrdoob/three.js/blob/r187/src/renderers/WebGLRenderer.js)).
  - **r187 breaking change:** `CubeUVReflectionMapping` was removed; PMREM now uses cube render targets natively (keep using `PMREMGenerator.fromScene(new RoomEnvironment())` — it works out of the box).
  - **Common API bug:** Max anisotropy lives on `renderer.capabilities.getMaxAnisotropy()`, not `renderer.getMaxAnisotropy()`.

---

## 2. Interactive Nose Deformation & Model Export

### Comparison of Deformation Architectures (5k–80k Vertices)

Note: **FLAME 2023 Open** has **5,023 vertices** (~9,976 faces), of which the nose region mask contains only ~400–800 vertices. However, subdivided or detail-reconstructed head meshes can reach 50k–80k vertices.

| Method | GPU/CPU Cost (5k verts) | GPU/CPU Cost (80k verts) | Normal Recalc | Exact mm & Nonlinear Rotation | Heatmap & Landmarks | Export Compatibility | 6h Feasibility |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. glTF Morph Targets (GPU `DataArrayTexture`)** | `<0.1 ms` | `<0.5 ms` | Precomputed `NORMAL` morph deltas on GPU (`<0.2 ms`) | Linear tools: exact; ±15° rotation needs 2 half-range targets (see below) | Need parallel CPU sum or shader delta for mm heatmap | Native glTF 2.0 `targets` + `weights` | **High** |
| **B. CPU Vertex Buffer Update** | `<0.4 ms` (all 5k) / `<0.1 ms` (nose mask only) | **15–40+ ms** (`computeVertexNormals` drops to 15–25 FPS) | Exact per-triangle normals (fast on 5k or nose-subset only) | **Exact** (supports exact Rodrigues rotation & deviation correction) | **Trivial**: exact `Δp` and updated landmarks in JS | Trivial: exported mesh has baked positions | **High (if ≤10k verts / FLAME)**; **Low (if 80k verts)** |
| **C. Custom Vertex Shader (`onBeforeCompile` / TSL)** | `<0.1 ms` | `<0.3 ms` | Hard (requires analytical Jacobian or neighbor lookup) | Exact math possible in GLSL | Easy in shader, but must duplicate math on CPU for landmarks/angles | **Broken** with `GLTFExporter` (must duplicate on CPU to bake) | **Low** (unnecessary complexity) |

### Deep-Dive Findings (Verified Against Three.js r187 & glTF 2.0 Spec)

1. **No 8-Target Limit in WebGL2 Three.js:** Inspecting `src/renderers/webgl/WebGLMorphtargets.js` and `morphtarget_vertex.glsl.js` in Three.js r187 confirms that all morph targets (`position`, `normal`, `color`) are packed into a single `Float32Array` **`DataArrayTexture`** (`sampler2DArray`) where each texture layer is one morph target, sampled via `texelFetch(morphTargetsTexture, ivec3(x, y, i), 0)` ([WebGLMorphtargets.js](https://github.com/mrdoob/three.js/blob/r187/src/renderers/webgl/WebGLMorphtargets.js), [morphtarget_vertex.glsl.js](https://github.com/mrdoob/three.js/blob/r187/src/renderers/shaders/ShaderChunk/morphtarget_vertex.glsl.js)). Zero-influence targets are skipped (`if (morphTargetInfluences[i] != 0.0)`). All 12 nose tools (6 core + 6 optional) fit comfortably inside WebGL2's minimum `MAX_ARRAY_TEXTURE_LAYERS >= 256` limit.
2. **Negative & Unbounded Weights Work for Exact mm Semantics:**
   - The glTF 2.0 specification defines **1 linear unit = 1 meter** (`1 mm = 0.001` units) ([glTF 2.0 Spec](https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/Specification.adoc)).
   - The glTF 2.0 `mesh.schema.json` defines `weights` as `"items": {"type": "number"}` with **no `[0, 1]` clamp** ([mesh.schema.json](https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/schema/mesh.schema.json)).
   - `GLTFLoader` sets `geometry.morphTargetsRelative = true` ([GLTFLoader.js L2513](https://github.com/mrdoob/three.js/blob/r187/examples/jsm/loaders/GLTFLoader.js)), which makes `morphTargetBaseInfluence = 1` in Three.js so `p = p_base + sum(delta_i * weight_i)`.
   - Therefore, storing each linear tool's morph target as a **+1 mm unit delta (`0.001 m` peak at the control landmark, smoothly feathered via geodesic/Gaussian falloff to 0 at nose mask boundary)** makes `mesh.morphTargetInfluences[i] = sliderValueMm` **exact in millimeters** (e.g., dorsal hump `-4.0` to `+2.0`, tip projection `-4.0` to `+4.0`).
3. **Critical Nonlinear Trap — Tip Rotation (±15°):**
   - A single signed linear morph target fails geometrically for ±15° rotation. At radius $r = 20\text{ mm}$ from the subnasale/alar pivot to pronasale:
     - A pure tangent delta scaled by $\theta = \pm 15^\circ = 0.2618\text{ rad}$ inflates nasal projection by $r(\sqrt{1+\theta^2}-1) \approx +0.67\text{ mm}$.
     - A chord delta baked at $+15^\circ$ and negated for $-15^\circ$ reverses the inward cosine pullback, adding $+2r(1-\cos 15^\circ) \approx +1.36\text{ mm}$ false outward projection.
   - **Fix (Two options):**
     - *If using glTF morph targets:* Split tip rotation into **two non-negative half-range targets**: `tip_rotation_up` (baked at exact Rodrigues $+15^\circ$, weight $w_+ = \max(0, \theta)/15$) and `tip_rotation_down` (baked at exact Rodrigues $-15^\circ$, weight $w_- = \max(0, -\theta)/15$). Mid-range chord error at $7.5^\circ$ drops to $\le 0.08\text{ mm}$ — visually imperceptible.
     - *If mesh is 5,023-vertex FLAME:* Computing exact Rodrigues rotation + linear deltas on the CPU for the ~600 masked nose vertices and recomputing normals only for faces touching the nose mask takes `<0.3 ms` in JS and guarantees exact geometry for all 12 tools simultaneously.
4. **Recomputing Normals:**
   - With morph targets, precompute per-target `NORMAL` deltas (`n_deformed - n_base`) when the backend builds the GLB. Three.js blends them on GPU (`morphnormal_vertex.glsl.js`) at 2× morph-texture width (`vertexDataCount = 2`), keeping lighting crisp as a dorsal hump is flattened or tip is rotated.
   - If deforming on CPU on a 5k FLAME mesh, `geometry.computeVertexNormals()` takes `<0.5 ms` (or `<0.1 ms` if scoped to the nose face indices). On a 50k–80k mesh, **never** call `computeVertexNormals()` inside `requestAnimationFrame` — debounce it on `pointerup` or use GPU morph normals instead.

### Exporting with `GLTFExporter` (Three.js r187 Source Audit)

Verified from `examples/jsm/exporters/GLTFExporter.js` ([GLTFExporter.js](https://github.com/mrdoob/three.js/blob/r187/examples/jsm/exporters/GLTFExporter.js)):
- **Actual options (L648–657):** `{ binary: true, trs: false, onlyVisible: true, maxTextureSize: Infinity, animations: [], includeCustomExtensions: false, copyright: null }`. (Note: `embedImages` is **not** a valid option in r187 — `binary: true` always embeds textures into the `.glb` BIN chunk.)
- **Morph targets export (L1995–2093):** Automatically exports `POSITION` and `NORMAL` morph targets, converts absolute morph attributes to glTF relative deltas if `!geometry.morphTargetsRelative`, writes `meshDef.weights` from `mesh.morphTargetInfluences`, and writes `meshDef.extras.targetNames` from `mesh.morphTargetDictionary`.
- **Verified Pitfalls:**
  1. **Material restriction (L1660, L2951):** Only `MeshStandardMaterial` (incl. `MeshPhysicalMaterial`) and `MeshBasicMaterial` (exported via `KHR_materials_unlit`) export cleanly. Custom `ShaderMaterial` (e.g., heatmap) or `MeshPhongMaterial` triggers warnings and loses PBR/texture bindings.
  2. **Shared geometry cache bug (L2044, L2072):** If Before and After meshes share a `BufferGeometry` instance, `GLTFExporter` can conflate cached morph attributes. Always export a single clean mesh (not a comparison group).
  3. **Texture pitfalls (L1433–1594):** `DataTexture` only supports `RGBAFormat`; external images must be CORS-clean; set `map.colorSpace = THREE.SRGBColorSpace` before export.
  4. **Competition requirement shortcut:** The hackathon asks to *"export the **unedited** textured model plus a JSON list of applied changes."* Keep the exact original `.glb` `ArrayBuffer` returned by the reconstruction backend in memory and download it directly (`new Blob([rawGlbBuffer], { type: 'model/gltf-binary' })`) for guaranteed zero-re-encoding loss, and optionally offer a second button ("Export Edited GLB") using `GLTFExporter` with `{ binary: true }` on a cleanly cloned mesh.

---

## 3. Before / After Comparison With the Same Camera

### Two Canvases vs. One Renderer With Scissor Viewports

| Approach | WebGL Contexts | VRAM (Textures + Mesh) | Camera Sync | 6h Build Complexity |
| :--- | :--- | :--- | :--- | :--- |
| **Single `WebGLRenderer` + `setScissor` / `setViewport`** | **1** | **1×** (shared texture + GPU resources) | **Exact** (identical `camera` object in same frame) | **Low (Recommended)** |
| **Two `<canvas>` / Two `WebGLRenderer`s** | 2 (risks browser 8–16 context cap during HMR/reloads) | 2× (cannot share WebGL textures across contexts) | Requires event forwarding; 1-frame lag risk on resize | Medium |

- **Side-by-Side Mode (Same Camera, Single Renderer):**
  - Set `renderer.autoClear = false; renderer.setScissorTest(true);`.
  - Compute `halfW = Math.floor(W / 2)`, set `camera.aspect = halfW / H; camera.updateProjectionMatrix();`.
  - Left half (`Before`): `setViewport(0, 0, halfW, H); setScissor(0, 0, halfW, H); renderer.clear(); renderer.render(sceneBefore, camera);`.
  - Right half (`After`): `setViewport(halfW, 0, W - halfW, H); setScissor(halfW, 0, W - halfW, H); renderer.clear(); renderer.render(sceneAfter, camera);`.
  - Attach `camera-controls` to the outer canvas container so dragging on **either** side orbits both Before and After identically.

### Curtain / Slider Comparison Implementations

| Technique | Pros | Cons | 6h Feasibility |
| :--- | :--- | :--- | :--- |
| **1. `setScissor` + `setScissorTest(true)`** ([webgl_multiple_scenes_comparison.html](https://threejs.org/examples/webgl_multiple_scenes_comparison.html)) | Pixel-sharp vertical split; full-canvas `setViewport(0,0,W,H)` keeps zero aspect distortion; works natively with MSAA & `NeutralToneMapping`; zero extra VRAM; ~25 LOC. | DOM overlays (`CSS2DRenderer`) need matching CSS `clip-path: inset(...)` to clip along the curtain; incompatible with full-screen `EffectComposer` passes unless run twice. | **High (Recommended)** |
| **2. Stencil Buffer** | Supports arbitrary non-rectangular mask shapes. | Unnecessary state-machine complexity for a straight vertical wipe. | Medium (overkill) |
| **3. 3D Clipping Planes (`localClippingEnabled`)** | Built into Three.js materials. | **Wrong abstraction:** cuts in 3D world space (exposes hollow mesh interior / backfaces at the seam) and must recompute plane orientation relative to camera every frame. | **Low (Avoid)** |
| **4. Dual `WebGLRenderTarget` + Fullscreen Mix Shader** | Supports soft/feathered wipe, alpha cross-fade, and post-processing. | 2× full-res MSAA render targets (`samples: 4`), extra blit quad, manual tone-mapping & sRGB output pass, plus r187 `setViewport` pixel-ratio nuance. | Medium (only needed for alpha cross-fade) |

- **Critical Curtain Interaction Detail (verified from Three.js example):** Bind `pointerdown` on the divider handle, call `handle.setPointerCapture(e.pointerId)`, set `controls.enabled = false` during drag and restore `controls.enabled = true` on `pointerup`, and set CSS `touch-action: none` on the handle and canvas so touch screens never scroll the page mid-drag ([webgl_multiple_scenes_comparison.html](https://github.com/mrdoob/three.js/blob/r187/examples/webgl_multiple_scenes_comparison.html)).

### Six Fixed Standard Rhinoplasty Cameras & Basal-View Gimbal Trap

Assume head is centered on the nose/face center $\mathbf{c}$ (glTF standard: `+Y` up, `+Z` front, `+X` patient's left), bounding sphere radius $R \approx 0.12\text{ m}$ (`120 mm`), and portrait camera vertical FOV = **`35°`** (equivalent to ~55–70 mm lens; avoids the wide-angle "big nose" distortion of default `50°–75°` FOV). Camera orbit distance $d \approx 0.45\text{–}0.55\text{ m}$.

| Preset View | Azimuth ($\phi$) | Polar Angle ($\theta$ from `+Y`) | Clinical Role |
| :--- | :--- | :--- | :--- |
| **1. Front (0°)** | `0°` | `90°` (eye level) | Symmetry, dorsal width, alar width, deviation |
| **2. Right Oblique (+45°)** | `+45°` | `90°` | 3/4 nasal contour, tip definition, hump transition |
| **3. Left Oblique (−45°)** | `−45°` | `90°` | Contralateral 3/4 symmetry check |
| **4. Right Profile (+90°)** | `+90°` | `90°` | Dorsal hump, radix, tip projection, rotation, length |
| **5. Left Profile (−90°)** | `−90°` | `90°` | Contralateral lateral profile |
| **6. Bottom / Basal (Submentovertex)** | `0°` | **`162°–168°`** (72°–78° below horizontal) | Nostril symmetry, alar base width, alar flare, columella |

- **Gimbal-lock pitfall on the Bottom view:** Spherical orbit controllers (`OrbitControls` and `camera-controls`) experience up-vector singularity at exact `polarAngle = Math.PI` (`180°`). Set `controls.maxPolarAngle = Math.PI - 0.12` (~`173°`) and place the Basal preset at **`165°`** (`~75°` below horizontal) — this matches real clinical basal rhinoplasty photography (tip projected near the glabella/brow line) without any camera flip.

### Smooth Animated Camera Transitions (`camera-controls`)

- **`camera-controls` `3.1.2`** (MIT, [yomotsu/camera-controls](https://github.com/yomotsu/camera-controls)):
  - Supports `controls.setLookAt(px, py, pz, tx, ty, tz, true)` and `controls.rotateTo(azimuth, polar, true)` with critically damped transitions (`controls.smoothTime = 0.25`, `controls.draggingSmoothTime = 0.125`), `controls.fitToBox(headMesh, false)` for automatic framing regardless of head scale, and native multi-touch pinch/orbit.
  - User dragging automatically interrupts an in-flight camera preset animation (no fighting the user).
- **Tool → Reference Camera Auto-Focus Mapping:**
  - *Dorsal hump, tip projection, tip rotation, radix, nose length, columella show, supratip:* → **Right Profile (+90°)** (or keep current ±90° side if user is already viewing left profile).
  - *Tip width, alar base width, alar flare:* → **Bottom (Basal)** (or Front 0°; basal is best for alar base/flare, front/basal for tip width).
  - *Dorsal width, deviation correction:* → **Front (0°)**.
  - Add a subtle **"Auto-focus view" toggle** (ON by default) in the toolbar so a surgeon inspecting a hump edit from 45° oblique can lock the camera when desired.

---

## 4. Rendering Realism for a Photo-Baked Texture

### Why Scanned Heads Look Plastic — and the Double-Lighting Trap

Smartphone reconstruction bakes room shadows, ambient occlusion (nostril interiors, alar creases), and skin oil speculars directly into the albedo texture. If you illuminate that texture with strong directional key lights + high-contrast HDRI, **double-lighting** occurs: real-time shadows stack onto baked shadows (turning under-nose/eye sockets muddy grey-brown) while synthetic glossy speculars sit on top of baked photo highlights, creating a waxy/plastic mannequin look ([Sketchfab Delighting](https://sketchfab.com), [LeePerrySmith Three.js demo](https://threejs.org/examples/webgl_materials_normalmap.html)).

### Unlit vs. Lit Material Trade-Off

- **Pure Unlit (`MeshBasicMaterial`):**
  - *Pros:* Exact 1:1 photo color fidelity; zero double-lighting; looks photorealistic at the original capture angles.
  - *Cons:* **Breaks 3D edit legibility!** When you reduce a dorsal hump or narrow a nasal tip in unlit mode, shading on the surface never updates — edits are only visible on the outer silhouette and look flat/broken in frontal & 45° views.
- **Recommended Solution — Soft Studio PBR (`MeshPhysicalMaterial` + EON Rough Diffuse):**
  - Use **`MeshPhysicalMaterial`** configured for matte-satin organic skin rather than plastic:
    - `metalness: 0.0`
    - `roughness: 0.68` (range `0.62–0.78`; never `<0.45` without a pore-level roughness map, or smooth low-poly FLAME looks like wet plastic)
    - **`diffuseRoughness: 0.45`** — **new in Three.js r187** (`WebGLRenderer` implements Portsmouth et al. 2025 *"EON: A Practical Energy-Preserving Rough Diffuse BRDF"* in `lights_physical_pars_fragment.glsl.js` [JCGT 2025](https://jcgt.org/published/0014/01/06/), [Three.js r187](https://github.com/mrdoob/three.js/blob/r187/src/renderers/shaders/ShaderChunk/lights_physical_pars_fragment.glsl.js)). EON flattens harsh Lambertian terminator falloff on rough organic surfaces, immediately making matte skin look more natural than standard Lambert.
    - `sheen: 0.18`, `sheenRoughness: 0.65`, `sheenColor: 0xffe8dc` — cheap approximation of facial vellus hair ("peach fuzz") softening grazing-angle contours.
    - `clearcoat: 0.0` (avoid clearcoat on a 5k mesh without micro-normal maps; it creates glossy doll reflections).
  - **Low-contrast Studio Lighting Rig (prevents double-lighting while revealing nose geometry edits):**
    - `RoomEnvironment` (`three/addons/environments/RoomEnvironment.js`) prefiltered via `PMREMGenerator` assigned to `scene.environment`, with **`scene.environmentIntensity = 0.45`** (soft wrap-around fill).
    - `HemisphereLight(0xfffaf5, 0x5c3e36, 0.75)` — cool-neutral sky + warm muted skin-bounce ground fill (reduces grey dead shadows under the nose/jaw).
    - `DirectionalLight(0xfffcf8, 0.75)` front-top-side key (`[0.8, 1.2, 1.5]`) + subtle rim `DirectionalLight(0xeef4ff, 0.35)` (`[-1.2, 0.6, -1.0]`) to separate nose profile from background.
  - **Safety hatch:** Provide a 2-option lighting switch (`Studio Lit` default / `Photo Flat` using high ambient `1.0` + subtle directional `0.25`) in case a hidden test subject's input photos contain harsh directional shadows.

### Tone Mapping & Color Management (Verified Three.js r187)

| Tone Mapper | Behavior on Skin Albedo | Recommendation |
| :--- | :--- | :--- |
| **`THREE.NeutralToneMapping`** (Khronos PBR Neutral) | Preserves Rec.709 hue & saturation 1:1 below `0.76` with smooth highlight roll-off (`Desaturation = 0.15`), zero orange/yellow skin shift ([Khronos PBR Neutral](https://github.com/KhronosGroup/ToneMapping/tree/main/PBR_Neutral), [interactive demo](https://modelviewer.dev/examples/tone-mapping)). | **Best for clinical/medical photo fidelity (Recommended)** |
| **`THREE.AgXToneMapping`** | Graceful highlight desaturation toward white; slightly reduces midtone contrast/saturation. | Good alternative if bright speculars clip |
| **`THREE.ACESFilmicToneMapping`** | High contrast; shifts bright warm reds/oranges toward yellow/orange and crushes dark shadows (nostrils/eyes). | **Avoid for clinical facial textures** |
| **`THREE.NoToneMapping`** | Hard-clips RGB > 1.0. | Only suitable for pure unlit mode |

- **Mandatory Color Management Settings:**
  - `THREE.ColorManagement.enabled = true` (default in r187)
  - `renderer.outputColorSpace = THREE.SRGBColorSpace`
  - `albedoTexture.colorSpace = THREE.SRGBColorSpace`; any `normalMap` / `roughnessMap` MUST be `THREE.NoColorSpace` (linear).
  - `renderer.toneMapping = THREE.NeutralToneMapping; renderer.toneMappingExposure = 1.0;`

### Cheap Skin Subsurface Scattering Approximations

- Three.js includes `SubsurfaceScatteringShader.js` (Barre-Brisebois GDC 2011 translucency; [demo](https://threejs.org/examples/webgl_materials_subsurface_scattering.html)), **but** it wraps legacy `MeshPhongMaterial`, requires a baked per-head thickness map, and breaks `GLTFExporter`.
- **Practical 6h approximation:** Combine warm-ground `HemisphereLight` (`0x5c3e36`), EON `diffuseRoughness: 0.45`, and warm `sheen` (`0xffe8dc`) on `MeshPhysicalMaterial` — zero custom shader maintenance, zero extra texture maps, full PBR & `GLTFExporter` compatibility.

### Antialiasing, Anisotropic Filtering, Mipmaps & UV Seam Padding

- **Antialiasing:** `new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })` + `renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))` (clamping DPR at 2 avoids 4K fill-rate lag without visible quality loss).
- **Anisotropic filtering:** `texture.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 16)` — essential so nose skin stays sharp in oblique ±45° and basal views ([Three.js WebGLRenderer docs](https://threejs.org/docs/#api/en/renderers/WebGLRenderer)).
- **Mipmaps + UV Dilation (Critical for Scoring Criterion A2 "no seams"):**
  - Keep `texture.generateMipmaps = true` and `texture.minFilter = THREE.LinearMipmapLinearFilter`.
  - **Backend texture baker requirement:** Apply **8–16 px morphological UV island dilation (gutter bleed)** outside every UV island (especially around custom LSCM + xatlas seams on FLAME!) before writing the PNG/JPEG. Without gutter padding, GPU trilinear mipmap filtering blends black/empty background pixels into UV seam edges, causing visible dark outlines across the cheek/neck/ear boundaries.
- **Background Choice:** Matte neutral dark-slate clinical studio backdrop (`#1f242b` flat or subtle CSS radial vignette `#2c333d` center → `#181c22` corners with `alpha: true` or canvas backdrop). Pure white causes halation glare along nose profiles; pure black swallows dark hair/jawline edges; chromatic blues/greens induce simultaneous-contrast hue shifts on skin tone.

---

## 5. Extras: Heatmap, Measurements, 6-View Sheet, Timer & Touch

### 5.1 Millimeter Difference Heatmap (6h Feasibility: **High, ~30–40 min**)

- **Metric:** Compute signed normal displacement in mm per vertex whenever sliders change:
  $$d_i = \big((\mathbf{p}_i^{\text{after}} - \mathbf{p}_i^{\text{before}}) \cdot \hat{\mathbf{n}}_i^{\text{before}}\big) \times 1000$$
  - Negative (`-4 mm`): tissue reduction/resection → **Cool Blue/Cyan**
  - Zero (`0 mm`): unchanged → **Transparent** (shows patient's photo texture underneath so identity stays clear!)
  - Positive (`+4 mm`): augmentation/projection → **Warm Orange/Red**
  - Matches Canfield VECTRA's clinical Color Distance Map convention ([Canfield VECTRA H2](https://www.canfieldsci.com/imaging-systems/vectra-h2-3d-imaging-system/)).
  - *Nuance:* Pure lateral edits (alar narrowing / deviation shift) move nearly tangentially to the surface normal; blend in `sign * max(|dot|, 0.6 * length(delta))` or offer a toggle between "Signed Depth (mm)" and "Total Displacement (mm)" (using Google **Turbo** or Moreland **Coolwarm** diverging palette: [Google Turbo](https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/), [Moreland Coolwarm](https://www.kennethmoreland.com/color-maps/)).
- **Rendering:** Keep a clean cloned overlay mesh (`heatmapMesh`) sharing the edited geometry (with a `Float32BufferAttribute('aDeltaMm', 1)` updated on slider change, `<0.2 ms` for 5k verts), rendered with a tiny transparent `ShaderMaterial` (`polygonOffset: true, polygonOffsetFactor: -1, depthWrite: false`) over the textured head so you **never touch or break** the PBR material or `GLTFExporter`. Pair with a compact HTML/CSS gradient colorbar legend (`−4 mm` to `+4 mm`).

### 5.2 Measurement Lines & Angles Overlay (6h Feasibility: **High, ~45 min**)

- **Landmarks (Fixed Vertex Indices on FLAME 2023 Open):** Glabella (`G`), Nasion (`N`), Pronasale (`Prn`), Subnasale (`Sn`), Labrale superius (`Ls`), Alar-facial groove (`Al` left/right). Reading positions directly from the deformed vertex buffer makes all measurements update live at 60 FPS with zero landmark re-detection!
- **Clinical Definitions (standard 3D rhinoplasty anthropometry):**
  - **Nasofrontal Angle:** Angle between vectors $(G - N)$ and $(Prn - N)$ projected onto the midsagittal plane (ideal: `115°–135°`).
  - **Nasolabial Angle:** Angle between columellar tangent $(Prn - Sn)$ and upper lip $(Ls - Sn)$ in midsagittal plane (ideal: `90°–105°` men, `95°–110°` women).
  - **Nose Length:** Euclidean distance $\|Prn - N\| \times 1000\text{ mm}$.
  - **Tip Projection (Goode method):** Perpendicular distance from alar-facial groove (`Al`) to the `N–Prn` line (in mm), plus Goode ratio $\text{projection} / \text{length}$ (ideal: `0.55–0.60`).
- **3D Rendering & Pitfalls:**
  - **Never use `THREE.Line` + `LineBasicMaterial({ linewidth: 3 })`** — ANGLE/WebGL clamps native `gl.lineWidth` to `1px` across almost all modern browsers. Use **`Line2` + `LineGeometry` + `LineMaterial`** from `three/addons/lines/` (`linewidth: 2.5` in screen pixels) and update `lineMaterial.resolution.set(viewportW, viewportH)` on resize ([LineMaterial.js](https://github.com/mrdoob/three.js/blob/r187/examples/jsm/lines/LineMaterial.js)).
  - **Labels (`CSS2DRenderer` vs. Projected HTML Overlay):** `CSS2DRenderer` ([CSS2DRenderer.js](https://github.com/mrdoob/three.js/blob/r187/examples/jsm/renderers/CSS2DRenderer.js)) is quick for 4 labels, **but** DOM nodes do not scissor cleanly in Side-by-Side/Curtain mode and are **invisible** to `canvas.toDataURL()` during PNG/PDF export. **Better pattern:** Project the 4 label anchor 3D points via `v.clone().project(camera)` into a lightweight React/HTML overlay for the interactive viewport (automatically skipping occluded/behind-camera labels), and draw measurement summaries directly in the 2D Canvas header/footer of the exported sheet.

### 5.3 One-Page PNG / PDF Sheet of 6 Views Before & After (6h Feasibility: **High, ~45 min**)

- **Avoid `preserveDrawingBuffer: true` in the main render loop** (forces buffer retention every frame) and **avoid `html2canvas`** (slow, breaks on WebGL canvases and Tailwind v4 modern CSS colors like `oklch`).
- **Fast, zero-glitch synchronous export pipeline:**
  1. On "Export 6-View Sheet (PNG / PDF)" click, allocate a temporary offscreen 2D `<canvas>` at A4 landscape resolution (`2100 × 1485 px`, clean 150+ DPI) or A4 portrait (`1654 × 2339 px`).
  2. Temporarily save main `renderer` size/scissor state, set `renderer.setScissorTest(false)`, `renderer.setPixelRatio(1)`, `renderer.setSize(480, 480, false)` (doesn't touch CSS layout!), and use a dedicated `PerspectiveCamera(35, 1, 0.05, 5)`.
  3. Loop over all **6 standard poses** × **`{sceneBefore, sceneAfter}`** (12 renders total, ~40–90 ms synchronously in one JS tick — no `preserveDrawingBuffer` needed because `ctx2d.drawImage(renderer.domElement, ...)` reads the WebGL canvas immediately after `renderer.render(...)` in the same frame! [MDN toDataURL](https://developer.mozilla.org/en-US/docs/Web/API/HTMLCanvasElement/toDataURL)).
  4. Restore main renderer size, pixelRatio, and scissor state immediately.
  5. Draw crisp 2D Canvas typography: clinic/hackathon header, patient/session timestamp, 6 labeled Before/After pairs (`Front 0°`, `+45°`, `−45°`, `+90°`, `−90°`, `Basal`), applied slider delta table (mm/°), before→after anthropometric measurements, and disclaimer.
  6. **PNG export (0 dependencies):** `sheetCanvas.toBlob(...)` → download `.png`.
  7. **1-Page PDF export:** `jsPDF` `4.2.1` (MIT, [parallax/jsPDF](https://github.com/parallax/jsPDF)):
     ```ts
     const pdf = new jsPDF({ orientation: 'landscape', unit: 'mm', format: 'a4' });
     pdf.addImage(sheetCanvas.toDataURL('image/jpeg', 0.94), 'JPEG', 0, 0, 297, 210);
     pdf.save('rhinoplasty-simulation-sheet.pdf');
     ```

### 5.4 On-Screen Timer & Responsive Touch Controls (6h Feasibility: **High, ~20 min**)

- **Generation Timer:** Start `t0 = performance.now()` on submit, tick via `requestAnimationFrame` displaying `00:42.3`, lock on mesh-ready with color-coded speed badge (`<1:00` green, `<3:00` teal, `<5:00` amber, `>5:00` red warning before 10-min gate) + stage checklist (`Detecting landmarks → Fitting 3D head → Baking photo texture → Building morph targets`).
- **Touch & Responsive Controls:** `touch-action: none` on viewport and curtain handle; Pointer Events (`setPointerCapture`) for curtain drag; `camera-controls` handles 1-finger orbit + 2-finger pinch zoom; below `1024px`, stack right tool panel into a collapsible bottom sheet.

---

## 6. Doctor–Patient UI / UX Patterns

### Commercial Aesthetic Simulator Benchmarks

- **Crisalix** ([crisalix.com](https://www.crisalix.com/en)): Web-based 3-photo upload workflow with silhouette pose guides (front + left/right angles), strict capture checklist (even lighting, neutral face, hair behind ears, no glasses, ~1 m distance), asynchronous upload → interactive 3D consultation with side-by-side and draggable slider views.
- **Canfield VECTRA / Face Sculptor** ([canfieldsci.com VECTRA H2](https://www.canfieldsci.com/imaging-systems/vectra-h2-3d-imaging-system/), [VECTRA XT](https://www.canfieldsci.com/imaging-systems/vectra-xt-3d-imaging-system/)): Clinical gold standard for rhinoplasty — emphasizes 6 standard clinical views (explicitly highlighting the **basal/submental view** for nostrils/columella), automated anthropometric landmarks, bidirectional sculpting controls, side-by-side / overlay comparisons, and a **Color Distance Map** (cool = reduction, warm = augmentation).
- **QuantifiCare 3D LifeViz** ([quantificare.com](https://www.quantificare.com/)): Combines before/after wipe slider, translucent overlay mode, and mm tissue displacement color mapping to align doctor-patient expectations objectively.
- **Arbrea Labs (Arbrea Face)** ([arbrea-labs.com](https://arbrea-labs.com/arbrea-face-the-ultimate-3d-simulation-solution-for-botox-and-fillers/)): Clean iPad/touch-first sidebar with predefined nasal sliders, smooth before/after slider, and explicit **local/offline privacy** positioning.

### Concrete Layout & Pattern Recommendations

1. **Upload Screen (Pre-Simulation):**
   - **3 Primary Dropzones** (`Front 0°`, `Right Oblique +45°`, `Left Oblique −45°`) side-by-side, each featuring an inline minimal **SVG head/nose pose silhouette** and angle badge, drag-and-drop + file picker, and instant thumbnail preview with retake/replace button.
   - **Collapsible Optional Row:** `Right Profile +90°`, `Left Profile −90°`, and `Head-Turn Video (5–10s)` clearly tagged *"Optional — improves profile accuracy"*.
   - **4-Point Capture Strip:** Even lighting · Neutral expression · Hair tucked back · No glasses.
   - **Privacy & Demo Footer:** Lock icon badge *"100% Local Processing — photos never leave this device"* + one-click *"Load Sample Head"* button (invaluable for rapid UI testing and live demo backup).
2. **Workspace Layout (Viewport-First Clinical Split):**
   ```text
   +-----------------------------------------------------------------------+
   | [Logo]  Patient Session  |  Gen: 00:38.4  |  [Undo] [Redo] [Reset]  | [Export v] |
   +-------------------------------------------------------+---------------+
   | [BEFORE · Original]          | [AFTER · Simulated]    | NOSE TOOLS    |
   |                              |                        | Core (6)      |
   |                                                       | Dorsal Hump   |
   |                  72–75% 3D Viewport                   | [-4  |0  +2]  |
   |        (Single / Side-by-Side / Curtain Wipe)         | Tip Project.  |
   |                                                       | Tip Rotation  |
   |                                                       | Tip Width     |
   |   [Front] [+45°] [-45°] [+90°] [-90°] [Bottom]        | Alar Base     |
   |   [Side-by-Side | Curtain | Single] [Heat] [Angles]   | Dorsal Width  |
   |   Disclaimer: 3D simulation only, not a surgical...   | > Advanced(6) |
   +-------------------------------------------------------+---------------+
   ```
3. **Tool Panel Ergonomics (Doctor + Patient Side-by-Side):**
   - Show the **6 mandatory sliders** immediately without scrolling; tuck the 6 optional tools under an expandable `Advanced (6)` section.
   - **Bidirectional zero-centered sliders** with a visible `0` tick mark, right-aligned monospace live value (`−2.5 mm`, `+8°`) that highlights in accent color when non-zero, and a single-click per-slider reset dot.
   - Clicking/dragging a slider pushes to a lightweight **Undo/Redo history stack** (committed on `pointerup`, not every `input` pixel, so Ctrl+Z / Undo reverts one edit cleanly).
4. **Before/After Labeling & Visual Clarity:**
   - Pin crisp translucent dark pills (`BEFORE · Original` left, `AFTER · Simulated` right) in both Side-by-Side and Curtain modes (dynamically dimming if the curtain is dragged all the way to 0% or 100%).
   - Keep **Heatmap** and **Measurements** as one-click toggle chips on the bottom viewport bar; show a compact translucent measurement card (Nasofrontal, Nasolabial, Length, Goode Projection — showing `Before → After (Δ)`) only when Measurements is active so the patient view stays uncluttered.
5. **Loading & Error States:**
   - **Loading:** Full-viewport frosted overlay showing the live `MM:SS.d` timer, active pipeline step, and subtle skeleton/preview of uploaded photos.
   - **Error / Partial Failure:** Non-destructive toast/banner that preserves already uploaded photos, explains the specific issue (e.g., *"Face not detected in +45° photo — please retake with unobstructed face"* or *"Profile pose estimated automatically"*), and offers one-click retry.

---

## 7. Libraries, Licenses & Minimal 4–5 Hour Architecture

### Verified Dependency Stack (100% Commercial-Friendly — Zero GPL/AGPL/NC)

| Package | Exact Version (Dec 2026) | License | Purpose |
| :--- | :--- | :--- | :--- |
| `three` | `0.187.0` | MIT | WebGL2 renderer, GLTFLoader, GLTFExporter, RoomEnvironment, Line2, NeutralToneMapping, EON BRDF |
| `@types/three` | `0.187.0` | MIT | TypeScript definitions for `three` |
| `camera-controls` | `3.1.2` | MIT | Smooth animated camera presets (`setLookAt`), damping, `fitToBox`, touch orbit/pinch |
| `jspdf` | `4.2.1` | MIT | Client-side 1-page A4 PDF export of the 6-view before/after canvas sheet |
| `react` / `react-dom` | `19.3.1` | MIT | Minimal UI shell (upload, sliders, toolbar, modals) |
| `vite` | `8.4.1` | MIT | Instant dev server & production bundle |
| `zustand` | `5.1.0` | MIT | Clean state + undo/redo stack without prop-drilling or re-rendering the WebGL loop |
| `tailwindcss` | `4.3.5` | MIT | Fast clinical UI styling |
| `lucide-react` | `1.88.0` | ISC | Crisp medical/viewer icons (undo, reset, split-screen, download, lock, camera) |

*(All licenses verified via npm registry metadata and upstream GitHub LICENSE files on Dec 6, 2026: MIT/ISC — fully compatible with the organizer's perpetual usage rights requirement.)*

### Minimal Code Architecture (~10 Files, Vanilla Three.js Engine + React Shell)

```text
frontend/src/
├── types/simulation.ts        # Tool specs (id, label, min, max, step, unit, refView), landmark IDs, API contract
├── store/useSimStore.ts       # Zustand store: sliders, undo/redo stacks, viewMode, activeCamera, toggles, timer, rawGlb
├── engine/
│   ├── ViewerEngine.ts        # Single WebGLRenderer, sceneBefore/sceneAfter, RoomEnvironment, NeutralToneMapping,
│   │                          # scissor loop (Single / Side-by-Side / Curtain), ResizeObserver, dispose()
│   ├── CameraRig.ts           # camera-controls wrapper, 6 fixed clinical presets (incl. basal 165°), tool->view flyTo
│   ├── DeformationDriver.ts   # Applies morphTargetInfluences (or CPU FLAME nose deform + normal update),
│   │                          # computes signed mm delta attribute & live anthropometric metrics
│   ├── Overlays.ts            # Heatmap ShaderMaterial overlay + Line2 measurement arcs/lines + 3D->2D label projection
│   └── ExportService.ts       # Raw unedited GLB + JSON download, GLTFExporter edited GLB, 12-pass 6-view PNG & jsPDF sheet
└── components/
    ├── UploadView.tsx         # 3 mandatory + 3 optional pose-guide dropzones, privacy badge, live timer overlay
    ├── ViewportStage.tsx      # Mounts ViewerEngine canvas, draggable curtain handle, Before/After badges, camera/mode bar
    └── ToolSidebar.tsx        # 6 core + 6 collapsible advanced sliders, live mm/° readouts, undo/reset, export menu
```

### Realistic Single-Developer Time Budget (Target: 4.5h Must + 1.5h Extras before 07:30 Freeze)

| Block | Scope | Est. Time | Priority |
| :--- | :--- | :--- | :--- |
| **1. Scaffold + Upload + Timer** | Vite+React+Tailwind+Zustand, 3+3 pose-guide upload screen, backend fetch + live `MM:SS.d` timer, sample GLB loader | 45 min | **Must** |
| **2. Core 3D Viewer + Realism** | `ViewerEngine` (WebGL2, `NeutralToneMapping`, `RoomEnvironment`, EON `MeshPhysicalMaterial`, anisotropy, slate bg), `GLTFLoader`, `CameraRig` with 6 fixed clinical presets | 60 min | **Must** |
| **3. Before/After Comparison** | Single-renderer scissor loop for **Side-by-Side** + **Curtain Wipe** with pointer-capture handle & Before/After pills | 45 min | **Must** |
| **4. Nose Deformation + Tool UI** | `DeformationDriver` (6 core + 6 optional sliders, exact mm/° binding, split ±15° tip rotation), auto-camera on tool focus, Undo/Redo/Reset | 60 min | **Must** |
| **5. Required Exports** | Unedited GLB + JSON changes download (+ optional edited GLB via `GLTFExporter`), clinical layout polish & error states | 35 min | **Must** |
| **6. Extras (High-Value Bonus)** | Signed mm heatmap + colorbar (~30m), `Line2` + projected angle/mm measurements (~35m), 12-pass 6-view PNG/jsPDF sheet (~35m) | 100 min | **Bonus** |
| **Total** | **All Must features in ~4h 05m**; **All Must + All Extras in ~5h 45m** | **~5.75h** | Fits 07:30 freeze |

---

## Recommendation

Build a **Vite (`8.4.1`) + React (`19.3.1`) + TypeScript + Zustand (`5.1.0`)** frontend wrapping a **vanilla Three.js `0.187.0` `WebGLRenderer` (WebGL2)** class (`ViewerEngine`) with **`camera-controls` `3.1.2`** and **`jsPDF` `4.2.1`** (100% MIT/ISC).

1. **Skip `WebGPURenderer`, R3F, `<model-viewer>`, and `EffectComposer`:** WebGL2 eliminates Linux/X11/Firefox GPU surprises, and a single imperative `WebGLRenderer` makes Side-by-Side + Curtain scissor wiping and synchronous 12-render 6-view sheet export trivial and rock-solid.
2. **Deformation:** Use glTF 2.0 relative morph targets (with precomputed `NORMAL` deltas and split `tip_rotation_up` / `tip_rotation_down` half-range targets for exact ±15° geometry) — **or**, if the backend delivers the 5,023-vertex FLAME mesh directly, CPU deformation of the ~600 nose vertices gives `<0.3 ms` exact Rodrigues rotation, exact normals, trivial live landmarks, and instant signed-mm heatmap updates. Preserve the backend's pristine unedited `.glb` buffer in memory for zero-loss required export alongside the JSON parameter list.
3. **Realism:** Pair **8–16 px UV island gutter dilation** on the backend texture bake with **`THREE.NeutralToneMapping` (Khronos PBR Neutral)**, `THREE.SRGBColorSpace`, max anisotropy, a neutral `#1f242b` clinical slate background, and soft `RoomEnvironment` + warm-bounce `HemisphereLight` on `MeshPhysicalMaterial` (`roughness: 0.68`, r187 EON `diffuseRoughness: 0.45`, subtle `sheen: 0.18`, `clearcoat: 0`). This prevents plastic speculars and double-lighting while making every millimeter of nose reshaping visually unmistakable across all 6 clinical angles.

---

## Unverified / Low Confidence

- **Exact backend mesh vertex count:** FLAME 2023 Open is 5,023 vertices, but it is unconfirmed whether the reconstruction pipeline exports the raw 5k mesh or a subdivided 20k–80k mesh; CPU normal recomputation is only safe in real time if the mesh stays $\le 10\text{k}$ vertices (or if normal updates are restricted to the nose face subset).
- **Exact CPU `computeVertexNormals()` timings on the hackathon hardware:** The `15–40+ ms` range for 50k–80k vertices comes from community Three.js benchmarks rather than a live timing run on the specific hackathon RTX 4060 Linux laptops.
- **Proprietary commercial UI internals (Crisalix / Canfield VECTRA Sculptor):** Public marketing pages, brochures, and clinical workflow articles were verified, but live interactive clinician screens sit behind commercial clinic logins; specific layout details (like exact pixel widths or menu hierarchies) are inferred from public documentation and clinical UX best practices.
- **Judges' evaluation browser/OS:** Unknown whether judges view the live demo on the team's Linux RTX 4060 laptop or their own machine (macOS/Windows/Firefox/Chrome); selecting WebGL2 + capped DPR (`<=2`) mitigates this uncertainty.
- **Baked lighting severity of hidden test photos:** Smartphone lighting in the hidden test set is unknown; if test photos contain extreme side-shadows, the studio PBR rig may still show mild double-lighting, which is why the fallback `Photo Flat` lighting toggle is recommended.
