import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { fixFlameIdName } from "../export/exporter.js";
import { applyToolsToGeometry } from "./deformBridge.js";
import { computeViewPosition, VIEW_BY_ID } from "./views.js";

function disposeGroup(group) {
  while (group.children.length > 0) {
    const child = group.children[0];
    child.traverse((obj) => {
      if (obj.isMesh) {
        obj.geometry?.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mat of mats) {
          if (!mat) continue;
          mat.map?.dispose();
          mat.dispose();
        }
      }
    });
    group.remove(child);
  }
}

function addSoftLights(scene, environment) {
  scene.environment = environment;
  // Çevre + hemisphere ağırlıklı, nötr ve düşük kontrastlı aydınlatma.
  scene.environmentIntensity = 0.55;
  const hemi = new THREE.HemisphereLight(0xffffff, 0xe9edf1, 0.4);
  scene.add(hemi);
  const rig = new THREE.Group();
  const key = new THREE.DirectionalLight(0xffffff, 0.85);
  rig.add(key);
  scene.add(rig, key.target);
  return { rig, key };
}

function addPreviewShader(material, flameAttrName, fadeUniforms) {
  const eyeAttr = material.isMeshStandardMaterial && /^_[a-z]\w*$/.test(flameAttrName || "")
    ? flameAttrName
    : null;
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, fadeUniforms);
    shader.vertexShader =
      "varying float vPreviewWorldY;\n" +
      (eyeAttr ? "attribute float " + eyeAttr + ";\nvarying float vPreviewEye;\n" : "") +
      shader.vertexShader;
    shader.vertexShader = shader.vertexShader.replace(
      "#include <project_vertex>",
      `#include <project_vertex>
      vec4 previewPosition = vec4(transformed, 1.0);
      #ifdef USE_BATCHING
        previewPosition = batchingMatrix * previewPosition;
      #endif
      #ifdef USE_INSTANCING
        previewPosition = instanceMatrix * previewPosition;
      #endif
      vPreviewWorldY = (modelMatrix * previewPosition).y;
      ${eyeAttr ? "vPreviewEye = step(3931.0, " + eyeAttr + ");" : ""}`
    );
    shader.fragmentShader =
      `uniform float previewFadeStart;
      uniform float previewFadeEnd;
      uniform vec3 previewBackground;
      varying float vPreviewWorldY;
      ${eyeAttr ? "varying float vPreviewEye;" : ""}
      ` + shader.fragmentShader;
    if (eyeAttr) {
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <roughnessmap_fragment>",
        `#include <roughnessmap_fragment>
        roughnessFactor = mix(roughnessFactor, 0.15, vPreviewEye);`
      );
    }
    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <dithering_fragment>",
      `#include <dithering_fragment>
      float previewFade = smoothstep(previewFadeStart, previewFadeEnd, vPreviewWorldY);
      gl_FragColor.rgb = mix(previewBackground, gl_FragColor.rgb, previewFade);`
    );
  };
  material.customProgramCacheKey = () => "head-preview-v1:" + (eyeAttr || "no-eyes");
  material.needsUpdate = true;
}

/**
 * Çift sahneli (Öncesi / Sonrası) senkronize 3D kafa görüntüleyici.
 * - single: yalnız düzenlenmiş model (Sonrası)
 * - side-by-side (F8): solda Öncesi, sağda Sonrası, aynı senkronize kamera
 * - curtain (F9): sürüklenebilir perde çizgisiyle aynı kamera üzerinde Öncesi / Sonrası
 */
export class HeadViewer {
  constructor(container, { onViewChange } = {}) {
    this.container = container;
    this.onViewChange = onViewChange;

    this.beforeScene = new THREE.Scene();
    this.beforeScene.background = new THREE.Color(0xe9edf1);
    this.afterScene = new THREE.Scene();
    this.afterScene.background = new THREE.Color(0xe9edf1);

    this.baseFov = 32;
    this.camera = new THREE.PerspectiveCamera(this.baseFov, 1, 1, 5000);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.container.appendChild(this.renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    this.environmentTarget = pmrem.fromScene(room, 0.04);
    room.dispose();
    pmrem.dispose();
    this.lightRigs = [
      addSoftLights(this.beforeScene, this.environmentTarget.texture),
      addSoftLights(this.afterScene, this.environmentTarget.texture),
    ];
    this.photoMode = false;
    this.previewMaterials = new Map();
    this.fadeUniforms = {
      previewFadeStart: { value: 0 },
      previewFadeEnd: { value: 1 },
      // dithering_fragment sonrası çıktı sRGB: burada lineer Color kullanma.
      previewBackground: { value: new THREE.Vector3(233 / 255, 237 / 255, 241 / 255) },
    };

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minDistance = 120;
    this.controls.maxDistance = 1400;

    this.loader = new GLTFLoader();
    this.exporter = new GLTFExporter();

    this.beforeGroup = new THREE.Group();
    this.afterGroup = new THREE.Group();
    this.beforeScene.add(this.beforeGroup);
    this.afterScene.add(this.afterGroup);

    this.primaryMesh = null; // afterScene içindeki canlı düzenlenen mesh
    this.beforePrimaryMesh = null;
    this.originalPositions = null;
    this.flameIdAttrName = null;
    this.flameIdMap = new Map();
    this.isSampleHead = false;
    this.hasModel = false;

    this.compareMode = "single"; // "single" | "side-by-side" | "curtain"
    this.curtainRatio = 0.5;

    this.defaultDistance = 480;
    this.defaultTarget = new THREE.Vector3(0, 0, 0);
    this.currentViewId = "front";
    this.cameraAnim = null;

    this._bindResize();
    this._setViewInstant("front");
    this._startLoop();
  }

  _bindResize() {
    const updateSize = () => {
      const w = this.container.clientWidth || 1;
      const h = this.container.clientHeight || 1;
      this.renderer.setSize(w, h, false);
    };
    this._resizeObserver = new ResizeObserver(updateSize);
    this._resizeObserver.observe(this.container);
    updateSize();
  }

  _startLoop() {
    const tick = () => {
      this._rafId = requestAnimationFrame(tick);
      if (this.cameraAnim) {
        const t = Math.min((performance.now() - this.cameraAnim.start) / this.cameraAnim.duration, 1);
        const eased = 1 - Math.pow(1 - t, 3);
        this.camera.position.lerpVectors(this.cameraAnim.fromPos, this.cameraAnim.toPos, eased);
        this.controls.target.lerpVectors(this.cameraAnim.fromTarget, this.cameraAnim.toTarget, eased);
        if (t >= 1) this.cameraAnim = null;
      }
      this.controls.update();
      this._renderFrame();
    };
    tick();
  }

  _renderFrame() {
    for (const { rig, key } of this.lightRigs) {
      rig.position.copy(this.camera.position);
      rig.quaternion.copy(this.camera.quaternion);
      // Kamera yerel -Z yönüne bakar; key sağda, yukarıda ve kameranın önünde.
      const distance = this.camera.position.distanceTo(this.defaultTarget);
      key.position.set(distance * 0.35, distance * 0.45, -distance * 0.15);
      key.target.position.copy(this.defaultTarget);
    }
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;

    if (this.compareMode === "side-by-side") {
      const leftW = Math.floor(w / 2);
      const rightW = w - leftW;
      const halfAspect = Math.max(leftW, 1) / h;
      const baseHalfTan = Math.tan((this.baseFov * Math.PI) / 360);
      const splitFov =
        halfAspect < 0.95
          ? Math.min(54, (2 * Math.atan(baseHalfTan / Math.max(halfAspect / 0.95, 0.55)) * 180) / Math.PI)
          : this.baseFov;

      this.renderer.setScissorTest(true);
      this.camera.fov = splitFov;

      // Sol yarı: Öncesi (orijinal)
      this.camera.aspect = halfAspect;
      this.camera.updateProjectionMatrix();
      this.renderer.setViewport(0, 0, leftW, h);
      this.renderer.setScissor(0, 0, leftW, h);
      this.renderer.render(this.beforeScene, this.camera);

      // Sağ yarı: Sonrası (düzenlenmiş), birebir aynı kamera
      this.camera.aspect = Math.max(rightW, 1) / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setViewport(leftW, 0, rightW, h);
      this.renderer.setScissor(leftW, 0, rightW, h);
      this.renderer.render(this.afterScene, this.camera);

      this.renderer.setScissorTest(false);
      return;
    }

    if (this.compareMode === "curtain") {
      const splitX = Math.round(w * Math.min(Math.max(this.curtainRatio, 0.02), 0.98));
      this.camera.fov = this.baseFov;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setScissorTest(true);
      this.renderer.setViewport(0, 0, w, h);

      // Perde solu: Öncesi
      this.renderer.setScissor(0, 0, splitX, h);
      this.renderer.render(this.beforeScene, this.camera);

      // Perde sağı: Sonrası
      this.renderer.setScissor(splitX, 0, w - splitX, h);
      this.renderer.render(this.afterScene, this.camera);

      this.renderer.setScissorTest(false);
      return;
    }

    // Tek görünüm (Sonrası)
    this.camera.fov = this.baseFov;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setScissorTest(false);
    this.renderer.setViewport(0, 0, w, h);
    this.renderer.render(this.afterScene, this.camera);
  }

  setCompareMode(mode) {
    if (mode === "single" || mode === "side-by-side" || mode === "curtain") {
      this.compareMode = mode;
    }
  }

  setCurtainRatio(ratio) {
    this.curtainRatio = Math.min(Math.max(Number(ratio) || 0.5, 0.05), 0.95);
  }

  setPhotoMode(on) {
    this.photoMode = Boolean(on);
    for (const [mesh, materials] of this.previewMaterials) {
      mesh.material = this.photoMode ? materials.photo : materials.original;
    }
  }

  _prepareMaterials(root) {
    const replaced = new Set();
    root.traverse((mesh) => {
      if (!mesh.isMesh) return;
      const attrName = Object.keys(mesh.geometry.attributes).find(
        (name) => name.toLowerCase() === "_flame_id" || name.toLowerCase() === "__flame_id"
      );
      const source = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const original = source.map((material) => {
        // Paylaşılan malzemelerde farklı vertex attribute'ları birbirini etkilemesin.
        replaced.add(material);
        const copy = material.clone();
        addPreviewShader(copy, attrName, this.fadeUniforms);
        return copy;
      });
      const photo = original.map((material) => {
        const basic = new THREE.MeshBasicMaterial({
          map: material.map,
          color: 0xffffff,
          toneMapped: false,
          side: material.side,
          transparent: material.transparent,
          opacity: material.opacity,
          alphaMap: material.alphaMap,
          alphaTest: material.alphaTest,
          depthTest: material.depthTest,
          depthWrite: material.depthWrite,
        });
        addPreviewShader(basic, null, this.fadeUniforms);
        return basic;
      });
      const multiple = Array.isArray(mesh.material);
      this.previewMaterials.set(mesh, {
        original: multiple ? original : original[0],
        photo: multiple ? photo : photo[0],
      });
    });
    // Texture'lar yeni malzemelerle ortak; yalnız eski malzemeleri serbest bırak.
    for (const material of replaced) material.dispose();
    this.setPhotoMode(this.photoMode);
  }

  _clearModels() {
    for (const [mesh, materials] of this.previewMaterials) {
      mesh.material = materials.original;
      const photo = Array.isArray(materials.photo) ? materials.photo : [materials.photo];
      for (const material of photo) material.dispose();
    }
    this.previewMaterials.clear();
    disposeGroup(this.beforeGroup);
    disposeGroup(this.afterGroup);
    this.primaryMesh = null;
    this.beforePrimaryMesh = null;
    this.originalPositions = null;
    this.flameIdAttrName = null;
    this.flameIdMap = new Map();
    this.isSampleHead = false;
    this.hasModel = false;
  }

  _buildFlameIdMap(mesh, attrName) {
    const map = new Map();
    if (!mesh || !attrName) return map;
    const attr = mesh.geometry?.attributes?.[attrName];
    if (!attr) return map;
    for (let i = 0; i < attr.count; i++) {
      const fid = Math.round(attr.getX(i));
      let indices = map.get(fid);
      if (!indices) {
        indices = [];
        map.set(fid, indices);
      }
      indices.push(i);
    }
    return map;
  }

  _buildSampleGroup() {
    const group = new THREE.Group();
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#dcb89d";
    ctx.fillRect(0, 0, 512, 512);
    ctx.strokeStyle = "rgba(80, 56, 42, 0.14)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 512; i += 32) {
      ctx.beginPath();
      ctx.moveTo(i, 0);
      ctx.lineTo(i, 512);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i);
      ctx.lineTo(512, i);
      ctx.stroke();
    }
    ctx.fillStyle = "#3f322a";
    ctx.beginPath();
    ctx.arc(212, 232, 8, 0, Math.PI * 2);
    ctx.arc(300, 232, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#b87a6b";
    ctx.fillRect(228, 326, 56, 10);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;

    const geo = new THREE.SphereGeometry(95, 64, 48);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i) * 0.84;
      let y = pos.getY(i) * 1.12;
      let z = pos.getZ(i) * 0.96;

      if (z > 30) {
        const dx = x / 17;
        const dy = (y + 20) / 26;
        const ridge = Math.exp(-(dx * dx + dy * dy));
        const hump = Math.exp(-((x / 10) ** 2 + ((y + 8) / 14) ** 2));
        const tip = Math.exp(-((x / 13) ** 2 + ((y + 32) / 11) ** 2));
        z += ridge * 18 + hump * 9 + tip * 15;
      }
      if (y < -45) x *= 0.86;
      pos.setXYZ(i, x, y, z);
    }
    geo.computeVertexNormals();

    const ids = new Float32Array(pos.count);
    for (let i = 0; i < pos.count; i++) ids[i] = i % 5023;
    geo.setAttribute("_flame_id", new THREE.BufferAttribute(ids, 1));

    const mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.62, metalness: 0.0 });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = "SampleHeadMM";
    group.add(mesh);
    return group;
  }

  async loadGlbArrayBuffer(buffer, label = "model.glb") {
    // Öncesi ve Sonrası için tamamen bağımsız iki mesh/geometri kopyası parse et
    const [beforeGltf, afterGltf] = await Promise.all([
      this.loader.parseAsync(buffer.slice(0), ""),
      this.loader.parseAsync(buffer.slice(0), ""),
    ]);
    return this._mountPair(beforeGltf.scene, afterGltf.scene, label, false);
  }

  loadSampleHead() {
    const beforeRoot = this._buildSampleGroup();
    const afterRoot = this._buildSampleGroup();
    return this._mountPair(beforeRoot, afterRoot, "Örnek test kafası (mm)", true);
  }

  _inspectRoot(root) {
    let bestMesh = null;
    let totalVertices = 0;
    let totalTriangles = 0;
    let hasTexture = false;
    let detectedFlameAttr = null;

    root.traverse((obj) => {
      if (!obj.isMesh || !obj.geometry) return;
      if (!obj.geometry.attributes.normal) {
        obj.geometry.computeVertexNormals();
      }
      const pos = obj.geometry.attributes.position;
      const vCount = pos ? pos.count : 0;
      totalVertices += vCount;
      totalTriangles += obj.geometry.index ? obj.geometry.index.count / 3 : vCount / 3;

      if (!bestMesh || vCount > bestMesh.geometry.attributes.position.count) {
        bestMesh = obj;
      }
      for (const name of Object.keys(obj.geometry.attributes)) {
        const lower = name.toLowerCase();
        if (lower === "_flame_id" || lower === "__flame_id") {
          detectedFlameAttr = name;
        }
      }
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (!mat) continue;
        if (mat.map) {
          mat.map.colorSpace = THREE.SRGBColorSpace;
          hasTexture = true;
          // trimesh GLB dışa aktarımında varsayılan baseColorFactor=[0.4,0.4,0.4] dokuyu karartır.
          if (mat.color) mat.color.setRGB(1, 1, 1);
        }
        // glTF'te metallicFactor eksikse Three.js 1.0 (tam metal) varsayar; cilt metalik değildir.
        if ("metalness" in mat) mat.metalness = 0.0;
        if ("roughness" in mat) mat.roughness = Math.max(mat.roughness ?? 0.72, 0.62);
        if ("flatShading" in mat && mat.flatShading) mat.flatShading = false;
        mat.side = THREE.FrontSide;
        mat.needsUpdate = true;
      }
    });

    return { bestMesh, totalVertices, totalTriangles, hasTexture, detectedFlameAttr };
  }

  _mountPair(beforeRoot, afterRoot, label, isSample) {
    this._clearModels();

    const beforeStats = this._inspectRoot(beforeRoot);
    const afterStats = this._inspectRoot(afterRoot);

    this.beforeGroup.add(beforeRoot);
    this.afterGroup.add(afterRoot);

    this.beforePrimaryMesh = beforeStats.bestMesh;
    this.primaryMesh = afterStats.bestMesh;
    this.flameIdAttrName = afterStats.detectedFlameAttr;
    this.flameIdMap = this._buildFlameIdMap(this.primaryMesh, this.flameIdAttrName);
    this.isSampleHead = isSample;
    this.hasModel = Boolean(this.primaryMesh);

    if (this.primaryMesh?.geometry?.attributes?.position) {
      this.originalPositions = new Float32Array(this.primaryMesh.geometry.attributes.position.array);
    }

    const box = new THREE.Box3().setFromObject(afterRoot);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 1);
    const fovRad = (this.baseFov * Math.PI) / 180;
    this.defaultDistance = (maxDim / (2 * Math.tan(fovRad / 2))) * 1.42;
    this.defaultTarget.copy(center);

    const height = Math.max(size.y, 1);
    const bottom = box.isEmpty() ? 0 : box.min.y;
    this.fadeUniforms.previewFadeStart.value = bottom + height * 0.15;
    this.fadeUniforms.previewFadeEnd.value = bottom + height * 0.27;
    this._prepareMaterials(beforeRoot);
    this._prepareMaterials(afterRoot);

    this.camera.near = Math.max(maxDim * 0.005, 0.1);
    this.camera.far = Math.max(maxDim * 30, 5000);
    this.camera.updateProjectionMatrix();

    this.controls.minDistance = this.defaultDistance * 0.35;
    this.controls.maxDistance = this.defaultDistance * 3.0;
    this._setViewInstant("front");

    return {
      label,
      isSample,
      vertexCount: Math.round(afterStats.totalVertices),
      triangleCount: Math.round(afterStats.totalTriangles),
      bboxMm: {
        x: Number(size.x.toFixed(1)),
        y: Number(size.y.toFixed(1)),
        z: Number(size.z.toFixed(1)),
      },
      hasTexture: afterStats.hasTexture,
      flameIdAttrName: afterStats.detectedFlameAttr,
      uniqueFlameIdCount: this.flameIdMap.size,
      attributes: this.primaryMesh ? Object.keys(this.primaryMesh.geometry.attributes) : [],
    };
  }

  applyTools(tools, values) {
    if (!this.primaryMesh || !this.originalPositions) return { mode: "none" };
    return applyToolsToGeometry({
      geometry: this.primaryMesh.geometry,
      originalPositions: this.originalPositions,
      flameIdAttr: this.getFlameIdAttribute(),
      flameIdMap: this.flameIdMap,
      tools,
      values,
      isSampleHead: this.isSampleHead,
    });
  }

  async exportEditedGlb() {
    if (!this.hasModel) throw new Error("Dışa aktarılacak düzenlenmiş model yok.");
    const root = this.afterGroup.children[0] || this.afterGroup;
    return this._exportGlb(root);
  }

  async exportOriginalGlb() {
    if (!this.hasModel) throw new Error("Dışa aktarılacak orijinal model yok.");
    const root = this.beforeGroup.children[0] || this.beforeGroup;
    return this._exportGlb(root);
  }

  async _exportGlb(root) {
    const swapped = [];
    let exportRoot;
    try {
      root.traverse((mesh) => {
        const materials = this.previewMaterials.get(mesh);
        if (!materials) return;
        swapped.push([mesh, mesh.material]);
        mesh.material = materials.original;
      });
      // Yalnız sahne ağacını kopyala; geometri ve Standard malzemeler paylaşılır.
      // Asenkron export sırasında ekranda Basic kalır, eşzamanlı export da güvenlidir.
      exportRoot = root.clone(true);
    } finally {
      for (const [mesh, material] of swapped) mesh.material = material;
    }
    const buffer = await this.exporter.parseAsync(exportRoot, { binary: true });
    return fixFlameIdName(buffer);
  }

  _setViewInstant(viewId) {
    const pos = computeViewPosition(viewId, this.defaultDistance, this.defaultTarget);
    this.cameraAnim = null;
    this.camera.position.set(pos.x, pos.y, pos.z);
    this.controls.target.copy(this.defaultTarget);
    this.controls.update();
    this.currentViewId = VIEW_BY_ID[viewId] ? viewId : "front";
    this.onViewChange?.(this.currentViewId);
  }

  setView(viewId, { animate = true } = {}) {
    if (!VIEW_BY_ID[viewId]) return;
    if (!animate) {
      this._setViewInstant(viewId);
      return;
    }
    const targetPos = computeViewPosition(viewId, this.defaultDistance, this.defaultTarget);
    this.cameraAnim = {
      start: performance.now(),
      duration: 260,
      fromPos: this.camera.position.clone(),
      toPos: new THREE.Vector3(targetPos.x, targetPos.y, targetPos.z),
      fromTarget: this.controls.target.clone(),
      toTarget: this.defaultTarget.clone(),
    };
    this.currentViewId = viewId;
    this.onViewChange?.(this.currentViewId);
  }

  resetCamera() {
    this.setView("front", { animate: true });
  }

  getPrimaryMesh() {
    return this.primaryMesh;
  }

  getOriginalPositions() {
    return this.originalPositions;
  }

  getFlameIdAttribute() {
    if (!this.primaryMesh || !this.flameIdAttrName) return null;
    return this.primaryMesh.geometry.attributes[this.flameIdAttrName];
  }

  /** FLAME vertex ID -> [glbVertexIndex...] eşlemesi (UV dikişleri için tek sefer kurulur) */
  getFlameIdMap() {
    return this.flameIdMap;
  }
}
