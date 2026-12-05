import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { computeViewPosition, VIEW_BY_ID } from "./views.js";

/**
 * Dokulu 3D kafa görüntüleyici (SOZLESME.md uyumlu, birim: mm).
 * Enes'in web/src/tools/ deformasyon kodu için orijinal vertex dizisini
 * ve _FLAME_ID attribute bilgisini temiz şekilde dışarı verir.
 */
export class HeadViewer {
  constructor(container, { onViewChange } = {}) {
    this.container = container;
    this.onViewChange = onViewChange;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xe9edf1);

    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 5000);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minDistance = 120;
    this.controls.maxDistance = 1400;

    this.loader = new GLTFLoader();
    this.modelGroup = new THREE.Group();
    this.scene.add(this.modelGroup);

    this.primaryMesh = null;
    this.originalPositions = null;
    this.flameIdAttrName = null;
    this.defaultDistance = 480;
    this.defaultTarget = new THREE.Vector3(0, 0, 0);
    this.currentViewId = "front";
    this.cameraAnim = null;

    this._setupLights();
    this._bindResize();
    this._setViewInstant("front");
    this._startLoop();
  }

  _setupLights() {
    // Klinik-doğal 3 noktalı stüdyo ışığı (sert parlama yok, burun profili net okunur)
    const hemi = new THREE.HemisphereLight(0xffffff, 0xcbd2da, 0.95);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfffaf4, 1.05);
    key.position.set(220, 320, 420);
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0xf1f5f9, 0.55);
    fill.position.set(-320, 120, 260);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight(0xffffff, 0.45);
    rim.position.set(0, 200, -400);
    this.scene.add(rim);
  }

  _bindResize() {
    const updateSize = () => {
      const w = this.container.clientWidth || 1;
      const h = this.container.clientHeight || 1;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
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
      this.renderer.render(this.scene, this.camera);
    };
    tick();
  }

  _clearModel() {
    while (this.modelGroup.children.length > 0) {
      const child = this.modelGroup.children[0];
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
      this.modelGroup.remove(child);
    }
    this.primaryMesh = null;
    this.originalPositions = null;
    this.flameIdAttrName = null;
  }

  async loadGlbArrayBuffer(buffer, label = "model.glb") {
    const gltf = await this.loader.parseAsync(buffer, "");
    return this._mountObject(gltf.scene, label);
  }

  /**
   * Geçici test için milimetre ölçekli (baş ~210 mm, belirgin burun profili)
   * prosedürel kafa modeli üretir. Gerçek rekonstrüksiyon yerine geçmez;
   * yalnız 6 kamera açısını ve dönmeyi anında doğrulamak içindir.
   */
  loadSampleHead() {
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
    // Göz ve kaş referans çizgileri (yön kontrolü için)
    ctx.fillStyle = "#3f322a";
    ctx.beginPath();
    ctx.arc(212, 232, 8, 0, Math.PI * 2);
    ctx.arc(300, 232, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#b87a6b";
    ctx.fillRect(228, 326, 56, 10);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;

    // 5023'e yakın çözünürlüklü elipsoid + belirgin burun çıkıntısı (mm ölçeği)
    const geo = new THREE.SphereGeometry(95, 64, 48);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i) * 0.84;
      let y = pos.getY(i) * 1.12;
      let z = pos.getZ(i) * 0.96;

      // Burun sırtı ve ucu (+Z yönünde, orijin göz ortasında olduğundan y: -42..+4 mm)
      if (z > 30) {
        const dx = x / 17;
        const dy = (y + 20) / 26;
        const ridge = Math.exp(-(dx * dx + dy * dy));
        const hump = Math.exp(-((x / 10) ** 2 + ((y + 8) / 14) ** 2));
        const tip = Math.exp(-((x / 13) ** 2 + ((y + 32) / 11) ** 2));
        z += ridge * 18 + hump * 9 + tip * 15;
      }

      // Çene ve alın hafif şekillendirme
      if (y < -45) {
        x *= 0.86;
      }
      pos.setXYZ(i, x, y, z);
    }
    geo.computeVertexNormals();

    // Test amaçlı sentetik _flame_id attribute'u
    const ids = new Uint16Array(pos.count);
    for (let i = 0; i < pos.count; i++) ids[i] = i % 5023;
    geo.setAttribute("_flame_id", new THREE.BufferAttribute(ids, 1));

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      roughness: 0.62,
      metalness: 0.0,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = "SampleHeadMM";
    group.add(mesh);

    return this._mountObject(group, "Örnek test kafası (mm)");
  }

  _mountObject(root, label) {
    this._clearModel();

    let bestMesh = null;
    let totalVertices = 0;
    let totalTriangles = 0;
    let hasTexture = false;
    let detectedFlameAttr = null;

    root.traverse((obj) => {
      if (!obj.isMesh || !obj.geometry) return;
      const pos = obj.geometry.attributes.position;
      const vCount = pos ? pos.count : 0;
      totalVertices += vCount;
      totalTriangles += obj.geometry.index ? obj.geometry.index.count / 3 : vCount / 3;

      if (!bestMesh || vCount > bestMesh.geometry.attributes.position.count) {
        bestMesh = obj;
      }

      const attrNames = Object.keys(obj.geometry.attributes);
      for (const name of attrNames) {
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
        }
        // Çift yüzlü olmayan geçici ağlarda kenar kaybını önle
        mat.side = THREE.FrontSide;
      }
    });

    this.modelGroup.add(root);
    this.primaryMesh = bestMesh;
    this.flameIdAttrName = detectedFlameAttr;

    if (bestMesh?.geometry?.attributes?.position) {
      this.originalPositions = new Float32Array(bestMesh.geometry.attributes.position.array);
    }

    // Bounding box'a göre güvenli kamera mesafesi hesapla (mm ya da m ölçeğine uyumlu)
    const box = new THREE.Box3().setFromObject(root);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 1);
    const fovRad = (this.camera.fov * Math.PI) / 180;
    this.defaultDistance = (maxDim / (2 * Math.tan(fovRad / 2))) * 1.42;
    this.defaultTarget.copy(center);

    this.camera.near = Math.max(maxDim * 0.005, 0.1);
    this.camera.far = Math.max(maxDim * 30, 5000);
    this.camera.updateProjectionMatrix();

    this.controls.minDistance = this.defaultDistance * 0.35;
    this.controls.maxDistance = this.defaultDistance * 3.0;
    this._setViewInstant("front");

    return {
      label,
      vertexCount: Math.round(totalVertices),
      triangleCount: Math.round(totalTriangles),
      bboxMm: {
        x: Number(size.x.toFixed(1)),
        y: Number(size.y.toFixed(1)),
        z: Number(size.z.toFixed(1)),
      },
      hasTexture,
      flameIdAttrName: detectedFlameAttr,
      attributes: bestMesh ? Object.keys(bestMesh.geometry.attributes) : [],
    };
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
      duration: 280,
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

  /** Enes'in web/src/tools/ modülü için temiz erişim kancaları */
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
}
