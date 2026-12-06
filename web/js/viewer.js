import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import CameraControls from 'camera-controls';

CameraControls.install({ THREE });

export const CAMERA_PRESETS = {
  front: { id: 'front', label: 'Ön 0°', azDeg: 0, polarDeg: 90 },
  right45: { id: 'right45', label: 'Sağ +45°', azDeg: -45, polarDeg: 90 },
  left45: { id: 'left45', label: 'Sol −45°', azDeg: 45, polarDeg: 90 },
  right90: { id: 'right90', label: 'Sağ +90°', azDeg: -90, polarDeg: 90 },
  left90: { id: 'left90', label: 'Sol −90°', azDeg: 90, polarDeg: 90 },
  bottom: { id: 'bottom', label: 'Alt (Bazal)', azDeg: 0, polarDeg: 165 },
};

export const PRESET_ORDER = ['front', 'right45', 'left45', 'right90', 'left90', 'bottom'];

const LIGHTING_PROFILES = {
  natural: {
    envIntensity: 0.08,
    ambient: 0.82,
    hemi: 0.22,
    // The photo already carries chin shadows. Keep some neutral fill below the head.
    groundColor: 0xd9d3cc,
    key: 0.27,
    rim: 0.10,
  },
  studio: {
    envIntensity: 0.30,
    ambient: 0.35,
    hemi: 0.55,
    groundColor: 0x5c3e36,
    key: 0.72,
    rim: 0.30,
  },
};

function shortestAngleTarget(currentRad, targetRad) {
  let diff = (targetRad - currentRad) % (Math.PI * 2);
  if (diff > Math.PI) diff -= Math.PI * 2;
  if (diff < -Math.PI) diff += Math.PI * 2;
  return currentRad + diff;
}

export class NoseViewer {
  constructor(canvas, stageEl) {
    this.canvas = canvas;
    this.stageEl = stageEl;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.autoClear = false;
    this.renderer.setScissorTest(true);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envTexture = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    this.sceneBefore = new THREE.Scene();
    this.sceneAfter = new THREE.Scene();
    this.sceneBefore.environment = this.envTexture;
    this.sceneAfter.environment = this.envTexture;

    this.lightsBefore = this._createLightRig(this.sceneBefore);
    this.lightsAfter = this._createLightRig(this.sceneAfter);
    this.lightingMode = 'natural';
    this.setLightingMode('natural');

    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 20);
    this.camera.position.set(0, 0, 0.55);

    this.controls = new CameraControls(this.camera, canvas);
    this.controls.dollyToCursor = false;
    this.controls.smoothTime = 0.24;
    this.controls.draggingSmoothTime = 0.12;
    this.controls.minPolarAngle = 0.15;
    this.controls.maxPolarAngle = Math.PI - 0.12; // ~173 deg: avoids gimbal lock on basal view
    this.controls.minDistance = 0.16;
    this.controls.maxDistance = 1.4;

    this.loader = new GLTFLoader();
    this.clock = new THREE.Clock();

    this.mode = 'side-by-side'; // 'side-by-side' | 'curtain' | 'single'
    this.curtainRatio = 0.5;
    this.activeView = 'front';

    this.beforeMesh = null;
    this.afterMesh = null;
    this.beforeExtras = [];
    this.afterExtras = [];
    this.headCenter = new THREE.Vector3(0, 0, 0);
    this.headRadius = 0.12;
    this.defaultDistance = 0.52;
    this.metersToMesh = 1.0;
    this.meshToMeters = 1.0;

    this.width = 1;
    this.height = 1;
    this.onAfterRender = null;
    this.onResize = null;

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(stageEl);
    this.resize();

    this._rafId = 0;
    this._animate = this._animate.bind(this);
    this._rafId = requestAnimationFrame(this._animate);
  }

  _createLightRig(scene) {
    const ambient = new THREE.AmbientLight(0xffffff, 1.0);
    const hemi = new THREE.HemisphereLight(0xfffaf5);
    const key = new THREE.DirectionalLight(0xfffcf8, 0.42);
    key.position.set(0.8, 1.2, 1.6);
    const rim = new THREE.DirectionalLight(0xeef4ff, 0.18);
    rim.position.set(-1.2, 0.6, -1.0);
    scene.add(ambient, hemi, key, rim);
    return { ambient, hemi, key, rim };
  }

  setLightingMode(mode) {
    const profile = LIGHTING_PROFILES[mode] || LIGHTING_PROFILES.natural;
    this.lightingMode = mode;
    for (const [scene, rig] of [
      [this.sceneBefore, this.lightsBefore],
      [this.sceneAfter, this.lightsAfter],
    ]) {
      scene.environmentIntensity = profile.envIntensity;
      rig.ambient.intensity = profile.ambient;
      rig.hemi.intensity = profile.hemi;
      rig.hemi.groundColor.setHex(profile.groundColor);
      rig.key.intensity = profile.key;
      rig.rim.intensity = profile.rim;
    }
  }

  setComparisonMode(mode) {
    this.mode = mode;
  }

  setCurtainRatio(ratio) {
    this.curtainRatio = Math.min(0.98, Math.max(0.02, ratio));
  }

  setControlsEnabled(enabled) {
    this.controls.enabled = enabled;
  }

  resize() {
    const rect = this.stageEl.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    this.width = w;
    this.height = h;
    this.renderer.setSize(w, h, false);
    if (this.onResize) {
      this.onResize(w, h);
    }
  }

  _buildClinicalMaterial(srcMaterial) {
    const maxAniso = Math.min(this.renderer.capabilities.getMaxAnisotropy(), 16);
    const map = srcMaterial && srcMaterial.map ? srcMaterial.map : null;
    if (map) {
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = maxAniso;
      map.generateMipmaps = true;
      map.minFilter = THREE.LinearMipmapLinearFilter;
      map.needsUpdate = true;
    }
    const normalMap = srcMaterial && srcMaterial.normalMap ? srcMaterial.normalMap : null;
    if (normalMap) {
      normalMap.colorSpace = THREE.NoColorSpace;
    }

    return new THREE.MeshPhysicalMaterial({
      color: map ? 0xffffff : 0xd8b8a4,
      map,
      normalMap,
      metalness: 0.0,
      roughness: 0.86,
      diffuseRoughness: 0.55,
      sheen: 0.03,
      sheenRoughness: 0.75,
      sheenColor: new THREE.Color(0xffe8dc),
      clearcoat: 0.0,
      side: THREE.FrontSide,
    });
  }

  _buildHairMaterial(srcMaterial) {
    const maxAniso = Math.min(this.renderer.capabilities.getMaxAnisotropy(), 16);
    const map = srcMaterial && srcMaterial.map ? srcMaterial.map : null;
    if (map) {
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = maxAniso;
      map.generateMipmaps = true;
      map.minFilter = THREE.LinearMipmapLinearFilter;
      map.needsUpdate = true;
    }

    return new THREE.MeshPhysicalMaterial({
      color: map ? 0xffffff : 0x261d18,
      map,
      metalness: 0.0,
      roughness: 0.88,
      diffuseRoughness: 0.65,
      sheen: 0.24,
      sheenRoughness: 0.55,
      sheenColor: new THREE.Color(0x5a4c44),
      clearcoat: 0.0,
      side: THREE.DoubleSide,
    });
  }

  _clearCurrentMeshes() {
    for (const [scene, mesh] of [
      [this.sceneBefore, this.beforeMesh],
      [this.sceneAfter, this.afterMesh],
    ]) {
      if (mesh) {
        scene.remove(mesh);
        if (mesh.geometry) mesh.geometry.dispose();
        if (mesh.material) {
          if (mesh.material.map) mesh.material.map.dispose();
          mesh.material.dispose();
        }
      }
    }
    for (const [scene, extras] of [
      [this.sceneBefore, this.beforeExtras],
      [this.sceneAfter, this.afterExtras],
    ]) {
      for (const mesh of extras) {
        scene.remove(mesh);
        if (mesh.geometry) mesh.geometry.dispose();
        if (mesh.material) {
          if (mesh.material.map) mesh.material.map.dispose();
          mesh.material.dispose();
        }
      }
    }
    this.beforeMesh = null;
    this.afterMesh = null;
    this.beforeExtras = [];
    this.afterExtras = [];
  }

  loadGlbBuffer(arrayBuffer) {
    return new Promise((resolve, reject) => {
      this.loader.parse(
        arrayBuffer,
        '',
        (gltf) => {
          const allMeshes = [];
          gltf.scene.updateMatrixWorld(true);
          gltf.scene.traverse((obj) => {
            if (obj.isMesh && obj.geometry && obj.geometry.attributes.position) {
              allMeshes.push(obj);
            }
          });

          // Prefer the mesh carrying _flame_id as primary head mesh (keeps all 12 nose tools exact)
          let primaryMesh =
            allMeshes.find((m) => Boolean(m.geometry.attributes._flame_id)) || null;
          if (!primaryMesh) {
            let maxVerts = -1;
            for (const obj of allMeshes) {
              const count = obj.geometry.attributes.position.count;
              if (count > maxVerts) {
                maxVerts = count;
                primaryMesh = obj;
              }
            }
          }

          if (!primaryMesh) {
            reject(new Error('GLB dosyasında 3D mesh bulunamadı.'));
            return;
          }

          this._clearCurrentMeshes();

          const baseGeom = primaryMesh.geometry.clone();
          if (!primaryMesh.matrixWorld.equals(new THREE.Matrix4())) {
            baseGeom.applyMatrix4(primaryMesh.matrixWorld);
          }

          const beforeGeom = baseGeom;
          const afterGeom = baseGeom.clone();

          const srcMat = Array.isArray(primaryMesh.material)
            ? primaryMesh.material[0]
            : primaryMesh.material;
          const matBefore = this._buildClinicalMaterial(srcMat);
          const matAfter = matBefore.clone();
          matAfter.map = matBefore.map;

          this.beforeMesh = new THREE.Mesh(beforeGeom, matBefore);
          this.afterMesh = new THREE.Mesh(afterGeom, matAfter);

          this.sceneBefore.add(this.beforeMesh);
          this.sceneAfter.add(this.afterMesh);

          // Attach any secondary meshes (e.g. 3D hair shell) to both Before and After scenes
          const identityMat = new THREE.Matrix4();
          for (const extra of allMeshes) {
            if (extra === primaryMesh) continue;
            const exGeomBefore = extra.geometry.clone();
            if (!extra.matrixWorld.equals(identityMat)) {
              exGeomBefore.applyMatrix4(extra.matrixWorld);
            }
            const exGeomAfter = exGeomBefore.clone();
            const exSrcMat = Array.isArray(extra.material) ? extra.material[0] : extra.material;
            const isHair = /hair/i.test(extra.name || '') || /hair/i.test(exSrcMat?.name || '');
            const exMatBefore = isHair
              ? this._buildHairMaterial(exSrcMat)
              : this._buildClinicalMaterial(exSrcMat);
            const exMatAfter = exMatBefore.clone();
            exMatAfter.map = exMatBefore.map;

            const mBefore = new THREE.Mesh(exGeomBefore, exMatBefore);
            const mAfter = new THREE.Mesh(exGeomAfter, exMatAfter);
            this.sceneBefore.add(mBefore);
            this.sceneAfter.add(mAfter);
            this.beforeExtras.push(mBefore);
            this.afterExtras.push(mAfter);
          }

          beforeGeom.computeBoundingBox();
          beforeGeom.computeBoundingSphere();

          const box = beforeGeom.boundingBox;
          const size = new THREE.Vector3();
          box.getSize(size);
          const maxDim = Math.max(size.x, size.y, size.z);
          const isMillimeters = maxDim > 2.0;
          this.metersToMesh = isMillimeters ? 1000.0 : 1.0;
          this.meshToMeters = isMillimeters ? 0.001 : 1.0;

          box.getCenter(this.headCenter);
          // Slight upward & forward bias toward facial/nasal plane so profile views stay centered
          this.headCenter.y += size.y * 0.03;
          this.headCenter.z += size.z * 0.12;
          this.headRadius = Math.max(beforeGeom.boundingSphere.radius, maxDim * 0.5, 0.05);
          this.defaultDistance = this.headRadius * 4.2;

          this.camera.near = this.headRadius * 0.04;
          this.camera.far = this.headRadius * 60;
          this.camera.updateProjectionMatrix();

          this.controls.minDistance = this.headRadius * 1.45;
          this.controls.maxDistance = this.headRadius * 8.5;

          this.setCameraPreset('front', false);

          resolve({
            beforeMesh: this.beforeMesh,
            afterMesh: this.afterMesh,
            metersToMesh: this.metersToMesh,
            meshToMeters: this.meshToMeters,
            vertexCount: afterGeom.attributes.position.count,
            hasFlameId: Boolean(afterGeom.attributes._flame_id),
            hasTexture: Boolean(matBefore.map),
          });
        },
        (err) => {
          reject(err || new Error('GLB dosyası okunamadı.'));
        },
      );
    });
  }

  setCameraPreset(viewId, animate = true) {
    const preset = CAMERA_PRESETS[viewId] || CAMERA_PRESETS.front;
    this.activeView = preset.id;

    const targetAz = THREE.MathUtils.degToRad(preset.azDeg);
    const targetPolar = THREE.MathUtils.degToRad(preset.polarDeg);
    const c = this.headCenter;

    if (!animate) {
      const r = this.defaultDistance;
      const sinP = Math.sin(targetPolar);
      const px = c.x + r * sinP * Math.sin(targetAz);
      const py = c.y + r * Math.cos(targetPolar);
      const pz = c.z + r * sinP * Math.cos(targetAz);
      this.controls.setLookAt(px, py, pz, c.x, c.y, c.z, false);
      return;
    }

    const nextAz = shortestAngleTarget(this.controls.azimuthAngle, targetAz);
    this.controls.setTarget(c.x, c.y, c.z, true);
    this.controls.dollyTo(this.defaultDistance, true);
    this.controls.rotateTo(nextAz, targetPolar, true);
  }

  /**
   * Synchronously renders one preset pose of either Before or After scene onto the WebGL canvas
   * at a fixed resolution so 2D canvas can capture it via drawImage() in a single tick.
   */
  renderPoseToBuffer(viewId, whichScene, sizePx, drawCallback) {
    const preset = CAMERA_PRESETS[viewId] || CAMERA_PRESETS.front;
    const prevPixelRatio = this.renderer.getPixelRatio();
    const prevW = this.width;
    const prevH = this.height;

    const az = THREE.MathUtils.degToRad(preset.azDeg);
    const polar = THREE.MathUtils.degToRad(preset.polarDeg);
    const c = this.headCenter;
    const r = this.defaultDistance * 0.96;

    const exportCam = new THREE.PerspectiveCamera(
      35,
      1,
      this.headRadius * 0.04,
      this.headRadius * 60,
    );
    exportCam.position.set(
      c.x + r * Math.sin(polar) * Math.sin(az),
      c.y + r * Math.cos(polar),
      c.z + r * Math.sin(polar) * Math.cos(az),
    );
    exportCam.lookAt(c);
    exportCam.updateProjectionMatrix();

    this.renderer.setScissorTest(false);
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(sizePx, sizePx, false);
    this.renderer.setViewport(0, 0, sizePx, sizePx);
    this.renderer.setClearColor(0x1b212a, 1);
    this.renderer.clear();
    this.renderer.render(whichScene === 'before' ? this.sceneBefore : this.sceneAfter, exportCam);

    drawCallback(this.renderer.domElement);

    // Restore live viewport state
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(prevPixelRatio);
    this.renderer.setSize(prevW, prevH, false);
    this.renderer.setScissorTest(true);
  }

  _renderFrame() {
    const W = this.width;
    const H = this.height;
    if (W <= 0 || H <= 0) return;

    this.renderer.setClearColor(0x000000, 0);

    if (this.mode === 'side-by-side') {
      const halfW = Math.floor(W / 2);
      const rightW = W - halfW;
      const aspect = halfW / H;
      if (Math.abs(this.camera.aspect - aspect) > 1e-4) {
        this.camera.aspect = aspect;
        this.camera.updateProjectionMatrix();
      }

      // Left: Before
      this.renderer.setViewport(0, 0, halfW, H);
      this.renderer.setScissor(0, 0, halfW, H);
      this.renderer.clear();
      this.renderer.render(this.sceneBefore, this.camera);

      // Right: After
      this.renderer.setViewport(halfW, 0, rightW, H);
      this.renderer.setScissor(halfW, 0, rightW, H);
      this.renderer.clear();
      this.renderer.render(this.sceneAfter, this.camera);
    } else if (this.mode === 'curtain') {
      const aspect = W / H;
      if (Math.abs(this.camera.aspect - aspect) > 1e-4) {
        this.camera.aspect = aspect;
        this.camera.updateProjectionMatrix();
      }
      const splitX = Math.round(W * this.curtainRatio);

      this.renderer.setViewport(0, 0, W, H);

      // Left slice: Before
      if (splitX > 0) {
        this.renderer.setScissor(0, 0, splitX, H);
        this.renderer.clear();
        this.renderer.render(this.sceneBefore, this.camera);
      }

      // Right slice: After
      if (W - splitX > 0) {
        this.renderer.setScissor(splitX, 0, W - splitX, H);
        this.renderer.clear();
        this.renderer.render(this.sceneAfter, this.camera);
      }
    } else {
      // Single: After
      const aspect = W / H;
      if (Math.abs(this.camera.aspect - aspect) > 1e-4) {
        this.camera.aspect = aspect;
        this.camera.updateProjectionMatrix();
      }
      this.renderer.setViewport(0, 0, W, H);
      this.renderer.setScissor(0, 0, W, H);
      this.renderer.clear();
      this.renderer.render(this.sceneAfter, this.camera);
    }

    if (this.onAfterRender) {
      this.onAfterRender(this.camera, this.mode, W, H);
    }
  }

  _animate() {
    this._rafId = requestAnimationFrame(this._animate);
    const delta = Math.min(this.clock.getDelta(), 0.1);
    this.controls.update(delta);
    this._renderFrame();
  }

  dispose() {
    cancelAnimationFrame(this._rafId);
    this._resizeObserver.disconnect();
    this._clearCurrentMeshes();
    this.controls.dispose();
    if (this.envTexture) this.envTexture.dispose();
    this.renderer.dispose();
  }
}
