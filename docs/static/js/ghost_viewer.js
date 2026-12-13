// Minimal interactive viewer for a GHOST reconstruction.
// Data is produced by tools/export_viewer_data.py from a Rerun recording.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const COLORS = {
  bg: 0xF0EEE9,
  text: '#2A1E1E',
};

async function fetchBin(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    n += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out.buffer;
}

// Rerun stores 3x3 matrices column-major.
function mat3(cm) {
  return [
    [cm[0], cm[3], cm[6]],
    [cm[1], cm[4], cm[7]],
    [cm[2], cm[5], cm[8]],
  ];
}

function apply(R, t, p) {
  return [
    R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2] + t[0],
    R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2] + t[1],
    R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2] + t[2],
  ];
}

function discTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  g.beginPath();
  g.arc(32, 32, 30, 0, Math.PI * 2);
  g.fillStyle = '#fff';
  g.fill();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export async function startViewer(container, baseUrl, { onProgress } = {}) {
  const meta = await (await fetch(baseUrl + 'meta.json')).json();
  const F = meta.frames.length;
  const V = meta.body.vertex_count;

  // ---- download binaries with a shared progress bar -------------------------
  const P = meta.people.length;
  const total = meta.cloud.count * 9 + meta.body.face_count * 6 + P * F * V * 6;
  let loaded = 0;
  const tick = (b) => { loaded += b; onProgress && onProgress(Math.min(1, loaded / total)); };
  const [cloudBuf, facesBuf, vertsBuf] = await Promise.all([
    fetchBin(baseUrl + 'cloud.bin', tick),
    fetchBin(baseUrl + 'body_faces.bin', tick),
    fetchBin(baseUrl + 'body_verts.bin', tick),
  ]);

  // ---- renderer / scene ------------------------------------------------------
  container.innerHTML = '';
  container.classList.add('gv-root');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(COLORS.bg);

  // Recording is in RDF (OpenCV) coordinates; three.js is y-up, camera looks down -z.
  const world = new THREE.Group();
  world.scale.set(1, -1, -1);
  scene.add(world);

  scene.add(new THREE.HemisphereLight(0xffffff, 0xb8aca6, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(3, 6, 4);
  scene.add(sun);

  // ---- point cloud -----------------------------------------------------------
  {
    const N = meta.cloud.count;
    const q = new Uint16Array(cloudBuf, 0, N * 3);
    const rgb = new Uint8Array(cloudBuf, N * 6, N * 3);
    const pos = new Float32Array(N * 3);
    const lo = meta.cloud.min, hi = meta.cloud.max;
    for (let i = 0; i < N * 3; i++) {
      const a = i % 3;
      pos[i] = lo[a] + (q[i] / 65535) * (hi[a] - lo[a]);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    // Colours are stored as sRGB; three.js expects linear vertex colours and re-encodes on output,
    // so convert here or the cloud comes out washed out.
    const lut = new Float32Array(256);
    for (let i = 0; i < 256; i++) lut[i] = THREE.ColorManagement.colorSpaceToWorking
      ? new THREE.Color().setRGB(i / 255, 0, 0, THREE.SRGBColorSpace).r
      : Math.pow(i / 255, 2.2);
    const col = new Float32Array(N * 3);
    for (let i = 0; i < N * 3; i++) col[i] = lut[rgb[i]];
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const m = new THREE.PointsMaterial({
      size: meta.cloud.radius * 2.4,
      vertexColors: true,
      map: discTexture(),
      alphaTest: 0.5,
      sizeAttenuation: true,
    });
    world.add(new THREE.Points(g, m));
  }

  // ---- people ---------------------------------------------------------------
  // body_verts.bin is int16 [person][frame][vertex][xyz], quantized to meta.body.min/max.
  const verts = new Int16Array(vertsBuf);
  const blo = meta.body.min, bhi = meta.body.max;
  const faces = new THREE.BufferAttribute(new Uint16Array(facesBuf), 1);
  const people = meta.people.map((person) => {
    const geom = new THREE.BufferGeometry();
    const pos = new Float32Array(V * 3);
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setIndex(faces);
    const [r, g, b] = person.color;
    const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({
      color: new THREE.Color(`rgb(${r},${g},${b})`),
      roughness: 0.6,
      metalness: 0.0,
      side: THREE.DoubleSide,
    }));
    world.add(mesh);
    return { ...person, geom, pos, mesh };
  });

  function setBodies(f) {
    people.forEach((p, pi) => {
      const on = !p.present || p.present[f];
      p.mesh.visible = !!on;
      if (!on) return;
      const off = (pi * F + f) * V * 3;
      for (let i = 0; i < V * 3; i++) {
        const a = i % 3;
        p.pos[i] = blo[a] + ((verts[off + i] + 32768) / 65535) * (bhi[a] - blo[a]);
      }
      p.geom.attributes.position.needsUpdate = true;
      p.geom.computeVertexNormals();
      p.geom.computeBoundingSphere();
    });
  }

  // ---- camera frustums -------------------------------------------------------
  const cams = meta.cameras.map((c) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(16 * 3), 3));
    const line = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: c.color }));
    line.frustumCulled = false;
    world.add(line);
    const K = mat3(c.K);
    const [w, h] = c.resolution;
    const d = 0.35; // frustum depth in metres
    const corners = [[0, 0], [w, 0], [w, h], [0, h]].map(([u, v]) => [
      ((u - K[0][2]) / K[0][0]) * d, ((v - K[1][2]) / K[1][1]) * d, d,
    ]);
    return { ...c, line, corners };
  });

  function setCams(f) {
    for (const c of cams) {
      const p = c.poses[f];
      if (!p) { c.line.visible = false; continue; }
      const R = mat3(p.R);
      const o = p.t;
      const w = c.corners.map((k) => apply(R, o, k));
      const segs = [o, w[0], o, w[1], o, w[2], o, w[3], w[0], w[1], w[1], w[2], w[2], w[3], w[3], w[0]];
      const arr = c.line.geometry.attributes.position.array;
      segs.forEach((s, i) => arr.set(s, i * 3));
      c.line.geometry.attributes.position.needsUpdate = true;
    }
  }

  // ---- view ----------------------------------------------------------------
  const camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.05, 200);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  setBodies(0);
  setCams(0);
  function homeView() {
    world.updateMatrixWorld();
    // Frame all visible people from behind the first camera, raised a little.
    const box = new THREE.Box3();
    people.forEach((p) => { if (p.mesh.visible) box.expandByObject(p.mesh); });
    const target = box.getCenter(new THREE.Vector3());
    const spread = Math.max(1, box.getSize(new THREE.Vector3()).length());
    const c0 = cams[0].poses.find((x) => x);
    const eye = new THREE.Vector3(...c0.t).applyMatrix4(world.matrixWorld);
    const dir = eye.clone().sub(target).setY(0).normalize();
    const dist = 4.0 + 1.5 * spread;
    camera.position.copy(target).addScaledVector(dir, dist).add(new THREE.Vector3(0, dist * 0.5, 0));
    controls.target.copy(target);
    controls.update();
  }
  homeView();

  // ---- UI ------------------------------------------------------------------
  const ui = document.createElement('div');
  ui.className = 'gv-ui';
  ui.innerHTML = `
    <button class="gv-btn gv-play" title="Play / pause"><i class="fas fa-pause"></i></button>
    <input class="gv-slider" type="range" min="0" max="${F - 1}" value="0" step="1">
    <span class="gv-frame"></span>
    <button class="gv-btn gv-toggle-inputs is-on" title="Show input views"><i class="fas fa-video"></i></button>
    <button class="gv-btn gv-toggle-cams is-on" title="Show cameras"><i class="fas fa-camera"></i></button>
    <button class="gv-btn gv-home" title="Reset view"><i class="fas fa-crosshairs"></i></button>`;
  container.appendChild(ui);

  const inputs = document.createElement('video');
  inputs.className = 'gv-inputs';
  inputs.src = baseUrl + 'inputs.mp4';
  inputs.muted = true;
  inputs.playsInline = true;
  inputs.preload = 'auto';
  container.appendChild(inputs);
  inputs.addEventListener('loadeddata', () => { inputs.currentTime = (frame + 0.5) / meta.fps; });

  const hint = document.createElement('div');
  hint.className = 'gv-hint';
  hint.textContent = 'Drag to orbit · right-drag to pan · scroll to zoom';
  container.appendChild(hint);
  renderer.domElement.addEventListener('pointerdown', () => hint.classList.add('is-hidden'), { once: true });

  const slider = ui.querySelector('.gv-slider');
  const label = ui.querySelector('.gv-frame');
  const playBtn = ui.querySelector('.gv-play');

  let frame = 0;
  let playing = true;
  let acc = 0;

  function show(f) {
    frame = f;
    setBodies(f);
    setCams(f);
    slider.value = f;
    label.textContent = `${String(f + 1).padStart(3, ' ')} / ${F}`;
    if (inputs.readyState >= 1) inputs.currentTime = (f + 0.5) / meta.fps;
  }
  show(0);

  function setPlaying(p) {
    playing = p;
    playBtn.innerHTML = `<i class="fas fa-${p ? 'pause' : 'play'}"></i>`;
  }
  playBtn.onclick = () => setPlaying(!playing);
  slider.oninput = () => { setPlaying(false); show(+slider.value); };
  ui.querySelector('.gv-home').onclick = homeView;
  const toggle = (sel, fn) => {
    const b = ui.querySelector(sel);
    b.onclick = () => { b.classList.toggle('is-on'); fn(b.classList.contains('is-on')); };
  };
  toggle('.gv-toggle-cams', (on) => cams.forEach((c) => { c.line.visible = on; }));
  toggle('.gv-toggle-inputs', (on) => { inputs.style.display = on ? '' : 'none'; });
  const onKey = (e) => {
    if (!container.matches(':hover')) return;
    if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); }
    if (e.code === 'ArrowRight') { setPlaying(false); show((frame + 1) % F); }
    if (e.code === 'ArrowLeft') { setPlaying(false); show((frame - 1 + F) % F); }
  };
  window.addEventListener('keydown', onKey);

  function resize() {
    const w = container.clientWidth, h = container.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize);
  ro.observe(container);
  resize();

  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    const dt = clock.getDelta();
    if (playing) {
      acc += dt;
      const step = 1 / meta.fps;
      if (acc >= step) {
        const n = Math.floor(acc / step);
        acc -= n * step;
        show((frame + n) % F);
      }
    }
    controls.update();
    renderer.render(scene, camera);
  });

  return {
    // Free GPU memory and listeners before loading another scene into the same container.
    dispose() {
      renderer.setAnimationLoop(null);
      window.removeEventListener('keydown', onKey);
      ro.disconnect();
      controls.dispose();
      scene.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) {
          if (o.material.map) o.material.map.dispose();
          o.material.dispose();
        }
      });
      renderer.dispose();
      inputs.removeAttribute('src');
      inputs.load();
      container.innerHTML = '';
    },
  };
}
