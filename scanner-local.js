// Escáner de Evolución · Reto Glúteo Brasileño
// Análise 100% no celular da cliente (MediaPipe Pose, gratuito). As fotos nunca saem do aparelho.
// Mede a silhueta nas duas fotos (cintura, quadril, projeção do glúteo), cruza com as medidas
// de fita métrica registradas no app e monta o resultado no formato que o app já desenha.

// A biblioteca (com a telemetria desligada) fica no seu site; os arquivos grandes vêm dos servidores oficiais.
// O celular só BAIXA esses arquivos: nenhuma foto é enviada.
const BASE = new URL("vendor/mediapipe/", document.baseURI).href;
const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
const FRAME_ASPECT = 3 / 4; // o app mostra a foto "Después" num quadro 3:4 com object-cover

// Variação normal da medição entre duas fotos da mesma pessoa sem mudança real (calibrado em testes).
// Abaixo destes valores o app diz "sin cambio claro" em vez de inventar progresso.
const NOISE = { whr: 0.03, width: 0.04, proj: 0.045 };

// ---------------------------------------------------------------- MediaPipe
// Erro técnico com a etapa onde falhou, para aparecer na tela (ajuda a diagnosticar no iPhone).
class StageError extends Error {
  constructor(stage, e) { super(stage + ": " + ((e && (e.message || e.name)) || String(e))); this.stage = stage; }
}
async function stage(name, fn) { try { return await fn(); } catch (e) { if (e instanceof StageError || e instanceof PhotoError) throw e; throw new StageError(name, e); } }

const WASM_SOURCES = [WASM, "https://unpkg.com/@mediapipe/tasks-vision@1.4.0/wasm"];
// Configurações tentadas em ordem: se uma falhar no aparelho (ex.: Safari do iPhone), tenta a próxima.
const CONFIGS = [
  { delegate: "CPU", htmlCanvas: false },
  { delegate: "CPU", htmlCanvas: true },
  { delegate: "GPU", htmlCanvas: true },
];
let cfgIndex = 0, landmarkerPromise = null, visionMod = null, filesetCache = null, modelBuf = null;
const failures = [];

async function loadModel() {
  if (modelBuf) return modelBuf;
  const r = await fetch(MODEL_URL, { mode: "cors" });
  if (!r.ok) throw new Error("HTTP " + r.status);
  modelBuf = new Uint8Array(await r.arrayBuffer());
  return modelBuf;
}
async function loadFileset() {
  if (filesetCache) return filesetCache;
  let last;
  for (const src of WASM_SOURCES) {
    try {
      const fs = await visionMod.FilesetResolver.forVisionTasks(src);
      // confere se o arquivo .wasm está acessível (o erro do próprio MediaPipe costuma ser genérico)
      const r = await fetch(fs.wasmBinaryPath, { method: "HEAD", mode: "cors" });
      if (!r.ok) throw new Error("HTTP " + r.status + " " + src);
      return (filesetCache = fs);
    } catch (e) { last = e; }
  }
  throw last;
}
async function createLandmarker(cfg) {
  const opts = {
    baseOptions: { modelAssetBuffer: modelBuf, delegate: cfg.delegate },
    runningMode: "IMAGE",
    numPoses: 2,
    outputSegmentationMasks: true,
    minPoseDetectionConfidence: 0.5,
  };
  if (cfg.htmlCanvas) opts.canvas = document.createElement("canvas");
  return visionMod.PoseLandmarker.createFromOptions(filesetCache, opts);
}
function getLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      if (typeof WebAssembly !== "object") throw new StageError("wasm", new Error("WebAssembly desactivado (¿Modo de Aislamiento?)"));
      visionMod = visionMod || await stage("biblioteca", () => import(BASE + "vision_bundle.mjs"));
      await stage("descarga-wasm", loadFileset);
      await stage("descarga-modelo", loadModel);
      while (cfgIndex < CONFIGS.length) {
        try { return await createLandmarker(CONFIGS[cfgIndex]); }
        catch (e) { failures.push("inicio[" + cfgIndex + "]: " + (e && e.message)); console.error(e); cfgIndex++; }
      }
      throw new StageError("inicio", new Error(failures.join(" | ")));
    })().catch((e) => { landmarkerPromise = null; if (cfgIndex >= CONFIGS.length) cfgIndex = 0; throw e; });
  }
  return landmarkerPromise;
}
// Se a detecção falhar com uma configuração, descarta e tenta a próxima.
async function detectWithFallback(img) {
  for (;;) {
    const lm = await getLandmarker();
    try {
      const res = lm.detect(img);
      const masks = res.segmentationMasks || [];
      const arrays = masks.map((m) => ({ W: m.width, H: m.height, data: m.getAsFloat32Array().slice() }));
      masks.forEach((m) => m.close());
      return { landmarks: res.landmarks || [], masks: arrays };
    } catch (e) {
      console.error(e);
      failures.push("detección[" + cfgIndex + "]: " + (e && e.message));
      try { lm.close(); } catch (_) {}
      landmarkerPromise = null;
      cfgIndex++;
      if (cfgIndex >= CONFIGS.length) { cfgIndex = 0; throw new StageError("detección", new Error(failures.join(" | "))); }
    }
  }
}

function loadImage(src) {
  return new Promise((ok, fail) => {
    const im = new Image();
    im.onload = () => ok(im);
    im.onerror = () => fail(new Error("No se pudo abrir la foto. Vuelve a subirla."));
    im.src = src;
  });
}

// Desenha a foto num canvas comum (o Safari às vezes falha ao passar a <img> direto).
function toCanvas(img) {
  const c = document.createElement("canvas");
  c.width = img.naturalWidth || img.width; c.height = img.naturalHeight || img.height;
  c.getContext("2d").drawImage(img, 0, 0);
  return c;
}

class PhotoError extends Error {}

// ---------------------------------------------------------------- medição de uma foto
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function distToSegment(px, py, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y, l2 = dx * dx + dy * dy || 1;
  const t = Math.max(0, Math.min(1, ((px - a.x) * dx + (py - a.y) * dy) / l2));
  return Math.hypot(px - (a.x + t * dx), py - (a.y + t * dy));
}

async function measurePhoto(src) {
  const img = await stage("foto", async () => toCanvas(await loadImage(src)));
  const res = await detectWithFallback(img);
  const poses = res.landmarks;
  if (!poses.length) throw new PhotoError("no_person");
  if (poses.length > 1) throw new PhotoError("two_people");
  if (!res.masks.length) throw new StageError("máscara", new Error("sin máscara"));

  const W = res.masks[0].W, H = res.masks[0].H;
  const m = res.masks[0].data;

  const L = poses[0];
  const P = (i) => ({ x: L[i].x * W, y: L[i].y * H, v: L[i].visibility ?? 1, inside: L[i].x > 0.01 && L[i].x < 0.99 && L[i].y > 0.01 && L[i].y < 0.99 });
  const need = [11, 12, 23, 24, 25, 26].map(P);
  if (need.some((p) => p.v < 0.5 || !p.inside)) throw new PhotoError("cropped");

  const [lS, rS, lH, rH, lK, rK] = need;
  const sh = mid(lS, rS), hp = mid(lH, rH), kn = mid(lK, rK);
  const torso = dist(sh, hp);
  if (torso < 0.14 * H) throw new PhotoError("far");

  // Orientação: de frente, de costas ou de lado.
  const shoulderW = Math.abs(lS.x - rS.x), hipJointW = Math.abs(lH.x - rH.x);
  const spread = Math.max(shoulderW, hipJointW * 1.3) / torso;
  let view;
  if (spread < 0.42) view = "side";
  else if (spread < 0.6) view = "diagonal";
  else view = lS.x > rS.x ? "front" : "back";

  // Máscara binária da pessoa, sem os braços (eles colam no corpo e "engordam" a medida).
  const armR = 0.1 * torso;
  const segs = []; // [a, b, raio]
  const handOf = (w, a, b) => { const pa = P(a), pb = P(b); return pa.v > 0.3 && pb.v > 0.3 ? mid(pa, pb) : P(w); };
  for (const [s, e, w, h1, h2] of [[11, 13, 15, 17, 19], [12, 14, 16, 18, 20]]) {
    const S = P(s), E = P(e), Wr = P(w), Hd = handOf(w, h1, h2);
    if (E.v > 0.3) segs.push([S, E, armR]);
    if (E.v > 0.3 && Wr.v > 0.3) segs.push([E, Wr, armR * 0.9]);
    if (Wr.v > 0.3) {
      // mão (e o que ela segura): estende além da mão e usa um raio maior
      const tip = { x: Hd.x + (Hd.x - Wr.x) * 0.8, y: Hd.y + (Hd.y - Wr.y) * 0.8 };
      segs.push([Wr, tip, armR * 1.4]);
    }
  }
  const onArm = (x, y) => { for (const [a, b, r] of segs) if (distToSegment(x, y, a, b) < r) return true; return false; };

  const kneeY = kn.y;
  // De lado: para onde ela está olhando (a borda de trás é a das costas e do glúteo).
  // Vários sinais votam: nariz × orelhas, ponta do pé × calcanhar, nariz × ombros.
  const nose = P(0), ears = mid(P(7), P(8)), toes = mid(P(31), P(32)), heels = mid(P(29), P(30));
  let vote = 0;
  if (nose.v > 0.3) vote += 2 * Math.sign(nose.x - ears.x) + Math.sign(nose.x - sh.x);
  if (Math.min(P(31).v, P(29).v) > 0.3) vote += 1.5 * Math.sign(toes.x - heels.x);
  const facingRight = vote > 0;
  const isSide = view === "side" || view === "diagonal";

  const yTop = Math.max(0, Math.floor(sh.y + 0.35 * torso));
  const yBot = Math.min(H - 1, Math.ceil(hp.y + 0.55 * (kneeY - hp.y)));
  const center = (y) => {
    if (y <= hp.y) { const t = (y - sh.y) / (hp.y - sh.y || 1); return sh.x + t * (hp.x - sh.x); }
    const t = (y - hp.y) / (kneeY - hp.y || 1); return hp.x + t * (kn.x - hp.x);
  };
  const reach = 0.95 * torso;
  const rows = [];
  let fuzzy = 0, total = 0, touchesEdge = false;
  for (let y = yTop; y <= yBot; y++) {
    const cx = center(y);
    const x0 = Math.max(0, Math.floor(cx - reach)), x1 = Math.min(W - 1, Math.ceil(cx + reach));
    let left = -1, right = -1, armMin = Infinity, armMax = -Infinity;
    for (let x = x0; x <= x1; x++) {
      const v = m[y * W + x];
      if (v > 0.15 && v < 0.85) fuzzy++;
      if (v > 0.5) total++;
      if (v <= 0.5) continue;
      if (onArm(x, y)) { if (x < armMin) armMin = x; if (x > armMax) armMax = x; continue; }
      if (left < 0) left = x;
      right = x;
    }
    if (left >= 0) {
      if (left <= 1 || right >= W - 2) touchesEdge = true;
      // Borda "suja": o braço (ou a mão) encosta nela, então a borda real está escondida.
      const margin = armR * 0.6;
      const dl = armMin !== Infinity && armMin < left + margin;
      const dr = armMax !== -Infinity && armMax > right - margin;
      rows.push({ y, left, right, w: right - left, dl, dr, dirty: dl || dr });
    }
  }
  if (window.__RGB_DEBUG) window.__RGB_LAST = { m, segs, rows, W, H, armR };
  if (rows.length < 10) throw new PhotoError("no_body");
  if (touchesEdge) throw new PhotoError("cropped");

  // Mediana de 5 linhas vizinhas (só linhas válidas) para ignorar pontos soltos da máscara.
  const smooth = (list, val) => list.map((r, i) => {
    const win = list.slice(Math.max(0, i - 2), i + 3).filter((q) => Math.abs(q.y - r.y) <= 4).map(val).sort((a, b) => a - b);
    return win[Math.floor(win.length / 2)];
  });
  const wA = sh.y + 0.45 * torso, wB = hp.y - 0.1 * torso;
  const hA = hp.y - 0.12 * torso, hB = hp.y + 0.45 * (kneeY - hp.y);
  const inBand = (r, a, b) => r.y >= a && r.y <= b;
  const nWaist = rows.filter((r) => inBand(r, wA, wB)).length || 1;
  const nHip = rows.filter((r) => inBand(r, hA, hB)).length || 1;
  const enough = (n, all) => n >= Math.max(3, 0.4 * all);

  // Largura (de frente/costas) ou profundidade (de lado): precisa das duas bordas limpas.
  const both = rows.filter((r) => !r.dirty);
  const bw = smooth(both, (q) => q.w);
  both.forEach((r, i) => (r.ws = bw[i]));
  const waistRows = both.filter((r) => inBand(r, wA, wB)), hipRows = both.filter((r) => inBand(r, hA, hB));
  const widthOk = enough(waistRows.length, nWaist) && enough(hipRows.length, nHip);

  const out = { view, W, H, torso, facingRight, fuzzy: total ? fuzzy / total : 1, kneeSpread: Math.abs(lK.x - rK.x) / torso };

  if (widthOk) {
    const waist = waistRows.reduce((a, b) => (b.ws < a.ws ? b : a));
    const hips = hipRows.reduce((a, b) => (b.ws > a.ws ? b : a));
    out.waist = { y: waist.y, left: waist.left, right: waist.right, w: waist.ws / torso };
    out.hips = { y: hips.y, left: hips.left, right: hips.right, w: hips.ws / torso };
    out.whr = out.waist.w / out.hips.w;
    out.armsClose = waistRows.length < 0.8 * nWaist || hipRows.length < 0.8 * nHip;
  } else if (!isSide) {
    throw new PhotoError("arms");
  }

  // De lado: projeção do glúteo = quanto o glúteo sai para trás em relação à curva das costas na cintura.
  if (isSide) {
    const backDirty = (r) => (facingRight ? r.dl : r.dr);
    const backX = (r) => (facingRight ? -r.left : r.right); // maior = mais para trás
    const bk = rows.filter((r) => !backDirty(r));
    const bs = smooth(bk, backX);
    bk.forEach((r, i) => (r.bs = bs[i]));
    const wr = bk.filter((r) => inBand(r, wA, wB)), gr = bk.filter((r) => inBand(r, hA, hB));
    if (!enough(wr.length, nWaist) || !enough(gr.length, nHip)) throw new PhotoError("arms");
    const lumbar = wr.reduce((a, b) => (b.bs < a.bs ? b : a));
    const glute = gr.reduce((a, b) => (b.bs > a.bs ? b : a));
    out.glute = {
      y: glute.y, left: glute.left, right: glute.right,
      lumbarY: lumbar.y, edge: facingRight ? -glute.bs : glute.bs,
      proj: (glute.bs - lumbar.bs) / torso,
    };
    out.armsClose = out.armsClose || wr.length < 0.8 * nWaist || gr.length < 0.8 * nHip;
  }
  if (window.__RGB_DEBUG) out.debug = { m, segs, rows, sh, hp, kn, armR, L: L.map((q) => [q.x * W, q.y * H, q.visibility]) };

  return out;
}

// ---------------------------------------------------------------- caixas no quadro 3:4 do app
const clamp = (v) => Math.max(0, Math.min(1, v));
function toFrame(x0, y0, x1, y1, W, H) {
  let xmin = x0 / W, xmax = x1 / W, ymin = y0 / H, ymax = y1 / H;
  const aspect = W / H;
  if (aspect > FRAME_ASPECT) {
    const vis = FRAME_ASPECT / aspect, off = (1 - vis) / 2;
    xmin = (xmin - off) / vis; xmax = (xmax - off) / vis;
  } else {
    const vis = aspect / FRAME_ASPECT, off = (1 - vis) / 2;
    ymin = (ymin - off) / vis; ymax = (ymax - off) / vis;
  }
  xmin = clamp(xmin); xmax = clamp(xmax); ymin = clamp(ymin); ymax = clamp(ymax);
  if (xmax - xmin < 0.02 || ymax - ymin < 0.02) return null;
  return { x: xmin, y: ymin, width: xmax - xmin, height: ymax - ymin };
}

// ---------------------------------------------------------------- medidas de fita métrica e peso
const isDate = (d) => typeof d === "string" && /^\d{4}-\d{2}-\d{2}$/.test(d);
const days = (a, b) => Math.round((Date.parse(b) - Date.parse(a)) / 864e5);
const num = (v, min, max) => { const n = Number(v); return Number.isFinite(n) && n >= min && n <= max ? n : null; };
const fmt = (n, d = 1) => n.toLocaleString("es", { minimumFractionDigits: d === 2 ? 2 : 0, maximumFractionDigits: d });
const sign = (d, dec = 1) => (d > 0 ? "+" : d < 0 ? "−" : "±") + fmt(Math.abs(d), dec);
const dm = (d) => d.slice(8, 10) + "/" + d.slice(5, 7);

function series(list, fields) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((x) => x && isDate(x.date))
    .map((x) => { const o = { date: x.date }; for (const [k, a, b] of fields) o[k] = num(x[k], a, b); return o; })
    .filter((o) => fields.every(([k]) => o[k] !== null))
    .sort((a, b) => a.date.localeCompare(b.date));
}
function nearest(s, date) {
  if (!isDate(date)) return null;
  let best = null;
  for (const x of s) { const d = Math.abs(days(x.date, date)); if (d <= 21 && (!best || d < best.d)) best = { ...x, d }; }
  return best;
}
function tapeFacts(measures, weights, bDate, aDate) {
  const ms = series(measures, [["cintura", 40, 200], ["cadera", 50, 220]]);
  const ws = series(weights, [["kg", 30, 250]]);
  const f = { lines: [], waist: null, hips: null, has: ms.length > 0 };
  let a = nearest(ms, bDate), b = nearest(ms, aDate), note = "";
  if (!(a && b && a.date !== b.date) && ms.length >= 2) { a = ms[0]; b = ms[ms.length - 1]; note = `Del ${dm(a.date)} al ${dm(b.date)}:`; }
  if (a && b && a.date !== b.date) {
    f.waist = b.cintura - a.cintura; f.hips = b.cadera - a.cadera;
    if (note) f.lines.push(note);
    f.lines.push(`Cintura: ${fmt(a.cintura)} → ${fmt(b.cintura)} cm (${sign(f.waist)} cm)`);
    f.lines.push(`Cadera / glúteo: ${fmt(a.cadera)} → ${fmt(b.cadera)} cm (${sign(f.hips)} cm)`);
  }
  const wa = nearest(ws, bDate), wb = nearest(ws, aDate);
  if (wa && wb && wa.date !== wb.date) f.lines.push(`Peso: ${fmt(wa.kg)} → ${fmt(wb.kg)} kg (${sign(wb.kg - wa.kg)} kg)`);
  return f;
}

// ---------------------------------------------------------------- textos
const pick = (arr, seed) => arr[Math.abs(seed) % arr.length];
const pct = (a, b) => ((b - a) / a) * 100;
const classify = (delta, noise, better) => (Math.abs(delta) < noise ? "igual" : (delta > 0) === (better === "up") ? "mejoro" : "menos");
const ICON = { mejoro: "✅", igual: "➖", menos: "⚠️" };

const PHOTO_MSG = {
  no_person: "No encontramos tu cuerpo en una de las fotos. Tómate la foto de cuerpo entero, con buena luz y un fondo despejado.",
  two_people: "Hay más de una persona en una de las fotos. Usa fotos donde aparezcas solo tú.",
  cropped: "En una de las fotos tu cuerpo sale cortado. Necesitamos verte de los hombros a las rodillas, sin salir del borde de la foto.",
  far: "En una de las fotos estás muy lejos. Acércate (o acerca el celular) para que tu cuerpo ocupe casi toda la altura de la foto.",
  arms: "Tus brazos o tus manos tapan el borde de tu cintura o de tu cadera en una de las fotos. Tómate la foto con los brazos separados del cuerpo (o las manos en la cabeza) y sin cosas en las manos.",
  no_body: "No pudimos leer bien tu silueta. Usa ropa ajustada (legging y top), un fondo liso y buena luz.",
};

function buildResult(B, A, tape, ctx) {
  const seed = Math.round((A.whr || 0) * 1000 + (A.glute ? A.glute.proj * 1000 : 0) + (ctx.days || 0));
  const side = A.view === "side" || A.view === "diagonal";
  const regions = [];
  const tips = [];
  const weak = new Set();
  let score = 5;

  // Cintura × quadril (só de frente ou de costas; de lado a "largura" seria a profundidade da barriga)
  let whrLine = null;
  if (!side) {
  const dWhr = A.whr - B.whr;
  const whrState = classify(dWhr, NOISE.whr, "down");
  const hipPct = pct(B.hips.w, A.hips.w);
  const hipState = classify(hipPct / 100, NOISE.width, "up");
  const waistPct = pct(B.waist.w, A.waist.w);
  const waistState = classify(waistPct / 100, NOISE.width, "down");

  const conf = (A.armsClose || B.armsClose || ctx.poseDiff) ? " (confianza media: brazos o pose distintos)" : "";

  // Cintura
  {
    let note;
    if (waistState === "mejoro") note = `Tu cintura se ve ${fmt(Math.abs(waistPct), 0)}% más fina en relación a tu altura de torso.`;
    else if (waistState === "menos") note = `Tu cintura se ve ${fmt(Math.abs(waistPct), 0)}% más ancha en la foto. Puede ser la postura, la respiración o la ropa: compara con tu cinta métrica.`;
    else note = "Sin cambio claro en el ancho de la cintura todavía.";
    if (tape.waist !== null) note += ` Tu cinta métrica marca ${sign(tape.waist)} cm.`;
    const st = tape.waist !== null ? (tape.waist <= -0.5 ? "mejoro" : tape.waist >= 0.5 ? "menos" : waistState) : waistState;
    const box = toFrame(A.waist.left, A.waist.y - 0.06 * A.torso, A.waist.right, A.waist.y + 0.06 * A.torso, A.W, A.H);
    if (box) regions.push({ key: "cintura", label: "Cintura", note: `${ICON[st]} ${note}${conf}`, ...box, st });
    if (st === "mejoro") score += 1; else weak.add("cintura");
  }

  // Quadril / glúteo médio (largura)
  {
    let note;
    if (hipState === "mejoro") note = `Tu cadera se ve ${fmt(Math.abs(hipPct), 0)}% más ancha: el glúteo medio está ganando volumen a los lados.`;
    else if (hipState === "menos") note = `Tu cadera se ve ${fmt(Math.abs(hipPct), 0)}% más angosta en la foto. Si bajaste de peso es normal; la forma se construye con los ejercicios de abducción.`;
    else note = "El ancho de la cadera está igual por ahora.";
    if (tape.hips !== null) note += ` Tu cinta métrica marca ${sign(tape.hips)} cm.`;
    const st = tape.hips !== null ? (tape.hips >= 0.5 ? "mejoro" : tape.hips <= -0.5 ? "menos" : hipState) : hipState;
    const box = toFrame(A.hips.left, A.hips.y - 0.12 * A.torso, A.hips.right, A.hips.y + 0.12 * A.torso, A.W, A.H);
    if (box) regions.push({ key: "gluteo_medio", label: "Cadera", note: `${ICON[st]} ${note}${conf}`, ...box, st });
    if (st === "mejoro") score += 1; else weak.add("cadera");
  }

  // Curva (relação cintura/quadril da silhueta)
  whrLine = `Curva de tu silueta (cintura ÷ cadera): ${fmt(B.whr, 2)} → ${fmt(A.whr, 2)}${whrState === "mejoro" ? " (más curva ✅)" : whrState === "menos" ? "" : " (igual)"}`;
  if (whrState === "mejoro") score += 1.5; else if (whrState === "menos") score -= 0.5;
  } else {
    // De lado: a cinta métrica ainda diz se cintura e quadril mudaram.
    if (tape.waist !== null) { if (tape.waist <= -0.5) score += 1; else weak.add("cintura"); }
    if (tape.hips !== null) { if (tape.hips >= 0.5) score += 1; else weak.add("cadera"); }
  }

  // Projeção do glúteo (só de lado)
  let projLine = null;
  if (A.glute && B.glute) {
    const d = A.glute.proj - B.glute.proj;
    const st = classify(d, NOISE.proj, "up");
    const note = st === "mejoro" ? "Tu glúteo sobresale más hacia atrás respecto a tu espalda: más proyección. ¡El hip thrust está funcionando!"
      : st === "menos" ? "Tu glúteo se ve con menos proyección en esta foto. Revisa que la postura sea la misma (sin meter la cadera)."
      : "La proyección del glúteo está igual por ahora.";
    const x0 = A.facingRight ? A.glute.edge - 0.05 * A.torso : A.glute.edge - 0.45 * A.torso;
    const x1 = A.facingRight ? A.glute.edge + 0.45 * A.torso : A.glute.edge + 0.05 * A.torso;
    const box = toFrame(x0, A.glute.y - 0.2 * A.torso, x1, A.glute.y + 0.15 * A.torso, A.W, A.H);
    if (box) regions.push({ key: "gluteo_maximo", label: "Glúteo", note: `${ICON[st]} ${note}`, ...box, st });
    projLine = `Proyección del glúteo (cuánto sale hacia atrás, en % de tu torso): ${fmt(B.glute.proj * 100, 0)}% → ${fmt(A.glute.proj * 100, 0)}%${st === "mejoro" ? " ✅" : st === "igual" ? " (igual)" : ""}`;
    if (st === "mejoro") score += 1.5; else weak.add("gluteo");
  } else {
    weak.add("gluteo_sin_dato");
  }

  score = Math.max(1, Math.min(10, Math.round(score)));
  const improved = regions.filter((r) => r.st === "mejoro").map((r) => r.label.toLowerCase());
  const tapeWins = [];
  if (tape.waist !== null && tape.waist <= -0.5) tapeWins.push(`cintura ${sign(tape.waist)} cm`);
  if (tape.hips !== null && tape.hips >= 0.5) tapeWins.push(`cadera ${sign(tape.hips)} cm`);

  // Resumo
  const days_ = ctx.days;
  let resumen;
  if (improved.length >= 2) resumen = pick([
    `¡Tu cuerpo está respondiendo! ${days_ ? `En ${days_} días` : "Desde tu foto de antes"} se nota cambio en ${improved.join(" y ")}. 💪`,
    `¡Qué buen avance! Tu silueta muestra cambio real en ${improved.join(" y ")}${days_ ? ` en ${days_} días` : ""}. Sigue así. 🔥`,
  ], seed);
  else if (improved.length === 1 && tapeWins.length) resumen = pick([
    `¡Vas muy bien! En la foto se nota cambio en tu ${improved[0]}, y tu cinta métrica lo confirma: ${tapeWins.join(" y ")}. 💪`,
    `Tu ${improved[0]} ya muestra cambio en la foto y tu cinta métrica marca ${tapeWins.join(" y ")}. ¡Tu cuerpo está respondiendo! 🔥`,
  ], seed);
  else if (improved.length === 1) resumen = pick([
    `Vas por buen camino: ya se nota cambio en tu ${improved[0]}. Lo demás todavía está igual, y es normal: el cuerpo cambia por partes. 💪`,
    `Tu ${improved[0]} ya muestra cambio. El resto todavía no se mueve en la foto: con constancia, llega. 🔥`,
  ], seed);
  else if (tapeWins.length) resumen = pick([
    `En la foto el cambio todavía es pequeño, pero tu cinta métrica no miente: ${tapeWins.join(" y ")}. ¡Tu cuerpo sí está cambiando! 💪`,
    `Tu cinta métrica ya muestra resultado (${tapeWins.join(" y ")}), aunque en la foto todavía se nota poco. Es normal: la foto tarda más en mostrarlo. 🔥`,
  ], seed);
  else resumen = pick([
    "En estas fotos todavía no se ve un cambio claro, y está bien: el cambio visible suele aparecer entre la semana 4 y la 8. Lo importante es no parar. 💪",
    "Tu silueta está igual por ahora. No es retroceso: el músculo se construye antes de verse. Sigue con tu plan y vuelve a escanear en 30 días. 🔥",
  ], seed);
  if (improved.length >= 2 && tapeWins.length) resumen += ` Y tu cinta métrica lo confirma: ${tapeWins.join(" y ")}.`;
  if ((tape.waist !== null || tape.hips !== null) && !tapeWins.length) resumen += " Tus medidas con cinta métrica son la prueba más confiable: abajo las tienes junto a tus fotos.";

  // Metas e exercícios para o que menos melhorou
  const metas = [], ejercicios = [];
  if (weak.has("gluteo") || weak.has("gluteo_sin_dato")) { metas.push("Hip thrust 4 veces por semana, con pausa de 2 segundos arriba."); ejercicios.push("Hip thrust", "Frog pump"); }
  if (weak.has("cadera")) { metas.push("3 series diarias de abducción lateral (15 por lado) para el glúteo medio."); ejercicios.push("Abducción lateral acostada", "Clamshell"); }
  if (weak.has("cintura")) { metas.push("Vacuum abdominal de 5 minutos todos los días y proteína en cada comida."); ejercicios.push("Vacuum abdominal", "Plancha"); }
  for (const extra of [
    "Subir un poco la carga o las repeticiones del hip thrust cada semana (sobrecarga progresiva).",
    "Completar los 28 días del Reto sin saltarte más de 1 día por semana.",
    "Medir cintura y cadera cada domingo y anotarlo en Evolución.",
  ]) if (metas.length < 3) metas.push(extra);
  if (!ejercicios.length) ejercicios.push("Sentadilla búlgara", "Peso muerto rumano");

  // Dica de foto
  if ((A.armsClose || B.armsClose) && !side) tips.push("separa un poco los brazos del cuerpo (o pon las manos en la cabeza)");
  if (ctx.poseDiff) tips.push("usa la misma pose y la misma separación de pies en las dos fotos");
  if (A.fuzzy > 0.35 || B.fuzzy > 0.35) tips.push("usa ropa más ajustada y una luz de frente");
  if (!side) tips.push("suma un escaneo con fotos de lado: así medimos la proyección del glúteo");
  else tips.push("de lado, cruza los brazos al frente o pon las manos en la cabeza, sin tapar la espalda ni el glúteo");
  const consejoFoto = tips.length ? "Para tu próxima foto: " + tips.slice(0, 2).join(" y ") + "." : "Para tu próxima foto: mismo lugar, misma distancia y el celular a la altura de la cadera.";

  const parts = [resumen];
  const nums = [whrLine, projLine].filter(Boolean);
  if (nums.length) parts.push("📐 Medido en tu silueta:\n" + nums.map((l) => "• " + l).join("\n"));
  if (tape.lines.length) parts.push("📏 Tus medidas con cinta métrica:\n" + tape.lines.map((l) => "• " + l).join("\n"));
  else parts.push("📏 Registra tu cintura y tu cadera con cinta métrica en Evolución el mismo día de la foto: el próximo análisis las cruzará con tu silueta y será mucho más preciso.");
  parts.push("🎯 Tus metas para los próximos 30 días:\n" + metas.slice(0, 3).map((m) => "• " + m).join("\n"));
  parts.push("🏋️ Ejercicios para priorizar:\n" + [...new Set(ejercicios)].slice(0, 4).map((e) => "• " + e).join("\n"));
  parts.push("📸 " + consejoFoto);
  parts.push("🔒 Este análisis se hizo en tu celular: tus fotos no se enviaron a ningún lugar.");

  return {
    score,
    regions: regions.map(({ st, ...r }) => r),
    highlights: regions.filter((r) => r.st === "mejoro").map((r) => r.label),
    feedback: parts.join("\n\n"),
  };
}

// ---------------------------------------------------------------- API usada pelo app
async function analyze({ before, after, measures, weights }) {
  let B, A;
  try {
    B = await measurePhoto(before.data);
    A = await measurePhoto(after.data);
  } catch (e) {
    if (e instanceof PhotoError) throw new Error((PHOTO_MSG[e.message] || PHOTO_MSG.no_body) + " Tu escaneo no se gastó: intenta otra vez.");
    console.error(e);
    const det = String((e && e.message) || e).slice(0, 300);
    const net = e && (e.stage === "biblioteca" || e.stage === "descarga-wasm" || e.stage === "descarga-modelo");
    throw new Error((net
      ? "No se pudo descargar el escáner. Si usas un bloqueador de contenido, VPN o “Relay privado”, desactívalo e intenta de nuevo."
      : "El escáner no pudo funcionar en este celular.") + " Tu escaneo no se gastó. (detalle: " + det + ")");
  }

  const kind = (v) => (v === "front" || v === "back" ? "frente" : "lado");
  if (B.view === "diagonal" || A.view === "diagonal") {
    throw new Error("Una de las fotos está en diagonal. Tómate las fotos bien de frente, de espaldas o de lado (perfil), para poder medir. Tu escaneo no se gastó.");
  }
  if (kind(B.view) !== kind(A.view)) {
    throw new Error(`Las fotos tienen ángulos distintos (una de ${kind(B.view)} y otra de ${kind(A.view)}). Elige dos fotos en la misma posición. Tu escaneo no se gastó.`);
  }

  if (Math.abs(A.kneeSpread - B.kneeSpread) > 0.5) {
    throw new Error("Las poses son muy distintas: en una foto tus piernas están mucho más abiertas (o caminando) que en la otra. Usa la misma pose en las dos fotos: de pie, quieta, con los pies a la misma distancia. Tu escaneo no se gastó.");
  }

  const ctx = {
    poseDiff: Math.abs(A.kneeSpread - B.kneeSpread) > 0.25,
    days: isDate(before.date) && isDate(after.date) ? days(before.date, after.date) : null,
  };
  const tape = tapeFacts(measures, weights, before.date, after.date);
  return buildResult(B, A, tape, ctx);
}

window.RGBScan = { analyze, measurePhoto, preload: () => getLandmarker().catch(() => {}) };
