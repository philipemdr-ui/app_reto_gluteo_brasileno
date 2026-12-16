// Escáner de Evolución con IA (Gemini) · Reto Glúteo Brasileño
// Recebe 2 fotos (Antes / Después) em data URL e devolve a análise no formato que o app já desenha.
// Variáveis na Vercel: GEMINI_API_KEY (obrigatória), GEMINI_MODEL (opcional, padrão abaixo).

const MODEL = process.env.GEMINI_MODEL || "gemini-3.8-flash";
const MAX_IMAGE_BYTES = 2.5 * 1024 * 1024; // cada foto (o app já comprime para ~1024 px)
const FRAME_ASPECT = 3 / 4; // o app mostra a foto "Después" num quadro 3:4 com object-cover

const REGIONS = {
  gluteo_maximo: "Glúteo máximo",
  gluteo_medio: "Glúteo medio",
  cintura: "Cintura",
  abdomen: "Abdomen",
  piernas: "Piernas",
  postura: "Postura",
};

const EXERCISES = [
  "Hip thrust", "Hip thrust a una pierna", "Puente de glúteo", "Puente con marcha", "Frog pump",
  "Patada de glúteo en cuatro apoyos", "Abducción lateral acostada", "Abducción en cuatro apoyos", "Clamshell",
  "Sentadilla búlgara", "Sentadilla sumo", "Zancada", "Zancada lateral",
  "Peso muerto rumano", "Peso muerto a una pierna", "Plancha", "Vacuum abdominal",
];

const PROMPT = `Eres una entrenadora personal experta en glúteos y recomposición corporal femenina, que analiza fotos de progreso de alumnas del "Reto Glúteo Brasileño" (entrenamiento de glúteo de 20 minutos al día, en casa o en el gimnasio).

Recibes DOS fotos de la misma alumna: la PRIMERA es "Antes" y la SEGUNDA es "Después".

PASO 1 · Verifica si las fotos se pueden comparar:
- ¿Es la misma persona? ¿Se ve el cuerpo de la cintura a las rodillas? ¿Pose, ángulo y distancia parecidos? ¿Luz suficiente? ¿Ropa ajustada que deja ver la forma?
- Si NO se pueden comparar de forma honesta, pon "comparable": false, explica en "problemas_fotos" qué corregir (concreto y amable) y deja "regiones" vacío.

PASO 2 · Si se pueden comparar, analiza con honestidad, región por región (solo las que se vean bien):
gluteo_maximo (proyección, volumen, parte alta del glúteo, pliegue glúteo), gluteo_medio (lateral de la cadera, forma redondeada), cintura (relación cintura-cadera, definición), abdomen, piernas (muslos, firmeza), postura (pelvis, espalda baja).
- Para cada región describe lo que REALMENTE ves en la foto "Después" comparado con "Antes", con detalles visuales concretos (ej.: "la curva superior del glúteo se ve más alta y el pliegue bajo el glúteo más marcado").
- "cambio": "mejoro", "igual" o "menos_definido". No inventes progreso: si no hay cambio visible, dilo. Si la diferencia puede ser por luz, pose o ropa, dilo.
- "confianza": "alta", "media" o "baja".
- "caja": la región en la foto "Después" como [ymin, xmin, ymax, xmax] normalizada de 0 a 1000.

PASO 2b · Si recibes "DATOS REALES DE LA ALUMNA" (cinta métrica y báscula), úsalos como la fuente más confiable:
- Cruza lo que ves con los números. Ej.: si la cadera subió y la cintura bajó, la foto debería mostrar más curva; dilo.
- Si los números y la foto no coinciden, confía en los números y explica que la foto puede engañar (luz, pose, ropa).
- Interpreta el peso con cuidado: subir de peso con cintura igual o menor y cadera mayor puede ser músculo (buena señal); bajar de peso con cadera igual también es progreso. Nunca juzgues el peso como bueno o malo por sí solo.
- Si no hay medidas, en "metas" incluye registrar cintura y cadera cada semana en la sección Evolución.

PASO 3 · Plan para los próximos 30 días:
- "resumen": 3 a 5 frases cálidas y motivadoras, pero honestas, en segunda persona, sobre la evolución real.
- "metas": exactamente 3 metas concretas y medibles para el próximo escaneo (ej.: "hip thrust 4 veces por semana con pausa de 2 s arriba").
- "ejercicios": de 2 a 4 ejercicios SOLO de esta lista, eligiendo los que más ayudan a lo que menos mejoró: ${EXERCISES.join(", ")}.
- "consejo_alimentacion": 1 consejo simple (ej. proteína en cada comida, agua). Sin dietas extremas.
- "consejo_foto": 1 consejo para que la próxima foto sea más comparable.
- "puntaje": de 1 a 10, cuánto cambio hay (5 = casi igual). Sé realista. Si hay medidas, pesan más que la foto.

REGLAS:
- Escribe en español latino neutro, cercano, con 1 o 2 emojis como máximo en el resumen.
- Nunca inventes números. Solo puedes citar los centímetros y kilos que aparecen en "DATOS REALES DE LA ALUMNA" (si los hay), tal cual. Nunca estimes porcentaje de grasa, talla ni medidas a partir de la foto. Nunca diagnósticos médicos.
- Habla solo de forma, firmeza, postura y progreso del entrenamiento. Sin comentarios sexuales ni sobre partes íntimas. Nunca critiques ni avergüences el cuerpo.
- Responde SOLO con el JSON del esquema.`;

const SCHEMA = {
  type: "OBJECT",
  properties: {
    comparable: { type: "BOOLEAN" },
    problemas_fotos: { type: "ARRAY", items: { type: "STRING" } },
    puntaje: { type: "INTEGER" },
    resumen: { type: "STRING" },
    regiones: {
      type: "ARRAY",
      items: {
        type: "OBJECT",
        properties: {
          key: { type: "STRING", enum: Object.keys(REGIONS) },
          cambio: { type: "STRING", enum: ["mejoro", "igual", "menos_definido"] },
          confianza: { type: "STRING", enum: ["alta", "media", "baja"] },
          nota: { type: "STRING" },
          caja: { type: "ARRAY", items: { type: "NUMBER" } },
        },
        required: ["key", "cambio", "confianza", "nota", "caja"],
      },
    },
    metas: { type: "ARRAY", items: { type: "STRING" } },
    ejercicios: { type: "ARRAY", items: { type: "STRING" } },
    consejo_alimentacion: { type: "STRING" },
    consejo_foto: { type: "STRING" },
  },
  required: ["comparable", "problemas_fotos", "puntaje", "resumen", "regiones", "metas", "ejercicios", "consejo_alimentacion", "consejo_foto"],
};

function parseDataUrl(u) {
  const m = /^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$/.exec(u || "");
  if (!m) return null;
  const bytes = Math.floor((m[2].length * 3) / 4);
  if (bytes > MAX_IMAGE_BYTES) return null;
  return { mime: m[1], b64: m[2] };
}

// Largura e altura de um JPEG/PNG/WebP, para alinhar as caixas ao quadro 3:4 do app.
function imageSize(img) {
  const buf = Buffer.from(img.b64, "base64");
  try {
    if (img.mime === "image/png") return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
    if (img.mime === "image/webp") {
      const tag = buf.toString("ascii", 12, 16);
      if (tag === "VP8 ") return { w: buf.readUInt16LE(26) & 0x3fff, h: buf.readUInt16LE(28) & 0x3fff };
      if (tag === "VP8L") { const b = buf.readUInt32LE(21); return { w: (b & 0x3fff) + 1, h: ((b >> 14) & 0x3fff) + 1 }; }
      if (tag === "VP8X") return { w: 1 + buf.readUIntLE(24, 3), h: 1 + buf.readUIntLE(27, 3) };
      return null;
    }
    let i = 2;
    while (i < buf.length) {
      if (buf[i] !== 0xff) { i++; continue; }
      const marker = buf[i + 1];
      const len = buf.readUInt16BE(i + 2);
      if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) {
        return { h: buf.readUInt16BE(i + 5), w: buf.readUInt16BE(i + 7) };
      }
      i += 2 + len;
    }
  } catch (e) { /* tamanho desconhecido */ }
  return null;
}

const clamp = (v) => Math.max(0, Math.min(1, v));

// Converte a caixa do Gemini (0–1000 na foto inteira) para x/y/width/height (0–1) no quadro 3:4 recortado do app.
function toFrame(caja, size) {
  if (!Array.isArray(caja) || caja.length !== 4) return null;
  let [ymin, xmin, ymax, xmax] = caja.map((n) => Number(n) / 1000);
  if (![ymin, xmin, ymax, xmax].every(Number.isFinite) || ymax <= ymin || xmax <= xmin) return null;
  if (size && size.w && size.h) {
    const aspect = size.w / size.h;
    if (aspect > FRAME_ASPECT) {
      const visible = FRAME_ASPECT / aspect, off = (1 - visible) / 2;
      xmin = (xmin - off) / visible; xmax = (xmax - off) / visible;
    } else {
      const visible = aspect / FRAME_ASPECT, off = (1 - visible) / 2;
      ymin = (ymin - off) / visible; ymax = (ymax - off) / visible;
    }
  }
  xmin = clamp(xmin); xmax = clamp(xmax); ymin = clamp(ymin); ymax = clamp(ymax);
  if (xmax - xmin < 0.02 || ymax - ymin < 0.02) return null;
  return { x: xmin, y: ymin, width: xmax - xmin, height: ymax - ymin };
}

// ---------- Medidas reais (cinta métrica e balança) ----------
const isDate = (d) => typeof d === "string" && /^\d{4}-\d{2}-\d{2}$/.test(d);
const days = (a, b) => Math.round((Date.parse(b) - Date.parse(a)) / 864e5);
const num = (v, min, max) => { const n = Number(v); return Number.isFinite(n) && n >= min && n <= max ? n : null; };
const fmt = (n) => (Math.round(n * 10) / 10).toLocaleString("es", { maximumFractionDigits: 1 });
const sign = (d) => (d > 0 ? "+" : d < 0 ? "−" : "±") + fmt(Math.abs(d));

function cleanSeries(list, fields) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((x) => x && isDate(x.date))
    .map((x) => { const o = { date: x.date }; for (const [k, min, max] of fields) o[k] = num(x[k], min, max); return o; })
    .filter((o) => fields.every(([k]) => o[k] !== null))
    .sort((a, b) => a.date.localeCompare(b.date));
}

// Registro mais perto da data da foto (até 21 dias de distância).
function nearest(series, date) {
  if (!isDate(date) || !series.length) return null;
  let best = null;
  for (const x of series) { const d = Math.abs(days(x.date, date)); if (d <= 21 && (!best || d < best.d)) best = { ...x, d }; }
  return best;
}

function buildMeasureFacts(body) {
  const measures = cleanSeries(body.measures, [["cintura", 40, 200], ["cadera", 50, 220]]);
  const weights = cleanSeries(body.weights, [["kg", 30, 250]]);
  const bDate = body.before?.date, aDate = body.after?.date;
  const mB = nearest(measures, bDate), mA = nearest(measures, aDate);
  const wB = nearest(weights, bDate), wA = nearest(weights, aDate);
  const facts = { measures, weights, lines: [], prompt: "" };
  const p = [];

  if (mB && mA && mB.date !== mA.date) {
    const dc = mA.cintura - mB.cintura, dh = mA.cadera - mB.cadera;
    const rB = mB.cintura / mB.cadera, rA = mA.cintura / mA.cadera;
    facts.lines.push(`Cintura: ${fmt(mB.cintura)} → ${fmt(mA.cintura)} cm (${sign(dc)} cm)`);
    facts.lines.push(`Cadera / glúteo: ${fmt(mB.cadera)} → ${fmt(mA.cadera)} cm (${sign(dh)} cm)`);
    const r2 = (n) => n.toFixed(2).replace(".", ",");
    facts.lines.push(`Relación cintura/cadera: ${r2(rB)} → ${r2(rA)}${rA < rB - 0.005 ? " (más curva ✅)" : rA > rB + 0.005 ? "" : " (igual)"}`);
    p.push(`Medidas con cinta métrica: ${mB.date} cintura ${mB.cintura} cm, cadera ${mB.cadera} cm. ${mA.date} cintura ${mA.cintura} cm, cadera ${mA.cadera} cm. Diferencia: cintura ${sign(dc)} cm, cadera ${sign(dh)} cm (${days(mB.date, mA.date)} días). Relación cintura/cadera ${rB.toFixed(2)} → ${rA.toFixed(2)} (menor = más curva).`);
  } else if (measures.length >= 2) {
    const f = measures[0], l = measures[measures.length - 1];
    const dm = (d) => d.slice(8, 10) + "/" + d.slice(5, 7);
    facts.lines.push(`Del ${dm(f.date)} al ${dm(l.date)} (no coincide con las fechas de las fotos):`);
    facts.lines.push(`Cintura: ${fmt(f.cintura)} → ${fmt(l.cintura)} cm (${sign(l.cintura - f.cintura)} cm)`);
    facts.lines.push(`Cadera / glúteo: ${fmt(f.cadera)} → ${fmt(l.cadera)} cm (${sign(l.cadera - f.cadera)} cm)`);
    p.push(`No hay medidas en las fechas de las fotos. Historial general: ${f.date} cintura ${f.cintura} / cadera ${f.cadera} cm; ${l.date} cintura ${l.cintura} / cadera ${l.cadera} cm. Úsalo solo como contexto, sin afirmar que corresponde a las fotos.`);
  }

  if (wB && wA && wB.date !== wA.date) {
    const dw = wA.kg - wB.kg;
    facts.lines.push(`Peso: ${fmt(wB.kg)} → ${fmt(wA.kg)} kg (${sign(dw)} kg)`);
    p.push(`Peso en báscula: ${wB.date} ${wB.kg} kg → ${wA.date} ${wA.kg} kg (${sign(dw)} kg).`);
  }

  if (p.length) facts.prompt = "\n\nDATOS REALES DE LA ALUMNA (registrados por ella en el app):\n" + p.join("\n");
  else facts.prompt = "\n\nDATOS REALES DE LA ALUMNA: no registró medidas ni peso cerca de las fechas de las fotos. Analiza solo la foto y recomienda registrar cintura y cadera cada semana.";
  return facts;
}

const CAMBIO = { mejoro: "✅", igual: "➖", menos_definido: "⚠️" };
const CONFIANZA = { alta: "", media: " (confianza media)", baja: " (confianza baja: puede ser la luz o la pose)" };

function buildResult(ai, afterSize, facts) {
  const regions = [];
  const seen = new Set();
  for (const r of ai.regiones || []) {
    if (!REGIONS[r.key] || seen.has(r.key)) continue;
    const box = toFrame(r.caja, afterSize);
    if (!box) continue;
    seen.add(r.key);
    regions.push({
      key: r.key,
      label: REGIONS[r.key],
      note: `${CAMBIO[r.cambio] || ""} ${String(r.nota || "").trim()}${CONFIANZA[r.confianza] || ""}`.trim(),
      ...box,
    });
  }
  const ejercicios = (ai.ejercicios || []).filter((e) => EXERCISES.some((x) => x.toLowerCase() === String(e).toLowerCase()));
  const parts = [String(ai.resumen || "").trim()];
  if (facts && facts.lines.length) parts.push("📏 Tus medidas reales (cinta métrica y báscula):\n" + facts.lines.map((l) => "• " + l).join("\n"));
  else parts.push("📏 Registra tu cintura y tu cadera cada semana en Evolución: en tu próximo escaneo la IA las va a cruzar con tus fotos y el análisis será mucho más preciso.");
  if ((ai.metas || []).length) parts.push("🎯 Tus metas para los próximos 30 días:\n" + ai.metas.slice(0, 3).map((m) => "• " + m).join("\n"));
  if (ejercicios.length) parts.push("🏋️ Ejercicios para priorizar:\n" + ejercicios.map((e) => "• " + e).join("\n"));
  if (ai.consejo_alimentacion) parts.push("🥗 " + ai.consejo_alimentacion);
  if (ai.consejo_foto) parts.push("📸 Para tu próxima foto: " + ai.consejo_foto);
  const score = Math.max(1, Math.min(10, Math.round(Number(ai.puntaje) || 5)));
  return {
    score,
    regions,
    highlights: regions.filter((r) => r.note.startsWith("✅")).map((r) => r.label),
    feedback: parts.filter(Boolean).join("\n\n"),
  };
}

module.exports = async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Método no permitido." });

  // Só aceita chamadas do próprio site (evita que outros usem sua chave da IA).
  const origin = req.headers.origin || "";
  const host = req.headers["x-forwarded-host"] || req.headers.host || "";
  let originHost = "";
  try { originHost = origin ? new URL(origin).host : ""; } catch (e) { originHost = "invalid"; }
  if (originHost && host && originHost !== host) return res.status(403).json({ error: "Origen no permitido." });

  const key = process.env.GEMINI_API_KEY;
  if (!key) return res.status(500).json({ error: "El escáner no está configurado todavía. Intenta más tarde." });

  let body = req.body;
  if (typeof body === "string") { try { body = JSON.parse(body); } catch (e) { body = {}; } }
  const before = parseDataUrl(body?.before?.data);
  const after = parseDataUrl(body?.after?.data);
  if (!before || !after) return res.status(400).json({ error: "Fotos inválidas o muy pesadas. Vuelve a subirlas." });

  let prompt = PROMPT;
  if (body.before?.date && body.after?.date) prompt += `\n\nFecha de la foto Antes: ${String(body.before.date).slice(0, 20)}. Fecha de la foto Después: ${String(body.after.date).slice(0, 20)}.`;
  const facts = buildMeasureFacts(body);
  prompt += facts.prompt;
  if (body.previous?.feedback) prompt += `\n\nAnálisis anterior de esta alumna (para dar continuidad, no lo repitas):\n${String(body.previous.feedback).slice(0, 1500)}`;

  let r, data;
  try {
    r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify({
        contents: [{
          role: "user",
          parts: [
            { text: prompt },
            { text: "Foto 1 · ANTES:" },
            { inline_data: { mime_type: before.mime, data: before.b64 } },
            { text: "Foto 2 · DESPUÉS:" },
            { inline_data: { mime_type: after.mime, data: after.b64 } },
          ],
        }],
        generationConfig: { temperature: 0.4, responseMimeType: "application/json", responseSchema: SCHEMA },
      }),
    });
    data = await r.json();
  } catch (e) {
    return res.status(502).json({ error: "No se pudo conectar con la IA. Intenta de nuevo en unos minutos." });
  }

  if (r.status === 429) return res.status(429).json({ error: "Muchas solicitudes ahora. Intenta de nuevo en unos minutos." });
  if (!r.ok) {
    console.error("Gemini error", r.status, JSON.stringify(data).slice(0, 500));
    return res.status(502).json({ error: "La IA no pudo analizar ahora. Intenta de nuevo en unos minutos." });
  }

  const cand = data?.candidates?.[0];
  const text = cand?.content?.parts?.map((p) => p.text || "").join("");
  if (data?.promptFeedback?.blockReason || !text) {
    return res.status(422).json({ error: "La IA no pudo leer estas fotos. Usa ropa deportiva ajustada (legging y top), buena luz y la misma pose en las dos fotos." });
  }

  let ai;
  try { ai = JSON.parse(text); } catch (e) {
    return res.status(502).json({ error: "La IA devolvió una respuesta incompleta. Intenta de nuevo." });
  }

  if (!ai.comparable) {
    const tips = (ai.problemas_fotos || []).slice(0, 4).join(" ");
    return res.status(422).json({ error: "Estas fotos no se pueden comparar bien. " + (tips || "Usa la misma pose, la misma distancia, buena luz y ropa ajustada.") + " Tu escaneo no se gastó: sube nuevas fotos e intenta otra vez." });
  }

  return res.status(200).json({ result: buildResult(ai, imageSize(after), facts) });
};
