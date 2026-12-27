// The search, away from the page so that it stays responsive: model, product vectors and ranking.
import * as ort from "./runtime/ort.webgpu.bundle.min.mjs";
import { SIDE, resize, toInput } from "./photo.js";

const LARGEST = 2048; // larger photos are reduced first, because phones limit the size of a canvas
const LOWEST_CHECK = 0.99;

ort.env.wasm.numThreads = 1; // more need HTTP headers that GitHub Pages does not send
ort.env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;
ort.env.logLevel = "error";

let site, session, vectors, lengths;

async function get(path) {
  const response = await fetch(path).catch((cause) => {
    throw new Error("download", { cause });
  });
  if (!response.ok) throw new Error("download", { cause: `${path}: HTTP ${response.status}` });
  return response;
}

/** The model file, from this browser's storage or in parts from the site. */
async function modelBytes() {
  const name = `model-${site.model.slice(0, 16)}`;
  const store = await caches.open(name).catch(() => null);
  const total = site.parts.reduce((a, b) => a + b, 0);
  const bytes = new Uint8Array(total);
  let at = 0;
  for (const [number, size] of site.parts.entries()) {
    const path = `model/photo.${number}`;
    const stored = await store?.match(path).catch(() => null);
    const start = at;
    const reader = (stored ?? (await get(path))).body.getReader();
    for (let step = await reader.read(); !step.done; step = await reader.read()) {
      if (at + step.value.length > start + size) throw new Error(`${path} is too long`);
      bytes.set(step.value, at);
      at += step.value.length;
      postMessage({ type: "progress", done: at, total });
    }
    if (at !== start + size) throw new Error(`${path} is incomplete`);
    // Without space or permission to store it, the next visit downloads it again.
    if (!stored) await store?.put(path, new Response(bytes.slice(start, at))).catch(() => {});
  }
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if ([...digest].map((b) => b.toString(16).padStart(2, "0")).join("") !== site.model) {
    await caches.delete(name).catch(() => {});
    throw new Error("The model file is damaged");
  }
  return bytes;
}

async function pixels(blob) {
  const options = { premultiplyAlpha: "none", colorSpaceConversion: "none" };
  const bitmap = await createImageBitmap(blob, options);
  const scale = Math.min(1, LARGEST / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const context = new OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
  context.fillStyle = "#fff"; // behind transparent areas, like the background of catalog photos
  context.fillRect(0, 0, width, height);
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return { data: context.getImageData(0, 0, width, height).data, width, height };
}

/** The vector of a photo that is already 224 by 224 RGB bytes. */
async function run(rgb) {
  const input = toInput(rgb);
  const output = await session.run({ input: new ort.Tensor("float32", input, [1, 3, SIDE, SIDE]) });
  return Object.values(output)[0].data;
}

async function embed(blob) {
  const { data, width, height } = await pixels(blob);
  return run(resize(data, width, height, 4));
}

/** Start the model and check it on pixels with a known answer. */
async function start(bytes, device) {
  session = await ort.InferenceSession.create(bytes, { executionProviders: [device] });
  const rgb = new Uint8Array(await (await get("data/check-pixels.bin")).arrayBuffer());
  const known = new Float32Array(await (await get("data/check.bin")).arrayBuffer());
  const vector = await run(rgb);
  const cosine = known.reduce((sum, value, k) => sum + value * vector[k], 0);
  if (!(cosine > LOWEST_CHECK)) throw new Error(`The model gives wrong numbers on ${device}`);
}

async function load(only) {
  site = await (await get("data/site.json")).json();
  vectors = new Int16Array(await (await get("data/vectors.bin")).arrayBuffer());
  if (vectors.length !== site.products * site.size) throw new Error("The product data is incomplete");
  lengths = Float64Array.from({ length: site.products }, (_, row) => {
    let sum = 0;
    for (let k = row * site.size; k < (row + 1) * site.size; k++) sum += vectors[k] ** 2;
    return Math.sqrt(sum);
  });
  let bytes;
  try {
    bytes = await modelBytes();
  } catch (error) {
    throw new Error("download", { cause: error });
  }
  postMessage({ type: "starting" });
  const gpu = await navigator.gpu?.requestAdapter().catch(() => null);
  const devices = only ? [only] : gpu ? ["webgpu", "wasm"] : ["wasm"];
  for (const device of devices) {
    try {
      await start(bytes, device);
      return { device };
    } catch (error) {
      await session?.release().catch(() => {});
      session = null;
      if (device === devices.at(-1)) throw error;
    }
  }
}

async function search(blob, count) {
  const began = performance.now();
  let vector;
  try {
    vector = await embed(blob);
  } catch (error) {
    if (error.name === "InvalidStateError") throw new Error("unreadable");
    throw error;
  }
  const scores = new Float64Array(site.products);
  for (let row = 0, at = 0; row < site.products; row++) {
    let sum = 0;
    for (let k = 0; k < site.size; k++) sum += vector[k] * vectors[at++];
    scores[row] = sum / lengths[row];
  }
  const rows = [...scores.keys()].sort((a, b) => scores[b] - scores[a]).slice(0, count);
  const hits = rows.map((row) => ({ row, score: scores[row] }));
  return { hits, vector, milliseconds: performance.now() - began };
}

let last = Promise.resolve(); // one job at a time: the model cannot run two
onmessage = ({ data }) => {
  last = last.then(async () => {
    try {
      const result = data.type === "load" ? await load(data.device) : await search(data.photo, data.count);
      postMessage({ type: "done", id: data.id, ...result });
    } catch (error) {
      console.error(error, error.cause ?? "");
      postMessage({ type: "failed", id: data.id, message: String(error.message ?? error) });
    }
  });
};
