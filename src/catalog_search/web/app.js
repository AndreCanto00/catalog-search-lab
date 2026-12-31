const $ = (selector, root = document) => root.querySelector(selector);

const form = $("#search");
const text = $("#text");
const photo = $("#photo");
const status = $("#status");
const problem = $("#problem");
const results = $("#results");
const slot = $("#slot");
const bench = $("#bench");
const match = $("#match");

const STEPS = {
  image_decode: "Open photo",
  image_preprocess: "Prepare photo",
  image_inference: "Read photo with the model",
  text_preprocess: "Prepare description",
  text_inference: "Read description with the model",
  encoder_wait: "Wait for the model",
  vector_search: "Search similar products",
  rank: "Rank",
  rerank: "Compare the first matches again",
  metadata: "Look up names",
};

let pending = null; // AbortController of the search in progress
let photoUrl = null;

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

function picture(url, alt, fallback) {
  const image = element("img", { src: url, alt });
  image.addEventListener("error", () => image.replaceWith(element("p", { textContent: fallback })));
  return image;
}

function setPhoto(file) {
  const transfer = new DataTransfer();
  if (file) transfer.items.add(file);
  photo.files = transfer.files;
  showPhoto();
}

function showPhoto() {
  const file = photo.files[0];
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = file ? URL.createObjectURL(file) : null;
  $("img, p", slot)?.remove();
  if (file) slot.prepend(picture(photoUrl, "Your photo", "This photo can't be shown"));
  slot.classList.toggle("empty", !file);
  $("#remove-photo").hidden = !file;
}

/** Back to the first screen: no match, examples again. */
function clearResults() {
  $("#match-print").className = "print empty";
  $("#match-print").replaceChildren(element("p", { textContent: "The closest product appears here" }));
  match.hidden = $("#rail").hidden = results.hidden = true;
  $("#examples").hidden = false;
}

function setBusy(busy) {
  for (const part of [bench, results]) part.setAttribute("aria-busy", busy);
}

/** Return the photo as JPEG at 512 px. The model reads 224 px, so nothing useful is lost. */
async function encodePhoto(file) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    throw new Error("This file can't be opened as a photo. Choose a JPEG, PNG or WebP file.");
  }
  const scale = Math.min(1, 512 / Math.max(bitmap.width, bitmap.height));
  const canvas = element("canvas", {
    width: Math.max(1, Math.round(bitmap.width * scale)),
    height: Math.max(1, Math.round(bitmap.height * scale)),
  });
  const context = canvas.getContext("2d");
  context.fillStyle = "#fff"; // transparent areas would turn black in JPEG
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.92).split(",")[1];
}

function messageFor(code, message) {
  return {
    model_unavailable: "The search model is starting. Wait a few seconds, then try again.",
    overloaded: "Too many searches are running. Wait a few seconds, then try again.",
    index_unavailable: "The catalog is not loaded yet. Try again in a minute.",
    invalid_image: "This photo can't be read. Choose a JPEG, PNG or WebP file.",
    payload_too_large: "This photo is too large. Choose a smaller one.",
    invalid_request: `The search was not accepted: ${message}`,
  }[code] ?? "The search failed. Try again.";
}

async function search() {
  const words = text.value.trim();
  const file = photo.files[0];
  if (!words && !file) {
    status.textContent = "Enter a description or add a photo first.";
    text.focus();
    return;
  }
  pending?.abort();
  const controller = (pending = new AbortController());
  problem.hidden = true;
  setBusy(true);
  status.textContent = "Searching…";
  try {
    const body = { top_k: 10 };
    if (words) body.text = words;
    if (file) body.image_base64 = await encodePhoto(file);
    let response;
    const start = performance.now();
    try {
      response = await fetch("/v1/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
      });
    } catch (error) {
      if (error.name === "AbortError") throw error;
      throw new Error("The search service can't be reached. Check that it is running, then try again.");
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(messageFor(data.error?.code, data.error?.message));
    show(data, words, file, performance.now() - start, response.headers.get("Server-Timing") ?? "");
  } catch (error) {
    if (error.name === "AbortError") return;
    status.textContent = "";
    clearResults();
    $("p", problem).textContent = error.message;
    problem.hidden = false;
  } finally {
    if (pending === controller) {
      pending = null;
      setBusy(false);
    }
  }
}

function show(data, words, file, elapsed, timing) {
  if (!data.results.length) {
    clearResults();
    status.textContent = "No products match. Try fewer words or add a photo.";
    return;
  }
  const fromExample = $("#examples").contains(document.activeElement);
  $("#examples").hidden = true;
  $("#degraded").hidden = !data.degraded.length;
  match.hidden = $("#rail").hidden = false;

  const scores = data.results.map((product) => product.score);
  const frames = data.results.map((product, index) => frame(product, index + 1, scores, Boolean(words)));
  $("#sheet").replaceChildren(...frames.map((item) => item.node));
  frames[0].select();

  $("#timing summary").textContent = `Found in ${Math.round(elapsed)} ms. Show each step`;
  $("#timing tbody").replaceChildren(
    ...timing.split(", ").filter(Boolean).map((part) => {
      const [name, value] = part.split(";dur=");
      return element("tr", {},
        element("th", { scope: "row", textContent: STEPS[name] ?? name }),
        element("td", { textContent: Number(value).toFixed(1) }));
    }),
  );
  $("#versions").textContent = `Index ${data.index_version}. Model ${data.model_version}.`;
  status.textContent = `${data.results.length} matches found.`;
  results.hidden = false;
  if (fromExample) $("h2", match).focus({ preventScroll: true }); // its button is gone
  bench.scrollIntoView({ block: "nearest" });
}

/** Draw every match at its similarity, with the compared one marked, and say the gap in words. */
function drawScale(scores, rank) {
  const [high, low] = [Math.max(...scores), Math.min(...scores)];
  const place = (score) => `${high > low ? 2 + (96 * (score - low)) / (high - low) : 50}%`;
  const strokes = scores.map((score, index) => {
    const stroke = element("i", { className: index + 1 === rank ? "now" : "" });
    stroke.style.left = place(score);
    return stroke;
  });
  const number = element("b", { textContent: rank });
  number.style.left = place(scores[rank - 1]);
  $("#rail .ticks").replaceChildren(...strokes, number);
  $("#rail .low").textContent = low.toFixed(2);
  $("#rail .high").textContent = high.toFixed(2);
  // A photo and text search compares its first matches again, so a later one can be more similar.
  const other = rank > 1 ? rank - 1 : 1;
  const size = scores[0] - scores[other];
  const amount = Math.abs(size).toFixed(2);
  const [name, best] = rank > 1 ? [`Match ${rank}`, "the best match"] : ["The next match", "this one"];
  $("#gap").textContent =
    scores.length < 2 ? ""
    : Math.abs(size) < 0.005 ? `${name} is about as similar as ${best}.`
    : size > 0 ? `${name} is ${amount} less similar than ${best}.`
    : `${name} is ${amount} more similar, but a second check prefers ${best}.`;
}

function frame(product, rank, scores, hasWords) {
  const name = product.title ?? `Product ${product.product_id}`;
  const print = () => {
    const box = element("div", { className: "print" });
    box.append(product.image_path
      ? picture(`/images/${product.image_path}`, "", name)
      : element("p", { textContent: name }));
    return box;
  };
  const shown = element("span", { className: "shown" });
  const button = element("button", { type: "button" },
    element("span", { className: "rank", textContent: rank }), print(),
    element("span", { className: "name", textContent: name }), shown);

  function select() {
    for (const other of document.querySelectorAll("#sheet button")) {
      other.setAttribute("aria-pressed", "false");
      $(".shown", other).textContent = "";
    }
    button.setAttribute("aria-pressed", "true");
    shown.textContent = "Comparing";
    const large = print();
    large.id = "match-print";
    $("#match-print").replaceWith(large);
    $("h2", match).textContent = rank === 1 ? "Best match" : `Match ${rank}`;
    $(".name", match).textContent = name;
    drawScale(scores, rank);
    $("dl", match).replaceChildren(
      ...[["Looks and meaning", product.components.vector], ["Shared words", product.components.lexical]]
        .slice(0, hasWords ? 2 : 1)
        .flatMap(([term, value]) => [
          element("dt", { textContent: term }),
          element("dd", { textContent: value.toFixed(2) }),
        ]),
    );
  }
  button.addEventListener("click", () => {
    select();
    status.textContent = `Comparing match ${rank}: ${name}`;
    bench.scrollIntoView({ block: "nearest" });
  });
  return { node: element("li", {}, button), select };
}

photo.addEventListener("change", () => {
  showPhoto();
  if (photo.files.length) search();
});
$("#remove-photo").addEventListener("click", () => {
  setPhoto(null);
  photo.focus();
  if (text.value.trim()) return search();
  pending?.abort();
  clearResults();
  status.textContent = "Photo removed.";
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  search();
});
$("button", problem).addEventListener("click", search);

document.addEventListener("paste", (event) => {
  const file = [...event.clipboardData.files].find((item) => item.type.startsWith("image/"));
  if (file) {
    event.preventDefault();
    setPhoto(file);
    search();
  }
});
document.addEventListener("dragover", (event) => {
  if (event.dataTransfer.types.includes("Files")) {
    event.preventDefault();
    document.body.classList.add("dropping");
  }
});
document.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) document.body.classList.remove("dropping");
});
document.addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("dropping");
  if (event.dataTransfer.files[0]) {
    setPhoto(event.dataTransfer.files[0]);
    search();
  }
});

async function example({ words = "", image }) {
  text.value = words;
  setPhoto(null);
  if (image) {
    const response = await fetch(`/images/${image}`).catch(() => null);
    if (!response?.ok) {
      status.textContent = "This example photo is not available. Add your own photo instead.";
      return;
    }
    setPhoto(new File([await response.blob()], "example.jpg", { type: "image/jpeg" }));
  }
  search();
}

const examples = await fetch("/static/examples.json").then((response) => response.json());
$("#examples ul").replaceChildren(
  ...examples.map((item) => {
    const button = element("button", { type: "button" });
    const box = element("div", { className: "print" });
    box.append(item.image
      ? picture(`/images/${item.image}`, "", "Photo")
      : element("p", { textContent: item.words }));
    button.append(box, element("span", { textContent: item.label }));
    button.addEventListener("click", () => example(item));
    return element("li", {}, button);
  }),
);
