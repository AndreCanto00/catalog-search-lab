const $ = (selector, root = document) => root.querySelector(selector);
const RESULTS = 10;

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

function picture(url, alt = "") {
  const image = element("img", { src: url, alt });
  image.addEventListener("error", () =>
    image.replaceWith(element("p", { textContent: "This photo can't be shown" })));
  return image;
}

function print(path, right = false) {
  return element("div", { className: right ? "print right" : "print" }, picture(`images/${path}`));
}

function item(tag, { rank, photo, title, right }) {
  const node = element(tag, {});
  if (rank) node.append(element("span", { className: "rank", textContent: rank }));
  node.append(print(photo, right), element("span", { className: "name", textContent: title }));
  if (right) node.append(element("span", { className: "tag", textContent: "Right product" }));
  return node;
}

/* Part 1: stored searches */

const number = new Intl.NumberFormat("en");

function showCase(entry, index) {
  const { rank, top } = entry[index];
  const best = top[0];
  $("#query").replaceChildren(picture(`images/${entry.photo}`, entry.label));
  $("#first").className = best.right ? "print right" : "print";
  $("#first").replaceChildren(picture(`images/${best.photo}`));
  $("#first-name").textContent = `Ranked first: ${best.title}`;
  $("#verdict").textContent = best.right
    ? "The right product is first."
    : `Wrong product. The right one is at rank ${rank}.`;
  $("#top").replaceChildren(...top.map((hit, at) => item("li", { ...hit, rank: at + 1 })));
  const missing = !top.some((hit) => hit.right);
  $("#missing").hidden = !missing;
  if (missing) $("#missing .sheet").replaceChildren(item("div", { ...entry.product, rank }));
}

async function startFinding() {
  const response = await fetch("data/finding.json");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const { cases, totals } = await response.json();
  $("#cases .options").replaceChildren(
    ...cases.map((entry, at) => {
      const box = print(entry.photo);
      const input = element("input", { type: "radio", name: "case", value: at, checked: at === 0 });
      input.setAttribute("aria-label", entry.label);
      return element("label", { title: entry.label }, input, box);
    }),
  );
  const update = () =>
    showCase(cases[$("[name=case]:checked").value], $("[name=index]:checked").value);
  $("#cases").addEventListener("change", update);
  $("#index").addEventListener("change", update);
  const share = (count) => `${Math.round((100 * count) / totals.searches)}%`;
  $("#totals").textContent =
    `Over all ${number.format(totals.searches)} searches, the right product is first in ${share(totals.first.one)} ` +
    `with one photo and in ${share(totals.first.all)} with all photos. Extra photos broke ${totals.broken} ` +
    `searches and fixed ${totals.fixed}.`;
  update();
}

/* Part 2: the visitor's own photo */

let worker = null;
let products = null;
let ready = false;
let lastId = 0;
let latest = 0; // the newest search; older answers are dropped
let photoUrl = null;
const waiting = new Map();

function ask(message) {
  return new Promise((resolve, reject) => {
    const id = ++lastId;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ ...message, id });
  });
}

function startWorker() {
  worker = new Worker("worker.js", { type: "module" });
  worker.addEventListener("message", ({ data }) => {
    if (data.type === "progress") {
      $("progress").value = data.done / data.total;
      return;
    }
    if (data.type === "starting") {
      $("progress").removeAttribute("value");
      $("#status").textContent = "Starting the model…";
      return;
    }
    const { resolve, reject } = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.type === "done") resolve(data);
    else reject(new Error(data.message));
  });
  worker.addEventListener("error", () => {
    for (const { reject } of waiting.values()) reject(new Error("The worker stopped"));
    waiting.clear();
  });
}

async function load() {
  $("#load").hidden = true;
  $("#loading").hidden = false;
  $("#problem").textContent = "";
  $("#status").textContent = "Downloading the model…";
  try {
    const list = fetch("data/products.json").then((response) => {
      if (!response.ok) throw new Error("download");
      return response.json();
    });
    startWorker();
    const [names, { device }] = await Promise.all([list, ask({ type: "load" })]);
    products = names;
    ready = true;
    $("#offer").hidden = true;
    $("#own").hidden = false;
    $("#status").textContent = device === "webgpu"
      ? "The model is ready and runs on your graphics processor."
      : "The model is ready. This browser runs it on the processor, so a search takes a little longer.";
    $("#photo").focus({ preventScroll: true });
  } catch (error) {
    console.error(error);
    worker?.terminate();
    waiting.clear();
    $("#load").hidden = false;
    $("#load").textContent = "Try again";
    $("#status").textContent = "";
    $("#problem").textContent = error.message === "download" || error instanceof TypeError
      ? "The download did not finish. Check the connection, then try again."
      : "The model could not start in this browser. It may not have enough memory. The searches above work without it.";
  } finally {
    $("#loading").hidden = true;
    $("progress").value = 0;
  }
}

function clearMatch() {
  $("#match").className = "print empty";
  $("#match").replaceChildren(element("p", { textContent: "The closest product appears here" }));
  $("#match-name").textContent = "";
  $("#found").hidden = true;
}

async function search(file) {
  const mine = ++latest;
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(file);
  $("#slot img, #slot p")?.remove();
  $("#slot").prepend(picture(photoUrl, "Your photo"));
  $("#slot").classList.remove("empty");
  $("#change").hidden = false;
  $("#problem").textContent = "";
  $("#status").textContent = "Searching…";
  $("#own").setAttribute("aria-busy", "true");
  try {
    const { hits, milliseconds } = await ask({ type: "search", photo: file, count: RESULTS });
    if (mine !== latest) return;
    const found = hits.map(({ row }, at) => ({ title: products[row][0], photo: products[row][1], rank: at + 1 }));
    $("#match").className = "print";
    $("#match").replaceChildren(picture(`images/${found[0].photo}`));
    $("#match-name").textContent = `Closest product: ${found[0].title}`;
    $("#hits").replaceChildren(...found.map((hit) => item("li", hit)));
    $("#found").hidden = false;
    $("#status").textContent =
      `Searched ${number.format(products.length)} products in ${Math.round(milliseconds)} ms on this device.`;
  } catch (error) {
    if (mine !== latest) return;
    console.error(error);
    clearMatch();
    $("#status").textContent = "";
    $("#problem").textContent = error.message === "unreadable"
      ? "This file can't be opened as a photo. Choose a JPEG, PNG or WebP file."
      : "The search failed. Choose the photo again, or reload the page.";
  } finally {
    if (mine === latest) $("#own").setAttribute("aria-busy", "false");
  }
}

$("#load").addEventListener("click", load);
$("#photo").addEventListener("change", ({ target }) => {
  if (target.files[0]) search(target.files[0]);
  target.value = ""; // so that choosing the same file again starts a search
});
document.addEventListener("paste", (event) => {
  const file = [...event.clipboardData.files].find((entry) => entry.type.startsWith("image/"));
  if (ready && file) {
    event.preventDefault();
    search(file);
  }
});
document.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  if (ready) document.body.classList.add("dropping");
});
document.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) document.body.classList.remove("dropping");
});
document.addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("dropping");
  const file = event.dataTransfer.files[0];
  if (ready && file) search(file);
});

startFinding().catch((error) => {
  console.error(error);
  $("#verdict").textContent = "The stored searches could not be loaded. Reload the page.";
});
