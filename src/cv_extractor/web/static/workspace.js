"use strict";
/** Find a workspace control by its unique element ID. */
const el = id => document.getElementById(id);
let file = null;
let busy = false;
let asJSON = false;
let result = null;
const picker = el("picker");
const modelRow = document.querySelector(".model-row");
const modelAction = el("model-action");
let loaded = modelRow.dataset.loaded || null;
let cachedTokens = Number(modelRow.dataset.tokens);
const sampleText = [
  "Robin Sample", "robin@example.org", "Skills: Python, SQL", "Experience",
  "Data Engineer | Example Labs | 2023 - Present", "Analyst | Example Works | 2020 - 2022"
].join("\n");

/** Return a safe text-only element, including for untrusted model strings. */
function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

/** Convert schema keys into human-readable field labels. */
function label(key) {
  const labels = {
    personal_info: "Personal information", social_links: "Social links",
    emails: "Email", phones: "Phone", github: "GitHub", linkedin: "LinkedIn",
    cefr_level: "CEFR level", raw: "Full address", is_current: "Current", url: "URL", gpa: "GPA"
  };
  return labels[key] || (key[0].toUpperCase() + key.slice(1)).replaceAll("_", " ");
}

/** Detect populated nested sections while retaining numbers and false values. */
function present(value) {
  if (value === null || value === undefined || value === "") return false;
  return typeof value !== "object" || Object.values(value).some(present);
}

/** Format nested components and lists without interpreting markup or following links. */
function describe(value) {
  if (Array.isArray(value)) return value.map(describe).join("\n");
  if (typeof value === "object" && value !== null) {
    return Object.entries(value).filter(([,part]) => present(part))
      .map(([key,part]) => label(key) + " · " + describe(part)).join("\n");
  }
  return typeof value === "boolean" ? (value ? "Yes" : "No") : String(value ?? "—");
}

/** Build a key-value grid for a single contact record, role or other section item. */
function record(data, personal) {
  const grid = node("dl", undefined, "entry");
  const priority = ["position", "company", "institution", "degree", "name", "title"];
  const keys = [...priority.filter(key => Object.hasOwn(data, key)),
    ...Object.keys(data).filter(key => !priority.includes(key))];
  for (const key of keys) {
    const value = data[key];
    if (!personal && !present(value)) continue;
    const text = present(value) ? describe(value) : "—";
    const field = node("div", undefined, text.length > 46 || text.includes("\n") ? "wide" : "");
    const detail = node("dd", text);
    detail.dir = "auto";
    field.append(node("dt", label(key)), detail);
    grid.append(field);
  }
  return grid;
}

/** Show populated CV sections and keep missing contact fields visible for review. */
function showFields(data) {
  const root = el("data");
  root.replaceChildren();
  for (const [key, value] of Object.entries(data)) {
    const personal = key === "personal_info";
    if (!personal && !present(value)) continue;
    root.append(node("h3", label(key)));
    if (key === "skills" || key === "languages" || key === "interests") {
      const tags = node("div", undefined, "tags");
      for (const item of value) {
        const text = typeof item === "string" ? item :
          [item.name, item.category, item.proficiency, item.cefr_level].filter(present).join(" · ");
        const tag = node("span", text);
        tag.dir = "auto";
        tags.append(tag);
      }
      root.append(tags);
    } else if (typeof value === "string") {
      const paragraph = node("p", value);
      paragraph.dir = "auto";
      root.append(paragraph);
    } else {
      for (const entry of Array.isArray(value) ? value : [value]) {
        root.append(record(entry, personal));
      }
    }
  }
  root.scrollTop = 0;
}

/** Select the visible format and update its corresponding empty state. */
function switchView(json) {
  asJSON = json;
  el("structured").setAttribute("aria-pressed", String(!json));
  el("json").setAttribute("aria-pressed", String(json));
  el("raw").hidden = !json;
  el("data").hidden = json;
  if (!result && !busy) {
    el("state").textContent = file ? "Ready to extract" : json ? "No JSON yet" : "No data yet";
    el("description").replaceChildren(file ? "Select " : "Upload a CV and select ",
      node("b", "Extract fields"), json ? " to view the JSON response." : " to see the results here.");
  }
}

/** Clear candidate data whenever the source file changes. */
function resetResult() {
  result = null;
  el("results").hidden = true;
  el("placeholder").hidden = false;
  el("raw").textContent = "";
  el("data").replaceChildren();
  el("warnings").replaceChildren();
  el("summary").textContent = "";
  switchView(asJSON);
}

/** Show validation or service errors beside the selected source document. */
function error(message) {
  el("error").hidden = !message;
  el("error").textContent = message;
}

/** Keep a single validated browser File in memory until extraction is requested. */
function choose(files) {
  if (busy) return;
  picker.value = "";
  const next = files[0];
  if (files.length > 1) return error("Choose one CV at a time.");
  if (next && !/\.(pdf|docx|txt)$/i.test(next.name)) return error("Choose a PDF, DOCX or TXT file.");
  if (next && next.size > Number(picker.dataset.limit)) return error("Choose a file up to 20 MB.");
  if (next && !next.size) return error("This file is empty. Choose another CV.");
  file = next || null;
  error("");
  resetResult();
  el("choose").hidden = Boolean(file);
  el("chosen").hidden = !file;
  el("filename").textContent = file?.name || "";
  el("filesize").textContent = file ? file.name.split(".").pop().toUpperCase() + " · " +
    (file.size < 1024 ? file.size + " bytes" : (file.size / 1024).toFixed(1) + " KB") : "";
}

/** Read the requested device independently of the currently loaded runtime. */
function selectedDevice() {
  return document.querySelector("input[name=device]:checked").value;
}

/** Reflect server state without loading a model just because a device was selected. */
function showModel() {
  const ready = loaded === selectedDevice();
  modelRow.classList.toggle("ready", ready);
  modelRow.classList.remove("loading");
  el("model-status").textContent = loaded
    ? loaded.toUpperCase() + (ready ? " ready" : " loaded")
    : "Model not loaded";
  el("cache-status").hidden = !loaded;
  el("cache-status").textContent = cachedTokens
    ? cachedTokens + " prompt tokens cached" : "Prompt cache inactive";
  modelAction.textContent = ready ? "Unload" : loaded ? "Load on " + selectedDevice().toUpperCase() : "Load model";
}

/** Refresh device state after another tab or extraction may have changed it. */
async function syncModel() {
  if (busy) return;
  try {
    const response = await fetch("/api/model");
    if (!response.ok) return;
    const data = await response.json();
    if (busy) return;
    loaded = data.device;
    cachedTokens = data.cached_tokens;
    showModel();
  } catch {
    // Keep the last confirmed state if the server is briefly unreachable.
  }
}

/** Block conflicting model and input actions while a request is running. */
function lockControls(active) {
  busy = active;
  for (const id of ["sample", "replace", "remove", "extract"]) el(id).disabled = active;
  document.querySelector("fieldset").disabled = active;
}

/** Prepare or release the local runtime without uploading the selected CV. */
async function toggleModel() {
  if (busy) return;
  const device = selectedDevice();
  const release = loaded === device;
  lockControls(true);
  error("");
  modelRow.classList.remove("ready");
  modelRow.classList.add("loading");
  el("cache-status").hidden = true;
  el("model-status").textContent = (release ? "Releasing " : "Loading on ") + device.toUpperCase();
  modelAction.textContent = release ? "Unloading…" : "Loading…";
  try {
    const response = await fetch("/api/model", {
      method: release ? "DELETE" : "POST", headers: {"X-CV-Device": device}
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The model could not be prepared.");
    loaded = data.device;
    cachedTokens = data.cached_tokens;
  } catch (err) {
    error(err instanceof TypeError || err instanceof SyntaxError
      ? "Check that the local server is running and try again." : err.message);
  } finally {
    lockControls(false);
    showModel();
    syncModel();
  }
}

/** Update the extraction progress indicator without changing the selected device. */
function processing(active) {
  lockControls(active);
  el("extract").querySelector("span").textContent = active ? "Extracting…" : "Extract fields";
  el("placeholder").querySelector("img").hidden = active;
  document.querySelector(".spinner").hidden = !active;
  el("results").setAttribute("aria-busy", String(active));
}

/** Present warnings, structured fields and a downloadable copy of the exact response. */
function display(data) {
  result = data;
  const meta = result.metadata;
  const duration = (meta.processing_time_ms / 1000).toFixed(1);
  el("summary").textContent = (meta.status === "partial" ? "Partial result" : "Extracted") +
    " · " + duration + "s · " + meta.device.toUpperCase();
  const warnings = el("warnings");
  warnings.hidden = !meta.warnings.length;
  for (const warning of meta.warnings) warnings.append(node("div", warning.message));
  el("raw").textContent = JSON.stringify(result, null, 2);
  el("raw").scrollTop = 0;
  showFields(result.extracted_data);
  el("placeholder").hidden = true;
  el("results").hidden = false;
}

/** Send the raw file to the loopback service, tracking actual elapsed time. */
async function run() {
  if (busy) return;
  if (!file) return picker.click();
  resetResult();
  error("");
  processing(true);
  const device = selectedDevice();
  const start = Date.now();
  el("state").textContent = "Extracting fields…";
  el("description").textContent = "Reading your CV locally on " + device.toUpperCase() + ".";
  const timer = setInterval(() => {
    el("description").textContent = "Processing locally on " + device.toUpperCase() + " · " +
      Math.floor((Date.now() - start) / 1000) + "s";
  }, 1000);
  if (matchMedia("(max-width: 780px)").matches) {
    document.querySelector(".output").scrollIntoView({block: "start"});
  }
  try {
    const response = await fetch("/api/extract", {
      method: "POST",
      headers: {"Content-Type": "application/octet-stream", "X-CV-Device": device,
        "X-CV-Format": file.name.split(".").pop().toLowerCase()},
      body: file
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The file could not be processed.");
    if (data.metadata.status === "failed") {
      const warnings = data.metadata.warnings;
      throw new Error(warnings.some(item => item.code === "OCR_REQUIRED")
        ? "This CV needs OCR. Choose a file with selectable text."
        : warnings.map(item => item.message).join(" ") || "No fields could be extracted.");
    }
    display(data);
  } catch (err) {
    el("state").textContent = "Extraction failed";
    el("description").textContent = err instanceof TypeError || err instanceof SyntaxError
      ? "Check that the local server is running and try again." : err.message;
  } finally {
    clearInterval(timer);
    processing(false);
    syncModel();
  }
}

/** Download a UTF-8 JSON record directly from browser memory. */
function download() {
  const url = URL.createObjectURL(new Blob([el("raw").textContent], {type: "application/json"}));
  const link = node("a");
  link.href = url;
  link.download = "extracted.cv.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Copy JSON on a user gesture and offer manual selection if access is denied. */
async function copyJSON() {
  const current = result;
  const summary = el("summary").textContent;
  try {
    await navigator.clipboard.writeText(el("raw").textContent);
    if (result !== current) return;
    el("summary").textContent = "JSON copied";
    setTimeout(() => {
      if (result === current) el("summary").textContent = summary;
    }, 2000);
  } catch {
    switchView(true);
    window.getSelection().selectAllChildren(el("raw"));
    el("summary").textContent = "JSON selected · Copy manually";
  }
}

showModel();
modelAction.onclick = toggleModel;
document.querySelector("fieldset").onchange = showModel;
window.addEventListener("focus", syncModel);
el("guide").onclick = () => document.querySelector("dialog").showModal();
el("browse").onclick = el("replace").onclick = () => picker.click();
picker.onchange = () => choose([...picker.files]);
el("remove").onclick = () => choose([]);
el("sample").onclick = () => choose([new File([sampleText], "Robin Sample CV.txt", {type: "text/plain"})]);
el("extract").onclick = run;
el("structured").onclick = () => switchView(false);
el("json").onclick = () => switchView(true);
el("save").onclick = download;
el("copy-json").onclick = copyJSON;
const drop = el("drop");
drop.ondragover = event => {
  event.preventDefault();
  if (!busy) drop.classList.add("over");
};
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("over");
  choose([...event.dataTransfer.files]);
};
