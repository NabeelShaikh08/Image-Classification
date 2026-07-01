// BoneScan AI — upload, preview, async predict, animated results
const form = document.getElementById("form");
const fileInput = document.getElementById("file");
const dzInner = document.getElementById("dzInner");
const preview = document.getElementById("preview");
const analyzeBtn = document.getElementById("analyzeBtn");
const resetBtn = document.getElementById("resetBtn");
const spinner = analyzeBtn.querySelector(".spinner");
const btnLabel = analyzeBtn.querySelector(".btn-label");
const result = document.getElementById("result");
const labelEl = document.getElementById("label");
const blurbEl = document.getElementById("blurb");
const barsEl = document.getElementById("bars");
const errorEl = document.getElementById("error");

let selectedFile = null;

// ---- open file dialog on dropzone click (but not when clicking preview twice)
form.addEventListener("click", (e) => {
  if (e.target === analyzeBtn || e.target === resetBtn) return;
  fileInput.click();
});

// ---- drag & drop
["dragenter", "dragover"].forEach((ev) =>
  form.addEventListener(ev, (e) => {
    e.preventDefault();
    form.classList.add("drag");
  })
);
["dragleave", "drop"].forEach((ev) =>
  form.addEventListener(ev, (e) => {
    e.preventDefault();
    form.classList.remove("drag");
  })
);
form.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) handleFile(f);
});

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

function handleFile(f) {
  if (!f.type.startsWith("image/")) {
    showError("Please choose an image file.");
    return;
  }
  selectedFile = f;
  hideError();
  result.hidden = true;
  const reader = new FileReader();
  reader.onload = (e) => {
    preview.src = e.target.result;
    preview.hidden = false;
    dzInner.hidden = true;
  };
  reader.readAsDataURL(f);
  analyzeBtn.disabled = false;
  resetBtn.hidden = false;
}

resetBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  preview.hidden = true;
  dzInner.hidden = false;
  analyzeBtn.disabled = true;
  resetBtn.hidden = true;
  result.hidden = true;
  hideError();
});

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  setLoading(true);
  hideError();
  result.hidden = true;

  const data = new FormData();
  data.append("file", selectedFile);

  try {
    const res = await fetch("/predict", { method: "POST", body: data });
    const json = await res.json();
    if (!res.ok) {
      showError(json.error || "Prediction failed.");
      return;
    }
    renderResult(json);
  } catch (err) {
    showError("Could not reach the server. Is the app running?");
  } finally {
    setLoading(false);
  }
});

function renderResult(json) {
  labelEl.textContent = json.label;
  blurbEl.textContent = json.blurb || "";

  barsEl.innerHTML = "";
  json.probabilities
    .slice()
    .sort((a, b) => b.value - a.value)
    .forEach((p) => {
      const lead = p.name === json.label;
      const row = document.createElement("div");
      row.className = "bar-row" + (lead ? " lead" : "");
      row.innerHTML = `
        <div class="bar-top">
          <span class="name">${p.name}</span>
          <span class="pct">${p.value.toFixed(2)}%</span>
        </div>
        <div class="track"><div class="fill"></div></div>`;
      barsEl.appendChild(row);
      // animate width on next frame
      requestAnimationFrame(() =>
        requestAnimationFrame(() => {
          row.querySelector(".fill").style.width = p.value + "%";
        })
      );
    });

  result.hidden = false;
}

function setLoading(on) {
  analyzeBtn.disabled = on || !selectedFile;
  spinner.hidden = !on;
  btnLabel.textContent = on ? "Analyzing…" : "Analyze X-ray";
}

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.hidden = false;
}
function hideError() {
  errorEl.hidden = true;
}
