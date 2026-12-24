const form = document.getElementById("assessForm");
const groupsRoot = document.getElementById("formGroups");
const formError = document.getElementById("formError");
const submitBtn = document.getElementById("submitBtn");
const submitLabel = submitBtn.querySelector(".btn-label");
const resultEmpty = document.getElementById("resultEmpty");
const resultBody = document.getElementById("resultBody");
const levelBadge = document.getElementById("levelBadge");
const confidenceText = document.getElementById("confidenceText");
const probBars = document.getElementById("probBars");
const elevatedValue = document.getElementById("elevatedValue");
const elevatedFill = document.getElementById("elevatedFill");
const resultNote = document.getElementById("resultNote");
const metricsBody = document.getElementById("metricsBody");
const metricsFoot = document.getElementById("metricsFoot");
const imbalanceList = document.getElementById("imbalanceList");

let schema = null;
const inputs = new Map();

const PRESETS = {
  typical: {
    age: 32, gender: "Male", job_role: "Software Engineer", experience_years: 5,
    company_size: "Mid-size", work_mode: "Hybrid", work_hours_per_week: 47,
    overtime_hours: 6, meetings_per_day: 4, deadlines_missed: 1, job_satisfaction: 5.5,
    manager_support: 5.5, work_life_balance: 5, social_support_score: 5.5, has_therapy: "0",
    sleep_hours: 6.5, physical_activity_days: 2.5, screen_time_hours: 8, caffeine_intake: 2,
    stress_level: 5.8, anxiety_score: 4.5, depression_score: 3.1,
  },
  crunch: {
    age: 29, gender: "Male", job_role: "Backend Developer", experience_years: 3.5,
    company_size: "Startup", work_mode: "Onsite", work_hours_per_week: 64,
    overtime_hours: 18, meetings_per_day: 7, deadlines_missed: 5, job_satisfaction: 3.2,
    manager_support: 2.8, work_life_balance: 2.4, social_support_score: 3.2, has_therapy: "0",
    sleep_hours: 4.8, physical_activity_days: 0.5, screen_time_hours: 11.5, caffeine_intake: 5,
    stress_level: 8.6, anxiety_score: 7.4, depression_score: 6.2,
  },
  balanced: {
    age: 41, gender: "Female", job_role: "Product Manager", experience_years: 12,
    company_size: "Large", work_mode: "Remote", work_hours_per_week: 40,
    overtime_hours: 1, meetings_per_day: 3, deadlines_missed: 0, job_satisfaction: 8.2,
    manager_support: 8.4, work_life_balance: 8.1, social_support_score: 8, has_therapy: "1",
    sleep_hours: 7.8, physical_activity_days: 4, screen_time_hours: 5.5, caffeine_intake: 1,
    stress_level: 2.8, anxiety_score: 2.1, depression_score: 1.6,
  },
};

const NOTE_BY_LEVEL = {
  Low: "Your answers land closest to the low-burnout group. Keep protecting the habits doing the heavy lifting — sleep, boundaries and support.",
  Moderate:
    "Your answers land in the moderate range. Workload and recovery are out of balance in a way worth addressing before it compounds — start with the factors you can control this week.",
  High: "The model flags high burnout risk. This class is rare in the training data, so the signal is noisy — but it is a good reason to check in with a doctor, counsellor or someone you trust.",
};

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "className") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (value !== null && value !== undefined && value !== false) {
      node.setAttribute(key, value === true ? "" : String(value));
    }
  }
  for (const child of children) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

function isScoreField(field) {
  return field.type === "number" && field.min === 1 && field.max === 10;
}

function renderField(field) {
  const id = `f-${field.name}`;
  const label = el("label", { for: id });
  label.append(document.createTextNode(field.label));

  let input;
  let valueEl = null;

  if (field.type === "select") {
    input = el("select", { id, name: field.name });
    for (const opt of field.options) {
      const option = el("option", { value: opt.value, text: opt.label });
      if (String(opt.value) === String(field.default)) option.selected = true;
      input.append(option);
    }
  } else if (isScoreField(field)) {
    valueEl = el("span", { className: "range-value", text: String(field.default) });
    label.append(valueEl);
    input = el("input", {
      type: "range",
      id,
      name: field.name,
      min: field.min,
      max: field.max,
      step: field.step,
      value: field.default,
    });
    input.addEventListener("input", () => {
      valueEl.textContent = input.value;
    });
  } else {
    input = el("input", {
      type: "number",
      id,
      name: field.name,
      min: field.min,
      max: field.max,
      step: field.step,
      value: field.default,
      inputmode: field.step < 1 ? "decimal" : "numeric",
    });
  }

  const wrap = el("div", { className: "field" }, [label, input]);

  if (field.type === "number") {
    if (isScoreField(field)) {
      wrap.append(
        el("div", { className: "range-scale" }, [
          el("span", { text: String(field.min) }),
          el("span", { text: String(field.max) }),
        ])
      );
    } else if (field.unit) {
      wrap.append(el("span", { className: "hint", text: `in ${field.unit}` }));
    }
  }
  if (field.hint) wrap.append(el("span", { className: "hint", text: field.hint }));

  const errorEl = el("span", { className: "field-error", id: `${id}-error`, hidden: true });
  wrap.append(errorEl);

  inputs.set(field.name, { field, input, valueEl, errorEl, wrap });
  return wrap;
}

function renderForm(data) {
  schema = data;
  inputs.clear();
  groupsRoot.textContent = "";

  for (const group of data.groups) {
    const fields = data.fields.filter((f) => f.group === group.id);
    if (fields.length === 0) continue;

    const fs = el("fieldset", { className: "fieldset" });
    fs.append(el("legend", { text: group.title }));
    if (group.description) fs.append(el("p", { className: "group-desc", text: group.description }));

    const grid = el("div", { className: "field-grid" });
    for (const field of fields) grid.append(renderField(field));
    fs.append(grid);
    groupsRoot.append(fs);
  }

  renderMetrics(data.metrics);
}

function renderMetrics(metrics) {
  if (!metrics) return;
  const classes = ["Low", "Moderate", "High"];
  metricsBody.textContent = "";
  for (const cls of classes) {
    const row = metrics.perClass[cls];
    if (!row) continue;
    metricsBody.append(
      el("tr", {}, [
        el("td", { text: cls }),
        el("td", { text: row.precision.toFixed(3) }),
        el("td", { text: row.recall.toFixed(3) }),
        el("td", {}, [el("strong", { text: row.f1.toFixed(3) })]),
        el("td", { text: row.support.toLocaleString("en-US") }),
      ])
    );
  }
  metricsFoot.textContent = `Accuracy ${(metrics.accuracy * 100).toFixed(2)}% · macro F1 ${metrics.macroF1.toFixed(3)} · ${metrics.nIterations} boosting iterations · ${metrics.model}`;

  const counts = metrics.dataset.classCounts;
  const total = metrics.dataset.rows;
  imbalanceList.textContent = "";
  for (const cls of classes) {
    const count = counts[cls] || 0;
    const pct = (count / total) * 100;
    const fill = el("div", { className: `imb-fill ${cls.toLowerCase()}` });
    fill.style.width = `${Math.max(pct, 0.4)}%`;
    imbalanceList.append(
      el("div", { className: "imb-row" }, [
        el("span", { className: "imb-label", text: cls }),
        el("div", { className: "imb-track" }, [fill]),
        el("span", {
          className: "imb-count",
          text: `${count.toLocaleString("en-US")} · ${pct >= 0.1 ? pct.toFixed(1) : pct.toFixed(2)}%`,
        }),
      ])
    );
  }
}

function readProfile() {
  const profile = {};
  for (const [name, entry] of inputs) {
    const raw = entry.input.value;
    profile[name] = entry.field.type === "select" ? raw : raw === "" ? "" : Number(raw);
  }
  return profile;
}

function applyPreset(name) {
  const preset = PRESETS[name];
  if (!preset) return;
  for (const [fieldName, value] of Object.entries(preset)) {
    const entry = inputs.get(fieldName);
    if (!entry) continue;
    entry.input.value = String(value);
    if (entry.valueEl) entry.valueEl.textContent = String(value);
  }
  clearErrors();
  formError.hidden = true;
}

function clearErrors() {
  for (const entry of inputs.values()) {
    entry.input.removeAttribute("aria-invalid");
    entry.errorEl.hidden = true;
    entry.errorEl.textContent = "";
  }
}

function showErrors(fieldErrors, message) {
  clearErrors();
  let firstInvalid = null;
  for (const [name, msg] of Object.entries(fieldErrors || {})) {
    const entry = inputs.get(name);
    if (!entry) continue;
    entry.input.setAttribute("aria-invalid", "true");
    entry.errorEl.textContent = msg;
    entry.errorEl.hidden = false;
    if (!firstInvalid) firstInvalid = entry.input;
  }
  formError.textContent = message || "Please fix the highlighted fields.";
  formError.hidden = false;
  if (firstInvalid) firstInvalid.focus();
}

function renderResult(result) {
  resultEmpty.hidden = true;
  resultBody.hidden = false;

  const level = result.prediction;
  levelBadge.textContent = level;
  levelBadge.className = `level-badge level-${level.toLowerCase()}`;
  confidenceText.textContent = `${Math.round(result.confidence * 100)}% model confidence`;

  probBars.textContent = "";
  for (const cls of ["Low", "Moderate", "High"]) {
    const p = result.probabilities[cls] ?? 0;
    const pct = p * 100;
    const fill = el("div", { className: `bar-fill ${cls.toLowerCase()}` });
    const row = el("div", { className: "bar-row" }, [
      el("span", { className: "bar-label", text: cls }),
      el("div", { className: "bar-track" }, [fill]),
      el("span", { className: "bar-value", text: `${pct >= 1 ? pct.toFixed(1) : pct.toFixed(2)}%` }),
    ]);
    probBars.append(row);
    requestAnimationFrame(() => {
      fill.style.width = `${Math.min(100, Math.max(pct, p > 0 ? 1.5 : 0))}%`;
    });
  }

  const elevatedPct = result.elevatedRisk * 100;
  elevatedValue.textContent = `${elevatedPct >= 1 ? elevatedPct.toFixed(1) : elevatedPct.toFixed(2)}%`;
  requestAnimationFrame(() => {
    elevatedFill.style.width = `${Math.min(100, Math.max(elevatedPct, 1.5))}%`;
  });

  resultNote.textContent =
    NOTE_BY_LEVEL[level] ||
    "This result reflects the patterns learned from the training dataset.";
}

async function submitAssessment(event) {
  event.preventDefault();
  if (!schema) return;

  clearErrors();
  formError.hidden = true;
  submitBtn.disabled = true;
  submitLabel.textContent = "Running the ensemble…";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readProfile()),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showErrors(data.fields, data.error || `The request failed (${res.status}).`);
      return;
    }
    renderResult(data.result);
  } catch {
    formError.textContent = "Could not reach the prediction service. Check your connection and try again.";
    formError.hidden = false;
  } finally {
    submitBtn.disabled = false;
    submitLabel.textContent = "Run assessment";
  }
}

function init() {
  form.addEventListener("submit", submitAssessment);
  form.addEventListener("reset", () => {
    // Let the browser restore defaults, then sync slider readouts.
    window.setTimeout(() => {
      for (const entry of inputs.values()) {
        if (entry.valueEl) entry.valueEl.textContent = entry.input.value;
      }
      clearErrors();
      formError.hidden = true;
    }, 0);
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  fetch("/api/schema")
    .then((res) => {
      if (!res.ok) throw new Error(`schema responded ${res.status}`);
      return res.json();
    })
    .then(renderForm)
    .catch(() => {
      groupsRoot.textContent = "";
      groupsRoot.append(
        el("p", {
          className: "loading-note",
          text: "The assessment form could not load. Please refresh the page or try again shortly.",
        })
      );
    });
}

init();
