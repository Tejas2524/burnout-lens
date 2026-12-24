// Pure-JS inference that mirrors the scikit-learn pipeline:
//   ColumnTransformer(StandardScaler(numeric), OneHotEncoder(drop="first", handle_unknown="ignore"))
//   -> HistGradientBoostingClassifier (binary trees, softmax over raw scores)
// The exported model lives in public/model.json (see scripts/export_model.py).

export class ValidationError extends Error {}

export function buildInputSpec(meta, fields) {
  return fields.map((field) => {
    if (field.type === "select") {
      if (field.fromModel) {
        const idx = meta.categoricalCols.indexOf(field.name);
        const cats = idx >= 0 ? meta.categories[idx] : [];
        return { ...field, options: cats.map((c) => ({ value: c, label: c })) };
      }
      return field;
    }
    return field;
  });
}

export function validateProfile(body, meta, fields) {
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    throw new ValidationError("Request body must be a JSON object.");
  }
  const clean = {};
  const errors = {};

  for (const field of fields) {
    const raw = body[field.name];
    if (field.type === "select") {
      const allowed = field.fromModel
        ? meta.categories[meta.categoricalCols.indexOf(field.name)]
        : field.options.map((o) => String(o.value));
      const value = raw === undefined || raw === null ? "" : String(raw);
      if (!allowed.includes(value)) {
        errors[field.name] = `Choose one of: ${allowed.join(", ")}`;
        continue;
      }
      clean[field.name] = field.fromModel ? value : Number(value);
      continue;
    }

    if (raw === undefined || raw === null || raw === "") {
      errors[field.name] = `${field.label} is required.`;
      continue;
    }
    const value = Number(raw);
    if (!Number.isFinite(value)) {
      errors[field.name] = `${field.label} must be a number.`;
      continue;
    }
    if (value < field.min || value > field.max) {
      errors[field.name] = `${field.label} must be between ${field.min} and ${field.max}.`;
      continue;
    }
    clean[field.name] = value;
  }

  const keys = Object.keys(errors);
  if (keys.length > 0) {
    const err = new ValidationError(`Invalid input for ${keys.length} field(s).`);
    err.details = errors;
    throw err;
  }
  return clean;
}

export function encodeProfile(profile, meta) {
  const nNum = meta.numericCols.length;
  const extra = meta.categories.reduce((sum, cats) => sum + cats.length - 1, 0);
  const out = new Float64Array(nNum + extra);

  for (let i = 0; i < nNum; i++) {
    const col = meta.numericCols[i];
    out[i] = (profile[col] - meta.mean[i]) / meta.scale[i];
  }

  let pos = nNum;
  for (let c = 0; c < meta.categoricalCols.length; c++) {
    const col = meta.categoricalCols[c];
    const cats = meta.categories[c];
    const value = profile[col];
    // drop="first": category 0 contributes no column; unseen values are ignored.
    for (let j = 1; j < cats.length; j++) {
      out[pos++] = value === cats[j] ? 1 : 0;
    }
  }
  return out;
}

function softmax(raw) {
  const max = Math.max(...raw);
  const exps = raw.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export function predictRaw(features, model) {
  const raw = model.baseline.slice();
  for (const tree of model.trees) {
    let node = 0;
    while (tree.feat[node] >= 0) {
      node = features[tree.feat[node]] <= tree.thr[node] ? tree.left[node] : tree.right[node];
    }
    raw[tree.k] += tree.val[node];
  }
  return raw;
}

export function scoreProfile(profile, model) {
  const { meta } = model;
  const features = encodeProfile(profile, meta);
  const raw = predictRaw(features, model);
  const probs = softmax(raw);

  const probabilities = {};
  meta.classes.forEach((cls, i) => {
    probabilities[cls] = Number(probs[i].toFixed(4));
  });

  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;

  const elevated = (probs[meta.classes.indexOf("Moderate")] || 0) + (probs[meta.classes.indexOf("High")] || 0);

  return {
    prediction: meta.classes[best],
    confidence: Number(probs[best].toFixed(4)),
    elevatedRisk: Number(elevated.toFixed(4)),
    probabilities,
    model: meta.metrics.model,
  };
}
