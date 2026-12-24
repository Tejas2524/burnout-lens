import { FIELDS, GROUPS } from "./schema.js";
import {
  ValidationError,
  buildInputSpec,
  scoreProfile,
  validateProfile,
} from "./inference.js";

const JSON_HEADERS = {
  "content-type": "application/json; charset=utf-8",
  "cache-control": "no-store",
  "x-content-type-options": "nosniff",
};

function json(data, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: JSON_HEADERS });
}

// Cache the parsed model per isolate. Reset the promise on failure so a
// transient asset error does not poison the isolate forever.
let modelPromise = null;
function loadModel(env, origin) {
  if (!modelPromise) {
    modelPromise = env.ASSETS.fetch(new Request(new URL("/model.json", origin)))
      .then((res) => {
        if (!res.ok) throw new Error(`model asset responded ${res.status}`);
        return res.json();
      })
      .catch((err) => {
        modelPromise = null;
        throw err;
      });
  }
  return modelPromise;
}

async function handlePredict(request, env) {
  const contentType = request.headers.get("content-type") || "";
  if (!contentType.toLowerCase().includes("application/json")) {
    return json({ error: "Send a JSON body with Content-Type: application/json." }, 415);
  }
  const text = await request.text();
  if (text.length > 16_384) {
    return json({ error: "Request body is too large." }, 413);
  }
  let body;
  try {
    body = JSON.parse(text);
  } catch {
    return json({ error: "Request body is not valid JSON." }, 400);
  }

  const model = await loadModel(env, request.url);
  let profile;
  try {
    profile = validateProfile(body, model.meta, FIELDS);
  } catch (err) {
    if (err instanceof ValidationError) {
      return json({ error: err.message, fields: err.details || {} }, 400);
    }
    throw err;
  }

  return json({ ok: true, result: scoreProfile(profile, model) });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname.startsWith("/api/")) {
      try {
        if (url.pathname === "/api/health" && request.method === "GET") {
          return json({ ok: true, service: "burnout-risk-api" });
        }

        if (url.pathname === "/api/schema" && request.method === "GET") {
          const model = await loadModel(env, request.url);
          return json({
            groups: GROUPS,
            fields: buildInputSpec(model.meta, FIELDS),
            metrics: model.meta.metrics,
          });
        }

        if (url.pathname === "/api/predict") {
          if (request.method !== "POST") {
            return json({ error: "Use POST for /api/predict." }, 405);
          }
          return await handlePredict(request, env);
        }

        return json({ error: "Not found." }, 404);
      } catch (err) {
        return json({ error: "The prediction service is unavailable right now." }, 503);
      }
    }

    return env.ASSETS.fetch(request);
  },
};
