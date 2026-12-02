import { LOGIN_HTML, PORTAL_HTML } from "./portal_html.js";

const COOKIE_NAME = "ff_session";
const SESSION_TTL_SEC = 14 * 24 * 3600; // 14 days
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024; // 25 MiB KV limit
const ALLOWED_KEY_RE = /^[a-zA-Z0-9._:/-]{1,180}$/;

const BASE_SECURITY_HEADERS = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
};

function jsonResponse(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...BASE_SECURITY_HEADERS,
      ...extraHeaders,
    },
  });
}

function htmlResponse(html, status = 200) {
  return new Response(html, {
    status,
    headers: {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-store",
      ...BASE_SECURITY_HEADERS,
    },
  });
}

async function constantTimeEqual(provided, expected) {
  if (typeof provided !== "string" || typeof expected !== "string" || !expected) {
    return false;
  }
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(provided)),
    crypto.subtle.digest("SHA-256", enc.encode(expected)),
  ]);
  return crypto.subtle.timingSafeEqual(a, b);
}

function toBase64Url(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

async function getHmacKey(secret) {
  return crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
}

async function createSessionToken(secret) {
  const exp = Date.now() + SESSION_TTL_SEC * 1000;
  const nonce = crypto.randomUUID();
  const payload = `${exp}.${nonce}`;
  const key = await getHmacKey(secret);
  const sig = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(payload));
  return `${payload}.${toBase64Url(sig)}`;
}

async function verifySessionToken(token, secret) {
  if (!token || !secret) return false;
  const parts = token.split(".");
  if (parts.length !== 3) return false;
  const [expStr, nonce, sig] = parts;
  const exp = Number(expStr);
  if (!Number.isFinite(exp) || Date.now() > exp) return false;
  const payload = `${expStr}.${nonce}`;
  const key = await getHmacKey(secret);
  const expectedSig = toBase64Url(await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(payload)));
  return constantTimeEqual(sig, expectedSig);
}

function parseCookies(cookieHeader) {
  const out = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(";")) {
    const eq = part.indexOf("=");
    if (eq === -1) continue;
    const k = part.slice(0, eq).trim();
    const v = part.slice(eq + 1).trim();
    out[k] = v;
  }
  return out;
}

async function isBrowserAuthenticated(request, env) {
  const cookies = parseCookies(request.headers.get("Cookie"));
  return verifySessionToken(cookies[COOKIE_NAME], env.SESSION_SECRET);
}

async function isUploaderAuthenticated(request, env) {
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return false;
  return constantTimeEqual(auth.slice(7).trim(), env.UPLOAD_TOKEN);
}

function isValidKey(key) {
  return Boolean(key) && ALLOWED_KEY_RE.test(key) && !key.includes("..");
}

async function streamKvObject(env, key, contentType, extraHeaders = {}) {
  const stream = await env.FORECAST_KV.get(key, { type: "stream" });
  if (!stream) {
    return jsonResponse({ error: "Not found", key }, 404);
  }
  return new Response(stream, {
    status: 200,
    headers: {
      "Content-Type": contentType,
      "Cache-Control": "private, max-age=21600",
      ...BASE_SECURITY_HEADERS,
      ...extraHeaders,
    },
  });
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const { pathname } = url;

    try {
      // Public health endpoint (no sensitive metadata)
      if (request.method === "GET" && pathname === "/health") {
        return jsonResponse({ ok: true, service: "frontfinder-portal" });
      }

      // Login endpoint
      if (request.method === "POST" && pathname === "/api/login") {
        const body = await request.json().catch(() => null);
        const pw = typeof body?.password === "string" ? body.password : "";
        const valid = await constantTimeEqual(pw, env.PORTAL_PASSWORD);
        if (!valid) {
          console.log(JSON.stringify({ event: "login_failed", path: pathname }));
          return jsonResponse({ error: "Invalid passcode." }, 401);
        }
        const token = await createSessionToken(env.SESSION_SECRET);
        console.log(JSON.stringify({ event: "login_success", path: pathname }));
        return jsonResponse({ ok: true }, 200, {
          "Set-Cookie": `${COOKIE_NAME}=${token}; Path=/; Max-Age=${SESSION_TTL_SEC}; HttpOnly; Secure; SameSite=Lax`,
        });
      }

      // Logout endpoint
      if (request.method === "POST" && pathname === "/api/logout") {
        return jsonResponse({ ok: true }, 200, {
          "Set-Cookie": `${COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Lax`,
        });
      }

      // Authenticated Publisher API (Bearer UPLOAD_TOKEN)
      if (pathname === "/api/upload/list" && request.method === "GET") {
        if (!(await isUploaderAuthenticated(request, env))) {
          return jsonResponse({ error: "Unauthorized" }, 401);
        }
        const prefix = url.searchParams.get("prefix") || "";
        const list = await env.FORECAST_KV.list({ prefix, limit: 1000 });
        return jsonResponse({ keys: list.keys.map((k) => k.name), list_complete: list.list_complete });
      }

      if (pathname.startsWith("/api/upload/")) {
        if (!(await isUploaderAuthenticated(request, env))) {
          return jsonResponse({ error: "Unauthorized" }, 401);
        }
        const rawKey = decodeURIComponent(pathname.slice("/api/upload/".length));
        if (!isValidKey(rawKey)) {
          return jsonResponse({ error: "Invalid storage key" }, 400);
        }
        if (request.method === "PUT") {
          const clHeader = request.headers.get("Content-Length");
          if (clHeader !== null && Number(clHeader) > MAX_UPLOAD_BYTES) {
            return jsonResponse({ error: "Payload exceeds 25 MiB KV limit" }, 413);
          }
          if (!request.body) {
            return jsonResponse({ error: "Empty body" }, 400);
          }
          const payload = clHeader !== null ? request.body : await request.arrayBuffer();
          await env.FORECAST_KV.put(rawKey, payload);
          console.log(JSON.stringify({ event: "upload_put", key: rawKey, bytes: clHeader ? Number(clHeader) : null }));
          return jsonResponse({ ok: true, key: rawKey });
        }
        if (request.method === "DELETE") {
          await env.FORECAST_KV.delete(rawKey);
          console.log(JSON.stringify({ event: "upload_delete", key: rawKey }));
          return jsonResponse({ ok: true, deleted: rawKey });
        }
        return jsonResponse({ error: "Method not allowed" }, 405);
      }

      // Root HTML route (gate behind signed cookie)
      if (request.method === "GET" && (pathname === "/" || pathname === "/index.html")) {
        const authed = await isBrowserAuthenticated(request, env);
        return htmlResponse(authed ? PORTAL_HTML : LOGIN_HTML);
      }

      // All forecast data APIs require authenticated browser session
      if (pathname.startsWith("/api/")) {
        const authed = await isBrowserAuthenticated(request, env);
        if (!authed) {
          return jsonResponse({ error: "Authentication required" }, 401);
        }

        if (request.method === "GET" && pathname === "/api/index") {
          return streamKvObject(env, "index/cycles.json", "application/json; charset=utf-8", {
            "Cache-Control": "private, max-age=120",
          });
        }

        const manifestMatch = pathname.match(/^\/api\/cycle\/([0-9]{10})\/manifest$/);
        if (request.method === "GET" && manifestMatch) {
          return streamKvObject(env, `cycle/${manifestMatch[1]}/manifest.json`, "application/json; charset=utf-8");
        }

        const packMatch = pathname.match(/^\/api\/cycle\/([0-9]{10})\/pack\/([a-z_]+)$/);
        if (request.method === "GET" && packMatch) {
          return streamKvObject(env, `cycle/${packMatch[1]}/pack/${packMatch[2]}`, "application/octet-stream");
        }

        const gifMatch = pathname.match(/^\/api\/cycle\/([0-9]{10})\/gif\/([a-z_]+)$/);
        if (request.method === "GET" && gifMatch) {
          const extra = url.searchParams.get("download") === "1"
            ? { "Content-Disposition": `attachment; filename="frontfinder_${gifMatch[1]}_${gifMatch[2]}_loop.gif"` }
            : {};
          return streamKvObject(env, `cycle/${gifMatch[1]}/gif/${gifMatch[2]}`, "image/gif", extra);
        }

        const geoMatch = pathname.match(/^\/api\/cycle\/([0-9]{10})\/geojson-pack$/);
        if (request.method === "GET" && geoMatch) {
          return streamKvObject(env, `cycle/${geoMatch[1]}/geojson-pack`, "application/octet-stream");
        }

        return jsonResponse({ error: "API route not found" }, 404);
      }

      return jsonResponse({ error: "Not found" }, 404);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error(JSON.stringify({ event: "unhandled_error", path: pathname, error: message }));
      return jsonResponse({ error: "Internal server error" }, 500);
    }
  },
};
