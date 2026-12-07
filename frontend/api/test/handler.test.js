/**
 * Tests for frontend/api/[...path].js
 *
 * Covers:
 *   - Route parsing from req.url (not req.query.path, which Vercel leaves empty)
 *   - Every read-only route returns 200 with a valid body
 *   - Any non-GET method returns 501
 *   - api/_data/snapshot.json has the expected top-level shape
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// ── load the handler ─────────────────────────────────────────────────────────
// The handler uses process.cwd() to find snapshot.json.
// Point it at the project root (api/test → api → frontend).
const ROOT = path.resolve(__dirname, "..", "..");
process.chdir(ROOT);

const { default: handler } = await import("../[...path].js");

// ── minimal request/response stubs ───────────────────────────────────────────
function makeReq(method, url) {
  return { method, url, query: {} };   // query.path intentionally empty
}

function makeRes() {
  const res = {
    statusCode: null,
    headers: {},
    body: null,
    setHeader(k, v) { this.headers[k] = v; },
    end(data) { this.body = data; },
  };
  return res;
}

function call(method, urlPath) {
  const req = makeReq(method, `/api${urlPath}`);
  const res = makeRes();
  handler(req, res);
  return { status: res.statusCode, body: JSON.parse(res.body) };
}

// ── load snapshot once (synchronously) ───────────────────────────────────────
const snapPath = path.join(ROOT, "api", "_data", "snapshot.json");
const snap = JSON.parse(fs.readFileSync(snapPath, "utf8"));

// ── snapshot shape ────────────────────────────────────────────────────────────
describe("snapshot.json shape", () => {
  it("has sources, env and caps keys", () => {
    assert.ok("sources" in snap, "missing sources");
    assert.ok("env" in snap, "missing env");
    assert.ok("caps" in snap, "missing caps");
  });

  it("sources has kaggle and nvidia_lab with bench/comm/files arrays", () => {
    for (const key of ["kaggle", "nvidia_lab"]) {
      assert.ok(key in snap.sources, `missing source: ${key}`);
      assert.ok(Array.isArray(snap.sources[key].bench), `${key}.bench not array`);
      assert.ok(Array.isArray(snap.sources[key].comm), `${key}.comm not array`);
      assert.ok(Array.isArray(snap.sources[key].files), `${key}.files not array`);
    }
  });
});

// ── route parsing ─────────────────────────────────────────────────────────────
describe("route parsing from req.url", () => {
  it("/health parsed correctly and returns ok:true", () => {
    const { status, body } = call("GET", "/health");
    assert.equal(status, 200);
    assert.equal(body.ok, true);
  });

  it("/env parsed correctly and returns an object", () => {
    const { status, body } = call("GET", "/env");
    assert.equal(status, 200);
    assert.equal(typeof body, "object");
  });

  it("unknown route returns 404", () => {
    const { status } = call("GET", "/no-such-route");
    assert.equal(status, 404);
  });
});

// ── read-only routes ──────────────────────────────────────────────────────────
describe("read-only GET routes", () => {
  const readRoutes = [
    "/health",
    "/capabilities",
    "/env",
    "/records",
    "/record-sources",
    "/results",
    "/gpus",
    "/readiness",
    "/autopilot/status",
    "/jobs",
  ];

  for (const route of readRoutes) {
    it(`GET ${route} returns 200`, () => {
      const { status } = call("GET", route);
      assert.equal(status, 200, `expected 200 for GET /api${route}`);
    });
  }
});

// ── write-blocking ────────────────────────────────────────────────────────────
describe("non-GET requests return 501", () => {
  const writeMethods = ["POST", "PUT", "PATCH", "DELETE"];

  for (const method of writeMethods) {
    it(`${method} /records returns 501`, () => {
      const { status } = call(method, "/records");
      assert.equal(status, 501, `expected 501 for ${method} /api/records`);
    });
  }

  it("GET /plan returns 501 (plan is intentionally disabled)", () => {
    const { status } = call("GET", "/plan");
    assert.equal(status, 501);
  });
});
