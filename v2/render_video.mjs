/**
 * Render `docs/video-studio.html` deterministically frame-by-frame via headless Chrome CDP
 * and encode crisp H.264 MP4 + poster PNG using ffmpeg.
 *
 * Usage: node v2/render_video.mjs
 */
import { spawn, execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const HTML_PATH = path.join(REPO, "docs", "video-studio.html");
const OUT_DIR = path.join(REPO, "site", "media");
const MP4_OUT = path.join(OUT_DIR, "system-one-v2.mp4");
const POSTER_OUT = path.join(OUT_DIR, "system-one-v2-poster.png");
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const FPS = 30;
const DURATION = 16; // seconds
const TOTAL_FRAMES = FPS * DURATION;
const PORT = 9237;

fs.mkdirSync(OUT_DIR, { recursive: true });
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "s1b-video-"));
const userData = fs.mkdtempSync(path.join(os.tmpdir(), "s1b-chrome-"));

const chrome = spawn(
  CHROME,
  [
    "--headless=new",
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${userData}`,
    "--window-size=1280,720",
    "--hide-scrollbars",
    "--disable-gpu-sandbox",
    "--no-first-run",
    "--no-default-browser-check",
    "about:blank",
  ],
  { stdio: "ignore" }
);

async function waitForCDP() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/list`);
      if (r.ok) {
        const list = await r.json();
        const page = list.find(t => t.type === "page");
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch {}
    await new Promise(r => setTimeout(r, 150));
  }
  throw new Error("Timed out waiting for Chrome DevTools Protocol");
}

function connectCDP(wsUrl) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    let nextId = 1;
    const pending = new Map();
    ws.addEventListener("open", () => {
      resolve({
        send(method, params = {}) {
          return new Promise((res, rej) => {
            const id = nextId++;
            pending.set(id, { res, rej });
            ws.send(JSON.stringify({ id, method, params }));
          });
        },
        close() {
          ws.close();
        },
      });
    });
    ws.addEventListener("message", ev => {
      const msg = JSON.parse(ev.data);
      if (msg.id && pending.has(msg.id)) {
        const { res, rej } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message));
        else res(msg.result);
      }
    });
    ws.addEventListener("error", reject);
  });
}

try {
  const wsUrl = await waitForCDP();
  const cdp = await connectCDP(wsUrl);
  await cdp.send("Page.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1280,
    height: 720,
    deviceScaleFactor: 1,
    mobile: false,
  });
  // The reel's suite, track and case counts and its lock hash come from the published dev sample.
  const v2dev = JSON.parse(fs.readFileSync(path.join(REPO, "site", "v2_dev.json"), "utf8"));
  const v2 = { dev_lock_sha256: v2dev.dev_lock_sha256, suites: Object.values(v2dev.suites).map(s => ({ track: s.track, target_eval_n: s.target_eval_n })) };
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
    source: `window.__HEADLESS_RENDER__ = true; window.__V2__ = ${JSON.stringify(v2)};`,
  });
  await cdp.send("Page.navigate", { url: "file://" + HTML_PATH });
  await new Promise(r => setTimeout(r, 600));
  // The page loads web fonts; wait for them so no frame is drawn in a fallback face.
  await cdp.send("Runtime.evaluate", {
    expression: "Promise.race([window.__ready || Promise.resolve(), new Promise(r => setTimeout(r, 8000))])",
    awaitPromise: true,
  });
  await new Promise(r => setTimeout(r, 200));

  for (let f = 0; f < TOTAL_FRAMES; f++) {
    const t = f / FPS;
    await cdp.send("Runtime.evaluate", { expression: `window.renderAt(${t.toFixed(6)})` });
    const { data } = await cdp.send("Page.captureScreenshot", { format: "png" });
    const buf = Buffer.from(data, "base64");
    const framePath = path.join(tmpDir, `frame_${String(f).padStart(4, "0")}.png`);
    fs.writeFileSync(framePath, buf);
    if (f === 54) {
      // Frame at t = 1.8s (hero settled) as poster
      fs.writeFileSync(POSTER_OUT, buf);
    }
    if ((f + 1) % 120 === 0) {
      console.log(`rendered ${f + 1}/${TOTAL_FRAMES} frames`);
    }
  }
  cdp.close();

  execFileSync(
    "ffmpeg",
    [
      "-y",
      "-framerate", String(FPS),
      "-i", path.join(tmpDir, "frame_%04d.png"),
      "-c:v", "libx264",
      "-pix_fmt", "yuv420p",
      "-crf", "20",
      "-preset", "medium",
      "-movflags", "+faststart",
      MP4_OUT,
    ],
    { stdio: "inherit" }
  );
  const sz = fs.statSync(MP4_OUT).size;
  console.log(`OK: wrote ${MP4_OUT} (${(sz / 1024).toFixed(1)} KB) and ${POSTER_OUT}`);
} finally {
  chrome.kill("SIGKILL");
  fs.rmSync(tmpDir, { recursive: true, force: true });
  fs.rmSync(userData, { recursive: true, force: true });
}
