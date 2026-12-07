#!/usr/bin/env node
/**
 * Zero-dependency headless Chrome CDP E2E verifier & screenshot generator for PoolSentinel MCP.
 * Strictly follows host RAM guardrails: single Chrome instance, 15s timeouts, guaranteed cleanup.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const DOCS = path.join(ROOT, "docs");
const OUT_DIR = process.argv[2] || "/tmp/poolsentinel_shots";
fs.mkdirSync(OUT_DIR, { recursive: true });

try {
  fs.writeFileSync("/proc/self/oom_score_adj", "500\n");
} catch {
  // best effort
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
};

function startStaticServer() {
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      const urlPath = (req.url || "/").split("?")[0];
      const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      const filePath = path.resolve(DOCS, rel);
      if (!filePath.startsWith(DOCS) || !fs.existsSync(filePath)) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath);
      res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
      fs.createReadStream(filePath).pipe(res);
    });
    srv.listen(0, "127.0.0.1", () => {
      resolve({ server: srv, port: srv.address().port });
    });
  });
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.events = [];
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener("open", () => resolve());
      this.ws.addEventListener("error", (e) => reject(e));
    });
    this.ws.addEventListener("message", (evt) => {
      const msg = JSON.parse(String(evt.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject, timer } = this.pending.get(msg.id);
        clearTimeout(timer);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        this.events.push(msg);
      }
    });
  }

  send(method, params = {}, timeoutMs = 15000) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`CDP timeout on ${method}`));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evalJs(expression) {
    const res = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`JS exception: ${res.exceptionDetails.text}`);
    }
    return res.result?.value;
  }

  async screenshot(outPath) {
    const { data } = await this.send("Page.captureScreenshot", { format: "png" });
    fs.writeFileSync(outPath, Buffer.from(data, "base64"));
  }

  close() {
    try {
      this.ws.close();
    } catch {
      // ignore
    }
  }
}

async function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function run() {
  const { server, port } = await startStaticServer();
  const debugPort = 19222 + Math.floor(Math.random() * 500);
  const userDir = fs.mkdtempSync(path.join(os.tmpdir(), "poolsentinel-chrome-"));
  const chrome = spawn(
    "/usr/bin/google-chrome",
    [
      "--headless=new",
      "--disable-gpu",
      "--no-sandbox",
      "--disable-dev-shm-usage",
      "--window-size=1440,900",
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${userDir}`,
      "about:blank",
    ],
    { stdio: "ignore" }
  );

  let cdp = null;
  try {
    let wsUrl = null;
    for (let i = 0; i < 40; i++) {
      try {
        const targets = await fetch(`http://127.0.0.1:${debugPort}/json/list`).then((r) => r.json());
        const page = targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
        if (page) {
          wsUrl = page.webSocketDebuggerUrl;
          break;
        }
      } catch {
        // waiting for Chrome CDP
      }
      await sleep(250);
    }
    if (!wsUrl) throw new Error("Chrome CDP did not start within 10s");

    cdp = new CdpClient(wsUrl);
    await cdp.ready;
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });

    await cdp.send("Page.navigate", { url: `http://127.0.0.1:${port}/` });

    // Wait for pools to load and render
    for (let i = 0; i < 30; i++) {
      const txt = await cdp.evalJs("document.getElementById('kpi-pools')?.textContent || ''");
      if (/^\d+$/.test(txt) && Number(txt) >= 100) break;
      await sleep(200);
    }

    const kpis = await cdp.evalJs(`({
      mode: document.getElementById('pill-mode')?.textContent,
      pools: document.getElementById('kpi-pools')?.textContent,
      spam: document.getElementById('kpi-spam')?.textContent,
      rpc: document.getElementById('kpi-rpc')?.textContent,
      roc: document.getElementById('kpi-roc')?.textContent,
      rows: document.querySelectorAll('#scout-tbody tr').length
    })`);
    console.log("KPIs:", JSON.stringify(kpis));
    if (Number(kpis.pools) < 100 || Number(kpis.spam) < 10 || kpis.rows < 50) {
      throw new Error(`Unexpected KPI state: ${JSON.stringify(kpis)}`);
    }
    await sleep(300);
    await cdp.screenshot(path.join(OUT_DIR, "01_scout_desktop.png"));

    // Tab 2: Firewall presets check
    await cdp.evalJs("document.querySelector('[data-tab=\"firewall\"]').click()");
    const presetResults = {};
    for (const preset of ["safe_sol", "bad_quote", "spam_tvl", "oversize"]) {
      await cdp.evalJs(`document.querySelector('[data-preset="${preset}"]').click()`);
      await sleep(150);
      const headline = await cdp.evalJs("document.querySelector('#fw-output .verdict-big')?.textContent || ''");
      presetResults[preset] = headline;
      if (preset === "spam_tvl") await cdp.screenshot(path.join(OUT_DIR, "02_firewall_spam_block.png"));
      if (preset === "bad_quote") await cdp.screenshot(path.join(OUT_DIR, "03_firewall_bad_quote.png"));
    }
    console.log("Firewall Presets:", JSON.stringify(presetResults));
    if (!presetResults.safe_sol.startsWith("ALLOW")) throw new Error(`safe_sol failed: ${presetResults.safe_sol}`);
    if (!presetResults.bad_quote.startsWith("HARD_BLOCK")) throw new Error(`bad_quote failed: ${presetResults.bad_quote}`);
    if (!presetResults.spam_tvl.startsWith("HARD_BLOCK")) throw new Error(`spam_tvl failed: ${presetResults.spam_tvl}`);
    if (!presetResults.oversize.startsWith("CAP_SIZE")) throw new Error(`oversize failed: ${presetResults.oversize}`);

    // Tab 3: Grounded Memo
    await cdp.evalJs("document.querySelector('[data-tab=\"memo\"]').click()");
    await sleep(200);
    const memoCheck = await cdp.evalJs(`({
      len: (document.getElementById('memo-text')?.textContent || '').length,
      hasSha: (document.getElementById('memo-text')?.textContent || '').includes('SHA-256'),
      hasSvg: Boolean(document.querySelector('#memo-breakdown svg polyline'))
    })`);
    console.log("Memo Check:", JSON.stringify(memoCheck));
    if (!memoCheck.hasSha || memoCheck.len < 300) throw new Error(`Memo incomplete: ${JSON.stringify(memoCheck)}`);
    await cdp.screenshot(path.join(OUT_DIR, "04_memo_dossier.png"));

    // Tab 4: Live Solana Mainnet RPC Wallet Audit
    await cdp.evalJs("document.querySelector('[data-tab=\"wallet\"]').click()");
    await cdp.evalJs("document.getElementById('wallet-run').click()");
    let walletText = "";
    for (let i = 0; i < 35; i++) {
      walletText = await cdp.evalJs("document.getElementById('wallet-output')?.textContent || ''");
      if (walletText.includes("Slot ") || walletText.includes("failed")) break;
      await sleep(300);
    }
    console.log("Wallet Audit snippet:", walletText.slice(0, 180));
    await cdp.screenshot(path.join(OUT_DIR, "05_wallet_audit.png"));

    // Tab 5: ML Transparency & MCP Setup
    await cdp.evalJs("document.querySelector('[data-tab=\"mcp\"]').click()");
    await sleep(200);
    const mcpSnippet = await cdp.evalJs("document.getElementById('mcp-config-snippet')?.textContent || ''");
    if (!mcpSnippet.includes("poolsentinel-mcp")) throw new Error("MCP snippet missing");
    await cdp.screenshot(path.join(OUT_DIR, "06_ml_mcp.png"));

    // Mobile 390x844 overflow check
    await cdp.evalJs("document.querySelector('[data-tab=\"scout\"]').click()");
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: 390,
      height: 844,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await sleep(250);
    const mobileOverflow = await cdp.evalJs("document.documentElement.scrollWidth - window.innerWidth");
    console.log("Mobile 390x844 horizontal overflow px:", mobileOverflow);
    await cdp.screenshot(path.join(OUT_DIR, "07_mobile_390x844.png"));

    const consoleErrors = cdp.events.filter(
      (e) =>
        (e.method === "Runtime.exceptionThrown") ||
        (e.method === "Runtime.consoleAPICalled" && e.params?.type === "error")
    );
    console.log("Console/Runtime Errors:", consoleErrors.length);
    if (consoleErrors.length > 0) {
      console.error(JSON.stringify(consoleErrors, null, 2));
      throw new Error(`Detected ${consoleErrors.length} console/runtime errors`);
    }
    if (mobileOverflow > 4) {
      throw new Error(`Mobile horizontal overflow detected: ${mobileOverflow}px`);
    }
    console.log("E2E HEADLESS CHROME VERIFICATION: ALL PASS! Screenshots in", OUT_DIR);
  } finally {
    if (cdp) cdp.close();
    try {
      chrome.kill("SIGKILL");
    } catch {
      // ignore
    }
    server.close();
    try {
      fs.rmSync(userDir, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
}

run().catch((err) => {
  console.error("E2E FAILED:", err);
  process.exit(1);
});
