"""Local interactive web UI for repository lab breakdown and per-token heatmap inspection."""

from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .analyzer import analyze_repository
from .model import DEFAULT_MODEL_DIR, LAB_COLORS, LAB_DISPLAY, LABS, LabTokenModel
from .svg_card import render_svg_card
from .tokenize import detect_modality_and_lang

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>AI Labs — __REPO_NAME__</title>
<style>
  :root {
    --bg: #0d1117;
    --surface: #161b22;
    --surface-2: #1c2128;
    --border: #30363d;
    --fg: #f0f6fc;
    --muted: #8b949e;
    --claude: #D97757;
    --gemini: #4285F4;
    --gpt: #10A37F;
    --other: #8B949E;
    --mono: ui-monospace, SFMono-Regular, SF Mono, Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--fg);
    font-family: var(--sans); font-size: 14px; line-height: 1.5;
  }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 24px 24px 48px; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 16px; margin-bottom: 20px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: baseline; gap: 12px; }
  .brand h1 { margin: 0; font-size: 20px; font-weight: 600; letter-spacing: -0.01em; }
  .brand .repo-pill {
    font-family: var(--mono); font-size: 12px; color: var(--muted);
    background: var(--surface); border: 1px solid var(--border);
    padding: 2px 9px; border-radius: 999px;
  }
  .controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .btn {
    background: var(--surface); color: var(--fg); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 12px; font-size: 12.5px; font-weight: 500;
    cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
  }
  .btn:hover { background: var(--surface-2); border-color: #6e7681; }
  .btn.active { background: #21262d; border-color: #8b949e; }

  /* GitHub Languages-style card */
  .hero-grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; margin-bottom: 20px; }
  @media (max-width: 900px) { .hero-grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 18px 20px;
  }
  .card-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; gap: 8px; }
  .card-title { font-size: 16px; font-weight: 600; margin: 0; }
  .sub-tabs { display: inline-flex; background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 2px; gap: 2px; }
  .sub-tab {
    border: 0; background: transparent; color: var(--muted); font-size: 12px; font-weight: 500;
    padding: 4px 10px; border-radius: 4px; cursor: pointer;
  }
  .sub-tab.active { background: var(--surface-2); color: var(--fg); }

  .gh-bar {
    display: flex; width: 100%; height: 10px; border-radius: 5px;
    overflow: hidden; background: #21262d; gap: 2px; margin: 10px 0 16px;
  }
  .gh-bar-seg { height: 100%; transition: width 0.25s ease; min-width: 2px; }
  .gh-legend {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 18px;
  }
  .gh-legend-item { display: flex; align-items: center; gap: 8px; font-size: 13.5px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .lab-name { font-weight: 600; color: var(--fg); }
  .lab-pct { color: var(--muted); }
  .lab-meta { color: var(--muted); font-size: 11.5px; margin-left: auto; }

  /* Dir mini bars */
  .dir-list { display: flex; flex-direction: column; gap: 8px; max-height: 150px; overflow-y: auto; }
  .dir-row {
    display: grid; grid-template-columns: 140px 1fr 56px; align-items: center; gap: 10px;
    font-size: 12.5px; cursor: pointer; padding: 3px 6px; border-radius: 5px;
  }
  .dir-row:hover { background: var(--surface-2); }
  .dir-row.selected { background: #1f2937; }
  .dir-name { font-family: var(--mono); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .mini-bar { display: flex; height: 6px; border-radius: 3px; overflow: hidden; background: #21262d; gap: 1px; }
  .dir-files { text-align: right; color: var(--muted); font-size: 11.5px; }

  /* Main navigation tabs */
  .nav-tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--border); margin-bottom: 18px; }
  .nav-tab {
    background: transparent; border: 0; border-bottom: 2px solid transparent;
    color: var(--muted); padding: 10px 14px; font-size: 13.5px; font-weight: 500; cursor: pointer;
  }
  .nav-tab:hover { color: var(--fg); }
  .nav-tab.active { color: var(--fg); border-bottom-color: #f78166; }

  .panel { display: none; }
  .panel.active { display: block; }

  /* Split explorer */
  .explorer { display: grid; grid-template-columns: 420px 1fr; gap: 16px; align-items: start; }
  @media (max-width: 1000px) { .explorer { grid-template-columns: 1fr; } }

  .filter-bar { display: flex; gap: 6px; margin-bottom: 10px; flex-wrap: wrap; }
  .filter-bar input, .filter-bar select {
    background: var(--bg); color: var(--fg); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 9px; font-size: 12.5px;
  }
  .filter-bar input { flex: 1; min-width: 140px; }

  .file-list { max-height: 640px; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; }
  .file-row {
    display: grid; grid-template-columns: 1fr 78px 54px; gap: 8px; align-items: center;
    padding: 7px 9px; border-radius: 6px; cursor: pointer; border: 1px solid transparent;
  }
  .file-row:hover { background: var(--surface-2); }
  .file-row.selected { background: var(--surface-2); border-color: #58a6ff66; }
  .file-path { font-family: var(--mono); font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .file-sub { font-size: 11px; color: var(--muted); }
  .pill {
    display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; font-weight: 600;
    padding: 2px 7px; border-radius: 999px; background: #21262d; justify-content: center;
  }

  /* Token viewer */
  .token-viewer-card { min-height: 640px; display: flex; flex-direction: column; }
  .drivers { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 12px; }
  .driver-chip {
    font-family: var(--mono); font-size: 11.5px; padding: 2px 8px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--bg); display: inline-flex; align-items: center; gap: 6px;
  }
  .code-box {
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 14px 16px; font-family: var(--mono); font-size: 12.5px; line-height: 1.65;
    white-space: pre-wrap; word-break: break-word; overflow-x: auto; max-height: 540px; overflow-y: auto;
  }
  .tok { border-radius: 3px; cursor: default; transition: outline 0.08s; }
  .tok:hover { outline: 1px solid rgba(255,255,255,0.65); }

  /* Floating token tooltip */
  #tok-tip {
    position: fixed; pointer-events: none; z-index: 999; display: none;
    background: #161b22f2; border: 1px solid #484f58; border-radius: 8px;
    padding: 9px 12px; min-width: 210px; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    font-size: 12px;
  }
  #tok-tip .tt-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; gap: 10px; }
  #tok-tip .tt-tok { font-family: var(--mono); font-weight: 600; background: #0d1117; padding: 1px 6px; border-radius: 4px; }
  #tok-tip .tt-row { display: grid; grid-template-columns: 62px 1fr 42px; align-items: center; gap: 6px; margin: 3px 0; }
  #tok-tip .tt-bar-bg { height: 6px; background: #21262d; border-radius: 3px; overflow: hidden; }
  #tok-tip .tt-bar { height: 100%; }

  /* Scratchpad */
  .scratch-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 960px) { .scratch-grid { grid-template-columns: 1fr; } }
  textarea {
    width: 100%; min-height: 360px; background: var(--bg); color: var(--fg);
    border: 1px solid var(--border); border-radius: 8px; padding: 12px;
    font-family: var(--mono); font-size: 12.5px; resize: vertical;
  }

  /* Distinctive tokens table */
  .tok-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  .tok-table th, .tok-table td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  .tok-table th { color: var(--muted); font-weight: 500; font-size: 12px; }
  .tok-code { font-family: var(--mono); background: var(--bg); padding: 2px 6px; border-radius: 4px; border: 1px solid var(--border); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>AI Labs Detector</h1>
      <span class="repo-pill" id="repo-pill">__REPO_NAME__</span>
    </div>
    <div class="controls">
      <a class="btn" href="/card.svg" download="ai-labs.svg">Download SVG Card</a>
      <a class="btn" href="/card.svg?theme=light" download="ai-labs-light.svg">Light SVG</a>
    </div>
  </header>

  <div class="hero-grid">
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">AI Labs</h2>
        <div class="sub-tabs" id="scope-tabs">
          <button class="sub-tab active" data-scope="summary_all">All</button>
          <button class="sub-tab" data-scope="summary_code">Code</button>
          <button class="sub-tab" data-scope="summary_text">Docs</button>
          <button class="sub-tab" data-scope="summary_soft">Soft Prob</button>
        </div>
      </div>
      <div class="gh-bar" id="hero-bar"></div>
      <div class="gh-legend" id="hero-legend"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2 class="card-title">By Directory</h2>
        <span style="font-size:12px;color:var(--muted)" id="dir-hint">Click to filter files</span>
      </div>
      <div class="dir-list" id="dir-list"></div>
    </div>
  </div>

  <div class="nav-tabs">
    <button class="nav-tab active" data-tab="explorer">Repository Files &amp; Token Heatmap</button>
    <button class="nav-tab" data-tab="scratch">Inspect Any Text / Code</button>
    <button class="nav-tab" data-tab="tokens">Distinctive Tokens Across Labs</button>
  </div>

  <!-- TAB 1: REPO EXPLORER -->
  <div class="panel active" id="panel-explorer">
    <div class="explorer">
      <div class="card">
        <div class="filter-bar">
          <input id="file-search" placeholder="Filter file path..." />
          <select id="lab-filter">
            <option value="all">All labs</option>
            <option value="anthropic">Claude</option>
            <option value="google">Gemini</option>
            <option value="openai">GPT</option>
            <option value="other">Other</option>
          </select>
          <select id="mod-filter">
            <option value="all">Code + Docs</option>
            <option value="code">Code only</option>
            <option value="text">Docs only</option>
          </select>
        </div>
        <div class="file-list" id="file-list"></div>
      </div>

      <div class="card token-viewer-card">
        <div class="card-head">
          <h2 class="card-title" id="viewer-title" style="font-family:var(--mono);font-size:14px;">Select a file to inspect per-token probabilities</h2>
          <span id="viewer-meta" style="font-size:12px;color:var(--muted);"></span>
        </div>
        <div class="gh-bar" id="viewer-bar" style="margin:6px 0 10px;"></div>
        <div class="gh-legend" id="viewer-legend" style="grid-template-columns:repeat(4,1fr);margin-bottom:8px;"></div>
        <div class="drivers" id="viewer-drivers"></div>
        <div class="code-box" id="viewer-code" style="color:var(--muted);">Hover over any highlighted token to see exact P(Claude), P(Gemini), P(GPT), and P(Other).</div>
      </div>
    </div>
  </div>

  <!-- TAB 2: SCRATCHPAD -->
  <div class="panel" id="panel-scratch">
    <div class="scratch-grid">
      <div class="card">
        <div class="card-head">
          <h2 class="card-title">Paste Code or Text</h2>
          <div style="display:flex;gap:6px;">
            <select id="scratch-mod" style="background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:4px 8px;font-size:12px;">
              <option value="code">Code (TypeScript/JS/Rust/Py)</option>
              <option value="text">Text / Docs / Prose</option>
            </select>
            <button class="btn" id="scratch-run">Analyze Tokens</button>
          </div>
        </div>
        <textarea id="scratch-input" placeholder="Paste any source code, comment, PR review, or doc paragraph here..."></textarea>
      </div>
      <div class="card">
        <div class="card-head">
          <h2 class="card-title">Per-Token Attribution</h2>
          <span id="scratch-meta" style="font-size:12px;color:var(--muted);"></span>
        </div>
        <div class="gh-bar" id="scratch-bar"></div>
        <div class="gh-legend" id="scratch-legend" style="grid-template-columns:repeat(4,1fr);margin-bottom:8px;"></div>
        <div class="drivers" id="scratch-drivers"></div>
        <div class="code-box" id="scratch-output" style="min-height:240px;color:var(--muted);">Click "Analyze Tokens" to score every token.</div>
      </div>
    </div>
  </div>

  <!-- TAB 3: DISTINCTIVE TOKENS -->
  <div class="panel" id="panel-tokens">
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">Cross-Repo Lab-Distinctive BPE Tokens</h2>
        <div style="display:flex;gap:8px;align-items:center;">
          <div class="sub-tabs" id="dt-mod-tabs">
            <button class="sub-tab active" data-mod="text">Text / Prose</button>
            <button class="sub-tab" data-mod="code">Code</button>
          </div>
          <div class="sub-tabs" id="dt-lab-tabs">
            <button class="sub-tab active" data-lab="anthropic">Claude</button>
            <button class="sub-tab" data-lab="google">Gemini</button>
            <button class="sub-tab" data-lab="openai">GPT</button>
            <button class="sub-tab" data-lab="other" id="dt-other-btn">Other</button>
          </div>
        </div>
      </div>
      <p style="margin:0 0 12px;color:var(--muted);font-size:12.5px;">
        Filtered to tokens appearing across multiple independent repositories and sessions (eliminating single-project variable names). Rates shown in tokens per million (TPM).
      </p>
      <table class="tok-table">
        <thead>
          <tr>
            <th>Token</th>
            <th>P(Lab | Token)</th>
            <th>Repos</th>
            <th>Sessions/PRs</th>
            <th id="dt-tpm-head">TPM (Claude / Gemini / GPT)</th>
          </tr>
        </thead>
        <tbody id="dt-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<div id="tok-tip"></div>

<script>
const REPORT = __REPORT_JSON__;
const DISTINCTIVE = __DISTINCTIVE_JSON__;
const COLORS = { anthropic: "#D97757", google: "#4285F4", openai: "#10A37F", other: "#8B949E" };
const RGB = { anthropic: "217,119,87", google: "66,133,244", openai: "16,163,127", other: "139,148,158" };
const LABELS = { anthropic: "Claude", google: "Gemini", openai: "GPT", other: "Other" };
const LAB_ORDER = ["anthropic", "google", "openai", "other"];

let currentScope = "summary_all";
let selectedDir = null;
let selectedFile = null;

function renderBarAndLegend(barEl, legendEl, labsArr, showMeta = true) {
  const active = labsArr.filter(x => x.percent > 0);
  barEl.innerHTML = active.map(x =>
    `<div class="gh-bar-seg" style="width:${x.percent}%;background:${x.color}" title="${x.label}: ${x.percent}%"></div>`
  ).join("");
  legendEl.innerHTML = labsArr.map(x =>
    `<div class="gh-legend-item">
      <span class="dot" style="background:${x.color}"></span>
      <span class="lab-name">${x.label}</span>
      <span class="lab-pct">${x.percent.toFixed(1)}%</span>
      ${showMeta && x.files !== undefined ? `<span class="lab-meta">${x.files} files</span>` : ""}
    </div>`
  ).join("");
}

function probsToLabsArr(probs) {
  return LAB_ORDER.map(l => ({
    lab: l, label: LABELS[l], color: COLORS[l], percent: +(probs[l] * 100).toFixed(1)
  })).sort((a, b) => (a.lab === "other" ? 1 : b.lab === "other" ? -1 : b.percent - a.percent));
}

function renderHero() {
  const s = REPORT[currentScope];
  renderBarAndLegend(document.getElementById("hero-bar"), document.getElementById("hero-legend"), s.labs, true);
}

function renderDirs() {
  const el = document.getElementById("dir-list");
  el.innerHTML = REPORT.directories.map(d => {
    const segs = d.labs.filter(x => x.percent > 0).map(x =>
      `<div style="width:${x.percent}%;background:${x.color}"></div>`
    ).join("");
    const sel = selectedDir === d.dir ? " selected" : "";
    return `<div class="dir-row${sel}" data-dir="${escapeHtml(d.dir)}">
      <span class="dir-name">${escapeHtml(d.dir)}</span>
      <div class="mini-bar">${segs}</div>
      <span class="dir-files">${d.total_files}f</span>
    </div>`;
  }).join("");
  el.querySelectorAll(".dir-row").forEach(row => {
    row.onclick = () => {
      const d = row.dataset.dir;
      selectedDir = selectedDir === d ? null : d;
      renderDirs();
      renderFiles();
    };
  });
}

function renderFiles() {
  const q = document.getElementById("file-search").value.trim().toLowerCase();
  const lf = document.getElementById("lab-filter").value;
  const mf = document.getElementById("mod-filter").value;
  const filtered = REPORT.files.filter(f => {
    if (selectedDir && f.dir !== selectedDir) return false;
    if (lf !== "all" && f.assigned_lab !== lf) return false;
    if (mf !== "all" && f.modality !== mf) return false;
    if (q && !f.path.toLowerCase().includes(q)) return false;
    return true;
  });
  const el = document.getElementById("file-list");
  el.innerHTML = filtered.slice(0, 400).map(f => {
    const sel = selectedFile === f.path ? " selected" : "";
    const kb = (f.bytes / 1024).toFixed(1);
    return `<div class="file-row${sel}" data-path="${escapeHtml(f.path)}">
      <div style="min-width:0">
        <div class="file-path" title="${escapeHtml(f.path)}">${escapeHtml(f.path)}</div>
        <div class="file-sub">${f.language} · ${kb} KB · ${f.n_tokens} tok</div>
      </div>
      <span class="pill" style="color:${COLORS[f.assigned_lab]}">
        <span class="dot" style="width:7px;height:7px;background:${COLORS[f.assigned_lab]}"></span>
        ${LABELS[f.assigned_lab]}
      </span>
      <span style="text-align:right;font-size:12px;color:var(--muted)">${Math.round(f.confidence * 100)}%</span>
    </div>`;
  }).join("") || `<div style="padding:16px;color:var(--muted);text-align:center;">No files match filter.</div>`;

  el.querySelectorAll(".file-row").forEach(row => {
    row.onclick = () => loadFileTokens(row.dataset.path);
  });
}

function escapeHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderDrivers(el, drivers) {
  el.innerHTML = (drivers || []).slice(0, 10).map(d =>
    `<span class="driver-chip">
      <span class="dot" style="width:7px;height:7px;background:${COLORS[d.top_lab]}"></span>
      <span>${escapeHtml(JSON.stringify(d.token))}</span>
      <span style="color:var(--muted)">${LABELS[d.top_lab]} ${Math.round(d.probs[d.top_lab]*100)}%</span>
    </span>`
  ).join("");
}

const tip = document.getElementById("tok-tip");
function bindTokenTooltips(container, tokens) {
  container.onmousemove = (e) => {
    const sp = e.target.closest(".tok");
    if (!sp) { tip.style.display = "none"; return; }
    const idx = Number(sp.dataset.i);
    const t = tokens[idx];
    if (!t) return;
    if (t.zone === "syntax") {
      tip.innerHTML = `
        <div class="tt-head">
          <span class="tt-tok">${escapeHtml(JSON.stringify(t.token))}</span>
          <span style="color:var(--muted);font-size:11px;">syntax (excluded)</span>
        </div>
        <div style="color:var(--muted);font-size:11.5px;">Forced by language grammar or import line — not scored.</div>
      `;
    } else {
      tip.innerHTML = `
        <div class="tt-head">
          <span class="tt-tok">${escapeHtml(JSON.stringify(t.token))}</span>
          <span style="color:var(--muted);font-size:11px;">${t.zone}</span>
        </div>
        ${LAB_ORDER.map(l => {
          const pct = Math.round(t.probs[l] * 100);
          return `<div class="tt-row">
            <span style="color:${COLORS[l]};font-weight:600">${LABELS[l]}</span>
            <div class="tt-bar-bg"><div class="tt-bar" style="width:${pct}%;background:${COLORS[l]}"></div></div>
            <span style="text-align:right;color:var(--muted)">${pct}%</span>
          </div>`;
        }).join("")}
      `;
    }
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 240, e.clientX + 14) + "px";
    tip.style.top = Math.min(window.innerHeight - 150, e.clientY + 14) + "px";
  };
  container.onmouseleave = () => { tip.style.display = "none"; };
}

function renderTokenHeatmap(container, tokens) {
  container.style.color = "var(--fg)";
  container.innerHTML = tokens.map((t, i) => {
    let style = "";
    if (t.strength >= 0.06) {
      const alpha = Math.min(0.42, 0.08 + t.strength * 0.52).toFixed(2);
      style = `background:rgba(${RGB[t.top_lab]},${alpha});`;
    }
    return `<span class="tok" data-i="${i}" style="${style}">${escapeHtml(t.token)}</span>`;
  }).join("");
  bindTokenTooltips(container, tokens);
}

async function loadFileTokens(relPath) {
  selectedFile = relPath;
  renderFiles();
  document.getElementById("viewer-title").textContent = relPath;
  document.getElementById("viewer-code").textContent = "Scoring tokens...";
  const res = await fetch("/api/file?path=" + encodeURIComponent(relPath));
  const data = await res.json();
  document.getElementById("viewer-meta").textContent =
    `${data.language} · ${data.n_tokens} tokens (${data.n_comment_tokens} comment)`;
  renderBarAndLegend(document.getElementById("viewer-bar"), document.getElementById("viewer-legend"), probsToLabsArr(data.probs), false);
  renderDrivers(document.getElementById("viewer-drivers"), data.top_tokens);
  renderTokenHeatmap(document.getElementById("viewer-code"), data.tokens);
}

document.getElementById("scratch-run").onclick = async () => {
  const text = document.getElementById("scratch-input").value;
  if (!text.trim()) return;
  const modality = document.getElementById("scratch-mod").value;
  const res = await fetch("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, modality, language: modality === "code" ? "typescript" : "markdown" })
  });
  const data = await res.json();
  document.getElementById("scratch-meta").textContent = `${data.n_tokens} tokens`;
  renderBarAndLegend(document.getElementById("scratch-bar"), document.getElementById("scratch-legend"), probsToLabsArr(data.probs), false);
  renderDrivers(document.getElementById("scratch-drivers"), data.top_tokens);
  renderTokenHeatmap(document.getElementById("scratch-output"), data.tokens);
};

// Distinctive tokens table
let dtMod = "text", dtLab = "anthropic";
function renderDistinctiveTable() {
  const hasOther = Boolean(DISTINCTIVE[dtMod] && DISTINCTIVE[dtMod].other);
  const otherBtn = document.getElementById("dt-other-btn");
  otherBtn.style.display = hasOther ? "" : "none";
  document.getElementById("dt-tpm-head").textContent =
    hasOther ? "TPM (Claude / Gemini / GPT / Other)" : "TPM (Claude / Gemini / GPT)";
  if (!hasOther && dtLab === "other") dtLab = "anthropic";
  const items = (DISTINCTIVE[dtMod] && DISTINCTIVE[dtMod][dtLab]) || [];
  const tbody = document.getElementById("dt-tbody");
  tbody.innerHTML = items.map(it => {
    const tpm = it.tpm;
    const tpmStr = hasOther
      ? `${tpm.anthropic} / ${tpm.google} / ${tpm.openai} / ${tpm.other}`
      : `${tpm.anthropic} / ${tpm.google} / ${tpm.openai}`;
    return `<tr>
      <td><span class="tok-code">${escapeHtml(JSON.stringify(it.token))}</span> <span style="color:var(--muted);font-size:11px;margin-left:4px;">${it.zone || ""}</span></td>
      <td style="color:${COLORS[dtLab]};font-weight:600">${Math.round(it.p_lab_tpm * 100)}%</td>
      <td>${it.repos}</td>
      <td>${it.groups}</td>
      <td style="font-family:var(--mono);color:var(--muted)">${tpmStr}</td>
    </tr>`;
  }).join("");
}

// Wire tabs & filters
document.querySelectorAll("#scope-tabs .sub-tab").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll("#scope-tabs .sub-tab").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    currentScope = b.dataset.scope;
    renderHero();
  };
});
document.querySelectorAll(".nav-tab").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll(".nav-tab").forEach(x => x.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    document.getElementById("panel-" + b.dataset.tab).classList.add("active");
  };
});
document.querySelectorAll("#dt-mod-tabs .sub-tab").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll("#dt-mod-tabs .sub-tab").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    dtMod = b.dataset.mod;
    renderDistinctiveTable();
  };
});
document.querySelectorAll("#dt-lab-tabs .sub-tab").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll("#dt-lab-tabs .sub-tab").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    dtLab = b.dataset.lab;
    renderDistinctiveTable();
  };
});
document.getElementById("file-search").oninput = renderFiles;
document.getElementById("lab-filter").onchange = renderFiles;
document.getElementById("mod-filter").onchange = renderFiles;

renderHero();
renderDirs();
renderFiles();
renderDistinctiveTable();
if (REPORT.files.length > 0) loadFileTokens(REPORT.files[0].path);
</script>
</body>
</html>
"""


def serve_inspector(
    repo_root: Path,
    model: LabTokenModel,
    report: dict[str, Any],
    *,
    port: int = 8765,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> None:
    root = repo_root.resolve()
    dist_path = model_dir / "distinctive_tokens.json"
    distinctive = json.loads(dist_path.read_text(encoding="utf-8")) if dist_path.exists() else {}

    # Embed slim report JSON directly in initial page load
    page_html = (
        HTML_TEMPLATE.replace("__REPO_NAME__", report["repo_name"])
        .replace("__REPORT_JSON__", json.dumps(report, ensure_ascii=False))
        .replace("__DISTINCTIVE_JSON__", json.dumps(distinctive, ensure_ascii=False))
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", page_html)
                return

            if parsed.path == "/card.svg":
                theme = qs.get("theme", ["dark"])[0]
                svg = render_svg_card(
                    report["summary_all"],
                    title="AI Labs",
                    subtitle=f"{report['repo_name']} · {report['summary_all']['total_files']} files",
                    theme=theme,
                )
                self._send(HTTPStatus.OK, "image/svg+xml; charset=utf-8", svg.encode("utf-8"))
                return

            if parsed.path == "/api/file":
                rel = qs.get("path", [""])[0]
                target = (root / rel).resolve()
                if not str(target).startswith(str(root)) or not target.is_file():
                    self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
                    return
                modality, lang = detect_modality_and_lang(target)
                text = target.read_text(encoding="utf-8", errors="ignore")[:80_000]
                pred = model.predict(text, modality=modality or "text", language=lang or "", include_tokens=True, max_tokens=6000)
                payload = {
                    "path": rel,
                    "modality": modality or "text",
                    "language": lang or "text",
                    "probs": pred.probs,
                    "predicted_lab": pred.predicted_lab,
                    "confidence": pred.confidence,
                    "n_tokens": pred.n_tokens,
                    "n_comment_tokens": pred.n_comment_tokens,
                    "top_tokens": pred.top_tokens,
                    "tokens": [
                        {
                            "token": t.token,
                            "zone": t.zone,
                            "probs": t.probs,
                            "top_lab": t.top_lab,
                            "strength": t.strength,
                        }
                        for t in (pred.token_scores or [])
                    ],
                }
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))
                return

            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/score":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 200_000))
                body = json.loads(raw.decode("utf-8"))
                text = str(body.get("text") or "")[:80_000]
                modality = "code" if body.get("modality") == "code" else "text"
                lang = str(body.get("language") or "")
                pred = model.predict(text, modality=modality, language=lang, include_tokens=True, max_tokens=6000)
                payload = {
                    "probs": pred.probs,
                    "predicted_lab": pred.predicted_lab,
                    "confidence": pred.confidence,
                    "n_tokens": pred.n_tokens,
                    "top_tokens": pred.top_tokens,
                    "tokens": [
                        {
                            "token": t.token,
                            "zone": t.zone,
                            "probs": t.probs,
                            "top_lab": t.top_lab,
                            "strength": t.strength,
                        }
                        for t in (pred.token_scores or [])
                    ],
                }
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))
                return
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"\nServing AI Labs interactive inspector at http://127.0.0.1:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
