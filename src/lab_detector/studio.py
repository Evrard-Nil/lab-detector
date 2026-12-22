"""Interactive local web Visualization Studio for the 32M Causal Prefix Transformer."""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .neural import LAB_COLORS, NeuralLabModel, analyze_repository_neural

DEFAULT_PRESETS: list[dict[str, str]] = [
    {
        "id": "gemini-carbon-wrapped",
        "label": "Gemini 4 Carbon (wrapped)",
        "hint": "Unseen conversational prose — v2 bag-of-words scored 94% Claude",
        "text": (
            '4. Where the industry converged: "Capability-Aware, Schema-Agnostic"\n'
            "Because pure tool-blindness breaks multi-step agency, while dumping 100\n"
            "JSON schemas into the main model wastes context, modern agent harnesses\n"
            "usually settle on a middle ground that captures 90% of your idea:\n"
            "Natural-language delegation (Sub-agents as servants): The main interactive\n"
            'model gets a 3-line plain-English summary in its system prompt ("You have\n'
            "a background research/execution assistant that can query databases, search\n"
            "docs, and inspect logs; ask it in plain English when you need outside\n"
            'state"). The main model stays schema-agnostic–it never formats JSON\n'
            "payloads or sees 80 API specs. It simply emits a natural-language request,\n"
            "and a fast, cheap sub-agent holding the actual MCP schemas executes the\n"
            "messy 5-step tool loop and returns a clean answer"
        ),
    },
    {
        "id": "gemini-carbon-unwrapped",
        "label": "Gemini 4 Carbon (unwrapped)",
        "hint": "Same paragraph with hard line-wraps removed",
        "text": (
            '4. Where the industry converged: "Capability-Aware, Schema-Agnostic" '
            "Because pure tool-blindness breaks multi-step agency, while dumping 100 "
            "JSON schemas into the main model wastes context, modern agent harnesses "
            "usually settle on a middle ground that captures 90% of your idea: "
            "Natural-language delegation (Sub-agents as servants): The main interactive "
            'model gets a 3-line plain-English summary in its system prompt ("You have '
            "a background research/execution assistant that can query databases, search "
            "docs, and inspect logs; ask it in plain English when you need outside "
            'state"). The main model stays schema-agnostic–it never formats JSON '
            "payloads or sees 80 API specs. It simply emits a natural-language request, "
            "and a fast, cheap sub-agent holding the actual MCP schemas executes the "
            "messy 5-step tool loop and returns a clean answer"
        ),
    },
    {
        "id": "human-rust",
        "label": "Human Rust CLI Snippet",
        "hint": "Pre-LLM idiomatic Rust main loop",
        "text": (
            "use std::env;\n"
            "use std::fs::File;\n"
            "use std::io::{self, BufRead, BufReader};\n"
            "use std::process;\n\n"
            "// TODO: support case-insensitive matching and line numbers\n"
            "fn grep_reader<R: BufRead>(needle: &str, rdr: R) -> io::Result<usize> {\n"
            "    let mut hits = 0;\n"
            "    for line in rdr.lines() {\n"
            "        let line = line?;\n"
            "        if line.contains(needle) {\n"
            "            println!(\"{}\", line);\n"
            "            hits += 1;\n"
            "        }\n"
            "    }\n"
            "    Ok(hits)\n"
            "}\n\n"
            "fn main() {\n"
            "    let args: Vec<String> = env::args().collect();\n"
            "    if args.len() < 3 {\n"
            "        eprintln!(\"usage: {} PATTERN FILE\", args[0]);\n"
            "        process::exit(2);\n"
            "    }\n"
            "    let f = File::open(&args[2]).unwrap_or_else(|e| {\n"
            "        eprintln!(\"cannot open {}: {}\", args[2], e);\n"
            "        process::exit(1);\n"
            "    });\n"
            "    let _ = grep_reader(&args[1], BufReader::new(f));\n"
            "}\n"
        ),
    },
    {
        "id": "claude-style-prose",
        "label": "Conversational Architecture Note",
        "hint": "Test how edits to em-dashes & phrasing move the causal curve",
        "text": (
            "The real problem isn't the serializer — it's that every worker retries the\n"
            "entire batch when a single row fails validation. That creates a subtle retry\n"
            "storm: nothing is lost, yet latency spikes 10x under partial outages.\n\n"
            "Instead of rolling back the whole chunk, we should isolate bad rows into a\n"
            "dead-letter queue, commit the healthy ones, and let the caller inspect why\n"
            "individual items failed. That keeps the happy path fast and makes failures\n"
            "boring to debug."
        ),
    },
]


def _build_presets(repo_root: Path) -> list[dict[str, str]]:
    presets = list(DEFAULT_PRESETS)
    readme = repo_root / "README.md"
    if readme.exists():
        txt = readme.read_text(encoding="utf-8", errors="ignore").strip()[:3200]
        if len(txt) >= 150:
            presets.insert(2, {
                "id": "repo-readme",
                "label": f"{repo_root.name} README.md",
                "hint": f"Live file from {repo_root.name}",
                "text": txt,
            })
    return presets


def _render_studio_html(bootstrap: dict[str, Any]) -> str:
    boot_json = json.dumps(bootstrap, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>lab-detector · Neural Causal Studio (Ettin-32M)</title>
<style>
  :root {{
    --bg: #0b0f14;
    --panel: #131922;
    --panel2: #18202c;
    --border: #263142;
    --text: #e6edf3;
    --muted: #8b949e;
    --claude: #d97757;
    --gemini: #4285f4;
    --gpt: #10a37f;
    --other_ai: #a855f7;
    --human: #8b949e;
    --gold: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: radial-gradient(1200px 600px at 15% -10%, rgba(66,133,244,0.10), transparent 60%),
                radial-gradient(1000px 500px at 85% -10%, rgba(217,119,87,0.08), transparent 60%),
                var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }}
  header {{
    position: sticky; top: 0; z-index: 20;
    background: rgba(11, 15, 20, 0.88);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  }}
  .brand {{ display: flex; align-items: center; gap: 12px; }}
  .brand h1 {{ margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }}
  .pill {{
    font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--panel); color: var(--muted);
    white-space: nowrap;
  }}
  .pill.accent {{ border-color: rgba(66,133,244,0.45); color: #93c5fd; background: rgba(66,133,244,0.12); }}
  nav.tabs {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .tab-btn {{
    background: transparent; border: 1px solid transparent; color: var(--muted);
    padding: 7px 13px; border-radius: 8px; font-size: 13px; font-weight: 600; cursor: pointer;
    transition: all 0.14s ease;
  }}
  .tab-btn:hover {{ color: var(--text); background: rgba(255,255,255,0.04); }}
  .tab-btn.active {{
    color: var(--text); background: var(--panel2); border-color: var(--border);
    box-shadow: 0 1px 6px rgba(0,0,0,0.25);
  }}
  main {{ max-width: 1440px; margin: 0 auto; padding: 20px 24px 48px; }}
  .view {{ display: none; }}
  .view.active {{ display: block; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; margin-bottom: 16px;
  }}
  .card-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    margin-bottom: 12px; flex-wrap: wrap;
  }}
  .card-title {{ font-size: 14px; font-weight: 700; margin: 0; }}
  .sub {{ font-size: 12px; color: var(--muted); }}
  .grid-2 {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; align-items: start; }}
  .grid-eq {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
  @media (max-width: 1024px) {{ .grid-2, .grid-eq {{ grid-template-columns: 1fr; }} }}

  /* Buttons & controls */
  .btn {{
    background: var(--panel2); border: 1px solid var(--border); color: var(--text);
    padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: all 0.12s ease; display: inline-flex; align-items: center; gap: 6px;
  }}
  .btn:hover {{ border-color: #4b5d78; background: #1e2838; }}
  .btn.primary {{ background: #2563eb; border-color: #3b82f6; color: #fff; }}
  .btn.primary:hover {{ background: #1d4ed8; }}
  .btn.active {{ background: rgba(66,133,244,0.18); border-color: #4285f4; color: #bfdbfe; }}
  .btn.gold {{ background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.5); color: #fcd34d; }}
  .row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}

  /* Stacked GitHub-style bar */
  .gh-bar {{
    height: 12px; width: 100%; border-radius: 999px; overflow: hidden;
    display: flex; background: #0d1117; border: 1px solid var(--border); gap: 1.5px;
  }}
  .gh-seg {{ height: 100%; transition: width 0.2s ease; }}
  .legend {{ display: flex; gap: 16px; flex-wrap: wrap; margin-top: 10px; align-items: center; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 6px; font-size: 13px; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .pct {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
  .delta-badge {{
    font-size: 11px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
    font-variant-numeric: tabular-nums;
  }}
  .delta-pos {{ background: rgba(16,163,127,0.18); color: #6ee7b7; }}
  .delta-neg {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}

  /* Textarea & heatmap */
  textarea#input-text {{
    width: 100%; min-height: 148px; resize: vertical;
    background: #0b0f14; color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px; line-height: 1.55; outline: none;
  }}
  textarea#input-text:focus {{ border-color: #4285f4; }}

  .token-box {{
    background: #0b0f14; border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; line-height: 1.75; white-space: pre-wrap; word-break: break-word;
    max-height: 360px; overflow-y: auto; position: relative;
  }}
  .tok {{
    border-radius: 3px; cursor: pointer; transition: outline 0.08s ease;
    padding: 1px 0;
  }}
  .tok:hover {{ outline: 1px solid rgba(255,255,255,0.55); }}
  .tok.cursor {{ outline: 2px solid var(--gold); background-clip: padding-box; }}
  .tok.future {{ opacity: 0.28; }}

  .jump-chips {{ display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }}
  .chip {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px;
    padding: 3px 8px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--panel2); cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
  }}
  .chip:hover {{ border-color: #64748b; }}

  /* Family bars */
  .fam-row {{
    display: grid; grid-template-columns: 188px 1fr 48px; align-items: center; gap: 10px;
    margin-bottom: 6px; font-size: 12px;
  }}
  .fam-name {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .fam-track {{ height: 8px; background: #0b0f14; border-radius: 999px; overflow: hidden; border: 1px solid rgba(255,255,255,0.06); }}
  .fam-fill {{ height: 100%; border-radius: 999px; transition: width 0.16s ease; }}
  .fam-pct {{ text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }}

  /* Scrub slider */
  .scrub-wrap {{ display: flex; align-items: center; gap: 12px; margin-top: 8px; }}
  input[type=range] {{ flex: 1; accent-color: var(--gold); cursor: pointer; }}

  /* Tooltip */
  #tok-tip {{
    position: fixed; pointer-events: none; z-index: 100; display: none;
    background: rgba(13, 17, 23, 0.96); border: 1px solid #3b4b63; border-radius: 9px;
    padding: 9px 12px; font-size: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    min-width: 210px;
  }}

  /* Matrix table */
  .matrix-wrap {{ overflow-x: auto; }}
  table.sim-mat {{ border-collapse: collapse; font-family: ui-monospace, Menlo, monospace; font-size: 10px; }}
  table.sim-mat th {{ font-weight: 600; color: var(--muted); padding: 2px 4px; white-space: nowrap; }}
  table.sim-mat th.col-h {{
    writing-mode: vertical-rl; transform: rotate(180deg); text-align: left; height: 156px; padding-bottom: 6px;
  }}
  table.sim-mat td {{
    width: 20px; height: 20px; border: 1px solid rgba(11,15,20,0.6); cursor: pointer;
    transition: transform 0.08s ease;
  }}
  table.sim-mat td:hover {{ outline: 2px solid #fff; z-index: 2; position: relative; }}

  /* Discovery lists */
  .disc-item {{
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 6px 8px; border-radius: 7px; font-size: 12px; cursor: pointer;
  }}
  .disc-item:hover {{ background: rgba(255,255,255,0.04); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}

  /* Repo files table */
  table.files {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  table.files th {{ text-align: left; color: var(--muted); font-weight: 600; padding: 8px; border-bottom: 1px solid var(--border); }}
  table.files td {{ padding: 7px 8px; border-bottom: 1px solid rgba(38,49,66,0.5); }}
  table.files tr:hover td {{ background: rgba(66,133,244,0.08); cursor: pointer; }}
  input.path-inp {{
    background: #0b0f14; border: 1px solid var(--border); color: var(--text);
    border-radius: 8px; padding: 7px 11px; font-size: 12.5px; font-family: ui-monospace, Menlo, monospace;
    min-width: 340px; flex: 1;
  }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>lab-detector · Neural Causal Studio</h1>
    <span class="pill accent" id="hdr-model">Ettin-32M ONNX</span>
    <span class="pill" id="hdr-stats">Loading…</span>
  </div>
  <nav class="tabs">
    <button class="tab-btn active" data-tab="reader">1. Live Causal Reader</button>
    <button class="tab-btn" data-tab="constellation">2. Style Constellation</button>
    <button class="tab-btn" data-tab="matrix">3. Style DNA Matrix</button>
    <button class="tab-btn" data-tab="repo">4. Repo Scanner</button>
  </nav>
</header>

<main>
  <!-- ==================== TAB 1: LIVE CAUSAL READER ==================== -->
  <section id="view-reader" class="view active">
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Watch the 32M Causal Transformer Read Token-by-Token</h2>
          <div class="sub">Strictly causal prefixes: every token shows its exact belief jump Δ log-odds — forced syntax cancels out automatically.</div>
        </div>
        <div class="row" id="preset-bar"></div>
      </div>
      <textarea id="input-text" spellcheck="false"></textarea>
      <div class="row" style="margin-top:10px; justify-content:space-between;">
        <div class="row">
          <button class="btn primary" id="btn-analyze">Analyze (⌘↵)</button>
          <button class="btn" id="btn-unwrap">Unwrap Lines</button>
          <button class="btn" id="btn-play">▶ Replay Reading</button>
          <select id="play-speed" class="btn" style="padding:5px 8px;">
            <option value="55">1× speed</option>
            <option value="22" selected>2.5× speed</option>
            <option value="8">6× speed</option>
          </select>
          <button class="btn" id="btn-baseline">Pin Baseline (Edit Diff)</button>
          <button class="btn" id="btn-clear-base" style="display:none;">Clear Baseline</button>
        </div>
        <div class="sub mono" id="run-meta">Ready</div>
      </div>
    </div>

    <!-- Prediction bar + Family breakdown -->
    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title" id="pred-headline">Lab Posterior at Cursor</h3>
            <div class="sub" id="pred-sub">Marginalized across all model-family prototypes</div>
          </div>
          <div class="row">
            <button class="btn active" id="mode-lines">Line Curve</button>
            <button class="btn" id="mode-stream">Belief River</button>
          </div>
        </div>
        <div class="gh-bar" id="main-bar"></div>
        <div class="legend" id="main-legend"></div>
        <div style="margin-top:14px;">
          <svg id="belief-svg" viewBox="0 0 820 220" style="width:100%; height:220px; display:block; background:#0b0f14; border:1px solid var(--border); border-radius:10px;"></svg>
          <div class="scrub-wrap">
            <span class="sub mono" style="min-width:95px;" id="scrub-label">Token 0 / 0</span>
            <input type="range" id="scrub-slider" min="0" max="0" value="0" />
            <span class="sub mono" id="scrub-tok" style="min-width:110px; text-align:right; color:#fcd34d;">—</span>
          </div>
        </div>
      </div>

      <div>
        <div class="card">
          <div class="card-head">
            <h3 class="card-title">Top Model Families at Cursor</h3>
            <span class="sub" id="fam-cursor-tag">Final token</span>
          </div>
          <div id="fam-bars"></div>
        </div>
        <div class="card">
          <div class="card-head">
            <h3 class="card-title">Live Reading Trajectory on Model Map</h3>
            <span class="sub">Start ○ → Cursor ★</span>
          </div>
          <svg id="mini-map-svg" viewBox="0 0 420 230" style="width:100%; height:230px; display:block; background:#0b0f14; border:1px solid var(--border); border-radius:10px;"></svg>
        </div>
      </div>
    </div>

    <!-- Token shockwave heatmap -->
    <div class="card">
      <div class="card-head">
        <div>
          <h3 class="card-title">Causal Token Belief-Jump Heatmap</h3>
          <div class="sub">Hover any token for exact prefix probabilities; click any token (or top-jump chip) to lock the reading cursor there.</div>
        </div>
        <div class="sub">Highlight = strong causal Δ log-odds · Plain text = neutral / predictable syntax</div>
      </div>
      <div class="jump-chips" id="jump-chips"></div>
      <div class="token-box" id="token-box"></div>
    </div>
  </section>

  <!-- ==================== TAB 2: STYLE CONSTELLATION ==================== -->
  <section id="view-constellation" class="view">
    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div>
            <h2 class="card-title">26+ Model-Family Style Constellation (2D PCA of 384-dim Head Weights)</h2>
            <div class="sub">Click any model node to inspect its closest style twins & opposites; notice how era and lab clusters emerge automatically.</div>
          </div>
          <div class="row">
            <button class="btn active" id="toggle-traj">Overlay Current Text Trail</button>
            <button class="btn" id="toggle-knn">Show Nearest Links</button>
          </div>
        </div>
        <div class="row" id="const-lab-filters" style="margin-bottom:10px;"></div>
        <svg id="constellation-svg" viewBox="0 0 880 540" style="width:100%; height:540px; display:block; background:#0b0f14; border:1px solid var(--border); border-radius:10px;"></svg>
      </div>
      <div class="card">
        <div class="card-head">
          <h3 class="card-title" id="node-title">Click a model node</h3>
          <span class="pill" id="node-lab-pill">—</span>
        </div>
        <div id="node-metrics" class="sub" style="margin-bottom:14px;"></div>
        <h4 style="margin:10px 0 6px; font-size:12.5px; color:#6ee7b7;">Closest Style Twins (Cosine Similarity)</h4>
        <div id="node-twins"></div>
        <h4 style="margin:16px 0 6px; font-size:12.5px; color:#fca5a5;">Most Distant / Opposite Styles</h4>
        <div id="node-opposites"></div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 3: STYLE DNA MATRIX ==================== -->
  <section id="view-matrix" class="view">
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Pairwise Model Style DNA Matrix (384-dim Cosine Similarity)</h2>
          <div class="sub">Grouped by lab. Hover any cell to inspect exact cosine similarity between two model families.</div>
        </div>
        <div class="pill mono" id="mat-hover-readout">Hover a cell…</div>
      </div>
      <div class="matrix-wrap" id="matrix-container"></div>
    </div>
    <div class="grid-eq">
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Closest Same-Lab Siblings</h3>
        <div id="disc-same"></div>
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Closest Cross-Lab Twins</h3>
        <div id="disc-cross"></div>
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Most Human-Like AI Prose</h3>
        <div id="disc-human-top"></div>
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:8px;">Least Human-Like AI Prose</h3>
        <div id="disc-human-bot"></div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 4: REPO SCANNER ==================== -->
  <section id="view-repo" class="view">
    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Neural Repository Scanner (5-Lab + Model-Family Breakdown)</h2>
          <div class="sub">Scan any local repository on CPU with the 32M transformer. Click any file to replay it in the Live Causal Reader.</div>
        </div>
      </div>
      <div class="row">
        <input class="path-inp" id="repo-path-inp" type="text" />
        <button class="btn primary" id="btn-scan-repo">Scan Repo (up to 150 files)</button>
        <span class="sub mono" id="repo-status"></span>
      </div>
    </div>
    <div id="repo-results" style="display:none;">
      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <h3 class="card-title" id="repo-title">AI Labs</h3>
            <span class="sub mono" id="repo-meta"></span>
          </div>
          <div class="gh-bar" id="repo-bar"></div>
          <div class="legend" id="repo-legend"></div>
          <div style="margin-top:16px;" id="repo-dirs"></div>
        </div>
        <div class="card">
          <h3 class="card-title" style="margin-bottom:10px;">Top Detected Model Families Across Repo</h3>
          <div id="repo-fams"></div>
        </div>
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Files (click any file to inspect token-by-token)</h3>
        <div style="overflow-x:auto;">
          <table class="files">
            <thead>
              <tr><th>File</th><th>Pred Lab</th><th>Top Family</th><th>Distribution</th><th>Size</th></tr>
            </thead>
            <tbody id="repo-files-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>
</main>

<div id="tok-tip"></div>

<script>
const BOOT = {boot_json};
const LABS = BOOT.labs;
const LAB_LABELS = BOOT.lab_labels;
const COLORS = BOOT.lab_colors;
const RGB = {{
  claude: "217,119,87",
  gemini: "66,133,244",
  gpt: "16,163,127",
  other_ai: "168,85,247",
  human: "139,148,158",
}};

let currentData = null;
let baselineProbs = null;
let cursorIdx = 0;
let chartMode = "lines"; // "lines" | "stream"
let playTimer = null;
let selectedNodeIdx = Math.max(0, BOOT.prototypes.families.indexOf("gemini-4-carbon"));
let showTraj = true;
let showKnn = false;
let activeConstLabs = new Set(LABS);

// Header stats
const tm = BOOT.meta.test_metrics || {{}};
document.getElementById("hdr-model").textContent = `${{BOOT.meta.backbone_id.split("/").pop()}} · ${{BOOT.prototypes.families.length}} families · ${{BOOT.model_size_mb.toFixed(0)}} MB ONNX`;
document.getElementById("hdr-stats").textContent = tm.lab_acc
  ? `Held-out 5-Lab: ${{(tm.lab_acc*100).toFixed(1)}}% (F1 ${{tm.lab_macro_f1.toFixed(3)}}) · Prose ${{(tm.by_modality?.prose?.acc*100||0).toFixed(1)}}%`
  : "Neural Causal ONNX";

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("view-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "constellation") renderConstellation();
    if (btn.dataset.tab === "matrix") renderMatrix();
  }});
}});

// Presets
const presetBar = document.getElementById("preset-bar");
BOOT.presets.forEach((p, idx) => {{
  const b = document.createElement("button");
  b.className = "btn" + (idx === 0 ? " active" : "");
  b.textContent = p.label;
  b.title = p.hint;
  b.onclick = () => {{
    presetBar.querySelectorAll(".btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    document.getElementById("input-text").value = p.text;
    analyzeCurrent();
  }};
  presetBar.appendChild(b);
}});
document.getElementById("input-text").value = BOOT.presets[0].text;
document.getElementById("repo-path-inp").value = BOOT.default_repo;

// Keyboard shortcut Cmd/Ctrl + Enter
document.getElementById("input-text").addEventListener("keydown", e => {{
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {{
    e.preventDefault();
    analyzeCurrent();
  }}
}});

document.getElementById("btn-analyze").onclick = analyzeCurrent;
document.getElementById("btn-unwrap").onclick = () => {{
  const ta = document.getElementById("input-text");
  ta.value = ta.value.replace(/(?<!\\n)\\n(?!\\n)/g, " ");
  analyzeCurrent();
}};
document.getElementById("btn-baseline").onclick = () => {{
  if (!currentData) return;
  baselineProbs = {{ ...currentData.final_lab_probs }};
  document.getElementById("btn-baseline").classList.add("gold");
  document.getElementById("btn-clear-base").style.display = "";
  renderCursorState();
}};
document.getElementById("btn-clear-base").onclick = () => {{
  baselineProbs = null;
  document.getElementById("btn-baseline").classList.remove("gold");
  document.getElementById("btn-clear-base").style.display = "none";
  renderCursorState();
}};
document.getElementById("mode-lines").onclick = () => {{
  chartMode = "lines";
  document.getElementById("mode-lines").classList.add("active");
  document.getElementById("mode-stream").classList.remove("active");
  renderBeliefChart();
}};
document.getElementById("mode-stream").onclick = () => {{
  chartMode = "stream";
  document.getElementById("mode-stream").classList.add("active");
  document.getElementById("mode-lines").classList.remove("active");
  renderBeliefChart();
}};

// Playback
const btnPlay = document.getElementById("btn-play");
function stopPlayback() {{
  if (playTimer) {{ clearInterval(playTimer); playTimer = null; }}
  btnPlay.textContent = "▶ Replay Reading";
  btnPlay.classList.remove("gold");
}}
btnPlay.onclick = () => {{
  if (!currentData || !currentData.tokens.length) return;
  if (playTimer) {{ stopPlayback(); return; }}
  if (cursorIdx >= currentData.tokens.length - 1) cursorIdx = 0;
  btnPlay.textContent = "⏸ Pause";
  btnPlay.classList.add("gold");
  const delay = parseInt(document.getElementById("play-speed").value, 10);
  playTimer = setInterval(() => {{
    if (!currentData || cursorIdx >= currentData.tokens.length - 1) {{
      stopPlayback();
      return;
    }}
    cursorIdx += 1;
    renderCursorState();
  }}, delay);
}};

document.getElementById("scrub-slider").addEventListener("input", e => {{
  stopPlayback();
  cursorIdx = parseInt(e.target.value, 10);
  renderCursorState();
}});

async function analyzeCurrent() {{
  stopPlayback();
  const text = document.getElementById("input-text").value;
  document.getElementById("run-meta").textContent = "Running Ettin-32M ONNX…";
  const resp = await fetch("/api/analyze", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ text }}),
  }});
  const data = await resp.json();
  currentData = data;
  cursorIdx = Math.max(0, (data.tokens?.length || 1) - 1);
  const slider = document.getElementById("scrub-slider");
  slider.max = Math.max(0, (data.tokens?.length || 1) - 1);
  slider.value = cursorIdx;
  document.getElementById("run-meta").textContent = `${{data.n_tokens}} tokens · ${{data.latency_ms.toFixed(1)}} ms CPU${{data.truncated ? " (truncated at 1024)" : ""}}`;
  renderTokenHeatmap();
  renderJumpChips();
  renderCursorState();
  renderConstellation();
}}

function renderStackedBar(barEl, legEl, probsMap, baseMap) {{
  const sorted = LABS.map(l => ({{ lab: l, p: (probsMap[l] || 0) * 100 }})).sort((a, b) => b.p - a.p);
  barEl.innerHTML = sorted.filter(x => x.p >= 0.4).map(x =>
    `<div class="gh-seg" style="width:${{x.p.toFixed(2)}}%; background:${{COLORS[x.lab]}};" title="${{LAB_LABELS[x.lab]}} ${{x.p.toFixed(1)}}%"></div>`
  ).join("");
  legEl.innerHTML = sorted.map(x => {{
    let diffHtml = "";
    if (baseMap) {{
      const d = x.p - (baseMap[x.lab] || 0) * 100;
      if (Math.abs(d) >= 0.2) {{
        const cls = d > 0 ? "delta-pos" : "delta-neg";
        diffHtml = `<span class="delta-badge ${{cls}}">${{d > 0 ? "+" : ""}}${{d.toFixed(1)}}%</span>`;
      }}
    }}
    return `<span class="leg-item"><span class="dot" style="background:${{COLORS[x.lab]}}"></span><span>${{LAB_LABELS[x.lab]}}</span> <span class="pct">${{x.p.toFixed(1)}}%</span> ${{diffHtml}}</span>`;
  }}).join("");
}}

function renderCursorState() {{
  if (!currentData || !currentData.tokens || !currentData.tokens.length) return;
  const toks = currentData.tokens;
  const t = toks[Math.min(cursorIdx, toks.length - 1)];
  const isEnd = cursorIdx === toks.length - 1;

  const probsMap = {{}};
  LABS.forEach((l, i) => probsMap[l] = t.p[i]);
  renderStackedBar(
    document.getElementById("main-bar"),
    document.getElementById("main-legend"),
    probsMap,
    isEnd ? baselineProbs : null
  );

  const topLab = LABS[t.p.indexOf(Math.max(...t.p))];
  document.getElementById("pred-headline").innerHTML =
    `Posterior at token ${{cursorIdx + 1}}/${{toks.length}}: <span style="color:${{COLORS[topLab]}}">${{LAB_LABELS[topLab]}} ${{(Math.max(...t.p)*100).toFixed(1)}}%</span>`;
  document.getElementById("scrub-slider").value = cursorIdx;
  document.getElementById("scrub-label").textContent = `Token ${{cursorIdx + 1}} / ${{toks.length}}`;
  document.getElementById("scrub-tok").textContent = JSON.stringify(t.tok);

  // Family bars (full top 6 at end, top 3 at intermediate prefix)
  const fams = isEnd
    ? currentData.top_families.slice(0, 6).map(x => [x.family, x.prob])
    : t.top_fams;
  document.getElementById("fam-cursor-tag").textContent = isEnd ? "Final token" : `Prefix 1..${{cursorIdx + 1}}`;
  document.getElementById("fam-bars").innerHTML = fams.map(([fam, p]) => {{
    const lab = BOOT.meta.fam_to_lab[fam] || "other_ai";
    return `<div class="fam-row">
      <div class="fam-name" title="${{fam}}"><span class="dot" style="background:${{COLORS[lab]}};margin-right:6px;"></span>${{fam}}</div>
      <div class="fam-track"><div class="fam-fill" style="width:${{Math.max(1, p*100).toFixed(1)}}%; background:${{COLORS[lab]}};"></div></div>
      <div class="fam-pct">${{(p*100).toFixed(1)}}%</div>
    </div>`;
  }}).join("");

  // Highlight active cursor & dim future tokens during replay/scrub
  const box = document.getElementById("token-box");
  const spans = box.querySelectorAll(".tok");
  spans.forEach((el, i) => {{
    el.classList.toggle("cursor", i === cursorIdx);
    el.classList.toggle("future", !isEnd && i > cursorIdx);
  }});

  renderBeliefChart();
  renderMiniMap();
}}

function renderBeliefChart() {{
  const svg = document.getElementById("belief-svg");
  if (!currentData || !currentData.tokens.length) {{ svg.innerHTML = ""; return; }}
  const toks = currentData.tokens;
  const N = toks.length;
  const W = 820, H = 220, padL = 38, padR = 14, padT = 14, padB = 26;
  const pw = W - padL - padR, ph = H - padT - padB;
  const xOf = i => padL + (N > 1 ? (i / (N - 1)) * pw : pw / 2);
  const yOf = p => padT + (1 - p) * ph;

  let out = "";
  // Grid lines
  for (const pct of [0, 25, 50, 75, 100]) {{
    const y = yOf(pct / 100);
    out += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#1f2937" stroke-width="1" />`;
    out += `<text x="${{padL-6}}" y="${{y+3}}" fill="#6b7280" font-size="10" text-anchor="end">${{pct}}%</text>`;
  }}

  if (chartMode === "stream") {{
    // Stacked streamgraph
    const cumBottom = new Array(N).fill(0);
    LABS.forEach((lab, li) => {{
      const topPts = [], botPts = [];
      for (let i = 0; i < N; i++) {{
        const b = cumBottom[i];
        const top = Math.min(1, b + toks[i].p[li]);
        topPts.push(`${{xOf(i).toFixed(1)}},${{yOf(top).toFixed(1)}}`);
        botPts.push(`${{xOf(i).toFixed(1)}},${{yOf(b).toFixed(1)}}`);
        cumBottom[i] = top;
      }}
      const poly = topPts.concat(botPts.reverse()).join(" ");
      out += `<polygon points="${{poly}}" fill="${{COLORS[lab]}}" fill-opacity="0.72" />`;
    }});
  }} else {{
    LABS.forEach((lab, li) => {{
      const pts = toks.map((t, i) => `${{xOf(i).toFixed(1)}},${{yOf(t.p[li]).toFixed(1)}}`).join(" ");
      out += `<polyline fill="none" stroke="${{COLORS[lab]}}" stroke-width="2.2" points="${{pts}}" />`;
    }});
  }}

  // Cursor scanner line
  const cx = xOf(cursorIdx);
  out += `<line x1="${{cx}}" y1="${{padT}}" x2="${{cx}}" y2="${{H-padB}}" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="4 3" />`;
  if (chartMode === "lines") {{
    LABS.forEach((lab, li) => {{
      const cy = yOf(toks[cursorIdx].p[li]);
      out += `<circle cx="${{cx}}" cy="${{cy}}" r="4" fill="${{COLORS[lab]}}" stroke="#0b0f14" stroke-width="1.5" />`;
    }});
  }}
  // X-axis ticks
  const ticks = [0, Math.floor(N*0.25), Math.floor(N*0.5), Math.floor(N*0.75), N-1];
  for (const ti of [...new Set(ticks)]) {{
    out += `<text x="${{xOf(ti)}}" y="${{H-7}}" fill="#6b7280" font-size="10" text-anchor="middle">t=${{ti+1}}</text>`;
  }}
  // Transparent scrub hit area
  out += `<rect id="belief-hit" x="${{padL}}" y="${{padT}}" width="${{pw}}" height="${{ph}}" fill="transparent" style="cursor:crosshair;" />`;
  svg.innerHTML = out;

  const hit = document.getElementById("belief-hit");
  const pickFromEvt = evt => {{
    const rect = svg.getBoundingClientRect();
    const sx = (evt.clientX - rect.left) / rect.width * W;
    const frac = Math.max(0, Math.min(1, (sx - padL) / pw));
    cursorIdx = Math.round(frac * (N - 1));
    renderCursorState();
  }};
  let dragging = false;
  hit.onmousedown = e => {{ stopPlayback(); dragging = true; pickFromEvt(e); }};
  hit.onmousemove = e => {{ if (dragging) pickFromEvt(e); }};
  window.addEventListener("mouseup", () => dragging = false);
  hit.onclick = e => {{ stopPlayback(); pickFromEvt(e); }};
}}

function renderTokenHeatmap() {{
  const box = document.getElementById("token-box");
  if (!currentData || !currentData.tokens.length) {{ box.innerHTML = ""; return; }}
  const esc = s => s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  box.innerHTML = currentData.tokens.map((t, i) => {{
    const alpha = t.jump_val >= 0.14 ? Math.min(0.62, t.jump_val * 0.72) : 0;
    const bg = alpha > 0 ? `background:rgba(${{RGB[t.jump_lab]}},${{alpha.toFixed(2)}});` : "";
    return `<span class="tok" data-i="${{i}}" style="${{bg}}">${{esc(t.tok)}}</span>`;
  }}).join("");

  const tip = document.getElementById("tok-tip");
  box.querySelectorAll(".tok").forEach(el => {{
    const i = parseInt(el.dataset.i, 10);
    el.onclick = () => {{ stopPlayback(); cursorIdx = i; renderCursorState(); }};
    el.onmouseenter = e => {{
      const t = currentData.tokens[i];
      const probsHtml = LABS.map((l, li) =>
        `<div style="display:flex;justify-content:space-between;gap:12px;"><span style="color:${{COLORS[l]}}">${{LAB_LABELS[l]}}</span><span class="mono">${{(t.p[li]*100).toFixed(1)}}% (${{t.d[li]>=0?"+":""}}${{t.d[li].toFixed(2)}})</span></div>`
      ).join("");
      tip.innerHTML = `<div class="mono" style="font-weight:700;margin-bottom:5px;color:#fcd34d;">t=${{i+1}} · ${{esc(JSON.stringify(t.tok))}}</div>`
        + probsHtml
        + `<div class="sub" style="margin-top:6px;border-top:1px solid #263142;padding-top:4px;">Top fam: <span class="mono" style="color:#e6edf3">${{t.top_fams[0]?.[0] || "—"}}</span></div>`;
      tip.style.display = "block";
    }};
    el.onmousemove = e => {{
      tip.style.left = Math.min(window.innerWidth - 245, e.clientX + 14) + "px";
      tip.style.top = Math.min(window.innerHeight - 170, e.clientY + 14) + "px";
    }};
    el.onmouseleave = () => {{ tip.style.display = "none"; }};
  }});
}}

function renderJumpChips() {{
  const el = document.getElementById("jump-chips");
  if (!currentData) {{ el.innerHTML = ""; return; }}
  el.innerHTML = (currentData.top_jumps || []).slice(0, 10).map(j =>
    `<span class="chip" data-pos="${{j.pos}}"><span class="dot" style="background:${{COLORS[j.lab]}}"></span>${{JSON.stringify(j.tok)}} <span style="color:${{COLORS[j.lab]}}">+$${{j.jump.toFixed(2)}}</span></span>`.replace("+$", "+")
  ).join("");
  el.querySelectorAll(".chip").forEach(c => {{
    c.onclick = () => {{
      stopPlayback();
      cursorIdx = parseInt(c.dataset.pos, 10);
      renderCursorState();
      const targetSpan = document.querySelector(`#token-box .tok[data-i="${{cursorIdx}}"]`);
      if (targetSpan) targetSpan.scrollIntoView({{ block: "nearest", behavior: "smooth" }});
    }};
  }});
}}

// Map helper shared by Mini Map & Full Constellation
function projectBounds(coords, W, H, pad) {{
  const xs = coords.map(c => c[0]), ys = coords.map(c => c[1]);
  const minX = Math.min(...xs) - 0.08, maxX = Math.max(...xs) + 0.08;
  const minY = Math.min(...ys) - 0.08, maxY = Math.max(...ys) + 0.08;
  return {{
    sx: x => pad + ((x - minX) / (maxX - minX || 1)) * (W - 2 * pad),
    sy: y => H - pad - ((y - minY) / (maxY - minY || 1)) * (H - 2 * pad),
  }};
}}

// Simple greedy label de-overlapper for dense 2D PCA clusters
function placeLabels(items, minDy = 13, minDx = 95) {{
  const placed = [];
  return items.map(it => {{
    let lx = it.x + (it.dx ?? 10);
    let ly = it.y + (it.dy ?? 4);
    for (let tries = 0; tries < 8; tries++) {{
      const hit = placed.find(p => Math.abs(p.x - lx) < minDx && Math.abs(p.y - ly) < minDy);
      if (!hit) break;
      ly += (tries % 2 === 0 ? 1 : -1) * Math.ceil((tries + 1) / 2) * minDy;
    }}
    placed.push({{ x: lx, y: ly }});
    return {{ ...it, lx, ly }};
  }});
}}

function renderMiniMap() {{
  const svg = document.getElementById("mini-map-svg");
  const P = BOOT.prototypes;
  const {{ sx, sy }} = projectBounds(P.pca_2d, 420, 230, 26);
  let out = "";
  const anchors = new Set(["gemini-4-carbon","gemini-4-neon","claude-5-opus","gpt-6-astra","human-prose","qwen","deepseek","claude-3.5"]);
  const labelItems = [];
  P.families.forEach((f, i) => {{
    const x = sx(P.pca_2d[i][0]), y = sy(P.pca_2d[i][1]);
    out += `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="4" fill="${{COLORS[P.labs[i]]}}" fill-opacity="0.65"><title>${{f}}</title></circle>`;
    if (anchors.has(f)) labelItems.push({{ f, x, y, dx: 6, dy: 3 }});
  }});
  placeLabels(labelItems, 11, 78).forEach(it => {{
    out += `<text x="${{it.lx.toFixed(1)}}" y="${{it.ly.toFixed(1)}}" fill="#8b949e" font-size="8.5" font-family="monospace">${{it.f}}</text>`;
  }});
  if (currentData && currentData.trajectory_2d && currentData.trajectory_2d.length) {{
    const traj = currentData.trajectory_2d.slice(0, cursorIdx + 1);
    const pts = traj.map(c => `${{sx(c[0]).toFixed(1)}},${{sy(c[1]).toFixed(1)}}`).join(" ");
    out += `<polyline fill="none" stroke="#f59e0b" stroke-width="2" stroke-opacity="0.85" points="${{pts}}" />`;
    const st = traj[0], cur = traj[traj.length - 1];
    out += `<circle cx="${{sx(st[0]).toFixed(1)}}" cy="${{sy(st[1]).toFixed(1)}}" r="4" fill="#0b0f14" stroke="#f59e0b" stroke-width="2" />`;
    out += `<circle cx="${{sx(cur[0]).toFixed(1)}}" cy="${{sy(cur[1]).toFixed(1)}}" r="6.5" fill="#f59e0b" stroke="#fff" stroke-width="2" />`;
  }}
  svg.innerHTML = out;
}}

// ==================== TAB 2: FULL CONSTELLATION ====================
const filterRow = document.getElementById("const-lab-filters");
LABS.forEach(l => {{
  const b = document.createElement("button");
  b.className = "btn active";
  b.innerHTML = `<span class="dot" style="background:${{COLORS[l]}}"></span>${{LAB_LABELS[l]}}`;
  b.onclick = () => {{
    if (activeConstLabs.has(l)) activeConstLabs.delete(l); else activeConstLabs.add(l);
    b.classList.toggle("active", activeConstLabs.has(l));
    renderConstellation();
  }};
  filterRow.appendChild(b);
}});
document.getElementById("toggle-traj").onclick = e => {{
  showTraj = !showTraj; e.target.classList.toggle("active", showTraj); renderConstellation();
}};
document.getElementById("toggle-knn").onclick = e => {{
  showKnn = !showKnn; e.target.classList.toggle("active", showKnn); renderConstellation();
}};

function renderConstellation() {{
  const svg = document.getElementById("constellation-svg");
  const P = BOOT.prototypes;
  const W = 880, H = 540;
  const {{ sx, sy }} = projectBounds(P.pca_2d, W, H, 54);
  const sim = P.cosine_sim;
  let out = "";

  // Subtle coordinate axes
  out += `<line x1="${{sx(0)}}" y1="24" x2="${{sx(0)}}" y2="${{H-24}}" stroke="#1f2937" stroke-dasharray="4 4" />`;
  out += `<line x1="24" y1="${{sy(0)}}" x2="${{W-24}}" y2="${{sy(0)}}" stroke="#1f2937" stroke-dasharray="4 4" />`;

  // Optional global top-2 nearest neighbor edges
  if (showKnn) {{
    P.families.forEach((f, i) => {{
      const nbrs = sim[i].map((v, j) => [v, j]).filter(x => x[1] !== i).sort((a, b) => b[0] - a[0]).slice(0, 2);
      nbrs.forEach(([v, j]) => {{
        if (v > 0.12) {{
          out += `<line x1="${{sx(P.pca_2d[i][0])}}" y1="${{sy(P.pca_2d[i][1])}}" x2="${{sx(P.pca_2d[j][0])}}" y2="${{sy(P.pca_2d[j][1])}}" stroke="#334155" stroke-width="${{Math.max(1, v*4)}}" stroke-opacity="0.55" />`;
        }}
      }});
    }});
  }}

  // Selected node similarity arcs
  const sel = selectedNodeIdx;
  if (sel >= 0 && sel < P.families.length) {{
    const row = sim[sel].map((v, j) => [v, j]).filter(x => x[1] !== sel).sort((a, b) => b[0] - a[0]);
    const x1 = sx(P.pca_2d[sel][0]), y1 = sy(P.pca_2d[sel][1]);
    row.slice(0, 4).forEach(([v, j]) => {{
      const x2 = sx(P.pca_2d[j][0]), y2 = sy(P.pca_2d[j][1]);
      out += `<line x1="${{x1}}" y1="${{y1}}" x2="${{x2}}" y2="${{y2}}" stroke="#38bdf8" stroke-width="${{Math.max(1.5, v*8)}}" stroke-opacity="0.7" />`;
    }});
    row.slice(-3).forEach(([v, j]) => {{
      const x2 = sx(P.pca_2d[j][0]), y2 = sy(P.pca_2d[j][1]);
      out += `<line x1="${{x1}}" y1="${{y1}}" x2="${{x2}}" y2="${{y2}}" stroke="#ef4444" stroke-width="1.3" stroke-dasharray="4 4" stroke-opacity="0.55" />`;
    }});
  }}

  // Overlay live reading trajectory from Tab 1
  if (showTraj && currentData && currentData.trajectory_2d && currentData.trajectory_2d.length) {{
    const traj = currentData.trajectory_2d;
    const pts = traj.map(c => `${{sx(c[0]).toFixed(1)}},${{sy(c[1]).toFixed(1)}}`).join(" ");
    out += `<polyline fill="none" stroke="#f59e0b" stroke-width="2.6" stroke-opacity="0.88" points="${{pts}}" />`;
    const st = traj[0], cur = traj[Math.min(cursorIdx, traj.length - 1)];
    out += `<circle cx="${{sx(st[0])}}" cy="${{sy(st[1])}}" r="5" fill="#0b0f14" stroke="#f59e0b" stroke-width="2.2" />`;
    out += `<circle cx="${{sx(cur[0])}}" cy="${{sy(cur[1])}}" r="8" fill="#f59e0b" stroke="#fff" stroke-width="2.2" />`;
    out += `<text x="${{sx(cur[0])+11}}" y="${{sy(cur[1])+4}}" fill="#fcd34d" font-size="11" font-weight="700">Your Text</text>`;
  }}

  // Model nodes with collision-free labels
  const nodeItems = P.families.map((f, i) => ({{
    f, i, lab: P.labs[i], x: sx(P.pca_2d[i][0]), y: sy(P.pca_2d[i][1]), dx: 11, dy: 4
  }}));
  placeLabels(nodeItems, 14, 115).forEach(it => {{
    const vis = activeConstLabs.has(it.lab);
    const isSel = it.i === sel;
    out += `<g class="cnode" data-i="${{it.i}}" style="cursor:pointer; opacity:${{vis ? 1 : 0.16}};">`;
    if (Math.abs(it.ly - (it.y + 4)) > 3) {{
      out += `<line x1="${{it.x.toFixed(1)}}" y1="${{it.y.toFixed(1)}}" x2="${{(it.lx-2).toFixed(1)}}" y2="${{(it.ly-3).toFixed(1)}}" stroke="#334155" stroke-width="0.8" />`;
    }}
    out += `<circle cx="${{it.x.toFixed(1)}}" cy="${{it.y.toFixed(1)}}" r="${{isSel ? 10 : 7}}" fill="${{COLORS[it.lab]}}" stroke="${{isSel ? "#ffffff" : "#0b0f14"}}" stroke-width="${{isSel ? 2.5 : 1.5}}" />`;
    out += `<text x="${{it.lx.toFixed(1)}}" y="${{it.ly.toFixed(1)}}" fill="${{isSel ? "#ffffff" : "#cbd5e1"}}" font-size="${{isSel ? 12 : 10.5}}" font-weight="${{isSel ? 700 : 500}}" font-family="ui-monospace, monospace">${{it.f}}</text>`;
    out += `</g>`;
  }});
  svg.innerHTML = out;
  svg.querySelectorAll(".cnode").forEach(g => {{
    g.onclick = () => {{ selectedNodeIdx = parseInt(g.dataset.i, 10); renderConstellation(); }};
  }});
  renderNodeInspector();
}}

function renderNodeInspector() {{
  const P = BOOT.prototypes;
  const i = selectedNodeIdx;
  if (i < 0 || i >= P.families.length) return;
  const fam = P.families[i], lab = P.labs[i];
  document.getElementById("node-title").textContent = fam;
  const pill = document.getElementById("node-lab-pill");
  pill.textContent = LAB_LABELS[lab];
  pill.style.borderColor = COLORS[lab];
  pill.style.color = COLORS[lab];

  const fm = BOOT.meta.test_metrics?.by_family?.[fam];
  document.getElementById("node-metrics").innerHTML = fm
    ? `Held-out test (n=${{fm.n}}): <b>${{(fm.lab_acc*100).toFixed(1)}}%</b> lab accuracy · <b>${{(fm.family_acc*100).toFixed(1)}}%</b> exact ${{P.families.length}}-way accuracy`
    : "Prototype vector in 384-dim output space";

  const row = P.cosine_sim[i].map((v, j) => [v, j]).filter(x => x[1] !== i).sort((a, b) => b[0] - a[0]);
  const fmtList = arr => arr.map(([v, j]) =>
    `<div class="disc-item" onclick="selectedNodeIdx=${{j}};renderConstellation();">
      <span class="mono"><span class="dot" style="background:${{COLORS[P.labs[j]]}};margin-right:6px;"></span>${{P.families[j]}}</span>
      <span class="mono" style="color:${{v>=0?'#6ee7b7':'#fca5a5'}}">${{v>=0?'+':''}}${{v.toFixed(3)}}</span>
    </div>`
  ).join("");
  document.getElementById("node-twins").innerHTML = fmtList(row.slice(0, 5));
  document.getElementById("node-opposites").innerHTML = fmtList(row.slice(-5).reverse());
}}

// ==================== TAB 3: 26x26 SIMILARITY MATRIX ====================
let matrixBuilt = false;
function simColor(v) {{
  if (v >= 0.99) return "rgba(255,255,255,0.16)";
  if (v >= 0) {{
    const t = Math.min(1, v / 0.36);
    return `rgba(16, 185, 129, ${{(0.08 + t * 0.82).toFixed(2)}})`;
  }} else {{
    const t = Math.min(1, Math.abs(v) / 0.22);
    return `rgba(239, 68, 68, ${{(0.08 + t * 0.72).toFixed(2)}})`;
  }}
}}
function renderMatrix() {{
  if (matrixBuilt) return;
  matrixBuilt = true;
  const P = BOOT.prototypes;
  const fams = P.families, sim = P.cosine_sim;
  let html = `<table class="sim-mat"><thead><tr><th></th>`;
  fams.forEach((f, i) => html += `<th class="col-h" style="color:${{COLORS[P.labs[i]]}}">${{f}}</th>`);
  html += `</tr></thead><tbody>`;
  fams.forEach((f, i) => {{
    html += `<tr><th style="text-align:right; color:${{COLORS[P.labs[i]]}}">${{f}}</th>`;
    fams.forEach((f2, j) => {{
      const v = sim[i][j];
      html += `<td style="background:${{simColor(v)}}" data-i="${{i}}" data-j="${{j}}"></td>`;
    }});
    html += `</tr>`;
  }});
  html += `</tbody></table>`;
  const cont = document.getElementById("matrix-container");
  cont.innerHTML = html;
  const readout = document.getElementById("mat-hover-readout");
  cont.querySelectorAll("td").forEach(td => {{
    td.onmouseenter = () => {{
      const i = +td.dataset.i, j = +td.dataset.j, v = sim[i][j];
      readout.textContent = `${{fams[i]}}  ↔  ${{fams[j]}}  :  cos = ${{v>=0?'+':''}}${{v.toFixed(3)}}`;
    }};
    td.onclick = () => {{
      selectedNodeIdx = +td.dataset.i;
      document.querySelector('.tab-btn[data-tab="constellation"]').click();
    }};
  }});

  const ins = BOOT.insights;
  const pairHtml = arr => arr.map(p =>
    `<div class="disc-item" onclick="selectedNodeIdx=BOOT.prototypes.families.indexOf('${{p.a}}');document.querySelector('.tab-btn[data-tab=constellation]').click();">
      <span class="mono"><span class="dot" style="background:${{COLORS[p.lab_a]}}"></span> ${{p.a}} <span style="color:#64748b">↔</span> <span class="dot" style="background:${{COLORS[p.lab_b]}}"></span> ${{p.b}}</span>
      <span class="mono" style="color:${{p.sim>=0?'#6ee7b7':'#fca5a5'}}">${{p.sim>=0?'+':''}}${{p.sim.toFixed(3)}}</span>
    </div>`
  ).join("");
  const humHtml = arr => arr.map(x =>
    `<div class="disc-item" onclick="selectedNodeIdx=BOOT.prototypes.families.indexOf('${{x.family}}');document.querySelector('.tab-btn[data-tab=constellation]').click();">
      <span class="mono"><span class="dot" style="background:${{COLORS[x.lab]}}"></span> ${{x.family}}</span>
      <span class="mono" style="color:${{x.sim>=0?'#6ee7b7':'#fca5a5'}}">${{x.sim>=0?'+':''}}${{x.sim.toFixed(3)}}</span>
    </div>`
  ).join("");
  document.getElementById("disc-same").innerHTML = pairHtml(ins.closest_same_lab);
  document.getElementById("disc-cross").innerHTML = pairHtml(ins.closest_cross_lab);
  document.getElementById("disc-human-top").innerHTML = humHtml(ins.most_human_like);
  document.getElementById("disc-human-bot").innerHTML = humHtml(ins.least_human_like);
}}

// ==================== TAB 4: REPO SCANNER ====================
document.getElementById("btn-scan-repo").onclick = scanRepo;
async function scanRepo() {{
  const path = document.getElementById("repo-path-inp").value.trim();
  const st = document.getElementById("repo-status");
  st.textContent = "Scanning files with Ettin-32M ONNX…";
  const resp = await fetch("/api/scan-repo", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ path }}),
  }});
  const rep = await resp.json();
  if (rep.error) {{ st.textContent = "Error: " + rep.error; return; }}
  st.textContent = `Scanned ${{rep.total_files}} files in ${{rep.scan_sec}}s`;
  document.getElementById("repo-results").style.display = "block";
  document.getElementById("repo-title").textContent = `AI Labs — ${{rep.repo_name}}`;
  document.getElementById("repo-meta").textContent = `${{rep.total_files}} files · ${{(rep.total_bytes/1024).toFixed(0)}} KB · ${{rep.scan_sec}}s`;

  const pmap = {{}};
  rep.labs.forEach(x => pmap[x.lab] = x.percent / 100);
  renderStackedBar(document.getElementById("repo-bar"), document.getElementById("repo-legend"), pmap, null);

  document.getElementById("repo-fams").innerHTML = rep.top_families.slice(0, 8).map(f =>
    `<div class="fam-row">
      <div class="fam-name"><span class="dot" style="background:${{COLORS[f.lab]}};margin-right:6px;"></span>${{f.family}}</div>
      <div class="fam-track"><div class="fam-fill" style="width:${{Math.max(1, f.percent).toFixed(1)}}%;background:${{COLORS[f.lab]}};"></div></div>
      <div class="fam-pct">${{f.percent.toFixed(1)}}%</div>
    </div>`
  ).join("");

  document.getElementById("repo-dirs").innerHTML = rep.directories.slice(0, 8).map(d => {{
    const segs = d.labs.filter(x => x.percent >= 1).map(x => `<div class="gh-seg" style="width:${{x.percent}}%;background:${{x.color}}"></div>`).join("");
    return `<div style="display:grid;grid-template-columns:150px 1fr 65px;gap:10px;align-items:center;margin-bottom:6px;font-size:12px;">
      <span class="mono" style="overflow:hidden;text-overflow:ellipsis;">${{d.dir}}</span>
      <div class="gh-bar" style="height:8px;">${{segs}}</div>
      <span class="sub" style="text-align:right;">${{d.total_files}}f</span>
    </div>`;
  }}).join("");

  const tbody = document.getElementById("repo-files-tbody");
  tbody.innerHTML = rep.files.map(f => {{
    const segs = LABS.map(l => `<div class="gh-seg" style="width:${{(f.probs[l]*100).toFixed(1)}}%;background:${{COLORS[l]}}"></div>`).join("");
    return `<tr data-path="${{f.path}}">
      <td class="mono">${{f.path}}</td>
      <td><span class="dot" style="background:${{COLORS[f.predicted_lab]}};margin-right:5px;"></span><b style="color:${{COLORS[f.predicted_lab]}}">${{LAB_LABELS[f.predicted_lab]}}</b> ${{(f.confidence*100).toFixed(0)}}%</td>
      <td class="mono sub">${{f.top_family}} (${{(f.top_family_prob*100).toFixed(0)}}%)</td>
      <td style="min-width:140px;"><div class="gh-bar" style="height:8px;">${{segs}}</div></td>
      <td class="sub mono">${{(f.bytes/1024).toFixed(1)}} KB</td>
    </tr>`;
  }}).join("");
  tbody.querySelectorAll("tr").forEach(tr => {{
    tr.onclick = async () => {{
      const rel = tr.dataset.path;
      const r2 = await fetch("/api/read-file", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ repo_path: rep.repo_path, rel_path: rel }}),
      }});
      const fdata = await r2.json();
      if (fdata.text) {{
        document.getElementById("input-text").value = fdata.text;
        document.querySelector('.tab-btn[data-tab="reader"]').click();
        analyzeCurrent();
      }}
    }};
  }});
}}

// Initial analysis on page load
analyzeCurrent();
</script>
</body>
</html>
"""


def serve_neural_studio(repo_root: Path, model: NeuralLabModel, *, port: int = 8765) -> None:
    repo_root = repo_root.resolve()
    bootstrap = {
        "labs": model.labs,
        "lab_labels": model.lab_labels,
        "lab_colors": LAB_COLORS,
        "meta": model.meta,
        "model_size_mb": round(model.model_size_mb, 2),
        "prototypes": model.prototypes,
        "insights": model.prototype_insights,
        "presets": _build_presets(repo_root),
        "default_repo": str(repo_root),
    }
    html_bytes = _render_studio_html(bootstrap).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if path == "/api/meta":
                self._send_json(bootstrap)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 2_000_000))
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                self._send_json({"error": "invalid JSON"}, status=400)
                return

            if path == "/api/analyze":
                text = str(payload.get("text") or "")
                res = model.predict_causal(text, max_tokens=1024, include_tokens=True)
                self._send_json(res)
                return

            if path == "/api/scan-repo":
                target = Path(str(payload.get("path") or repo_root)).expanduser().resolve()
                if not target.is_dir():
                    self._send_json({"error": f"Not a directory: {target}"}, status=400)
                    return
                rep = analyze_repository_neural(target, model, max_files=150)
                self._send_json(rep)
                return

            if path == "/api/read-file":
                base = Path(str(payload.get("repo_path") or repo_root)).expanduser().resolve()
                rel = str(payload.get("rel_path") or "")
                fpath = (base / rel).resolve()
                if not str(fpath).startswith(str(base)) or not fpath.is_file():
                    self._send_json({"error": "file not found"}, status=404)
                    return
                txt = fpath.read_text(encoding="utf-8", errors="ignore")[:30_000]
                self._send_json({"path": rel, "text": txt})
                return

            self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Neural Causal Studio ({model.onnx_path.name}, {len(model.families)} families) -> http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
