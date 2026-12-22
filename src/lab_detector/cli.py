"""CLI entrypoint for per-token AI model lab attribution and repo analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyzer import analyze_repository
from .model import DEFAULT_MODEL_DIR, LAB_DISPLAY, LABS, LabTokenModel
from .svg_card import render_svg_card
from .tokenize import detect_modality_and_lang

ANSI_COLORS = {
    "anthropic": "\033[38;2;217;119;87m",
    "google": "\033[38;2;66;133;244m",
    "openai": "\033[38;2;16;163;127m",
    "other": "\033[38;2;139;148;158m",
}
ANSI_BG = {
    "anthropic": "\033[48;2;92;42;28m",
    "google": "\033[48;2;24;54;102m",
    "openai": "\033[48;2;12;72;56m",
    "other": "",
}
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"


def _render_terminal_bar(summary: dict, width: int = 52) -> str:
    labs = [e for e in summary["labs"] if e["percent"] > 0]
    segs = []
    used = 0
    for i, e in enumerate(labs):
        w = max(1, round(width * e["percent"] / 100.0)) if e["percent"] >= 0.5 else 0
        if i == len(labs) - 1:
            w = max(0, width - used)
        used += w
        if w > 0:
            segs.append(f"{ANSI_COLORS[e['lab']]}{'█' * w}{RESET}")
    legend = "   ".join(
        f"{ANSI_COLORS[e['lab']]}●{RESET} {BOLD}{e['label']}{RESET} {DIM}{e['percent']:.1f}%{RESET}"
        for e in labs
    )
    return "".join(segs) + "\n" + legend


def _inspect_single_file(path: Path, model: LabTokenModel) -> None:
    modality, lang = detect_modality_and_lang(path)
    modality = modality or "text"
    lang = lang or ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    pred = model.predict(text, modality=modality, language=lang, include_tokens=True)

    print(f"\n{BOLD}{path.name}{RESET} {DIM}({modality} / {lang}, {pred.n_tokens} tokens, {pred.n_comment_tokens} comment tokens){RESET}")
    probs_line = "   ".join(
        f"{ANSI_COLORS[l]}●{RESET} {BOLD}{LAB_DISPLAY[l]}{RESET} {pred.probs[l] * 100:.1f}%"
        for l in LABS
    )
    print(f"Predicted: {ANSI_COLORS[pred.predicted_lab]}{BOLD}{LAB_DISPLAY[pred.predicted_lab]}{RESET} ({pred.confidence * 100:.1f}%)")
    print(probs_line)

    if pred.top_tokens:
        print(f"\n{BOLD}Top driving tokens:{RESET}")
        for td in pred.top_tokens[:10]:
            lab = td["top_lab"]
            print(
                f"  {ANSI_COLORS[lab]}{LAB_DISPLAY[lab]:6s}{RESET}  "
                f"p={td['probs'][lab]:.2f}  x{td['count']:<3d}  [{td['zone']:7s}]  {td['token']!r}"
            )

    print(f"\n{BOLD}Per-token highlight preview:{RESET}")
    out_parts = []
    for ts in (pred.token_scores or [])[:600]:
        if ts.strength >= 0.14 and ts.top_lab != "other":
            out_parts.append(f"{ANSI_BG[ts.top_lab]}{ts.token}{RESET}")
        else:
            out_parts.append(ts.token)
    print("".join(out_parts))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="lab-detector",
        description="Per-token AI model lab attribution and GitHub-style repo authorship bar.",
    )
    parser.add_argument("target", nargs="?", default=".", help="Repository directory or single file to analyze")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Path to trained model weights directory")
    parser.add_argument("--neural", metavar="BUNDLE_DIR", help="Use a trained Ettin-32M ONNX bundle (launches 5-lab neural mode & Causal Studio)")
    parser.add_argument("--svg", metavar="OUT.svg", help="Write embeddable GitHub-style SVG card")
    parser.add_argument("--theme", choices=("dark", "light"), default="dark", help="SVG card theme")
    parser.add_argument("--json", metavar="OUT.json", help="Write full JSON report")
    parser.add_argument("--serve", action="store_true", help="Launch interactive local web inspector")
    parser.add_argument("--port", type=int, default=8765, help="Port for --serve web inspector")
    parser.add_argument("--max-files", type=int, default=3000, help="Maximum files to scan")
    parser.add_argument("--top-tokens", action="store_true", help="Show global distinctive tokens discovered across labs")
    args = parser.parse_args(argv)

    if args.top_tokens:
        dist_path = Path(args.model_dir) / "distinctive_tokens.json"
        dist = json.loads(dist_path.read_text(encoding="utf-8"))
        for mod in ("code", "text"):
            print(f"\n{BOLD}=== Distinctive {mod.upper()} Tokens (multi-repo) ==={RESET}")
            for lab, items in dist[mod].items():
                print(f"\n  {ANSI_COLORS[lab]}{BOLD}{LAB_DISPLAY[lab]}{RESET}:")
                for it in items[:12]:
                    print(f"    P={it['p_lab_tpm']:.2f}  repos={it['repos']}  grps={it['groups']:4d}  tok={it['token']!r}")
        return

    if args.neural:
        from .neural import LAB_DISPLAY as N_DISPLAY, NeuralLabModel, analyze_repository_neural

        nmodel = NeuralLabModel(args.neural)
        target = Path(args.target).resolve()
        n_colors = {
            "claude": "\033[38;2;217;119;87m",
            "gemini": "\033[38;2;66;133;244m",
            "gpt": "\033[38;2;16;163;127m",
            "other_ai": "\033[38;2;168;85;247m",
            "human": "\033[38;2;139;148;158m",
        }
        if args.serve:
            from .studio import serve_neural_studio

            serve_neural_studio(target if target.is_dir() else target.parent, nmodel, port=args.port)
            return

        if target.is_file():
            txt = target.read_text(encoding="utf-8", errors="ignore")
            res = nmodel.predict_causal(txt, max_tokens=1024, include_tokens=True)
            print(f"\n{BOLD}{target.name}{RESET} {DIM}({res['n_tokens']} tokens · {res['latency_ms']:.1f} ms CPU · Ettin-32M ONNX){RESET}")
            print("   ".join(
                f"{n_colors.get(l, '')}●{RESET} {BOLD}{N_DISPLAY.get(l, l)}{RESET} {res['final_lab_probs'][l]*100:.1f}%"
                for l in nmodel.labs
            ))
            print(f"{BOLD}Top model families:{RESET} " + ", ".join(
                f"{tf['family']} ({tf['prob']*100:.1f}%)" for tf in res["top_families"][:5]
            ))
            if res["top_jumps"]:
                print(f"{BOLD}Top causal token jumps:{RESET} " + ", ".join(
                    f"{j['tok']!r} ({N_DISPLAY.get(j['lab'], j['lab'])} +{j['jump']:.2f})" for j in res["top_jumps"][:8]
                ))
            return

        rep = analyze_repository_neural(target, nmodel, max_files=min(args.max_files, 300))
        print(f"\n{BOLD}AI Labs (Ettin-32M Neural) — {rep['repo_name']}{RESET} {DIM}({rep['total_files']} files, {rep['total_bytes']/1024:.0f} KB, {rep['scan_sec']}s){RESET}")
        width = 52
        segs, used = [], 0
        nz = [e for e in rep["labs"] if e["percent"] > 0]
        for i, e in enumerate(nz):
            w = max(1, round(width * e["percent"] / 100.0)) if e["percent"] >= 0.5 else 0
            if i == len(nz) - 1:
                w = max(0, width - used)
            used += w
            if w > 0:
                segs.append(f"{n_colors.get(e['lab'], '')}{'█' * w}{RESET}")
        print("".join(segs))
        print("   ".join(f"{n_colors.get(e['lab'], '')}●{RESET} {BOLD}{e['label']}{RESET} {DIM}{e['percent']:.1f}%{RESET}" for e in nz))
        if rep["top_families"]:
            print(f"\n{BOLD}Top model families:{RESET} " + ", ".join(f"{f['family']} {f['percent']:.1f}%" for f in rep["top_families"][:6]))
        if args.json:
            Path(args.json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(f"\nSaved JSON report -> {args.json}")
        return

    model = LabTokenModel.load(args.model_dir)
    target = Path(args.target).resolve()

    if target.is_file():
        _inspect_single_file(target, model)
        return

    report = analyze_repository(target, model, max_files=args.max_files)

    print(f"\n{BOLD}AI Labs — {report['repo_name']}{RESET} {DIM}({report['summary_all']['total_files']} files, {report['summary_all']['total_bytes'] / 1024:.0f} KB){RESET}")
    print(_render_terminal_bar(report["summary_all"]))

    if report["summary_code"]["total_files"] and report["summary_text"]["total_files"]:
        print(f"\n{BOLD}Code only{RESET} {DIM}({report['summary_code']['total_files']} files){RESET}")
        print(_render_terminal_bar(report["summary_code"]))
        print(f"\n{BOLD}Docs / Markdown{RESET} {DIM}({report['summary_text']['total_files']} files){RESET}")
        print(_render_terminal_bar(report["summary_text"]))

    if report["directories"]:
        print(f"\n{BOLD}Top directories:{RESET}")
        for d in report["directories"][:8]:
            top = max(d["labs"], key=lambda x: x["bytes"])
            pcts = "  ".join(f"{ANSI_COLORS[e['lab']]}{e['label']} {e['percent']:.0f}%{RESET}" for e in d["labs"] if e["percent"] >= 5.0)
            print(f"  {d['dir']:24s} ({d['total_files']:4d} files)  {pcts}")

    print(f"\n{BOLD}Top distinctive tokens detected in {report['repo_name']}:{RESET}")
    for lab in ("anthropic", "google", "openai"):
        items = report["top_tokens_by_lab"].get(lab, [])[:6]
        if items:
            toks = ", ".join(f"{it['token']!r} ({it['files']}f)" for it in items)
            print(f"  {ANSI_COLORS[lab]}{LAB_DISPLAY[lab]:6s}{RESET}: {toks}")

    if args.svg:
        svg = render_svg_card(
            report["summary_all"],
            title="AI Labs",
            subtitle=f"{report['repo_name']} · {report['summary_all']['total_files']} files",
            theme=args.theme,
        )
        Path(args.svg).write_text(svg, encoding="utf-8")
        print(f"\nSaved SVG card -> {args.svg}")

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report -> {args.json}")

    if args.serve:
        from .server import serve_inspector

        serve_inspector(target, model, report, port=args.port)


if __name__ == "__main__":
    main()
