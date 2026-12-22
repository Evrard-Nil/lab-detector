"""Repository scanner that attributes files and directories by model lab."""

from __future__ import annotations

import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .model import LAB_COLORS, LAB_DISPLAY, LABS, LabTokenModel
from .tokenize import detect_modality_and_lang

SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    "out",
    "coverage",
    "__pycache__",
    "target",
    "vendor",
    ".dart_tool",
    ".idea",
    ".vscode",
    "android",
    "ios",
    "macos",
    "linux",
    "windows",
    "gradle",
    "javadoc",
    "apidocs",
    "jacoco",
    "cache",
}
SKIP_FILES = {
    "pnpm-lock.yaml",
    "package-lock.json",
    "yarn.lock",
    "uv.lock",
    "cargo.lock",
    "poetry.lock",
    "atlas.sum",
}
SKIP_SUFFIXES = (".min.js", ".min.css", ".bundle.js", ".map", ".snap", ".g.dart", ".freezed.dart")


def _should_skip_rel(rel_posix: str) -> bool:
    low = rel_posix.lower()
    parts = low.split("/")
    if any(p in SKIP_DIRS for p in parts[:-1]):
        return True
    name = parts[-1]
    if name in SKIP_FILES or name.startswith(".env"):
        return True
    if any(low.endswith(suf) for suf in SKIP_SUFFIXES):
        return True
    if any(s in low for s in ("secret", "credential", "auth.json", ".pem", ".key")):
        return True
    return False


def list_repo_files(root: Path, max_files: int = 3000) -> list[Path]:
    """List tracked files (via git ls-files if a git repo) or walk directory cleanly."""
    root = root.resolve()
    files: list[Path] = []
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
        )
        if proc.returncode == 0:
            for raw in proc.stdout.split(b"\x00"):
                if not raw:
                    continue
                rel = raw.decode("utf-8", errors="ignore")
                if _should_skip_rel(rel):
                    continue
                p = root / rel
                if p.is_file():
                    files.append(p)
                    if len(files) >= max_files:
                        break
            return files

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            rel = p.relative_to(root).as_posix()
            if _should_skip_rel(rel):
                continue
            files.append(p)
            if len(files) >= max_files:
                return files
    return files


def _aggregate_breakdown(
    file_results: list[dict[str, Any]],
    *,
    confidence_floor: float = 0.44,
    mode: str = "assigned",
) -> dict[str, Any]:
    """Compute GitHub-Languages-style byte-weighted percentages across the 4 labs."""
    lab_bytes = {l: 0.0 for l in LABS}
    lab_files = {l: 0 for l in LABS}
    total_bytes = 0.0

    for fr in file_results:
        b = float(fr["bytes"])
        total_bytes += b
        if mode == "soft":
            for l in LABS:
                lab_bytes[l] += b * fr["probs"][l]
            lab_files[fr["assigned_lab"]] += 1
        else:
            assigned = fr["assigned_lab"]
            lab_bytes[assigned] += b
            lab_files[assigned] += 1

    entries = []
    for l in LABS:
        pct = (100.0 * lab_bytes[l] / total_bytes) if total_bytes > 0 else 0.0
        entries.append(
            {
                "lab": l,
                "label": LAB_DISPLAY[l],
                "color": LAB_COLORS[l],
                "bytes": int(round(lab_bytes[l])),
                "files": lab_files[l],
                "percent": round(pct, 1),
            }
        )
    # Sort major labs descending, always keeping Other last (just like GitHub Languages!)
    non_other = sorted([e for e in entries if e["lab"] != "other"], key=lambda x: -x["bytes"])
    other_e = [e for e in entries if e["lab"] == "other"]
    ordered = non_other + other_e
    return {
        "total_bytes": int(round(total_bytes)),
        "total_files": len(file_results),
        "labs": ordered,
    }


def analyze_repository(
    repo_path: str | Path,
    model: LabTokenModel,
    *,
    max_files: int = 3000,
    max_file_bytes: int = 250_000,
    confidence_floor: float = 0.44,
) -> dict[str, Any]:
    root = Path(repo_path).resolve()
    paths = list_repo_files(root, max_files=max_files)

    file_results: list[dict[str, Any]] = []
    repo_token_drivers: dict[tuple[str, str], dict[str, Any]] = {}

    for p in paths:
        modality, lang = detect_modality_and_lang(p)
        if not modality or not lang:
            continue
        try:
            size = p.stat().st_size
        except OSError:
            continue
        if size < 100 or size > max_file_bytes:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not text.strip():
            continue

        pred = model.predict(text, modality=modality, language=lang, include_tokens=False)
        assigned_lab = pred.predicted_lab if pred.confidence >= confidence_floor else "other"
        rel = p.relative_to(root).as_posix()
        top_dir = rel.split("/")[0] if "/" in rel else "."

        file_results.append(
            {
                "path": rel,
                "dir": top_dir,
                "modality": modality,
                "language": lang,
                "bytes": size,
                "n_tokens": pred.n_tokens,
                "n_comment_tokens": pred.n_comment_tokens,
                "probs": pred.probs,
                "predicted_lab": pred.predicted_lab,
                "assigned_lab": assigned_lab,
                "confidence": pred.confidence,
                "top_tokens": pred.top_tokens[:6],
            }
        )

        for td in pred.top_tokens[:8]:
            key = (td["top_lab"], td["token"])
            cur = repo_token_drivers.get(key)
            if cur is None:
                repo_token_drivers[key] = {
                    "token": td["token"],
                    "lab": td["top_lab"],
                    "files": 1,
                    "occurrences": td["count"],
                    "max_strength": td["strength"],
                    "probs": td["probs"],
                }
            else:
                cur["files"] += 1
                cur["occurrences"] += td["count"]
                cur["max_strength"] = max(cur["max_strength"], td["strength"])

    code_files = [f for f in file_results if f["modality"] == "code"]
    text_files = [f for f in file_results if f["modality"] == "text"]

    # Directory breakdowns
    by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in file_results:
        by_dir[f["dir"]].append(f)
    dir_summaries = []
    for dname, items in by_dir.items():
        agg = _aggregate_breakdown(items, confidence_floor=confidence_floor)
        dir_summaries.append({"dir": dname, **agg})
    dir_summaries.sort(key=lambda x: -x["total_bytes"])

    # Top driving tokens per lab across this repo
    top_tokens_by_lab: dict[str, list[dict[str, Any]]] = {l: [] for l in LABS}
    for item in repo_token_drivers.values():
        top_tokens_by_lab[item["lab"]].append(item)
    for l in LABS:
        top_tokens_by_lab[l].sort(key=lambda x: (-x["files"] * x["max_strength"], -x["occurrences"]))
        top_tokens_by_lab[l] = top_tokens_by_lab[l][:12]

    file_results.sort(key=lambda x: -x["bytes"])
    return {
        "repo_name": root.name,
        "repo_path": str(root),
        "summary_all": _aggregate_breakdown(file_results, confidence_floor=confidence_floor, mode="assigned"),
        "summary_soft": _aggregate_breakdown(file_results, confidence_floor=confidence_floor, mode="soft"),
        "summary_code": _aggregate_breakdown(code_files, confidence_floor=confidence_floor, mode="assigned"),
        "summary_text": _aggregate_breakdown(text_files, confidence_floor=confidence_floor, mode="assigned"),
        "directories": dir_summaries[:20],
        "top_tokens_by_lab": top_tokens_by_lab,
        "files": file_results,
    }
