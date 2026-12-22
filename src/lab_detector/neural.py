"""32M Causal Prefix Transformer ONNX inference engine (zero PyTorch required)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .analyzer import SKIP_DIRS, SKIP_SUFFIXES
from .tokenize import detect_modality_and_lang

LAB_COLORS = {
    "claude": "#d97757",
    "gemini": "#4285f4",
    "gpt": "#10a37f",
    "other_ai": "#a855f7",
    "human": "#8b949e",
}

LAB_DISPLAY = {
    "claude": "Claude",
    "gemini": "Gemini",
    "gpt": "GPT",
    "other_ai": "Other AI",
    "human": "Human",
}


class NeuralLabModel:
    """Runs the quantized/fp16w Ettin-Decoder-32M ONNX causal prefix classifier on CPU."""

    def __init__(self, bundle_dir: str | Path) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Neural mode requires `onnxruntime` and `tokenizers<1.0`. "
                "Install via `uv sync --extra neural` or `uv run --with onnxruntime --with 'tokenizers<1.0'`."
            ) from exc

        self.bundle_dir = Path(bundle_dir).resolve()
        self.meta: dict[str, Any] = json.loads((self.bundle_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.labs: list[str] = list(self.meta["labs"])
        self.lab_labels: dict[str, str] = dict(self.meta.get("lab_labels", LAB_DISPLAY))
        self.families: list[str] = list(self.meta["families"])
        self.fam_to_lab: dict[str, str] = dict(self.meta["fam_to_lab"])
        self.fam_to_lab_idx: list[int] = [self.labs.index(self.fam_to_lab[f]) for f in self.families]
        self.temperature: float = float(self.meta.get("temperature", 1.0))
        self.max_len: int = int(self.meta.get("max_len", 1024))

        # Locate ONNX file
        model_file = self.meta.get("model_file")
        if model_file and (self.bundle_dir / model_file).exists():
            onnx_path = self.bundle_dir / model_file
        else:
            cands = sorted(self.bundle_dir.glob("*.onnx"))
            if not cands:
                raise FileNotFoundError(f"No .onnx file found in {self.bundle_dir}")
            onnx_path = cands[0]
        self.onnx_path = onnx_path
        self.model_size_mb = onnx_path.stat().st_size / 1e6

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(self.bundle_dir / "tokenizer.json"))

        # Precompute lab aggregation matrix [num_fams, num_labs]
        self.fam_lab_mat = np.zeros((len(self.families), len(self.labs)), dtype=np.float32)
        for fid, lid in enumerate(self.fam_to_lab_idx):
            self.fam_lab_mat[fid, lid] = 1.0

        # Load optional 2D prototype map & cosine similarity matrix
        proto_path = self.bundle_dir / "prototypes.json"
        if proto_path.exists():
            self.prototypes: dict[str, Any] = json.loads(proto_path.read_text(encoding="utf-8"))
        else:
            self.prototypes = self._fallback_prototypes()
        self.pca_coords = np.array(self.prototypes["pca_2d"], dtype=np.float32)  # [M, 2]
        self.prototype_insights = self._compute_prototype_insights()

    def _fallback_prototypes(self) -> dict[str, Any]:
        n = len(self.families)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return {
            "families": self.families,
            "labs": [self.fam_to_lab[f] for f in self.families],
            "pca_2d": [[round(float(np.cos(a) * 0.4), 4), round(float(np.sin(a) * 0.4), 4)] for a in angles],
            "cosine_sim": np.eye(n, dtype=float).tolist(),
        }

    def _compute_prototype_insights(self) -> dict[str, Any]:
        fams = self.prototypes["families"]
        labs = self.prototypes["labs"]
        sim = np.array(self.prototypes["cosine_sim"], dtype=np.float32)
        pairs = []
        for i in range(len(fams)):
            for j in range(i + 1, len(fams)):
                pairs.append({
                    "a": fams[i],
                    "b": fams[j],
                    "lab_a": labs[i],
                    "lab_b": labs[j],
                    "same_lab": labs[i] == labs[j],
                    "sim": round(float(sim[i, j]), 3),
                })
        pairs.sort(key=lambda x: -x["sim"])

        human_prose_idx = fams.index("human-prose") if "human-prose" in fams else (fams.index("human-code") if "human-code" in fams else -1)
        human_like = []
        if human_prose_idx >= 0:
            for i, f in enumerate(fams):
                if labs[i] != "human":
                    human_like.append({"family": f, "lab": labs[i], "sim": round(float(sim[human_prose_idx, i]), 3)})
            human_like.sort(key=lambda x: -x["sim"])

        return {
            "closest_same_lab": [p for p in pairs if p["same_lab"]][:8],
            "closest_cross_lab": [p for p in pairs if not p["same_lab"]][:8],
            "most_distant": list(reversed(pairs[-8:])),
            "most_human_like": human_like[:6],
            "least_human_like": list(reversed(human_like[-6:])),
        }

    def predict_causal(self, text: str, *, max_tokens: int = 1024, include_tokens: bool = True) -> dict[str, Any]:
        """Run a single causal forward pass and return exact per-prefix lab/family
        probabilities, per-token belief jumps (delta log-odds), and 2D constellation path."""
        t0 = time.perf_counter()
        enc = self.tokenizer.encode(text)
        ids = enc.ids[:max_tokens]
        offsets = enc.offsets[:max_tokens]

        if not ids:
            zero_probs = {l: (1.0 if l == "human" else 0.0) for l in self.labs}
            return {
                "n_tokens": 0,
                "latency_ms": 0.0,
                "final_lab_probs": zero_probs,
                "predicted_lab": "human",
                "confidence": 1.0,
                "top_families": [],
                "tokens": [] if include_tokens else None,
                "trajectory_2d": [],
            }

        inp = np.array([ids], dtype=np.int64)
        mask = np.ones_like(inp, dtype=np.int64)
        fam_logits = self.sess.run(None, {"input_ids": inp, "attention_mask": mask})[0][0].astype(np.float64)  # [T, M]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Calibrated family probabilities at every prefix t
        scaled = fam_logits / self.temperature
        scaled -= np.max(scaled, axis=-1, keepdims=True)
        exp_z = np.exp(scaled)
        probs_fam = exp_z / np.sum(exp_z, axis=-1, keepdims=True)  # [T, M]

        # Exact marginalized lab probabilities P(lab=L | x_{<=t}) = sum_{m in L} P(m | x_{<=t})
        probs_lab = probs_fam @ self.fam_lab_mat  # [T, L]
        probs_lab = np.clip(probs_lab, 1e-7, 1.0)
        probs_lab /= np.sum(probs_lab, axis=-1, keepdims=True)

        # Centered log-odds & causal belief jump delta_s_t = s_t - s_{t-1}
        lp = np.log(probs_lab)
        lp_centered = lp - np.mean(lp, axis=-1, keepdims=True)
        deltas = np.zeros_like(lp_centered)
        deltas[1:] = lp_centered[1:] - lp_centered[:-1]

        # Filter out zero-width special tokens ([BOS]/[EOS]) while keeping exact original text slices
        real_idxs = [i for i, (s, e) in enumerate(offsets) if e > s]
        if not real_idxs:
            real_idxs = list(range(len(ids)))
        last_real = real_idxs[-1]

        final_lab_probs = {self.labs[j]: round(float(probs_lab[last_real, j]), 4) for j in range(len(self.labs))}
        pred_idx = int(np.argmax(probs_lab[last_real]))
        predicted_lab = self.labs[pred_idx]
        confidence = float(probs_lab[last_real, pred_idx])

        top_fam_idxs = np.argsort(-probs_fam[last_real])[:8]
        top_families = [
            {
                "family": self.families[int(fi)],
                "lab": self.fam_to_lab[self.families[int(fi)]],
                "prob": round(float(probs_fam[last_real, int(fi)]), 4),
            }
            for fi in top_fam_idxs
        ]

        # 2D constellation trajectory via probability-weighted barycenter of prototype coords
        traj_all = probs_fam @ self.pca_coords  # [T, 2]

        token_list = None
        trajectory_2d = []
        top_jumps = []
        if include_tokens:
            token_list = []
            # Preserve any gaps between offsets (rare) cleanly
            prev_end = offsets[real_idxs[0]][0]
            for idx in real_idxs:
                s, e = offsets[idx]
                tok_str = text[prev_end:e] if s > prev_end else text[s:e]
                prev_end = e
                d_vec = deltas[idx]
                top_d_i = int(np.argmax(d_vec))
                d_val = float(max(0.0, d_vec[top_d_i]))
                p_vec = probs_lab[idx]
                f_top_idxs = np.argsort(-probs_fam[idx])[:3]
                token_list.append({
                    "i": len(token_list),
                    "tok": tok_str,
                    "p": [round(float(x), 4) for x in p_vec],
                    "d": [round(float(x), 3) for x in d_vec],
                    "jump_lab": self.labs[top_d_i],
                    "jump_val": round(d_val, 3),
                    "top_fams": [
                        [self.families[int(fi)], round(float(probs_fam[idx, int(fi)]), 3)]
                        for fi in f_top_idxs
                    ],
                })
                trajectory_2d.append([round(float(traj_all[idx, 0]), 4), round(float(traj_all[idx, 1]), 4)])
                if tok_str.strip() and d_val >= 0.15:
                    top_jumps.append({
                        "tok": tok_str,
                        "lab": self.labs[top_d_i],
                        "jump": round(d_val, 3),
                        "pos": len(token_list) - 1,
                    })
            top_jumps.sort(key=lambda x: -x["jump"])

        return {
            "n_tokens": len(real_idxs),
            "truncated": len(enc.ids) > max_tokens,
            "latency_ms": round(latency_ms, 1),
            "final_lab_probs": final_lab_probs,
            "predicted_lab": predicted_lab,
            "confidence": round(confidence, 4),
            "top_families": top_families,
            "top_jumps": top_jumps[:16] if include_tokens else [],
            "tokens": token_list,
            "trajectory_2d": trajectory_2d,
        }


def analyze_repository_neural(
    repo_path: str | Path,
    model: NeuralLabModel,
    *,
    max_files: int = 200,
    max_file_bytes: int = 250_000,
) -> dict[str, Any]:
    """Scan a local repository with the 32M neural ONNX model (fast CPU batching)."""
    root = Path(repo_path).resolve()
    files: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        if p.suffix.lower() in SKIP_SUFFIXES:
            continue
        modality, lang = detect_modality_and_lang(p)
        if modality is None:
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if sz < 120 or sz > max_file_bytes:
            continue
        files.append(p)
        if len(files) >= max_files:
            break

    t0 = time.perf_counter()
    results = []
    lab_bytes = {l: 0.0 for l in model.labs}
    fam_bytes = {f: 0.0 for f in model.families}
    dir_bytes: dict[str, dict[str, float]] = {}
    dir_counts: dict[str, int] = {}

    for p in files:
        rel = p.relative_to(root).as_posix()
        modality, lang = detect_modality_and_lang(p)
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(text.strip()) < 100:
            continue
        pred = model.predict_causal(text, max_tokens=768, include_tokens=False)
        n_bytes = len(text.encode("utf-8", errors="ignore"))
        top_dir = rel.split("/")[0] if "/" in rel else "."
        dir_counts[top_dir] = dir_counts.get(top_dir, 0) + 1
        d_map = dir_bytes.setdefault(top_dir, {l: 0.0 for l in model.labs})
        for l in model.labs:
            w = n_bytes * pred["final_lab_probs"][l]
            lab_bytes[l] += w
            d_map[l] += w
        for tf in pred["top_families"][:4]:
            fam_bytes[tf["family"]] = fam_bytes.get(tf["family"], 0.0) + n_bytes * tf["prob"]

        results.append({
            "path": rel,
            "modality": modality or "code",
            "language": lang or "",
            "bytes": n_bytes,
            "n_tokens": pred["n_tokens"],
            "probs": pred["final_lab_probs"],
            "predicted_lab": pred["predicted_lab"],
            "confidence": pred["confidence"],
            "top_family": pred["top_families"][0]["family"] if pred["top_families"] else "",
            "top_family_prob": pred["top_families"][0]["prob"] if pred["top_families"] else 0.0,
        })

    total_bytes = sum(lab_bytes.values()) or 1.0
    summary_labs = sorted(
        [
            {
                "lab": l,
                "label": model.lab_labels.get(l, l),
                "color": LAB_COLORS.get(l, "#8b949e"),
                "bytes": round(lab_bytes[l]),
                "percent": round(100.0 * lab_bytes[l] / total_bytes, 1),
            }
            for l in model.labs
        ],
        key=lambda x: -x["bytes"],
    )
    top_fams = sorted(
        [
            {
                "family": f,
                "lab": model.fam_to_lab[f],
                "percent": round(100.0 * b / total_bytes, 1),
            }
            for f, b in fam_bytes.items()
            if b > 0
        ],
        key=lambda x: -x["percent"],
    )[:10]

    directories = []
    for dname, dmap in sorted(dir_bytes.items(), key=lambda kv: -sum(kv[1].values())):
        dtot = sum(dmap.values()) or 1.0
        directories.append({
            "dir": dname,
            "total_files": dir_counts[dname],
            "total_bytes": round(dtot),
            "labs": [
                {
                    "lab": l,
                    "label": model.lab_labels.get(l, l),
                    "color": LAB_COLORS.get(l, "#8b949e"),
                    "percent": round(100.0 * dmap[l] / dtot, 1),
                }
                for l in model.labs
            ],
        })

    results.sort(key=lambda r: -r["bytes"])
    return {
        "repo_name": root.name,
        "repo_path": str(root),
        "total_files": len(results),
        "total_bytes": round(total_bytes),
        "scan_sec": round(time.perf_counter() - t0, 2),
        "labs": summary_labs,
        "top_families": top_fams,
        "directories": directories,
        "files": results,
    }
