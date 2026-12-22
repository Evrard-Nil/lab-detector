"""Compact, calibrated free-choice per-token AI model lab attribution model.

Scores ONLY tokens where the model is free to choose:
  - In prose / docs: all BPE tokens (unigrams + contextual bigrams)
  - In code: comments/docstrings, human-facing string/test messages, and cross-project identifier naming words.
    Syntax-forced tokens (import/use lines, language keywords, primitive types, brackets, operators) are
    explicitly excluded and kept neutral.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .tokenize import (
    ZONE_COMMENT,
    ZONE_FORCED,
    ZONE_IDENT,
    ZONE_NAMES,
    ZONE_STRING,
    ZONE_TEXT,
    tokenize_free_choice,
)

LABS = ("anthropic", "google", "openai", "other")
LAB_DISPLAY = {
    "anthropic": "Claude",
    "google": "Gemini",
    "openai": "GPT",
    "other": "Other",
}
LAB_COLORS = {
    "anthropic": "#D97757",
    "google": "#4285F4",
    "openai": "#10A37F",
    "other": "#8B949E",
}

_PKG_MODELS = Path(__file__).resolve().parent / "models"
_REPO_MODELS = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL_DIR = _PKG_MODELS if _PKG_MODELS.exists() else _REPO_MODELS


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits)
    ex = np.exp(x)
    return ex / np.sum(ex)


def _kl_from_uniform(probs: np.ndarray) -> float:
    k = len(probs)
    u = 1.0 / k
    kl = 0.0
    for p in probs:
        if p > 1e-12:
            kl += float(p) * math.log(float(p) / u)
    return kl


@dataclass
class TokenScore:
    token: str
    token_id: int
    zone: str
    probs: dict[str, float]
    top_lab: str
    strength: float  # 0..1 normalized informativeness (0 for syntax-forced tokens)


@dataclass
class FilePrediction:
    probs: dict[str, float]
    predicted_lab: str
    confidence: float
    n_tokens: int
    n_free_choice_tokens: int
    n_comment_tokens: int
    n_informative_tokens: int
    top_tokens: list[dict[str, Any]]
    token_scores: list[TokenScore] | None = None


class _TextLinearHead:
    """Sparse BPE unigram + bigram linear head for prose/docs/comments."""

    def __init__(
        self,
        uni_ids: np.ndarray,
        uni_w: np.ndarray,
        bi_a: np.ndarray,
        bi_b: np.ndarray,
        bi_w: np.ndarray,
        intercept: np.ndarray,
        temperature: float,
        token_temp: float,
        labs: tuple[str, ...],
    ) -> None:
        self.labs = labs
        self.n_labs = len(labs)
        self.intercept = intercept.astype(np.float64)
        self.temperature = float(temperature)
        self.token_temp = float(token_temp)
        self.uni_map = {int(t): uni_w[i].astype(np.float64) for i, t in enumerate(uni_ids)}
        self.bi_map = {(int(bi_a[i]), int(bi_b[i])): bi_w[i].astype(np.float64) for i in range(len(bi_a))}

    def score_ids(self, ids: list[int]) -> tuple[np.ndarray, int]:
        if not ids:
            return self.intercept.copy() / self.temperature, 0
        fu: Counter[int] = Counter()
        fb: Counter[tuple[int, int]] = Counter()
        matched = 0
        for i, tid in enumerate(ids):
            hit = False
            if tid in self.uni_map:
                fu[tid] += 1
                hit = True
            if i > 0 and (ids[i - 1], tid) in self.bi_map:
                fb[(ids[i - 1], tid)] += 1
                hit = True
            if hit:
                matched += 1
        norm_sq = sum((1.0 + math.log(c)) ** 2 for c in fu.values()) + sum(
            (1.0 + math.log(c)) ** 2 for c in fb.values()
        )
        logits = self.intercept.copy()
        if norm_sq > 0.0:
            inv = 1.0 / math.sqrt(norm_sq)
            for tid, c in fu.items():
                logits += ((1.0 + math.log(c)) * inv) * self.uni_map[tid]
            for bg, c in fb.items():
                logits += ((1.0 + math.log(c)) * inv) * self.bi_map[bg]
        return logits / self.temperature, matched


class _CodeFreeChoiceHead:
    """Free-choice code head over comment tokens, human-string tokens, and identifier sub-words."""

    def __init__(
        self,
        feat_keys: list[str],
        weights: np.ndarray,
        intercept: np.ndarray,
        temperature: float,
        token_temp: float,
        labs: tuple[str, ...],
    ) -> None:
        self.labs = labs
        self.n_labs = len(labs)
        self.intercept = intercept.astype(np.float64)
        self.temperature = float(temperature)
        self.token_temp = float(token_temp)
        self.w_map: dict[str, np.ndarray] = {
            k: weights[i].astype(np.float64) for i, k in enumerate(feat_keys)
        }

    def score_features(self, feats: Counter[str]) -> tuple[np.ndarray, int]:
        matched_counts: dict[str, int] = {}
        for k, c in feats.items():
            if k in self.w_map:
                matched_counts[k] = c
        if not matched_counts:
            return self.intercept.copy() / self.temperature, 0
        norm_sq = sum((1.0 + math.log(c)) ** 2 for c in matched_counts.values())
        inv = 1.0 / math.sqrt(norm_sq)
        logits = self.intercept.copy()
        for k, c in matched_counts.items():
            logits += ((1.0 + math.log(c)) * inv) * self.w_map[k]
        return logits / self.temperature, sum(matched_counts.values())


class LabTokenModel:
    """Free-choice per-token AI model lab attribution model."""

    def __init__(
        self,
        code_head: _CodeFreeChoiceHead,
        text_head: _TextLinearHead,
        meta: dict[str, Any],
    ) -> None:
        self.code_head = code_head
        self.text_head = text_head
        self.meta = meta
        self.comment_blend_weight = float(meta.get("comment_blend_weight", 0.45))
        self.text_other_uncertainty_floor = float(meta.get("text_other_uncertainty_floor", 0.45))

    @classmethod
    def load(cls, model_dir: str | Path = DEFAULT_MODEL_DIR) -> "LabTokenModel":
        mdir = Path(model_dir)
        meta = json.loads((mdir / "model_meta.json").read_text(encoding="utf-8"))
        vocab = json.loads((mdir / "code_vocab.json").read_text(encoding="utf-8"))
        npz = np.load(mdir / "model_weights.npz")

        code_head = _CodeFreeChoiceHead(
            feat_keys=vocab,
            weights=npz["code_w"],
            intercept=npz["code_intercept"],
            temperature=meta["code"]["temperature"],
            token_temp=meta["code"]["token_temp"],
            labs=tuple(meta["code"]["labs"]),
        )
        text_head = _TextLinearHead(
            uni_ids=npz["text_uni_ids"],
            uni_w=npz["text_uni_w"],
            bi_a=npz["text_bi_a"],
            bi_b=npz["text_bi_b"],
            bi_w=npz["text_bi_w"],
            intercept=npz["text_intercept"],
            temperature=meta["text"]["temperature"],
            token_temp=meta["text"]["token_temp"],
            labs=tuple(meta["text"]["labs"]),
        )
        return cls(code_head=code_head, text_head=text_head, meta=meta)

    def _expand_text_to_4labs(self, probs_sub: np.ndarray, n_matched: int) -> np.ndarray:
        if self.text_head.labs == LABS:
            return probs_sub
        probs4 = np.zeros(4, dtype=np.float64)
        max_p = float(np.max(probs_sub))
        ent = -sum(float(p) * math.log(max(float(p), 1e-12)) for p in probs_sub) / math.log(len(self.text_head.labs))
        other_p = 0.0
        if n_matched < 8:
            other_p = max(other_p, 0.55 * (1.0 - n_matched / 8.0))
        if max_p < self.text_other_uncertainty_floor:
            other_p = max(other_p, min(0.75, ent * 0.65))
        scale = 1.0 - other_p
        for idx, lab in enumerate(self.text_head.labs):
            probs4[LABS.index(lab)] = probs_sub[idx] * scale
        probs4[3] = other_p
        return probs4 / np.sum(probs4)

    def predict(
        self,
        text: str,
        *,
        modality: str = "code",
        language: str = "",
        include_tokens: bool = False,
        max_tokens: int | None = 12000,
    ) -> FilePrediction:
        ids, tok_strs, zones, ident_words = tokenize_free_choice(
            text, modality=modality, language=language, max_tokens=max_tokens
        )
        n_tokens = len(ids)
        if n_tokens == 0:
            return FilePrediction(
                probs={l: (1.0 if l == "other" else 0.0) for l in LABS},
                predicted_lab="other",
                confidence=1.0,
                n_tokens=0,
                n_free_choice_tokens=0,
                n_comment_tokens=0,
                n_informative_tokens=0,
                top_tokens=[],
                token_scores=[] if include_tokens else None,
            )

        n_comment = sum(1 for z in zones if z == ZONE_COMMENT)
        n_free = sum(1 for z in zones if z != ZONE_FORCED)
        per_tok_probs: list[np.ndarray] = []
        per_tok_uni_probs: list[np.ndarray] = []

        if modality == "code":
            feats: Counter[str] = Counter()
            cmt_ids: list[int] = []

            # Collect free-choice features & score each token strictly within its free-choice zone
            prev_cmt_tid: int | None = None
            prev_str_tid: int | None = None
            for i, tid in enumerate(ids):
                z = zones[i]
                if z == ZONE_FORCED:
                    prev_cmt_tid = None
                    prev_str_tid = None
                    per_tok_probs.append(np.full(4, 0.25))
                    per_tok_uni_probs.append(np.full(4, 0.25))
                    continue

                if z == ZONE_COMMENT:
                    prev_str_tid = None
                    cmt_ids.append(tid)
                    k_u = f"c:{tid}"
                    feats[k_u] += 1
                    w_u = self.code_head.w_map.get(k_u)
                    w_b = None
                    if prev_cmt_tid is not None:
                        k_b = f"cb:{prev_cmt_tid},{tid}"
                        feats[k_b] += 1
                        w_b = self.code_head.w_map.get(k_b)
                    # Also check the rich text head for comment tokens!
                    wt_u = self.text_head.uni_map.get(tid)
                    vec = np.zeros(4, dtype=np.float64)
                    vec_u = np.zeros(4, dtype=np.float64)
                    has_w = False
                    if w_u is not None:
                        vec += w_u
                        vec_u += w_u
                        has_w = True
                    if w_b is not None:
                        vec += 0.35 * w_b
                        has_w = True
                    if wt_u is not None:
                        wt4 = (wt_u if self.text_head.labs == LABS else np.array([wt_u[0], wt_u[1], wt_u[2], 0.0])) * 0.65
                        vec += wt4
                        vec_u += wt4
                        has_w = True
                    per_tok_probs.append(_softmax(vec / self.code_head.token_temp) if has_w else np.full(4, 0.25))
                    per_tok_uni_probs.append(_softmax(vec_u / self.code_head.token_temp) if has_w else np.full(4, 0.25))
                    prev_cmt_tid = tid

                elif z == ZONE_STRING:
                    prev_cmt_tid = None
                    k_u = f"s:{tid}"
                    feats[k_u] += 1
                    w_u = self.code_head.w_map.get(k_u)
                    w_b = None
                    if prev_str_tid is not None:
                        k_b = f"sb:{prev_str_tid},{tid}"
                        feats[k_b] += 1
                        w_b = self.code_head.w_map.get(k_b)
                    if w_u is None and w_b is None:
                        per_tok_probs.append(np.full(4, 0.25))
                        per_tok_uni_probs.append(np.full(4, 0.25))
                    else:
                        v = (w_u if w_u is not None else np.zeros(4)) + (0.35 * w_b if w_b is not None else 0.0)
                        per_tok_probs.append(_softmax(v / self.code_head.token_temp))
                        per_tok_uni_probs.append(
                            _softmax(w_u / self.code_head.token_temp) if w_u is not None else np.full(4, 0.25)
                        )
                    prev_str_tid = tid

                elif z == ZONE_IDENT:
                    prev_cmt_tid = None
                    prev_str_tid = None
                    words = ident_words[i]
                    vec = np.zeros(4, dtype=np.float64)
                    hits = 0
                    for w in words:
                        k = f"i:{w}"
                        feats[k] += 1
                        ww = self.code_head.w_map.get(k)
                        if ww is not None:
                            vec += ww
                            hits += 1
                    for w1, w2 in zip(words, words[1:]):
                        feats[f"ib:{w1},{w2}"] += 1
                    if hits > 0:
                        p = _softmax((vec / math.sqrt(hits)) / self.code_head.token_temp)
                        per_tok_probs.append(p)
                        per_tok_uni_probs.append(p)
                    else:
                        per_tok_probs.append(np.full(4, 0.25))
                        per_tok_uni_probs.append(np.full(4, 0.25))

            code_logits, matched_code = self.code_head.score_features(feats)
            probs4 = _softmax(code_logits)

            # Low-evidence shrinkage toward `other` if file has almost no free-choice tokens
            if matched_code < 10:
                shrink = 0.65 * (1.0 - matched_code / 10.0)
                probs4 = probs4 * (1.0 - shrink)
                probs4[3] += shrink

            # Blend comment prose with high-accuracy text head when comments are present
            if len(cmt_ids) >= 15:
                cmt_logits, cmt_matched = self.text_head.score_ids(cmt_ids)
                if cmt_matched >= 10:
                    probs_cmt = self._expand_text_to_4labs(_softmax(cmt_logits), cmt_matched)
                    w_cmt = self.comment_blend_weight * min(1.0, len(cmt_ids) / 70.0)
                    probs4 = (1.0 - w_cmt) * probs4 + w_cmt * probs_cmt

            probs4 = probs4 / np.sum(probs4)
        else:
            txt_logits, txt_matched = self.text_head.score_ids(ids)
            probs4 = self._expand_text_to_4labs(_softmax(txt_logits), txt_matched)
            for i, tid in enumerate(ids):
                w_u = self.text_head.uni_map.get(tid)
                w_b = self.text_head.bi_map.get((ids[i - 1], tid)) if i > 0 else None
                if w_u is None and w_b is None:
                    per_tok_probs.append(np.full(4, 0.25))
                    per_tok_uni_probs.append(np.full(4, 0.25))
                else:
                    v = (w_u if w_u is not None else np.zeros(self.text_head.n_labs)) + (
                        0.35 * w_b if w_b is not None else 0.0
                    )
                    p_sub = _softmax(v / self.text_head.token_temp)
                    p4 = p_sub if self.text_head.labs == LABS else np.array([p_sub[0] * 0.85, p_sub[1] * 0.85, p_sub[2] * 0.85, 0.15])
                    per_tok_probs.append(p4)
                    if w_u is not None:
                        pu_sub = _softmax(w_u / self.text_head.token_temp)
                        per_tok_uni_probs.append(
                            pu_sub if self.text_head.labs == LABS else np.array([pu_sub[0] * 0.85, pu_sub[1] * 0.85, pu_sub[2] * 0.85, 0.15])
                        )
                    else:
                        per_tok_uni_probs.append(np.full(4, 0.25))

        # Summarize top free-choice driving tokens
        max_kl = math.log(4.0)
        generic_punct = {",", ".", ":", ";", "(", ")", "{", "}", "[", "]", " (", " )", " {", " }", " =", "=", "'", '"', " '", ' "', " the", " a", " of", " to", " in", " for", " is"}
        tok_driver: dict[str, tuple[float, int, str, np.ndarray, int]] = {}
        token_scores: list[TokenScore] | None = [] if include_tokens else None
        n_informative = 0

        for i in range(n_tokens):
            z = zones[i]
            p4 = per_tok_probs[i]
            pu4 = per_tok_uni_probs[i]
            strength = 0.0 if z == ZONE_FORCED else min(1.0, _kl_from_uniform(p4) / max_kl)
            uni_strength = 0.0 if z == ZONE_FORCED else min(1.0, _kl_from_uniform(pu4) / max_kl)
            top_idx = int(np.argmax(p4))
            top_lab = LABS[top_idx] if strength > 0.04 else "other"
            if strength > 0.08:
                n_informative += 1

            if token_scores is not None:
                token_scores.append(
                    TokenScore(
                        token=tok_strs[i],
                        token_id=ids[i],
                        zone=ZONE_NAMES[z],
                        probs={LABS[j]: round(float(p4[j]), 4) for j in range(4)},
                        top_lab=top_lab,
                        strength=round(strength, 4),
                    )
                )

            s = tok_strs[i]
            if z != ZONE_FORCED and uni_strength > 0.09 and s.lower() not in generic_punct and s.strip():
                u_lab = LABS[int(np.argmax(pu4))]
                prev = tok_driver.get(s)
                if prev is None:
                    tok_driver[s] = (uni_strength, 1, u_lab, pu4, z)
                else:
                    tok_driver[s] = (max(prev[0], uni_strength), prev[1] + 1, prev[2], prev[3], prev[4])

        top_tokens = [
            {
                "token": tok,
                "count": cnt,
                "top_lab": tlab,
                "strength": round(st, 3),
                "zone": ZONE_NAMES[zn],
                "probs": {LABS[j]: round(float(p[j]), 3) for j in range(4)},
            }
            for tok, (st, cnt, tlab, p, zn) in sorted(
                tok_driver.items(), key=lambda kv: (-kv[1][0] * math.log1p(kv[1][1]))
            )[:12]
        ]

        probs_dict = {LABS[j]: round(float(probs4[j]), 4) for j in range(4)}
        pred_idx = int(np.argmax(probs4))
        return FilePrediction(
            probs=probs_dict,
            predicted_lab=LABS[pred_idx],
            confidence=round(float(probs4[pred_idx]), 4),
            n_tokens=n_tokens,
            n_free_choice_tokens=n_free,
            n_comment_tokens=n_comment,
            n_informative_tokens=n_informative,
            top_tokens=top_tokens,
            token_scores=token_scores,
        )
