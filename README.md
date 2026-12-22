# lab-detector

A lightweight (~3.0 MB, CPU-only) per-token AI model lab attribution tool that estimates which lab (**Claude**, **Gemini**, **GPT**, or **Other / Human**) wrote the files in any repository—rendered like GitHub's **Languages** bar.

<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/ai-labs.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/ai-labs-light.svg">
    <img alt="AI Labs breakdown" src=".github/ai-labs.svg">
  </picture>
</p>

## Quick Start (Zero Install via `uvx`)

Run directly on any local repository or single file—no API keys, no GPU, no cloning needed:

```bash
# Terminal GitHub-style stacked bar + directory breakdown
uvx --from git+https://github.com/Evrard-Nil/lab-detector lab-detector /path/to/your/repo

# Generate embeddable GitHub-style SVG cards (dark & light)
uvx --from git+https://github.com/Evrard-Nil/lab-detector lab-detector . --svg ai-labs.svg
uvx --from git+https://github.com/Evrard-Nil/lab-detector lab-detector . --svg ai-labs-light.svg --theme light

# Launch the interactive local web UI (per-file & per-token heatmap + paste scratchpad + distinctive tokens)
uvx --from git+https://github.com/Evrard-Nil/lab-detector lab-detector . --serve --port 8765

# Inspect per-token probabilities on a single file in your terminal
uvx --from git+https://github.com/Evrard-Nil/lab-detector lab-detector path/to/file.ts

# Print cross-repo lab-distinctive tokens
uvx --from git+https://github.com/Evrard-Nil/lab-detector lab-detector --top-tokens
```

## How It Works

Instead of scoring forced language syntax (like `use`, `const`, `pub`, `if`, brackets, or `import` statements, which are dictated by the programming language rather than the model), `lab-detector` scores **only free-choice tokens**:

- **In code files:** comments and docstrings, human-facing string literals (test names, error/log messages, UI copy), and free-choice identifier naming sub-words (split across camelCase/snake_case, excluding keywords, primitive types, and single-/multi-line import/use blocks).
- **In docs / Markdown / prose:** all `cl100k_base` BPE unigrams and contextual bigrams.
- **Cross-project vocabulary gating:** tokens only enter the model vocabulary if they appear across multiple independent projects (or are universal typography/comment markers), stripping project-specific domain nouns so the model transfers to unseen repositories.
- **Compact & transparent:** ~3.0 MB `float16` sparse token weights (`numpy` + `tiktoken` only). Every token gets an inspectable 4-class probability `[P(Claude), P(Gemini), P(GPT), P(Other)]` across both code and prose/docs.

## Distinctive Cross-Repo Tokens

| Lab | Code / Comment Tendencies | Prose / Docs Tendencies |
|---|---|---|
| **Claude** | Spaced em-dashes (` —`), JSDoc blocks (` *`, `/**`), backticks in comments (`` ` ``), conversational comment phrasing (`'s`, `so`, `would`, `nothing`, `every`) | Punctuation outside ASCII quotes (`".`), conversational phrasing (`nothing`, `own`, `says`, `shows`, `holds`) |
| **Gemini** | Naming choices (`repo`, `idx`, `area`, `prep`, `reset`, `outputs`, `spy`, `ws`, `stub`) and ASCII arrows (` ->`) | Ampersands (` &`) in headings/bullets, parenthetical bold/code (`)**`, ` (`), `cleanly` |
| **GPT** | Printf-style formatting (` %`, `=%`), formal test/message wording (`evidence`, `repair`, `fatal`, `maximum`, `requires`, `directory`) | Typographic curly quotes & apostrophes (`’s`, `’ll`, ` “`), GitHub line-range links (`/blob`, `-L`), formal connectives (`retain`, `reference`) |
| **Other / Human** | Classic OSS comment/naming patterns (`TODO`, `foo`, `ast`, `expr`, `https://`, `/issues` links) & low-signal fallback | Pre-LLM OSS docs patterns (`http`, `/master` links, `.org`, `API`, raw HTML tags) |

## Benchmarks (Strict Zero-Shot Unseen Repos)

Trained on ~121,000 deduplicated single-lab code and prose samples across 75+ repositories (including 8 pre-2022 open-source repositories for human-written `Other` code and docs), evaluated strictly zero-shot on 12 completely held-out repositories:

- **Text / Docs / Prose (4-class):** **87.9% accuracy** (`0.863` macro F1; in-repo held-out **94.5%**; unseen `Other` human docs F1 **0.812**)
- **Code (4-class, free-choice tokens only):** **66.6% accuracy** (`0.560` macro F1 vs. 25% random; in-repo held-out **74.8%**)

> **Caveat:** Stylometric attribution is a probabilistic indicator—strong on docs, comments, and multi-file repositories, and intentionally conservative on short or boilerplate files (which roll into `Other`). Treat it like GitHub's Languages bar, not forensic proof or a blocking CI gate.

## Auto-Updating GitHub Action Badge

Because the model is ~3.0 MB and scans a typical repo in a couple of seconds on CPU, you can keep a live **AI Labs** card in your README using `.github/workflows/ai-labs.yml` (runs on push to `main`, never blocks PRs):

```yaml
name: Update AI Labs Card
on:
  push:
    branches: [main]
permissions:
  contents: write
jobs:
  ai-labs:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - run: |
          uvx --from git+https://github.com/Evrard-Nil/lab-detector lab-detector . --svg .github/ai-labs.svg --theme dark
          uvx --from git+https://github.com/Evrard-Nil/lab-detector lab-detector . --svg .github/ai-labs-light.svg --theme light
      - run: |
          if ! git diff --quiet -- .github/ai-labs*.svg; then
            git config user.name "github-actions[bot]"
            git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
            git add .github/ai-labs*.svg
            git commit -m "chore: update AI Labs SVG card"
            git push
          fi
```

Then embed it in your `README.md` with automatic dark/light theme switching:

```markdown
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/ai-labs.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/ai-labs-light.svg">
  <img alt="AI Labs" src=".github/ai-labs.svg">
</picture>
```

## Train & Run the 32M Causal Prefix Transformer (Colab + Neural Studio)

Want to run the next-generation **Ettin-Decoder-32M** hierarchical causal transformer (**5 labs**, **30 model-family prototypes**, lossless `fp16`-weight ONNX running in ~20 ms on Mac CPU, **91–93% prose / 73–76% code** held-out accuracy) with the interactive **Neural Causal Studio** (live token-by-token reading replay, causal belief river, 2D Style Constellation + live trajectory trail, 30×30 Style DNA cosine-similarity matrix, and neural repo scanner)?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Evrard-Nil/lab-detector/blob/main/notebooks/train_ettin_32m_colab.ipynb)

```bash
# Install optional ONNX runtime extra and launch the Neural Causal Studio
uv sync --extra neural
uv run lab-detector . --neural /path/to/onnx_bundle --serve --port 8765
```

## License

MIT
