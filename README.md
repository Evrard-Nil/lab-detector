# lab-detector

A lightweight (~1.4 MB, CPU-only) per-token AI model lab attribution tool that estimates which lab (**Claude**, **Gemini**, **GPT**, or **Other / Human**) wrote the files in any repository—rendered like GitHub's **Languages** bar.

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
- **Compact & transparent:** ~1.4 MB `float16` sparse token weights (`numpy` + `tiktoken` only). Every token gets an inspectable 4-class probability `[P(Claude), P(Gemini), P(GPT), P(Other)]`.

## Distinctive Cross-Repo Tokens

| Lab | Code / Comment Tendencies | Prose / Docs Tendencies |
|---|---|---|
| **Claude** | Spaced em-dashes (` —`), JSDoc blocks (`/**`), Unicode arrows (` →`), conversational comment phrasing (`would`, `nothing`, `rather`, `every`) | Punctuation outside ASCII quotes (`".`, `",`), ellipses (` …`), checkmarks (` ✓`), conversational openers (`So`, `But`) |
| **Gemini** | ASCII arrows (` ->`) in comments, naming choices (`idx`, `repo`, `dir`, `reset`, `compile`, `real`) | Ampersands (` &`) in headings/bullets, parenthetical bold/italic (`)**`, `)*`, ` *(`), H4 headings (`####`), `cleanly` |
| **GPT** | Concise inline comments (rare JSDoc), formal test/message wording (`evidence`, `decision`, `original`, `retained`) | Typographic curly quotes & apostrophes (`’ll`, `’m`, `’s`, ` “`, `”`), formal connectives (`Consequently`, `nevertheless`, `retain`) |
| **Other / Human** | Block comments (`/*`), `TODO` comments, classic naming (`builder`, `my`, `equals`, `bar`) & low-signal fallback | Low-confidence uncertainty shrinkage to `Other` |

## Benchmarks (Strict Zero-Shot Unseen Repos)

Trained on ~82,000 deduplicated single-lab code and prose samples across 52 repositories (including pre-2023 human-written commits for `Other`), evaluated strictly zero-shot on completely held-out repositories:

- **Text / Docs / Prose:** **93.8% accuracy** (`0.928` macro F1; in-repo held-out **95.8%**)
- **Code (4-class, free-choice tokens only):** **59.0% accuracy** (`0.539` macro F1 vs. 25% random; in-repo held-out **72.7%**)

> **Caveat:** Stylometric attribution is a probabilistic indicator—strong on docs, comments, and multi-file repositories, and intentionally conservative on short or boilerplate files (which roll into `Other`). Treat it like GitHub's Languages bar, not forensic proof or a blocking CI gate.

## Auto-Updating GitHub Action Badge

Because the model is ~1.4 MB and scans a typical repo in a couple of seconds on CPU, you can keep a live **AI Labs** card in your README using `.github/workflows/ai-labs.yml` (runs on push to `main`, never blocks PRs):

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

## License

MIT
