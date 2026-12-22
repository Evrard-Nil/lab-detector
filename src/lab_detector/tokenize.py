"""Free-choice tokenization: separates syntax-forced code from model-chosen tokens.

Zones for code files:
  - ZONE_FORCED (0): import/use lines, language keywords, primitive types, operators, brackets, indentation
  - ZONE_COMMENT (1): comments & docstrings (100% free choice)
  - ZONE_STRING (2): human-facing string literals such as test names, error messages, UI copy (free choice)
  - ZONE_IDENT (3): free-choice identifier tokens outside imports/keywords (split into camel/snake words)
  - ZONE_TEXT (4): prose / markdown / docs files (100% free choice)
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import tiktoken

ZONE_FORCED = 0
ZONE_COMMENT = 1
ZONE_STRING = 2
ZONE_IDENT = 3
ZONE_TEXT = 4

ZONE_NAMES = {
    ZONE_FORCED: "syntax",
    ZONE_COMMENT: "comment",
    ZONE_STRING: "string",
    ZONE_IDENT: "identifier",
    ZONE_TEXT: "text",
}

CODE_EXT_TO_LANG: dict[str, str] = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "jsx",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".py": "python",
    ".rs": "rust",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".css": "css",
    ".scss": "scss",
    ".html": "html",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".go": "go",
    ".dart": "dart",
    ".rb": "ruby",
    ".java": "java",
    ".kt": "kotlin",
    ".swift": "swift",
    ".hs": "haskell",
    ".vue": "vue",
    ".svelte": "svelte",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".graphql": "graphql",
    ".gql": "graphql",
    ".prisma": "prisma",
    ".dockerfile": "dockerfile",
}
DOC_EXTS = {".md", ".mdx", ".rst", ".txt"}

HASH_COMMENT_LANGS = {"python", "shell", "yaml", "ruby", "toml", "dockerfile"}
SQL_COMMENT_LANGS = {"sql", "haskell"}

# Syntax-forced keywords, stdlib types, test harness primitives, and HTML/UI tag primitives.
FORCED_KEYWORDS: frozenset[str] = frozenset(
    {
        # Control flow, declarations, modifiers
        "if", "else", "elif", "for", "while", "do", "loop", "match", "switch", "case", "default",
        "break", "continue", "return", "yield", "pass", "goto", "defer", "select", "go", "fallthrough",
        "try", "catch", "except", "finally", "throw", "throws", "raise", "panic", "assert",
        "fn", "func", "function", "def", "lambda", "class", "struct", "enum", "union", "trait", "impl",
        "interface", "type", "typedef", "protocol", "extension", "mixin", "record", "namespace", "module", "mod",
        "const", "let", "var", "val", "mut", "ref", "static", "final", "readonly", "volatile", "extern", "inline",
        "pub", "public", "private", "protected", "internal", "open", "abstract", "virtual", "override", "sealed",
        "async", "await", "sync", "move", "unsafe", "dyn", "where", "as", "is", "in", "of", "from", "import",
        "export", "use", "require", "include", "package", "crate", "super", "self", "this", "new", "delete",
        "typeof", "instanceof", "sizeof", "keyof", "infer", "extends", "implements", "with", "using", "begin", "end",
        "and", "or", "not", "xor", "true", "false", "null", "nil", "none", "undefined", "nan", "inf", "void",
        # Primitives & ubiquitous standard library types
        "bool", "boolean", "int", "uint", "float", "double", "char", "byte", "short", "long", "number", "string",
        "str", "bytes", "any", "unknown", "never", "object", "symbol", "bigint",
        "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize", "f32", "f64",
        "vec", "box", "arc", "rc", "cell", "refcell", "mutex", "rwlock", "pin", "cow",
        "option", "some", "result", "ok", "err", "error", "promise", "future", "stream", "task",
        "array", "list", "dict", "map", "hashmap", "btreemap", "set", "hashset", "btreeset", "tuple", "pair",
        "partial", "required", "pick", "omit", "readonlyarray", "date", "regexp", "json", "math",
        "console", "window", "document", "process", "global", "std", "core", "alloc", "fmt", "io", "os", "sys",
        "len", "cap", "make", "append", "print", "println", "eprintln", "format", "write", "writeln", "todo", "unimplemented",
        "derive", "cfg", "allow", "test", "bench", "tokio", "serde", "clone", "copy", "debug", "eq", "ord",
        # Ubiquitous test / SQL / HTML / Flutter syntax words
        "describe", "it", "expect", "beforeeach", "aftereach", "beforeall", "afterall", "vi", "jest", "pytest",
        "insert", "into", "values", "update", "create", "table", "alter", "drop", "join", "left", "right",
        "inner", "outer", "on", "group", "order", "by", "limit", "offset", "having", "distinct", "exists",
        "between", "like", "ilike", "primary", "foreign", "key", "references", "constraint", "unique", "check",
        "coalesce", "cast", "when", "then", "returning", "cascade",
        "div", "span", "button", "input", "form", "label", "section", "header", "footer", "main", "nav", "ul", "li",
        "href", "src", "alt", "classname", "style", "onclick", "onchange", "children", "props",
        "widget", "build", "state", "statelesswidget", "statefulwidget",
        # Single-letter or trivial filler words
        "get", "set", "has", "add", "to", "be", "id", "the", "a", "an", "of", "at", "by",
    }
)

IMPORT_LINE_RE = re.compile(
    r"^\s*(?:import\b|export\s+\*|export\s*\{|use\s+|pub\s+use\s+|from\s+\S+\s+import\b|#include\b|package\s+|require\s*\(|mod\s+\w+\s*;)"
)

_C_LIKE_SCAN = re.compile(
    r'(?P<str>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`)'
    r"|(?P<cmt>/\*[\s\S]*?\*/|//[^\n]*)",
    re.MULTILINE,
)
_RUST_SCAN = re.compile(
    r'(?P<str>r#+"[\s\S]*?"#+|"(?:\\.|[^"\\])*")'
    r"|(?P<cmt>/\*[\s\S]*?\*/|//[^\n]*)",
    re.MULTILINE,
)
_PY_LIKE_SCAN = re.compile(
    r'(?P<doc>"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')'
    r'|(?P<str>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<cmt>#[^\n]*)",
    re.MULTILINE,
)
_HASH_ONLY_SCAN = re.compile(
    r'(?P<str>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<cmt>#[^\n]*)",
    re.MULTILINE,
)
_SQL_SCAN = re.compile(
    r"(?P<str>'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")"
    r"|(?P<cmt>/\*[\s\S]*?\*/|--[^\n]*)",
    re.MULTILINE,
)

IDENT_SPAN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


@lru_cache(maxsize=1)
def get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def detect_modality_and_lang(file_path: str | Path) -> tuple[str | None, str | None]:
    name = Path(file_path).name.lower()
    if name == "dockerfile":
        return "code", "dockerfile"
    if name == "makefile":
        return "code", "makefile"
    ext = Path(name).suffix
    if ext in CODE_EXT_TO_LANG:
        return "code", CODE_EXT_TO_LANG[ext]
    if ext in DOC_EXTS:
        return "text", "markdown" if ext in (".md", ".mdx") else "text"
    return None, None


def split_identifier_words(ident: str) -> list[str]:
    """Split camelCase/snake_case identifier into lowercase free-choice sub-words."""
    out: list[str] = []
    for seg in ident.split("_"):
        if not seg:
            continue
        for sub in CAMEL_SPLIT_RE.findall(seg):
            low = sub.lower()
            if len(low) >= 2 and not low.isdigit() and low not in FORCED_KEYWORDS:
                out.append(low)
    return out


def _is_human_facing_string(raw_inner: str) -> bool:
    if len(raw_inner) < 8 or " " not in raw_inner:
        return False
    s = raw_inner.strip()
    if s.startswith(("http://", "https://", "/", "./", "../", "@", "SELECT ", "INSERT ", "UPDATE ", "DELETE ", "CREATE ")):
        return False
    # Must contain at least two alphabetic words
    alpha_words = re.findall(r"[A-Za-z]{2,}", s)
    return len(alpha_words) >= 2


def segment_code_spans(text: str, language: str = "") -> list[tuple[int, int, int, list[str]]]:
    """Return sorted non-overlapping (start, end, zone, ident_words) spans for free-choice zones in code.

    Everything outside these spans is ZONE_FORCED (imports, keywords, brackets, operators, whitespace).
    """
    lang = (language or "").lower()
    if lang == "python":
        scanner = _PY_LIKE_SCAN
    elif lang == "rust":
        scanner = _RUST_SCAN
    elif lang in HASH_COMMENT_LANGS:
        scanner = _HASH_ONLY_SCAN
    elif lang in SQL_COMMENT_LANGS:
        scanner = _SQL_SCAN
    else:
        scanner = _C_LIKE_SCAN

    # Compute character ranges of single- and multi-line import/use blocks (masked as forced syntax)
    import_ranges: list[tuple[int, int]] = []
    pos = 0
    in_ml_import = False
    ml_brace_depth = 0
    for line in text.splitlines(keepends=True):
        st_l = pos
        en_l = pos + len(line)
        pos = en_l
        if in_ml_import:
            import_ranges.append((st_l, en_l))
            ml_brace_depth += line.count("{") - line.count("}") + line.count("(") - line.count(")")
            if ml_brace_depth <= 0 or ";" in line:
                in_ml_import = False
                ml_brace_depth = 0
        elif IMPORT_LINE_RE.match(line):
            import_ranges.append((st_l, en_l))
            delta = line.count("{") - line.count("}") + line.count("(") - line.count(")")
            if delta > 0:
                in_ml_import = True
                ml_brace_depth = delta

    def _in_import(idx: int) -> bool:
        for a, b in import_ranges:
            if a <= idx < b:
                return True
            if a > idx:
                break
        return False

    spans: list[tuple[int, int, int, list[str]]] = []
    covered: list[tuple[int, int]] = []

    for m in scanner.finditer(text):
        st, en = m.start(), m.end()
        covered.append((st, en))
        gd = m.groupdict()
        if gd.get("cmt") is not None or gd.get("doc") is not None:
            spans.append((st, en, ZONE_COMMENT, []))
        elif gd.get("str") is not None and not _in_import(st):
            raw_inner = m.group(0)[1:-1]
            if _is_human_facing_string(raw_inner):
                # Exclude surrounding quotes so only inner text is scored
                spans.append((st + 1, en - 1, ZONE_STRING, []))

    # Scan uncovered non-import regions for free-choice identifiers
    cov_idx = 0
    n_cov = len(covered)
    for m in IDENT_SPAN_RE.finditer(text):
        st, en = m.start(), m.end()
        while cov_idx < n_cov and covered[cov_idx][1] <= st:
            cov_idx += 1
        if cov_idx < n_cov and covered[cov_idx][0] < en and covered[cov_idx][1] > st:
            continue
        if _in_import(st):
            continue
        ident = m.group(0)
        if ident.lower() in FORCED_KEYWORDS:
            continue
        words = split_identifier_words(ident)
        if words:
            spans.append((st, en, ZONE_IDENT, words))

    spans.sort(key=lambda x: x[0])
    return spans


def tokenize_free_choice(
    text: str,
    modality: str = "code",
    language: str = "",
    max_tokens: int | None = None,
) -> tuple[list[int], list[str], list[int], list[list[str]]]:
    """Tokenize into (token_ids, token_strs, zones, ident_words_per_token).

    For `text` modality, every token has ZONE_TEXT.
    For `code` modality, only comments, human-facing strings, and non-keyword non-import identifiers
    receive active zones; all forced syntax tokens get ZONE_FORCED.
    """
    enc = get_encoding()
    ids = enc.encode(text, disallowed_special=())
    if max_tokens is not None and len(ids) > max_tokens:
        ids = ids[:max_tokens]

    tok_strs = [enc.decode_single_token_bytes(tid).decode("utf-8", errors="replace") for tid in ids]

    if modality != "code":
        return ids, tok_strs, [ZONE_TEXT] * len(ids), [[] for _ in ids]

    spans = segment_code_spans(text, language)
    if not spans:
        return ids, tok_strs, [ZONE_FORCED] * len(ids), [[] for _ in ids]

    zones: list[int] = []
    ident_words: list[list[str]] = []
    char_pos = 0
    s_idx = 0
    n_spans = len(spans)

    for s in tok_strs:
        tok_start = char_pos
        tok_end = char_pos + len(s)
        char_pos = tok_end

        while s_idx < n_spans and spans[s_idx][1] <= tok_start:
            s_idx += 1

        if s_idx < n_spans and spans[s_idx][0] < tok_end and spans[s_idx][1] > tok_start:
            _, _, z, words = spans[s_idx]
            zones.append(z)
            if z == ZONE_IDENT:
                # Extract sub-words specifically overlapping this token piece (or parent ident words if short subword)
                local_words = split_identifier_words(s)
                ident_words.append(local_words if local_words else words)
            else:
                ident_words.append([])
        else:
            zones.append(ZONE_FORCED)
            ident_words.append([])

    return ids, tok_strs, zones, ident_words


def is_typography_or_comment_marker(tok_str: str) -> bool:
    """True for free-choice typography/comment markers (em-dash, arrows, curly quotes, JSDoc, checkmarks)."""
    if not tok_str:
        return False
    if any(ord(ch) > 127 for ch in tok_str):
        return True
    s = tok_str.strip()
    if s in ("/**", "*/", "//", "///", "/*", "---", "====", "####", "###", "*"):
        return True
    return False
