#!/usr/bin/env python3
"""rdk_log_tokens.py - how many Inkling 2 tokens your RDK logs are, what pre-filtering would save, and a compact
digest of them for an LLM worker.

Counts tokens with the model's own tokenizer (tokenizer.json of thinkingmachines/Inkling-2-Mini, public on
Hugging Face, ~26 MB), then gives planning figures for a "worker" model that reads the logs and hands a
planner model the 20-100 lines that matter:

  * tokens in total and per line (mean / median / p90 / p99 / max), per file;
  * what deterministic pre-filtering would leave: timestamps stripped, exact duplicates dropped, one example
    per line template, lines with error / warning / failure words;
  * the most expensive line templates (where the tokens go);
  * prefill time at the speeds you give, and the answer's decode cost: the selected lines written out
    verbatim versus only their line numbers;
  * the KV cache of Inkling-2-Mini for one context holding everything, and the number of chunks.

With --digest OUTDIR it also writes, for every log stream, a compact digest for the model to read:

  * frequent line templates (--spam-count or more lines of one template in a file, or matching --drop) are
    taken out of the body; the file's header lists each with its count, line and time range, and a
    "[suppressed ...]" marker stands at its first line in the body;
  * timestamps and [tid=N] are removed from the lines; every body line starts with its ORIGINAL line number,
    so the planner can go back to the source (sed -n 'A,Bp' file);
  * identical lines are folded into their first one: "[xN, last L.. @time]";
  * a template with more than --max-variants different lines keeps the first ones, then one marker;
  * lines longer than --max-line-chars are cut;
  * the body is split into about --blocks blocks, each opened by "=== Bnn | L..L | time .. time ===", and
    the header has the block table: read from the block of the problem's time, then go back block by block.

  OUTDIR also gets index.txt (every digest with its size and time span) and templates.tsv (every line
  template of the run with a stable id - a hash of the template - its count, tokens, and where it was
  suppressed), for you, for the planner, and to compare two runs (an incident against a reproduction).

Token counts are exact for the tokenizer used; times and KV sizes are planning estimates.

Setup (Ubuntu 23.04+ refuses a plain `pip install`; a private folder needs no venv):
  pip3 install --target "$HOME/pylibs/rdk" --no-deps tokenizers
  export PYTHONPATH="$HOME/pylibs/rdk"       # (or run inside a venv: pip install tokenizers)

Examples:
  python3 rdk_log_tokens.py --download /rdklogs/logs/          # fetch tokenizer.json once into ~/.cache, count
  python3 rdk_log_tokens.py logs.tgz --digest out/             # count, and write the digests into out/
  python3 rdk_log_tokens.py logs/ --digest out/ --no-stats --drop 'lvl=DEBUG' --keep 'lvl=(ERROR|FATAL)'
  python3 rdk_log_tokens.py --tokenizer ./tokenizer.json logs.tgz --json report.json

Inputs: files, directories (recursive), single-file .gz / .bz2 / .xz, and .tar / .tgz / .tar.gz / .tar.bz2 /
.tar.xz / .zip archives (members are read in memory - nothing is extracted to disk; .gz / .bz2 / .xz members
inside an archive are opened too). Files that look binary (a NUL byte in the first 8 KB) are skipped.
"""
from __future__ import annotations

import argparse
import bz2
import glob
import gzip
import hashlib
import json
import lzma
import os
import re
import shutil
import statistics
import sys
import tarfile
import urllib.request
import zipfile
from array import array
from collections import Counter
from dataclasses import dataclass

DEFAULT_REPO = "thinkingmachines/Inkling-2-Mini"
HF_URL = "https://huggingface.co/{repo}/resolve/main/tokenizer.json"
CACHE_DIR = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "rdk_log_tokens")

# Inkling-2-Mini's KV cache that grows with the context: the 8 full-attention layer visits (of 48; the others use a
# 1024-token sliding window, a small constant not counted here) x 8 K/V heads x head dim 128 x (K + V):
# 32 KiB a token in FP16, 16 KiB in FP8 (project-maya docs/INKLING2.md, section 8).
KV_BYTES_PER_TOKEN = {"fp8": 16 * 1024, "fp16": 32 * 1024}
TRAINED_CONTEXT = 1_048_576

TAR_SUFFIXES = (".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
BATCH_LINES = 8192

# Leading prefixes that carry little for finding a cause but cost tokens (applied up to 3 times, so
# "<12>Nov 29 10:23:45 201129-10:23:45.123456 ..." loses all three).
TS_PREFIX = re.compile(
    r"""^\s*(?:
        <\d{1,3}>                                                        # syslog priority
      | \d{6}-\d{2}:\d{2}:\d{2}(?:\.\d+)?                                # RDK: 201129-10:23:45.123456
      | \d{4}[-/.]\d{2}[-/.]\d{2}[T\s_]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?
            (?:Z|[+-]\d{2}:?\d{2})?                                      # ISO-like
      | \d{4}\s+[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?    # 2026 Nov 29 10:23:45
      | [A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?            # Nov 29 10:23:45 (syslog)
      | \[\s*\d+(?:\.\d+)?\]                                             # [ 1234.567890] uptime / kernel
      | \d{10}(?:\.\d+)?(?=\s)                                           # epoch seconds
    )[\s:,|-]*""",
    re.X,
)
# A wall-clock timestamp anywhere near the start of a line (after a tag such as "[OneWifi] ").
TS_ANY = re.compile(
    r"""(?<![\d:])(?:
        \d{6}-\d{2}:\d{2}:\d{2}(?:\.\d+)?
      | \d{4}[-/.]\d{2}[-/.]\d{2}[T\s_]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?
      | \d{4}\s+[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?
      | [A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?
    )(?!\d)""",
    re.X,
)
TS_SCAN_CHARS = 96
TID_FIELD = re.compile(r"\s*\[tid=\d+\]")
FRACTION = re.compile(r"[.,]\d+")
CLOCK = re.compile(r"\d{2}:\d{2}:\d{2}")
# Aggressive templating (one example per template = a lower bound for what a smart pre-filter could keep).
TEMPLATE_SUBS = [
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b"), "<MAC>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "0x#"),
    (re.compile(r"\b[0-9a-fA-F]{12,}\b"), "<HEX>"),
    (re.compile(r"\d+"), "#"),
]
LEVEL_WORDS = re.compile(
    r"\b(?:error|err|fatal|crit(?:ical)?|alert|emerg|warn(?:ing)?|fail(?:ed|ure|s)?|panic|time(?:d ?)?out|"
    r"exception|assert(?:ion)?|segfault|crash(?:ed)?|core ?dump|abort(?:ed)?|reboot(?:ing)?)\b",
    re.I,
)


class BinaryInput(Exception):
    pass


# ---------------------------------------------------------------------------------------------------- tokenizer
class TokenCounter:
    """Counts tokens of a batch of strings, without special tokens (the text as it sits inside a prompt)."""

    def __init__(self, args: argparse.Namespace):
        if args.approx_o200k:
            try:
                import tiktoken
            except ImportError:
                sys.exit("--approx-o200k needs tiktoken: pip install tiktoken")
            self._enc = tiktoken.get_encoding("o200k_base")
            self.exact = False
            self.desc = ("tiktoken o200k_base - an APPROXIMATION: Inkling 2 has its own BPE vocabulary and on "
                         "log-like text usually gives more tokens than o200k (it splits '_' and '=' more often)")
            return
        try:
            from tokenizers import Tokenizer
        except ImportError:
            sys.exit("the tokenizers package is missing. On Ubuntu 23.04+ (no venv needed):\n"
                     '  pip3 install --target "$HOME/pylibs/rdk" --no-deps tokenizers\n'
                     '  export PYTHONPATH="$HOME/pylibs/rdk"\n'
                     "(or pip install tokenizers inside a venv; or run with --approx-o200k)")
        path = resolve_tokenizer_path(args)
        tok = Tokenizer.from_file(path)
        tok.no_truncation()
        tok.no_padding()
        self._tok = tok
        self.exact = True
        self.desc = f"{path} (vocabulary {tok.get_vocab_size(with_added_tokens=True):,} tokens) - exact"

    def counts(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        if not self.exact:
            return [len(ids) for ids in self._enc.encode_ordinary_batch(texts)]
        return [len(e.ids) for e in self._tok.encode_batch(texts, add_special_tokens=False)]

    def count(self, text: str) -> int:
        return self.counts([text])[0]


def resolve_tokenizer_path(args: argparse.Namespace) -> str:
    if args.tokenizer:
        p = args.tokenizer
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if not os.path.isfile(p):
            sys.exit(f"no tokenizer.json at {args.tokenizer}")
        return p
    cached = os.path.join(CACHE_DIR, args.repo.replace("/", "__"), "tokenizer.json")
    if os.path.isfile(cached):
        return cached
    if args.download:
        download_tokenizer(args.repo, cached)
        return cached
    sys.exit("no tokenizer: pass --tokenizer PATH (tokenizer.json or its folder), or --download to fetch "
             f"tokenizer.json (~26 MB) of {args.repo} from huggingface.co into {os.path.dirname(cached)}, "
             "or --approx-o200k for a rough count")


def download_tokenizer(repo: str, dest: str) -> None:
    url = HF_URL.format(repo=repo)
    print(f"downloading {url} ...", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": "rdk-log-tokens/1.1"})
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    try:
        with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        with open(part, encoding="utf-8") as f:
            model_type = (json.load(f).get("model") or {}).get("type")
        if model_type != "BPE":
            sys.exit(f"{url} did not return a BPE tokenizer.json (model type: {model_type})")
        os.replace(part, dest)
    finally:
        if os.path.exists(part):
            os.remove(part)


# ---------------------------------------------------------------------------------------------------- inputs
def _wrap_compressed(name: str, f):
    low = name.lower()
    if low.endswith(".gz"):
        return gzip.GzipFile(fileobj=f)
    if low.endswith(".bz2"):
        return bz2.BZ2File(f)
    if low.endswith(".xz"):
        return lzma.LZMAFile(f)
    return f


def iter_sources(paths: list[str]):
    """(display name, binary file object) for every log stream under the given paths."""
    expanded: list[str] = []
    for p in paths:
        if os.path.exists(p):
            expanded.append(p)
        else:
            hits = sorted(glob.glob(p, recursive=True))
            if not hits:
                print(f"warning: {p}: not found", file=sys.stderr)
            expanded.extend(hits)
    for p in expanded:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs.sort()
                for fn in sorted(files):
                    yield from _open_path(os.path.join(root, fn))
        else:
            yield from _open_path(p)


def _open_path(path: str):
    low = path.lower()
    if low.endswith(TAR_SUFFIXES):
        with tarfile.open(path, "r:*") as tf:
            for m in tf:
                if m.isfile():
                    f = tf.extractfile(m)
                    if f is not None:
                        yield f"{path}!{m.name}", _wrap_compressed(m.name, f)
    elif low.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if not info.is_dir():
                    with zf.open(info) as f:
                        yield f"{path}!{info.filename}", _wrap_compressed(info.filename, f)
    else:
        with open(path, "rb") as raw:
            yield path, _wrap_compressed(path, raw)


def iter_lines(f, encoding: str):
    first = f.read(65536)
    if b"\x00" in first[:8192]:
        raise BinaryInput()
    pending = first
    while True:
        parts = pending.split(b"\n")
        pending = parts.pop()
        for raw in parts:
            yield raw.decode(encoding, "replace").rstrip("\r")
        chunk = f.read(1 << 20)
        if not chunk:
            break
        pending += chunk
    if pending:
        yield pending.decode(encoding, "replace").rstrip("\r")


# ---------------------------------------------------------------------------------------------------- line parts
def split_ts(line: str) -> tuple[str, str | None]:
    """The line without its timestamp(s) and syslog / uptime prefixes, and the wall-clock timestamp found."""
    ts = None
    for _ in range(3):
        m = TS_PREFIX.match(line)
        if not m or m.end() == 0:
            break
        if ts is None:
            mt = TS_ANY.search(line, 0, m.end())
            if mt:
                ts = mt.group(0)
        line = line[m.end():]
    if ts is None:
        m = TS_ANY.search(line, 0, TS_SCAN_CHARS)
        if m:
            ts = m.group(0)
            left, right = line[:m.start()].rstrip(), line[m.end():].lstrip()
            line = f"{left} {right}" if left and right else (left or right)
    return line, ts


def short_ts(ts: str | None) -> str:
    return FRACTION.sub("", ts) if ts else "?"


def template_of(line: str) -> str:
    for rx, rep in TEMPLATE_SUBS:
        line = rx.sub(rep, line)
    return line


def template_id(template: str) -> str:
    return hashlib.sha1(template.encode("utf-8", "replace")).hexdigest()[:8]


@dataclass
class FileStat:
    name: str
    lines: int = 0
    tokens: int = 0
    bytes: int = 0


# ---------------------------------------------------------------------------------------------------- statistics
class Analysis:
    def __init__(self, counter: TokenCounter, digester: "Digester | None" = None):
        self.c = counter
        self.digester = digester
        self.files: list[FileStat] = []
        self.skipped: list[tuple[str, str]] = []
        self.line_tokens = array("I")
        self.total_exact = 0
        self.empty_lines = 0
        self.stripped_tokens = 0
        self.dedup_tokens = 0
        self._seen: set[int] = set()
        self.templates: dict[str, list] = {}  # template -> [count, tokens, tokens of first example, example]
        self.level_lines = 0
        self.level_tokens = 0

    def add_stream(self, name: str, f, encoding: str) -> None:
        try:
            lines = list(iter_lines(f, encoding))
        except BinaryInput:
            self.skipped.append((name, "binary"))
            return
        except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile, lzma.LZMAError) as e:
            self.skipped.append((name, f"unreadable: {e}"))
            return
        if not lines:
            return
        st = FileStat(name)
        counts: list[int] = []
        for i in range(0, len(lines), BATCH_LINES):
            counts.extend(self._batch(lines[i:i + BATCH_LINES], st))
        self.files.append(st)
        if self.digester is not None:
            self.digester.add(name, lines, counts)

    def _batch(self, lines: list[str], st: FileStat) -> list[int]:
        texts = [ln + "\n" for ln in lines]
        counts = self.c.counts(texts)
        self.total_exact += self.c.count("".join(texts))  # (one text: merges across line ends counted right)
        self.line_tokens.extend(counts)
        st.lines += len(lines)
        st.tokens += sum(counts)
        st.bytes += sum(len(t.encode("utf-8", "replace")) for t in texts)

        stripped = [split_ts(ln)[0] for ln in lines]
        s_counts = self.c.counts([s + "\n" for s in stripped])
        self.stripped_tokens += sum(s_counts)
        for ln, s, n_raw, n_s in zip(lines, stripped, counts, s_counts):
            if not ln.strip():
                self.empty_lines += 1
            h = hash(TID_FIELD.sub("", s))
            if h not in self._seen:
                self._seen.add(h)
                self.dedup_tokens += n_s
            t = template_of(s)
            rec = self.templates.get(t)
            if rec is None:
                self.templates[t] = [1, n_raw, n_s, ln[:200]]
            else:
                rec[0] += 1
                rec[1] += n_raw
            if LEVEL_WORDS.search(ln):
                self.level_lines += 1
                self.level_tokens += n_raw
        return counts


# ---------------------------------------------------------------------------------------------------- digest
def _rules(patterns: list[str] | None, files: list[str] | None) -> list[re.Pattern]:
    out = []
    for p in patterns or []:
        out.append(re.compile(p))
    for fn in files or []:
        with open(fn, encoding="utf-8") as f:
            for raw in f:
                p = raw.strip()
                if p and not p.startswith("#"):
                    out.append(re.compile(p))
    return out


def _safe_name(stream_name: str) -> str:
    base = re.split(r"[/\\!]", stream_name)[-1]
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")[:80]
    return base or "stream"


class Digester:
    """Writes one digest a log stream (see the module's docstring), then index.txt and templates.tsv."""

    def __init__(self, counter: TokenCounter, args: argparse.Namespace):
        self.c = counter
        self.out = args.digest
        self.spam_count = args.spam_count
        self.max_variants = args.max_variants
        self.max_chars = args.max_line_chars
        self.n_blocks = max(1, args.blocks)
        self.min_block = args.min_block_tokens
        self.line_time = args.line_time
        self.keep = _rules(args.keep, args.keep_file)
        self.drop = _rules(args.drop, args.drop_file)
        self.index: list[dict] = []
        self.templates: dict[str, dict] = {}
        os.makedirs(self.out, exist_ok=True)

    def _cut(self, text: str) -> str:
        if self.max_chars and len(text) > self.max_chars:
            return f"{text[:self.max_chars]} ...[+{len(text) - self.max_chars} chars]"
        return text

    def _line(self, no: int, ts: str | None, text: str) -> str:
        if self.line_time and ts:
            m = CLOCK.search(ts)
            if m:
                return f"{no}| {m.group(0)} {text}"
        return f"{no}| {text}"

    def add(self, name: str, lines: list[str], raw_counts: list[int]) -> None:
        # ---- parse: (line no, raw, text without timestamp / tid, effective timestamp, template id, raw tokens)
        recs = []
        last_ts = None
        first_ts = None
        ts_at: list[str | None] = [None] * (len(lines) + 1)   # the time in force at every original line
        for no, (raw, ntok) in enumerate(zip(lines, raw_counts), 1):
            text, ts = split_ts(raw)
            if ts:
                last_ts = ts
                first_ts = first_ts or ts
            ts_at[no] = last_ts
            text = TID_FIELD.sub("", text).strip()
            if not text:
                continue
            tmpl = template_of(text)
            tid = template_id(tmpl)
            recs.append((no, raw, text, last_ts, tid, ntok))
            g = self.templates.get(tid)
            if g is None:
                g = self.templates[tid] = {"template": tmpl, "count": 0, "tokens": 0, "streams": set(),
                                           "suppressed_in": set(), "example": raw[:200]}
            g["count"] += 1
            g["tokens"] += ntok
            g["streams"].add(name)

        # ---- pass 1: what is suppressed, which lines repeat, which variants are past the cap
        per_template = Counter(r[4] for r in recs)
        status = []
        supp: dict[str, dict] = {}       # template id -> count, first / last line and time, example, why
        keys: dict[str, list] = {}       # text -> [count, last line, last time, within the cap]
        variants: Counter = Counter()    # template id -> distinct texts seen (emitted candidates)
        capped: dict[str, dict] = {}     # template id -> lines past the cap, first / last line and time
        for no, raw, text, ts, tid, _ in recs:
            if any(rx.search(raw) for rx in self.keep):
                s = "E"
            elif any(rx.search(raw) for rx in self.drop):
                s = "D"
            elif per_template[tid] >= self.spam_count:
                s = "S"
            else:
                s = "E"
            status.append(s)
            if s != "E":
                d = supp.get(tid)
                if d is None:
                    supp[tid] = {"count": 1, "first": no, "first_ts": ts, "last": no, "last_ts": ts,
                                 "example": text, "why": "rule" if s == "D" else "frequent"}
                else:
                    d["count"] += 1
                    d["last"], d["last_ts"] = no, ts
                continue
            k = keys.get(text)
            if k is None:
                variants[tid] += 1
                keys[text] = [1, no, ts, variants[tid] <= self.max_variants]
            else:
                k[0] += 1
                k[1], k[2] = no, ts
            if not keys[text][3]:
                d = capped.get(tid)
                if d is None:
                    capped[tid] = {"count": 1, "first": no, "first_ts": ts, "last": no, "last_ts": ts}
                else:
                    d["count"] += 1
                    d["last"], d["last_ts"] = no, ts
        for tid in supp:
            self.templates[tid]["suppressed_in"].add(name)

        # ---- pass 2: the body, in the file's order
        body: list[tuple[int, str | None, str]] = []   # (line no, time, text)
        emitted: set[str] = set()
        marked: set[str] = set()
        for (no, raw, text, ts, tid, _), s in zip(recs, status):
            if s != "E":
                if tid not in marked:
                    marked.add(tid)
                    d = supp[tid]
                    body.append((no, ts, f"{no}| [suppressed T{tid} from here: x{d['count']} until L{d['last']} "
                                         f"@{short_ts(d['last_ts'])}]"))
                continue
            k = keys[text]
            if not k[3]:
                if "c" + tid not in marked:
                    marked.add("c" + tid)
                    d = capped[tid]
                    body.append((no, ts, f"{no}| [T{tid}: +{d['count']} more lines of this template "
                                         f"until L{d['last']} @{short_ts(d['last_ts'])}]"))
                continue
            if text in emitted:
                continue
            emitted.add(text)
            line = self._line(no, ts, self._cut(text))
            if k[0] > 1:
                line += f" [x{k[0]}, last L{k[1]} @{short_ts(k[2])}]"
            body.append((no, ts, line))

        # ---- blocks of about equal tokens, for navigation
        toks = self.c.counts([b[2] + "\n" for b in body])
        total = sum(toks)
        target = max(self.min_block, -(-total // self.n_blocks))
        blocks: list[tuple[int, int]] = []
        start, cur = 0, 0
        for i, n in enumerate(toks):
            if cur and cur + n > target:
                blocks.append((start, i))
                start, cur = i, 0
            cur += n
        if body:
            blocks.append((start, len(body)))

        def block_meta(k: int) -> tuple[int, int, str, str]:
            s, _ = blocks[k]
            a = 1 if k == 0 else body[s][0]
            b = (body[blocks[k + 1][0]][0] - 1) if k + 1 < len(blocks) else len(lines)
            return a, b, short_ts(ts_at[a] or first_ts), short_ts(ts_at[b] or last_ts)

        metas = [block_meta(k) for k in range(len(blocks))]
        many = len(blocks) > 1

        # ---- header (the format's legend is in index.txt, once)
        raw_total = sum(raw_counts)
        parts = re.split(r"[/\\]", name.split("!")[-1])
        short_name = "/".join(p for p in parts[-3:] if p not in ("", "."))
        head = [f"# DIGEST {short_name}: {len(lines):,} lines, {raw_total:,} tokens, "
                f"{short_ts(first_ts)} .. {short_ts(last_ts)}"]
        if supp:
            head.append(f"# suppressed: {len(supp)} templates, {sum(d['count'] for d in supp.values()):,} lines")
            for tid, d in sorted(supp.items(), key=lambda kv: -kv[1]["count"]):
                head.append(f"#   T{tid} x{d['count']} L{d['first']}..L{d['last']} "
                            f"{short_ts(d['first_ts'])}..{short_ts(d['last_ts'])}  {d['example'][:110]}")
        if capped:
            head.append(f"# capped (>{self.max_variants} variants): {len(capped)} templates, "
                        f"{sum(d['count'] for d in capped.values()):,} lines")
        block_rows_at = len(head) + 1
        if many:
            head.append(f"# blocks ({len(blocks)}):")
            head.extend([""] * len(blocks))
        pos = len(head) + 1
        for k, (a, b, t0, t1) in enumerate(metas):
            if many:
                head[block_rows_at + k] = f"#   B{k + 1:02d} L{a}..L{b}  {t0} .. {t1}  digest line {pos}"
            pos += (1 if many else 0) + (blocks[k][1] - blocks[k][0])

        out_lines = list(head)
        for k, (s, e) in enumerate(blocks):
            a, b, t0, t1 = metas[k]
            if many:
                out_lines.append(f"=== B{k + 1:02d} | L{a}..L{b} | {t0} .. {t1} ===")
            out_lines.extend(x[2] for x in body[s:e])
        text_out = "\n".join(out_lines) + "\n"
        digest_tokens = self.c.count(text_out)

        fname = f"{len(self.index) + 1:03d}_{_safe_name(name)}.digest.txt"
        with open(os.path.join(self.out, fname), "w", encoding="utf-8") as f:
            f.write(text_out)
        self.index.append({"file": fname, "source": name, "lines": len(lines), "raw_tokens": raw_total,
                           "digest_tokens": digest_tokens, "first_ts": short_ts(first_ts),
                           "last_ts": short_ts(last_ts), "suppressed_lines": sum(d["count"] for d in supp.values()),
                           "blocks": len(blocks)})

    def finish(self) -> dict:
        raw = sum(e["raw_tokens"] for e in self.index)
        dig = sum(e["digest_tokens"] for e in self.index)
        with open(os.path.join(self.out, "index.txt"), "w", encoding="utf-8") as f:
            f.write(f"# Digest index: {len(self.index)} log streams; raw {raw:,} tokens -> digests {dig:,} tokens "
                    f"({100 * dig / max(raw, 1):.1f}%)\n"
                    "#\n"
                    "# How to read a digest:\n"
                    "#  - every body line is '<original line no>| <text>'; timestamps and [tid=N] are removed;\n"
                    "#    the original lines are at those numbers in the source file (sed -n 'A,Bp' file)\n"
                    "#  - '[xN, last L.. @time]': N identical lines folded into the first one\n"
                    f"#  - templates with {self.spam_count}+ lines in a file (or matching --drop) are suppressed: the\n"
                    "#    header lists them (count, line and time range, example) and '[suppressed T.. from here ...]'\n"
                    "#    stands at the first one; templates.tsv has every template of the run, ids stable across runs\n"
                    f"#  - '[T..: +N more lines ...]': a template had more than {self.max_variants} different lines;\n"
                    f"#    lines longer than {self.max_chars} chars are cut ('...[+N chars]')\n"
                    "#  - a long digest is split into blocks: '=== Bnn | L..L | time .. time ===', listed in its header\n"
                    "#    with their line in the digest file; read the block of the problem's time, then earlier ones\n"
                    "#\n"
                    "# file | digest tokens | raw tokens | kept % | lines | time span | source\n")
            for e in self.index:
                f.write(f"{e['file']} | {e['digest_tokens']:,} | {e['raw_tokens']:,} | "
                        f"{100 * e['digest_tokens'] / max(e['raw_tokens'], 1):.1f}% | {e['lines']:,} | "
                        f"{e['first_ts']} .. {e['last_ts']} | {e['source']}\n")
        with open(os.path.join(self.out, "templates.tsv"), "w", encoding="utf-8") as f:
            f.write("id\tcount\traw_tokens\tstreams\tsuppressed_in\ttemplate\texample\n")
            for tid, g in sorted(self.templates.items(), key=lambda kv: -kv[1]["tokens"]):
                clean = lambda s: s.replace("\t", " ")  # noqa: E731
                f.write(f"T{tid}\t{g['count']}\t{g['tokens']}\t{len(g['streams'])}\t{len(g['suppressed_in'])}\t"
                        f"{clean(g['template'])}\t{clean(g['example'])}\n")
        return {"dir": self.out, "streams": len(self.index), "raw_tokens": raw, "digest_tokens": dig,
                "templates": len(self.templates), "files": self.index}


def print_digest_summary(d: dict, top: int, prefill_tps: list[float]) -> None:
    raw, dig = d["raw_tokens"], d["digest_tokens"]
    print(f"Digest: {d['streams']} file(s) in {d['dir']}/ (+ index.txt, templates.tsv; {d['templates']:,} templates)")
    print(f"  raw {raw:,} tokens -> digests {dig:,} tokens ({100 * dig / max(raw, 1):.1f}%)")
    cols = "  ".join(f"{int(s)} tok/s: {fmt_time(dig / s)}" for s in prefill_tps)
    print(f"  reading every digest once: {cols}")
    print(f"  {'digest':>9} {'raw':>10} {'kept':>6} {'blocks':>6}  file")
    for e in sorted(d["files"], key=lambda e: -e["digest_tokens"])[:top]:
        print(f"  {e['digest_tokens']:>9,} {e['raw_tokens']:>10,} {100 * e['digest_tokens'] / max(e['raw_tokens'], 1):5.1f}%"
              f" {e['blocks']:>6}  {e['file']}")


# ---------------------------------------------------------------------------------------------------- report
def pct(sorted_vals, q: float) -> int:
    if not sorted_vals:
        return 0
    return sorted_vals[min(len(sorted_vals) - 1, int(q * (len(sorted_vals) - 1) + 0.5))]


def fmt_time(sec: float) -> str:
    if sec < 90:
        return f"{sec:.1f} s"
    m, s = divmod(int(round(sec)), 60)
    if m < 90:
        return f"{m} min {s:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def parse_list(text: str, kind=float) -> list:
    return [kind(x) for x in text.split(",") if x.strip()]


def chunk_plan(line_tokens: array, budget: int) -> int:
    chunks, cur = 0, 0
    for n in line_tokens:
        if cur and cur + n > budget:
            chunks += 1
            cur = 0
        cur += n
    return chunks + (1 if cur else 0)


def build_report(a: Analysis, args: argparse.Namespace) -> dict:
    vals = sorted(a.line_tokens)
    n_lines = len(vals)
    nonempty = [v for v in a.line_tokens if v > 1] or [0]
    mean_line = statistics.fmean(nonempty)
    ref_tokens = a.c.count(f"{max(n_lines, 1)}\n")  # one line number in the answer
    by_cost = sorted(a.templates.items(), key=lambda kv: -kv[1][1])
    one_per_template = sum(rec[2] for rec in a.templates.values())
    overhead = args.prompt_overhead
    budget = max(1, args.chunk_tokens - overhead)
    n_chunks = chunk_plan(a.line_tokens, budget)
    return {
        "tokenizer": a.c.desc,
        "exact": a.c.exact,
        "inputs": {"streams": len(a.files), "lines": n_lines, "bytes": sum(f.bytes for f in a.files),
                   "skipped": [{"name": n, "why": w} for n, w in a.skipped]},
        "tokens": {"total": a.total_exact, "sum_of_lines": int(sum(a.line_tokens)),
                   "per_line": {"mean": round(statistics.fmean(vals), 2) if vals else 0,
                                "mean_nonempty": round(mean_line, 2), "median": pct(vals, 0.5),
                                "p90": pct(vals, 0.9), "p99": pct(vals, 0.99), "max": vals[-1] if vals else 0},
                   "empty_lines": a.empty_lines,
                   "chars_per_token": round(sum(f.bytes for f in a.files) / max(a.total_exact, 1), 2)},
        "files": [{"name": f.name, "lines": f.lines, "tokens": f.tokens} for f in
                  sorted(a.files, key=lambda f: -f.tokens)],
        "prefilter": {"raw": a.total_exact, "timestamps_stripped": a.stripped_tokens,
                      "timestamps_stripped_dedup": a.dedup_tokens, "one_per_template": one_per_template,
                      "templates": len(a.templates), "level_word_lines": a.level_lines,
                      "level_word_tokens": a.level_tokens},
        "top_templates": [{"count": rec[0], "tokens": rec[1], "template": t[:160], "example": rec[3]}
                          for t, rec in by_cost[: args.top_templates]],
        "answer": {"tokens_per_line_verbatim": round(mean_line, 2), "tokens_per_line_number": ref_tokens,
                   "k": args.answer_lines},
        "chunks": {"chunk_tokens": args.chunk_tokens, "prompt_overhead": overhead, "count": n_chunks,
                   "prefill_tokens": a.total_exact + n_chunks * overhead},
        "speeds": {"prefill_tps": args.prefill_tps, "decode_tps": args.decode_tps},
        "kv": {"bytes_per_token": KV_BYTES_PER_TOKEN, "trained_context": TRAINED_CONTEXT},
    }


def print_report(r: dict, top_files: int) -> None:
    gib = 1 << 30
    tk, inp, pf = r["tokens"], r["inputs"], r["prefilter"]
    total = max(tk["total"], 1)
    print(f"Tokenizer: {r['tokenizer']}")
    print(f"Inputs:    {inp['streams']} log stream(s), {inp['lines']:,} lines, {inp['bytes'] / 1e6:.2f} MB")
    for s in inp["skipped"]:
        print(f"           skipped {s['name']} ({s['why']})")
    print()
    print("Tokens")
    print(f"  total (each stream as one text)  {tk['total']:>12,}    ({tk['chars_per_token']} bytes a token)")
    pl = tk["per_line"]
    print(f"  per line   mean {pl['mean']}  (non-empty {pl['mean_nonempty']})  median {pl['median']}  "
          f"p90 {pl['p90']}  p99 {pl['p99']}  max {pl['max']}")
    print(f"  empty lines {tk['empty_lines']:,}")
    print()
    files = r["files"]
    if len(files) > 1:
        print(f"Per stream (top {min(top_files, len(files))} by tokens)")
        print(f"  {'tokens':>10} {'lines':>9} {'tok/line':>8}  name")
        for f in files[:top_files]:
            print(f"  {f['tokens']:>10,} {f['lines']:>9,} {f['tokens'] / max(f['lines'], 1):>8.1f}  {f['name']}")
        print()
    print("What deterministic pre-filtering would leave (planning figures)")
    rows = [
        ("raw", pf["raw"], ""),
        ("timestamps stripped (leading and embedded)", pf["timestamps_stripped"], ""),
        ("  + exact duplicate lines dropped", pf["timestamps_stripped_dedup"], "([tid=N] ignored)"),
        ("one example per line template", pf["one_per_template"], f"({pf['templates']:,} templates; aggressive)"),
        ("lines with error/warn/fail-like words", pf["level_word_tokens"], f"({pf['level_word_lines']:,} lines)"),
    ]
    for label, n, note in rows:
        print(f"  {label:<44} {n:>12,}  {100 * n / total:5.1f}%  {note}")
    print()
    print("Most expensive line templates (where the tokens go)")
    print(f"  {'share':>6} {'count':>8} {'tokens':>10}  template")
    for t in r["top_templates"]:
        tpl = t["template"].replace("\t", " ") if t["template"].strip() else "(empty lines)"
        print(f"  {100 * t['tokens'] / total:5.1f}% {t['count']:>8,} {t['tokens']:>10,}  {tpl[:110]}")
    print()
    sp, ans, ch = r["speeds"], r["answer"], r["chunks"]
    print("Prefill time at the given speeds (tokens/s; put in what you measure)")
    sizes = [("raw", pf["raw"]), ("timestamps stripped + dedup", pf["timestamps_stripped_dedup"]),
             (f"raw in {ch['count']} chunk(s) of {ch['chunk_tokens']:,}", ch["prefill_tokens"])]
    for label, n in sizes:
        cols = "  ".join(f"{int(s):>5}: {fmt_time(n / s):>12}" for s in sp["prefill_tps"])
        print(f"  {label:<34} {n:>10,} tok   {cols}")
    print()
    print("The answer: the selected lines written out vs only their line numbers (thinking tokens not included)")
    for k in ans["k"]:
        verb = k * ans["tokens_per_line_verbatim"]
        refs = k * ans["tokens_per_line_number"]
        cols = "  ".join(f"{int(s):>4} tok/s: {fmt_time(verb / s):>9} vs {fmt_time(refs / s):>7}"
                         for s in sp["decode_tps"])
        print(f"  {k:>4} lines: {verb:>7,.0f} vs {refs:>5,.0f} tokens   {cols}")
    print()
    print("Inkling-2-Mini KV cache (the 8 full-attention layer visits; the windowed ones add a small constant)")
    for label, n in (("one context with every raw line", pf["raw"] + ch["prompt_overhead"]),
                     ("one context after strip + dedup", pf["timestamps_stripped_dedup"] + ch["prompt_overhead"]),
                     (f"one chunk of {ch['chunk_tokens']:,}", ch["chunk_tokens"])):
        kv = r["kv"]["bytes_per_token"]
        note = "  past the trained context!" if n > r["kv"]["trained_context"] else ""
        print(f"  {label:<34} {n:>10,} tok   FP8 {n * kv['fp8'] / gib:6.2f} GiB   "
              f"FP16 {n * kv['fp16'] / gib:6.2f} GiB{note}")
    if not r["exact"]:
        print()
        print("NOTE: counts above are an approximation (o200k); use the model's tokenizer.json for exact ones.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("paths", nargs="+", help="log files, directories, archives or glob patterns")
    tg = ap.add_argument_group("tokenizer")
    tg.add_argument("--tokenizer", help="tokenizer.json of the model (or the folder holding it)")
    tg.add_argument("--download", action="store_true",
                    help="fetch tokenizer.json of --repo from huggingface.co into ~/.cache/rdk_log_tokens once")
    tg.add_argument("--repo", default=DEFAULT_REPO, help=f"Hugging Face repo for --download (default {DEFAULT_REPO})")
    tg.add_argument("--approx-o200k", action="store_true",
                    help="count with tiktoken's o200k_base instead (approximate: Inkling's vocabulary differs)")
    eg = ap.add_argument_group("estimates")
    eg.add_argument("--prefill-tps", type=lambda s: parse_list(s), default=[1000.0, 2000.0, 3000.0],
                    help="prefill speeds to estimate with, tokens/s, comma separated (default 1000,2000,3000)")
    eg.add_argument("--decode-tps", type=lambda s: parse_list(s), default=[40.0, 85.0],
                    help="decode speeds, tokens/s, comma separated (default 40,85)")
    eg.add_argument("--answer-lines", type=lambda s: parse_list(s, int), default=[20, 100],
                    help="how many lines the worker selects, comma separated (default 20,100)")
    eg.add_argument("--chunk-tokens", type=int, default=32768, help="context of one chunk for a chunked pass")
    eg.add_argument("--prompt-overhead", type=int, default=600,
                    help="instructions + chat template tokens added to every prompt / chunk (default 600)")
    dg = ap.add_argument_group("digest")
    dg.add_argument("--digest", metavar="OUTDIR", help="write a digest of every log stream into OUTDIR")
    dg.add_argument("--no-stats", action="store_true", help="with --digest: print only the digest summary")
    dg.add_argument("--spam-count", type=int, default=200,
                    help="a template with this many lines or more in one file is suppressed (default 200)")
    dg.add_argument("--max-variants", type=int, default=20,
                    help="different lines kept of one template in one file; the rest one marker (default 20)")
    dg.add_argument("--max-line-chars", type=int, default=300, help="cut longer lines (default 300; 0 = never)")
    dg.add_argument("--blocks", type=int, default=20, help="navigation blocks a digest, about (default 20)")
    dg.add_argument("--min-block-tokens", type=int, default=1000, help="smallest block (default 1000 tokens)")
    dg.add_argument("--line-time", action="store_true", help="keep HH:MM:SS on every body line (costs tokens)")
    dg.add_argument("--keep", action="append", metavar="REGEX",
                    help="lines matching are never suppressed (repeatable; still folded and capped)")
    dg.add_argument("--keep-file", action="append", metavar="FILE", help="a file of --keep regexes, one a line")
    dg.add_argument("--drop", action="append", metavar="REGEX", help="lines matching are always suppressed")
    dg.add_argument("--drop-file", action="append", metavar="FILE", help="a file of --drop regexes, one a line")
    og = ap.add_argument_group("output")
    og.add_argument("--encoding", default="utf-8", help="log text encoding (undecodable bytes are replaced)")
    og.add_argument("--top-files", type=int, default=20)
    og.add_argument("--top-templates", type=int, default=15)
    og.add_argument("--json", metavar="FILE", help="also write the whole report as JSON")
    args = ap.parse_args()

    counter = TokenCounter(args)
    try:
        digester = Digester(counter, args) if args.digest else None
    except re.error as e:
        sys.exit(f"bad --keep / --drop regex: {e}")
    a = Analysis(counter, digester)
    for name, f in iter_sources(args.paths):
        a.add_stream(name, f, args.encoding)
    if not a.files:
        print("no readable log lines found", file=sys.stderr)
        for n, w in a.skipped:
            print(f"  skipped {n} ({w})", file=sys.stderr)
        return 1
    report = build_report(a, args)
    if not (args.digest and args.no_stats):
        print_report(report, args.top_files)
    if digester is not None:
        summary = digester.finish()
        report["digest"] = {k: v for k, v in summary.items() if k != "files"}
        print()
        print_digest_summary(summary, args.top_files, args.prefill_tps)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print(f"\nJSON report: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
