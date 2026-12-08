#!/usr/bin/env python3
"""rdk_log_tokens.py - how many Inkling 2 tokens your RDK logs are, and what pre-filtering would save.

Counts tokens with the model's own tokenizer (tokenizer.json of thinkingmachines/Inkling-2-Mini, public on
Hugging Face, ~26 MB), then gives planning figures for a "worker" model that reads the logs and hands a
planner model the 20-100 lines that matter:

  * tokens in total and per line (mean / median / p90 / p99 / max), per file;
  * what deterministic pre-filtering would leave: leading timestamps stripped, exact duplicates dropped,
    one example per line template, lines with error / warning / failure words;
  * the most expensive line templates (where the tokens go);
  * prefill time at the speeds you give, and the answer's decode cost: the selected lines written out
    verbatim versus only their line numbers;
  * the KV cache of Inkling-2-Mini for one context holding everything, and the number of chunks for a
    chunked (map) pass.

Token counts are exact for the tokenizer used; times and KV sizes are planning estimates.

Setup:
  pip install tokenizers          # (only for --approx-o200k: pip install tiktoken)

Examples:
  python rdk_log_tokens.py --download /rdklogs/logs/          # fetch tokenizer.json once into ~/.cache, count
  python rdk_log_tokens.py --tokenizer ./tokenizer.json logs.tgz WiFiLog.txt.0
  python rdk_log_tokens.py logs/ --prefill-tps 1200,2500 --decode-tps 60,90 --json report.json
  python rdk_log_tokens.py --approx-o200k logs/               # no tokenizer.json at hand: an approximation

Inputs: files, directories (recursive), single-file .gz / .bz2 / .xz, and .tar / .tgz / .tar.gz / .tar.bz2 /
.tar.xz / .zip archives (members are read in memory - nothing is extracted to disk; .gz / .bz2 / .xz members
inside an archive are opened too). Files that look binary (a NUL byte in the first 8 KB) are skipped.
"""
from __future__ import annotations

import argparse
import bz2
import glob
import gzip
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

# Leading timestamps / prefixes that carry little for finding a cause but cost tokens (applied up to 3 times,
# so "<12>Nov 29 10:23:45 201129-10:23:45.123456 ..." loses all three).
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
            sys.exit("the tokenizers package is missing: pip install tokenizers   (or run with --approx-o200k)")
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
    req = urllib.request.Request(url, headers={"User-Agent": "rdk-log-tokens/1.0"})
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


# ---------------------------------------------------------------------------------------------------- analysis
def strip_timestamps(line: str) -> str:
    for _ in range(3):
        m = TS_PREFIX.match(line)
        if not m or m.end() == 0:
            break
        line = line[m.end():]
    return line


def template_of(line: str) -> str:
    for rx, rep in TEMPLATE_SUBS:
        line = rx.sub(rep, line)
    return line


@dataclass
class FileStat:
    name: str
    lines: int = 0
    tokens: int = 0
    bytes: int = 0


class Analysis:
    def __init__(self, counter: TokenCounter):
        self.c = counter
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
        st = FileStat(name)
        batch: list[str] = []
        try:
            for line in iter_lines(f, encoding):
                batch.append(line)
                if len(batch) >= BATCH_LINES:
                    self._batch(batch, st)
                    batch = []
            self._batch(batch, st)
        except BinaryInput:
            self.skipped.append((name, "binary"))
            return
        except (OSError, EOFError, tarfile.TarError, zipfile.BadZipFile, lzma.LZMAError) as e:
            self.skipped.append((name, f"unreadable: {e}"))
            return
        if st.lines:
            self.files.append(st)

    def _batch(self, lines: list[str], st: FileStat) -> None:
        if not lines:
            return
        texts = [ln + "\n" for ln in lines]
        counts = self.c.counts(texts)
        self.total_exact += self.c.count("".join(texts))  # (one text: merges across line ends counted right)
        self.line_tokens.extend(counts)
        st.lines += len(lines)
        st.tokens += sum(counts)
        st.bytes += sum(len(t.encode("utf-8", "replace")) for t in texts)

        stripped = [strip_timestamps(ln) for ln in lines]
        s_counts = self.c.counts([s + "\n" for s in stripped])
        self.stripped_tokens += sum(s_counts)
        for ln, s, n_raw, n_s in zip(lines, stripped, counts, s_counts):
            if not ln.strip():
                self.empty_lines += 1
            h = hash(s)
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
        ("leading timestamps stripped", pf["timestamps_stripped"], ""),
        ("  + exact duplicate lines dropped", pf["timestamps_stripped_dedup"], ""),
        ("one example per line template", pf["one_per_template"], f"({pf['templates']:,} templates; aggressive)"),
        ("lines with error/warn/fail-like words", pf["level_word_tokens"], f"({pf['level_word_lines']:,} lines)"),
    ]
    for label, n, note in rows:
        print(f"  {label:<40} {n:>12,}  {100 * n / total:5.1f}%  {note}")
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
    og = ap.add_argument_group("output")
    og.add_argument("--encoding", default="utf-8", help="log text encoding (undecodable bytes are replaced)")
    og.add_argument("--top-files", type=int, default=20)
    og.add_argument("--top-templates", type=int, default=15)
    og.add_argument("--json", metavar="FILE", help="also write the whole report as JSON")
    args = ap.parse_args()

    counter = TokenCounter(args)
    a = Analysis(counter)
    for name, f in iter_sources(args.paths):
        a.add_stream(name, f, args.encoding)
    if not a.files:
        print("no readable log lines found", file=sys.stderr)
        for n, w in a.skipped:
            print(f"  skipped {n} ({w})", file=sys.stderr)
        return 1
    report = build_report(a, args)
    print_report(report, args.top_files)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print(f"\nJSON report: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
