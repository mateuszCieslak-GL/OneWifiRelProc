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
  * timestamps and [tid=N] are removed, UUIDs shortened to their first 8 hex digits and runs of spaces
    collapsed; every body line starts with its ORIGINAL line number, so the planner can go back to the
    source (sed -n 'A,Bp' file);
  * identical lines are folded into their first one: "[xN, last L.. @time]";
  * a template with more than --max-variants different lines keeps the first ones, then one marker;
  * lines longer than --max-line-chars are cut;
  * JSON dumps (a JSON object or array of --json-min-chars or more after "=" or ":", e.g. "cJSON Report = {")
    go to OUTDIR/json_dump.tsv (time, digest, line, key, sha256, length, the JSON); the line keeps
    "<json in json_dump.tsv>" and folds like any other;
  * periodic ovsdb dumps ("#ovsdb-client dump" blocks between "*****" lines, e.g. ovsMeshDebugLogs.txt): the
    full first and last state go to OUTDIR/snapshots/, the body keeps only what changed between snapshots
    (rows added / removed, non-numeric values changed, ovs-vsctl show lines), and the header sums up the
    numeric counters (first -> last value);
  * the body is split into about --blocks blocks, each opened by "=== Bnn | L..L | time .. time ===", and
    the header has the block table: read from the block of the problem's time, then go back block by block.

  OUTDIR also gets index.txt (every digest with its size and time span, and how to read them), templates.tsv
  (every line template of the run with a stable id - a hash of the template - its count, tokens and where it
  was suppressed: to compare two runs, an incident against a reproduction) and timeline.txt: every digest's
  lines merged in time order ("HH:MM:SS [NNN:line] text", NNN = the digest's number), without suppressed
  templates, JSON dumps and ovsdb counters, also split into navigation blocks.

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
from datetime import datetime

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
UUID_RX = re.compile(r"\b([0-9a-fA-F]{8})-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
SPACE_RUN = re.compile(r" {3,}")
JSON_START = re.compile(r"[=:]\s*(?=[\[{])")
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
MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
                                      "Nov", "Dec"), 1)}
RX_RDK = re.compile(r"^(\d{2})(\d{2})(\d{2})-(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$")
RX_ISO = re.compile(r"^(\d{4})[-/.](\d{2})[-/.](\d{2})[T\s_](\d{2}):(\d{2}):(\d{2})(?:[.,](\d+))?")
RX_YSYS = re.compile(r"^(\d{4})\s+([A-Z][a-z]{2})\s+(\d{1,2})\s+(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$")
RX_SYS = re.compile(r"^([A-Z][a-z]{2})\s+(\d{1,2})\s+(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$")
# ovsdb dumps
SNAP_SEP = re.compile(r"^\*{20,}\s*$")
OVS_TABLE = re.compile(r"^(\S+) table$")
OVS_DASH = re.compile(r"^-+(?: -+)*\s*$")
OVS_LABELS = ("name", "if_name", "ssid", "radio_name", "mac", "key", "id")
EMPTY_VALUES = ("", "[]", "{}", '""')
MAP_ITEM = re.compile(r'\s*([^=,{}\s]+)=("(?:[^"\\]|\\.)*"|[^,{}]*)\s*(?:,|$)')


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
    req = urllib.request.Request(url, headers={"User-Agent": "rdk-log-tokens/1.2"})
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


def parse_ts(ts: str | None, year_hint: int) -> datetime | None:
    """A sortable time for the timestamp forms above (a syslog stamp has no year: year_hint is used)."""
    if not ts:
        return None

    def micro(frac: str | None) -> int:
        return int((frac or "0")[:6].ljust(6, "0"))

    try:
        m = RX_RDK.match(ts)
        if m:
            y, mo, d, h, mi, s, f = m.groups()
            return datetime(2000 + int(y), int(mo), int(d), int(h), int(mi), int(s), micro(f))
        m = RX_ISO.match(ts)
        if m:
            y, mo, d, h, mi, s, f = m.groups()
            return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), micro(f))
        m = RX_YSYS.match(ts)
        if m and m.group(2) in MONTHS:
            y, mon, d, h, mi, s, f = m.groups()
            return datetime(int(y), MONTHS[mon], int(d), int(h), int(mi), int(s), micro(f))
        m = RX_SYS.match(ts)
        if m and m.group(1) in MONTHS:
            mon, d, h, mi, s, f = m.groups()
            return datetime(year_hint, MONTHS[mon], int(d), int(h), int(mi), int(s), micro(f))
    except ValueError:
        return None
    return None


def ts_year(ts: str) -> int | None:
    m = RX_RDK.match(ts)
    if m:
        return 2000 + int(m.group(1))
    m = RX_ISO.match(ts) or RX_YSYS.match(ts)
    return int(m.group(1)) if m else None


def template_of(line: str) -> str:
    for rx, rep in TEMPLATE_SUBS:
        line = rx.sub(rep, line)
    return line


def template_id(template: str) -> str:
    return hashlib.sha1(template.encode("utf-8", "replace")).hexdigest()[:8]


def split_json(text: str, min_chars: int) -> tuple[str, str | None, str | None]:
    """(the line with a long JSON dump replaced by a reference, the dump's key, the dump) - or the line alone."""
    if min_chars <= 0:
        return text, None, None
    for m in JSON_START.finditer(text):
        blob = text[m.end():]
        if len(blob) >= min_chars:
            return text[:m.end()] + "<json in json_dump.tsv>", text[:m.start()].strip()[-80:], blob
    return text, None, None


@dataclass
class FileStat:
    name: str
    lines: int = 0
    tokens: int = 0
    bytes: int = 0


# ---------------------------------------------------------------------------------------------------- ovsdb dumps
def find_ovsdb_snapshots(lines: list[str]) -> list[tuple[int, int, list[str]]]:
    """(index of the "*****" line, index past the snapshot, its lines) of every ovsdb-client dump snapshot."""
    seps = [i for i, ln in enumerate(lines) if SNAP_SEP.match(ln)]
    if len(seps) < 2 or not any(ln.startswith("#ovsdb-client dump") for ln in lines):
        return []
    out = []
    for k, s in enumerate(seps):
        e = seps[k + 1] if k + 1 < len(seps) else len(lines)
        body = lines[s + 1:e]
        if any(ln.startswith("#ovsdb-client dump") for ln in body):
            out.append((s, e, body))
    return out


def parse_ovsdb(body: list[str]) -> tuple[str | None, dict, list[str]]:
    """(the snapshot's date line, {table: (columns, {_uuid: {column: value}})}, its other text lines)."""
    date, tables, text, i, in_text = None, {}, [], 0, False
    while i < len(body):
        ln = body[i]
        if date is None and ln.strip() and not ln.startswith("#") and TS_ANY.search(ln):
            date = ln.strip()
            i += 1
            continue
        if ln.startswith("#ovsdb-client dump"):
            i += 1
            continue
        if ln.startswith("#"):          # e.g. "#ovs-vsctl show": free text from here on
            in_text = True
            i += 1
            continue
        m = None if in_text else OVS_TABLE.match(ln)
        if m and i + 2 < len(body) and OVS_DASH.match(body[i + 2]):
            starts = [mm.start() for mm in re.finditer(r"-+", body[i + 2])]

            def cut(s: str, starts: list[int] = starts) -> list[str]:
                return [s[a:(starts[k + 1] if k + 1 < len(starts) else None)].strip() for k, a in enumerate(starts)]

            cols, rows, j = cut(body[i + 1]), {}, i + 3
            while j < len(body) and body[j].strip():
                v = cut(body[j])
                rows[v[0]] = dict(zip(cols, v))
                j += 1
            tables[m.group(1)] = (cols, rows)
            i = j + 1
            continue
        if ln.strip():
            text.append(UUID_RX.sub(r"\1", ln.rstrip()))
        i += 1
    return date, tables, text


def parse_map(value: str | None) -> dict | None:
    if value is None:
        return None
    s = value.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    inner, out, pos = s[1:-1].strip(), {}, 0
    while pos < len(inner):
        m = MAP_ITEM.match(inner, pos)
        if not m or m.end() == pos:
            return None
        out[m.group(1)] = m.group(2).strip()
        pos = m.end()
    return out


def as_number(value: str | None):
    if value is None:
        return None
    v = value.strip().strip('"')
    try:
        return int(v)
    except ValueError:
        try:
            return float(v) if re.fullmatch(r"-?\d+\.\d+", v) else None
        except ValueError:
            return None


def human(n) -> str:
    a = abs(n)
    for div, suffix in ((1e9, "G"), (1e6, "M"), (1e4, "K")):
        if a >= div:
            return f"{n / div:.1f}{suffix}" if suffix != "K" else f"{n / 1e3:.1f}K"
    return f"{n:g}" if isinstance(n, float) else str(n)


def ovs_label(row: dict) -> str:
    for c in OVS_LABELS:
        v = row.get(c, "").strip('"')
        if v and v not in EMPTY_VALUES:
            return v[:40]
    return ""


def ovs_row_name(table: str, uid: str, row: dict) -> str:
    lab = ovs_label(row)
    return f"{table} {uid[:8]}" + (f"({lab})" if lab else "")


def ovs_compact(cols: list[str], row: dict) -> str:
    parts = []
    for c in cols[1:]:
        v = row.get(c, "")
        if v not in EMPTY_VALUES:
            parts.append(c + "=" + UUID_RX.sub(r"\1", v))
    return "; ".join(parts)


def ovs_changes(prev: dict, cur: dict, counters: dict) -> list[str]:
    """Row-level events between two parsed snapshots; numeric changes go to counters instead."""
    events = []

    def short(v: str | None) -> str:
        if v is None:
            return "none"
        v = UUID_RX.sub(r"\1", v)
        return v if len(v) <= 60 else v[:60] + "..."

    def counter(key: tuple, a, b) -> None:
        c = counters.get(key)
        if c is None:
            counters[key] = [a, b, 1, 1 if b < a else 0]
        else:
            c[1] = b
            c[2] += 1
            c[3] += 1 if b < a else 0

    for t in sorted(set(prev) | set(cur)):
        pcols, prows = prev.get(t, ([], {}))
        ccols, crows = cur.get(t, ([], {}))
        for u in sorted(set(prows) | set(crows)):
            a, b = prows.get(u), crows.get(u)
            if a == b:
                continue
            if a is None:
                events.append(f"+ {ovs_row_name(t, u, b)}: {ovs_compact(ccols, b)}")
                continue
            if b is None:
                events.append(f"- {ovs_row_name(t, u, a)}")
                continue
            ev = []
            name = ovs_row_name(t, u, b)
            for c in ccols:
                va, vb = a.get(c), b.get(c)
                if va == vb:
                    continue
                ma, mb = parse_map(va), parse_map(vb)
                if ma is not None and mb is not None:
                    for k in sorted(set(ma) | set(mb)):
                        xa, xb = ma.get(k), mb.get(k)
                        if xa == xb:
                            continue
                        na, nb = as_number(xa), as_number(xb)
                        if na is not None and nb is not None:
                            counter((name, f"{c}.{k}"), na, nb)
                        else:
                            ev.append(f"{c}.{k} {short(xa)}->{short(xb)}")
                    continue
                na, nb = as_number(va), as_number(vb)
                if na is not None and nb is not None:
                    counter((name, c), na, nb)
                else:
                    ev.append(f"{c} {short(va)}->{short(vb)}")
            if ev:
                events.append(f"{name}: " + "; ".join(ev))
    return events


def ovs_state_text(title: str, tables: dict, text: list[str]) -> str:
    out = [f"# {title}", "# UUIDs shortened to 8 hex digits; empty values ([] {} \"\") left out"]
    empty = []
    for t in sorted(tables):
        cols, rows = tables[t]
        if not rows:
            empty.append(t)
            continue
        out.append(f"## {t} ({len(rows)} row{'s' if len(rows) != 1 else ''})")
        for u, row in rows.items():
            lab = ovs_label(row)
            out.append(f"{u[:8]}" + (f"({lab})" if lab else "") + ": " + ovs_compact(cols, row))
    if empty:
        out.append(f"## empty tables ({len(empty)}): " + ", ".join(empty))
    if text:
        out.append("## other text (e.g. ovs-vsctl show)")
        out.extend(text)
    return "\n".join(out) + "\n"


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


def _short_name(stream_name: str, parts: int = 3) -> str:
    bits = re.split(r"[/\\]", stream_name.split("!")[-1])
    return "/".join(p for p in bits[-parts:] if p not in ("", "."))


def partition(toks: list[int], n_blocks: int, min_block: int) -> list[tuple[int, int]]:
    """Consecutive ranges of about equal tokens: about n_blocks of them, none under min_block (but the last)."""
    total = sum(toks)
    target = max(min_block, -(-total // max(1, n_blocks)))
    blocks, start, cur = [], 0, 0
    for i, n in enumerate(toks):
        if cur and cur + n > target:
            blocks.append((start, i))
            start, cur = i, 0
        cur += n
    if toks:
        blocks.append((start, len(toks)))
    return blocks


class Digester:
    """Writes one digest a log stream (see the module's docstring), then index.txt, templates.tsv, timeline.txt."""

    def __init__(self, counter: TokenCounter, args: argparse.Namespace):
        self.c = counter
        self.out = args.digest
        self.spam_count = args.spam_count
        self.max_variants = args.max_variants
        self.max_chars = args.max_line_chars
        self.n_blocks = max(1, args.blocks)
        self.min_block = args.min_block_tokens
        self.line_time = args.line_time
        self.json_min = args.json_min_chars
        self.full_uuids = args.full_uuids
        self.keep_spaces = args.keep_spaces
        self.keep = _rules(args.keep, args.keep_file)
        self.drop = _rules(args.drop, args.drop_file)
        self.timeline = not args.no_timeline
        self.tl_exclude = re.compile(args.timeline_exclude) if args.timeline_exclude else None
        self.index: list[dict] = []
        self.templates: dict[str, dict] = {}
        self.tl: list[tuple[str, int, int, str]] = []   # (timestamp, digest no, line no, text)
        self.years: Counter = Counter()
        self.json_rows = 0
        self._json_f = None
        self.ovs_streams = 0
        os.makedirs(self.out, exist_ok=True)

    # -- small helpers
    def _cut(self, text: str) -> str:
        if self.max_chars and len(text) > self.max_chars:
            return f"{text[:self.max_chars]} ...[+{len(text) - self.max_chars} chars]"
        return text

    def _norm(self, text: str) -> str:
        if not self.full_uuids:
            text = UUID_RX.sub(r"\1", text)
        if not self.keep_spaces:
            text = SPACE_RUN.sub("  ", text)
        return text

    def _json_out(self):
        if self._json_f is None:
            self._json_f = open(os.path.join(self.out, "json_dump.tsv"), "w", encoding="utf-8")
            self._json_f.write("time\tdigest\tline\tkey\tsha256_12\tchars\tjson\n")
        return self._json_f

    def _render(self, no: int, ts: str | None, text: str) -> str:
        if self.line_time and ts:
            m = CLOCK.search(ts)
            if m:
                return f"{no}| {m.group(0)} {text}"
        return f"{no}| {text}"

    # -- one log stream
    def add(self, name: str, lines: list[str], raw_counts: list[int]) -> None:
        idx = len(self.index) + 1
        safe = _safe_name(name)
        snaps = find_ovsdb_snapshots(lines)
        in_snap = bytearray(len(lines) + 2)
        for s, e, _ in snaps:
            for i in range(s, e):
                in_snap[i + 1] = 1

        # ---- parse: (line no, raw, text, effective timestamp, template id, raw tokens, a JSON reference)
        recs = []
        last_ts = None
        first_ts = None
        ts_at: list[str | None] = [None] * (len(lines) + 1)   # the time in force at every original line
        for no, (raw, ntok) in enumerate(zip(lines, raw_counts), 1):
            text, ts = split_ts(raw)
            if ts:
                last_ts = ts
                first_ts = first_ts or ts
                y = ts_year(ts)
                if y:
                    self.years[y] += 1
            ts_at[no] = last_ts
            if in_snap[no]:
                continue
            text = TID_FIELD.sub("", text).strip()
            if not text:
                continue
            text, jkey, blob = split_json(text, self.json_min)
            if blob is not None:
                sha = hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()[:12]
                self._json_out().write(f"{short_ts(last_ts)}\t{idx:03d}\t{no}\t{jkey}\t{sha}\t{len(blob)}\t"
                                       f"{blob.replace(chr(9), ' ')}\n")
                self.json_rows += 1
            tmpl = template_of(text)
            tid = template_id(tmpl)
            text = self._norm(text)
            recs.append((no, raw, text, last_ts, tid, ntok, blob is not None))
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
        for no, raw, text, ts, tid, _, _ in recs:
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

        # ---- pass 2: the body, in the file's order: (line no, time, text, kind)
        body: list[tuple[int, str | None, str, str]] = []
        emitted: set[str] = set()
        marked: set[str] = set()
        for (no, raw, text, ts, tid, _, is_json), s in zip(recs, status):
            if s != "E":
                if tid not in marked:
                    marked.add(tid)
                    d = supp[tid]
                    body.append((no, ts, f"[suppressed T{tid} from here: x{d['count']} until L{d['last']} "
                                         f"@{short_ts(d['last_ts'])}]", "supp"))
                continue
            k = keys[text]
            if not k[3]:
                if "c" + tid not in marked:
                    marked.add("c" + tid)
                    d = capped[tid]
                    body.append((no, ts, f"[T{tid}: +{d['count']} more lines of this template "
                                         f"until L{d['last']} @{short_ts(d['last_ts'])}]", "cap"))
                continue
            if text in emitted:
                continue
            emitted.add(text)
            line = self._cut(text)
            if k[0] > 1:
                line += f" [x{k[0]}, last L{k[1]} @{short_ts(k[2])}]"
            body.append((no, ts, line, "json" if is_json else "line"))

        # ---- ovsdb snapshots: the state's changes in the body, counters and the full states aside
        ovs_head: list[str] = []
        if snaps:
            self.ovs_streams += 1
            ovs_head = self._ovsdb(idx, safe, snaps, body)
            body.sort(key=lambda b: b[0])

        # ---- blocks of about equal tokens, for navigation
        rendered = [self._render(no, ts, text) for no, ts, text, _ in body]
        blocks = partition(self.c.counts([r + "\n" for r in rendered]), self.n_blocks, self.min_block)

        def block_meta(k: int) -> tuple[int, int, str, str]:
            s, _ = blocks[k]
            a = 1 if k == 0 else body[s][0]
            b = (body[blocks[k + 1][0]][0] - 1) if k + 1 < len(blocks) else len(lines)
            return a, b, short_ts(ts_at[a] or first_ts), short_ts(ts_at[b] or last_ts)

        metas = [block_meta(k) for k in range(len(blocks))]
        many = len(blocks) > 1

        # ---- header (the format's legend is in index.txt, once)
        raw_total = sum(raw_counts)
        head = [f"# DIGEST {_short_name(name)}: {len(lines):,} lines, {raw_total:,} tokens, "
                f"{short_ts(first_ts)} .. {short_ts(last_ts)}"]
        if supp:
            head.append(f"# suppressed: {len(supp)} templates, {sum(d['count'] for d in supp.values()):,} lines")
            for tid, d in sorted(supp.items(), key=lambda kv: -kv[1]["count"]):
                head.append(f"#   T{tid} x{d['count']} L{d['first']}..L{d['last']} "
                            f"{short_ts(d['first_ts'])}..{short_ts(d['last_ts'])}  {d['example'][:110]}")
        if capped:
            head.append(f"# capped (>{self.max_variants} variants): {len(capped)} templates, "
                        f"{sum(d['count'] for d in capped.values()):,} lines")
        n_json = sum(1 for r in recs if r[6])
        if n_json:
            head.append(f"# JSON dumps: {n_json} lines, the JSON in json_dump.tsv (digest {idx:03d})")
        head.extend(ovs_head)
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
            out_lines.extend(rendered[s:e])
        text_out = "\n".join(out_lines) + "\n"
        digest_tokens = self.c.count(text_out)

        fname = f"{idx:03d}_{safe}.digest.txt"
        with open(os.path.join(self.out, fname), "w", encoding="utf-8") as f:
            f.write(text_out)
        self.index.append({"file": fname, "source": name, "lines": len(lines), "raw_tokens": raw_total,
                           "digest_tokens": digest_tokens, "first_ts": short_ts(first_ts),
                           "last_ts": short_ts(last_ts), "suppressed_lines": sum(d["count"] for d in supp.values()),
                           "blocks": len(blocks)})
        if self.timeline and not (self.tl_exclude and self.tl_exclude.search(name)):
            for no, ts, text, kind in body:
                if kind in ("line", "snap") and ts:
                    self.tl.append((ts, idx, no, text))

    def _ovsdb(self, idx: int, safe: str, snaps: list, body: list) -> list[str]:
        parsed = [parse_ovsdb(b) for _, _, b in snaps]
        n = len(parsed)
        os.makedirs(os.path.join(self.out, "snapshots"), exist_ok=True)

        def snap_ts(date: str | None) -> str | None:
            if not date:
                return None
            m = TS_ANY.search(date)
            if not m:
                return None
            y = re.search(r"\b(\d{4})\s*$", date)
            return f"{y.group(1)} {m.group(0)}" if y and RX_SYS.match(m.group(0)) else m.group(0)

        files = []
        for k in sorted({0, n - 1}):
            fn = f"snapshots/{idx:03d}_{safe}.snap{k + 1:02d}.txt"
            date, tables, text = parsed[k]
            with open(os.path.join(self.out, fn), "w", encoding="utf-8") as f:
                f.write(ovs_state_text(f"ovsdb state, snapshot {k + 1}/{n} @{date}, lines {snaps[k][0] + 2}.."
                                       f"{snaps[k][1]} of the source", tables, text))
            files.append(fn)
        counters: dict = {}
        quiet = 0
        for k, (s, _, _) in enumerate(snaps):
            date, tables, text = parsed[k]
            no, ts = s + 2, snap_ts(date)
            if k == 0:
                body.append((no, ts, f"[ovsdb snapshot 1/{n} @{date}: full state in {files[0]}]", "snap"))
                continue
            events = ovs_changes(parsed[k - 1][1], tables, counters)
            prev_text = set(parsed[k - 1][2])
            cur_text = set(text)
            events += [f"text + {t.strip()}" for t in text if t not in prev_text]
            events += [f"text - {t.strip()}" for t in parsed[k - 1][2] if t not in cur_text]
            if not events:
                quiet += 1
            for ev in events:
                body.append((no, ts, self._cut(f"[ovsdb {k + 1}/{n}] {ev}"), "snap"))
        d0, t0, _ = parsed[0]
        rows = sum(len(r) for _, r in t0.values())
        empty = sum(1 for _, r in t0.values() if not r)
        head = [f"# ovsdb: {n} snapshots {d0} .. {parsed[-1][0]}; {len(t0)} tables ({empty} empty), {rows} rows; "
                f"full state: {', '.join(files)}; {quiet} snapshots without a change but counters",
                f"# ovsdb counters that changed (first -> last snapshot{', resets' if any(c[3] for c in counters.values()) else ''}):"]
        by_row: dict[str, list[str]] = {}
        for (row, field), (a, b, changes, resets) in counters.items():
            delta = b - a
            note = f" ({'+' if delta >= 0 else ''}{human(delta)}" + (f", {resets} resets" if resets else "") + ")"
            by_row.setdefault(row, []).append(f"{field} {human(a)}->{human(b)}{note}")
        for row in sorted(by_row):
            items = by_row[row]
            more = f"; +{len(items) - 8} more" if len(items) > 8 else ""
            head.append(f"#   {row}: " + "; ".join(items[:8]) + more)
        if not counters:
            head.pop()
        return head

    # -- the run's files
    def _write_timeline(self) -> dict:
        year = self.years.most_common(1)[0][0] if self.years else datetime.now().year
        items, untimed = [], 0
        for ts, idx, no, text in self.tl:
            dt = parse_ts(ts, year)
            if dt is None:
                untimed += 1
                continue
            items.append((dt, idx, no, text))
        items.sort(key=lambda x: (x[0], x[1], x[2]))
        rendered, stamps, day = [], [], None
        for dt, idx, no, text in items:
            if dt.date() != day:
                day = dt.date()
                rendered.append(f"--- {day.isoformat()} ---")
                stamps.append(dt)
            rendered.append(f"{dt:%H:%M:%S} [{idx:03d}:{no}] {text}")
            stamps.append(dt)
        blocks = partition(self.c.counts([r + "\n" for r in rendered]), self.n_blocks, self.min_block)
        used = sorted({idx for _, idx, _, _ in items})
        names = {i + 1: _short_name(e["source"], 1) for i, e in enumerate(self.index)}
        excluded = [_short_name(e["source"], 1) for e in self.index
                    if self.tl_exclude and self.tl_exclude.search(e["source"])]
        head = [f"# TIMELINE: {len(items):,} lines from {len(used)} digests"
                + (f", {items[0][0]:%Y-%m-%d %H:%M:%S} .. {items[-1][0]:%Y-%m-%d %H:%M:%S}" if items else "")
                + "; times as written in the logs (time zones not converted)",
                "# 'HH:MM:SS [NNN:line] text': NNN = digest NNN in index.txt, line = the original line in its source;",
                "# suppressed templates, JSON dumps and ovsdb counters are only in the digests",
                "# sources: " + "; ".join(f"{i:03d} {names[i]}" for i in used)]
        if untimed or excluded:
            head.append(f"# not here: {untimed} lines without a usable timestamp"
                        + (f"; excluded files: {', '.join(excluded)}" if excluded else ""))
        many = len(blocks) > 1
        rows_at = len(head) + 1
        if many:
            head.append(f"# blocks ({len(blocks)}):")
            head.extend([""] * len(blocks))
        pos = len(head) + 1
        out = []
        for k, (s, e) in enumerate(blocks):
            t0, t1 = f"{stamps[s]:%Y-%m-%d %H:%M:%S}", f"{stamps[e - 1]:%Y-%m-%d %H:%M:%S}"
            if many:
                head[rows_at + k] = f"#   T{k + 1:02d} {t0} .. {t1}  timeline line {pos}"
                out.append(f"=== T{k + 1:02d} | {t0} .. {t1} ===")
            out.extend(rendered[s:e])
            pos += (1 if many else 0) + (e - s)
        text_out = "\n".join(head + out) + "\n"
        with open(os.path.join(self.out, "timeline.txt"), "w", encoding="utf-8") as f:
            f.write(text_out)
        return {"lines": len(items), "tokens": self.c.count(text_out), "blocks": len(blocks), "untimed": untimed}

    def finish(self) -> dict:
        if self._json_f is not None:
            self._json_f.close()
        raw = sum(e["raw_tokens"] for e in self.index)
        dig = sum(e["digest_tokens"] for e in self.index)
        with open(os.path.join(self.out, "index.txt"), "w", encoding="utf-8") as f:
            f.write(f"# Digest index: {len(self.index)} log streams; raw {raw:,} tokens -> digests {dig:,} tokens "
                    f"({100 * dig / max(raw, 1):.1f}%)\n"
                    "#\n"
                    "# How to read a digest:\n"
                    "#  - every body line is '<original line no>| <text>'; timestamps and [tid=N] are removed,\n"
                    "#    UUIDs shortened to 8 hex digits; the original lines are at those numbers in the source\n"
                    "#  - '[xN, last L.. @time]': N identical lines folded into the first one\n"
                    f"#  - templates with {self.spam_count}+ lines in a file (or matching --drop) are suppressed: the\n"
                    "#    header lists them (count, line and time range, example) and '[suppressed T.. from here ...]'\n"
                    "#    stands at the first one; templates.tsv has every template of the run, ids stable across runs\n"
                    f"#  - '[T..: +N more lines ...]': a template had more than {self.max_variants} different lines;\n"
                    f"#    lines longer than {self.max_chars} chars are cut ('...[+N chars]')\n"
                    "#  - '<json in json_dump.tsv>': a JSON dump moved out (time, digest, line, key, sha256, JSON)\n"
                    "#  - '[ovsdb k/n] ...': what changed in snapshot k of a periodic ovsdb dump (rows +/-, values\n"
                    "#    old->new, other text +/-); the full first / last state are in snapshots/, the counters\n"
                    "#    (numeric values) are summed up in the digest's header\n"
                    "#  - a long digest is split into blocks: '=== Bnn | L..L | time .. time ===', listed in its header\n"
                    "#    with their line in the digest file; read the block of the problem's time, then earlier ones\n"
                    "#  - timeline.txt: the digests' lines in time order, 'HH:MM:SS [NNN:line] text'\n"
                    "#\n"
                    "# file | digest tokens | raw tokens | kept % | lines | time span | source\n")
            for e in self.index:
                f.write(f"{e['file']} | {e['digest_tokens']:,} | {e['raw_tokens']:,} | "
                        f"{100 * e['digest_tokens'] / max(e['raw_tokens'], 1):.1f}% | {e['lines']:,} | "
                        f"{e['first_ts']} .. {e['last_ts']} | {e['source']}\n")
        with open(os.path.join(self.out, "templates.tsv"), "w", encoding="utf-8") as f:
            f.write("id\tcount\traw_tokens\tstreams\tsuppressed_in\ttemplate\texample\n")
            for tid, g in sorted(self.templates.items(), key=lambda kv: -kv[1]["tokens"]):
                tpl = g["template"].replace("\t", " ")
                ex = g["example"].replace("\t", " ")
                f.write(f"T{tid}\t{g['count']}\t{g['tokens']}\t{len(g['streams'])}\t{len(g['suppressed_in'])}\t"
                        f"{tpl}\t{ex}\n")
        tl = self._write_timeline() if self.timeline else None
        return {"dir": self.out, "streams": len(self.index), "raw_tokens": raw, "digest_tokens": dig,
                "templates": len(self.templates), "json_lines": self.json_rows, "ovsdb_streams": self.ovs_streams,
                "timeline": tl, "files": self.index}


def print_digest_summary(d: dict, top: int, prefill_tps: list[float]) -> None:
    raw, dig = d["raw_tokens"], d["digest_tokens"]
    print(f"Digest: {d['streams']} file(s) in {d['dir']}/ (+ index.txt, templates.tsv; {d['templates']:,} templates)")
    print(f"  raw {raw:,} tokens -> digests {dig:,} tokens ({100 * dig / max(raw, 1):.1f}%)")
    cols = "  ".join(f"{int(s)} tok/s: {fmt_time(dig / s)}" for s in prefill_tps)
    print(f"  reading every digest once: {cols}")
    if d["json_lines"]:
        print(f"  JSON dumps moved out: {d['json_lines']:,} lines -> json_dump.tsv")
    if d["ovsdb_streams"]:
        print(f"  ovsdb dump files: {d['ovsdb_streams']} (changes in the digest, full states in snapshots/)")
    tl = d.get("timeline")
    if tl:
        cols = "  ".join(f"{int(s)} tok/s: {fmt_time(tl['tokens'] / s)}" for s in prefill_tps)
        print(f"  timeline.txt: {tl['lines']:,} lines, {tl['tokens']:,} tokens, {tl['blocks']} blocks"
              + (f" ({tl['untimed']} lines without a timestamp left out)" if tl["untimed"] else "") + f"; {cols}")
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
    dg.add_argument("--json-min-chars", type=int, default=200,
                    help="a JSON dump this long or longer goes to json_dump.tsv (default 200; 0 = never)")
    dg.add_argument("--full-uuids", action="store_true", help="keep UUIDs whole (default: first 8 hex digits)")
    dg.add_argument("--keep-spaces", action="store_true", help="keep runs of spaces (default: collapsed to two)")
    dg.add_argument("--blocks", type=int, default=20, help="navigation blocks a digest, about (default 20)")
    dg.add_argument("--min-block-tokens", type=int, default=1000, help="smallest block (default 1000 tokens)")
    dg.add_argument("--line-time", action="store_true", help="keep HH:MM:SS on every body line (costs tokens)")
    dg.add_argument("--keep", action="append", metavar="REGEX",
                    help="lines matching are never suppressed (repeatable; still folded and capped)")
    dg.add_argument("--keep-file", action="append", metavar="FILE", help="a file of --keep regexes, one a line")
    dg.add_argument("--drop", action="append", metavar="REGEX", help="lines matching are always suppressed")
    dg.add_argument("--drop-file", action="append", metavar="FILE", help="a file of --drop regexes, one a line")
    dg.add_argument("--no-timeline", action="store_true", help="do not write timeline.txt")
    dg.add_argument("--timeline-exclude", metavar="REGEX", help="files whose name matches stay off the timeline")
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
        sys.exit(f"bad --keep / --drop / --timeline-exclude regex: {e}")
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
