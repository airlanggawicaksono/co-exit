"""Import the legacy board sessions and new board runs into data/raw (PLAN_v1 sec. 2.8, 2.9, 3.1-3.5).

```
legacy_root/<session>  --copy used files, gzip requests.jsonl + clocks.csv once-->  data/raw/legacy_<name>/
FR or BK plan file     --verbatim-------------------------------------------->  plan.json
reference lists + tgz  --check the sha256 of every copied file---------------->  import.json files[].verified_by
```

Every copied file is checked against each reference that lists it (board list, BK manifest.sha256 or the
run3dl tgz). SHA256SUMS holds the sha256 of the uncompressed bytes under the original relative path. Files are
written once: an existing file is compared, never rewritten or re-gzipped (PLAN_v1_1 minor 10). import.json is
written last, so a session without it is incomplete and the next import resumes it. A reference or plan
mismatch stops the session before plan.json, SHA256SUMS and import.json. Every legacy row is mapped
(run3.py:53-60) and validated as a RequestRow; every legacy manifest is converted and validated as a Manifest.
`ingest_legacy` and `ingest_run` return 0 when every check passed, else 1 (each problem is a log event).

A new run (`ingest_run`, the board runs since S11) is imported into dest/<run_id> (data/raw, or data/raw_ext for
the runs of the new slices):

```
runs/<run_id> --DONE.json sha256 check on the original bytes--> kept files
    --requests.jsonl, clocks.csv: gzip once, never scrubbed-----------> <rel>.gz
    --every other file: scrub_home_paths (board home dir -> <user>)--> <rel>
    --sha256 of the bytes as stored (uncompressed)--------------------> SHA256SUMS
    --only if a file was scrubbed--------------------------------------> scrubbed.json (not in SHA256SUMS)
```

| scrubbed.json key | Value |
|---|---|
| original relative path | {"original_sha256": sha256 of the bytes on the board, "replacements": number of HOME_PATH hits} |
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import logging
import os
import posixpath
import re
import tarfile
import time
from collections.abc import Iterable, Mapping
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from coexit.core.config import LaptopLocal, validate
from coexit.core.records import (
    ExcludedGlob,
    ImportedFile,
    LegacyImport,
    Manifest,
    RequestRow,
    RunManifest,
)
from coexit.core.request_types import ContractError
from coexit.shared.files import sha256_content, write_json_atomic
from coexit.shared.rundir import RunDir, read_done

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
FROZEN_RUN2 = Path("exp2", "frozen", "run2")  # below LaptopLocal.legacy_repo: the FR plans
SUMS, IMPORT, SCRUBBED = "SHA256SUMS", "import.json", "scrubbed.json"
HOME_PATH = re.compile(rb"/home/[^/\s\"'<>\[\]]+")
"""A board home directory: one path component of any characters but '/', whitespace, quotes, '<' '>' and '[' ']'.

The user name is a secret pattern of tests/test_dod_static.py. The replacement /home/<user> does not match, so a
re-import gives the same bytes. Square brackets start a regex or glob in a git.diff, never a user name.
"""
HOME_PATH_REPLACEMENT = b"/home/<user>"
KEEP_TOP = ("session.json", "telemetry/clocks.csv", "telemetry/meta.json")
KEEP_CONDITION = ("manifest.json", "requests.jsonl")
RUN_TOP = ("plan.json", "config.resolved.json", "run.json", "git.diff", "log.jsonl", "DONE.json")
EXCLUDED = (
    ("telemetry/power.csv", "power samples: energy only, the paper is latency only (PLAN_v1 sec. 3.5)"),
    ("*/freq_switch.csv", "header only, no reader (PLAN_v1 sec. 1.4)"),
    ("servers/*", "server logs and ports, read by hand (PLAN_v1 sec. 3.5)"),
    ("jetson_clocks.store*", "board clock snapshot for the restore at the end of the session (ephemeral)"),
)
Refs = Mapping[str, list[tuple[str, str]]]  # path below BK -> [(reference name, sha256)]


@dataclasses.dataclass(frozen=True)
class RefSource:
    """A reference of sha256 values: a sha256sum list or the run3dl tgz; its paths lie below `root` (below BK)."""

    kind: str  # the ImportedFile.verified_by value
    path: str
    root: str


REFS = {
    "bk_manifest": RefSource("bk_manifest", "manifest.sha256", ""),
    "board_profiling": RefSource(
        "board_list", "exp2_pilot_20261020/board_sha256_profiling.txt", "exp2_pilot_20261020"
    ),
    "board_run3": RefSource("board_list", "run3_20261023/board_sha256.txt", "run3_20261023"),
    "board_run3lp": RefSource("board_list", "run3lp_20261026_full/board_sha256.txt", "run3lp_20261026_full"),
    "tgz_run3dl": RefSource("tgz", "run3dl_20261028/run3dl_20261028.tgz", "run3dl_20261028"),
}


@dataclasses.dataclass(frozen=True)
class LegacySession:
    """One legacy session of PLAN_v1 sec. 3.1-3.2: its plan file and its references (preferred first)."""

    run_id: str
    source: str
    plan: str  # "fr:<path below FR>" or "bk:<path below BK>"
    refs: tuple[str, ...]
    build_commit: str
    build_evidence: str
    notes: str = ""
    history: tuple[str, ...] = ()


_B131, _BEB0, _BA6F, _B7CD = (
    "131f1f1a197aaba9d2e358f7f72b2da1cd5a57c6",
    "eb0447fc90135b2771f11a57419348339dd561bf",
    "a6fccb3d2d3e782deb382d48b07d66ab0a8d8773",
    "7cd16169b1fbdae68dc958746f987c903179c216",
)
_FROM_SESSION = "session.json git.commit"
_KILLED = "no session.json: the memory watchdog killed the session ({}), so run_session never wrote it"
SESSIONS = (
    LegacySession(
        "legacy_run1", "exp2_pilot_20261020/session_run1", "fr:plans/plan_run1_3fam.json", ("bk_manifest",),
        _B131, _FROM_SESSION + " (dirty; diff_sha256 = sha256 of empty input, untracked files only)",
        history=("check1.txt", "refetch.txt", "check2.txt"),
    ),
    LegacySession(
        "legacy_run1b", "exp2_pilot_20261020/session_run1b", "fr:plans/plan_run1b_816.json",
        ("board_profiling",), _B131, _FROM_SESSION,
    ),
    LegacySession(
        "legacy_run1d", "exp2_pilot_20261020/session_run1d", "fr:plans/plan_run1d_llama.json",
        ("board_profiling",), _B131, _FROM_SESSION,
    ),
    LegacySession(
        "legacy_run1e", "exp2_pilot_20261020/session_run1e", "fr:plans/plan_run1e_ref.json",
        ("board_profiling",), _B131, _FROM_SESSION,
    ),
    LegacySession(
        "legacy_run3", "run3_20261023/run3/session_run3", "bk:run3_20261023/run3/plan_run3.json", ("board_run3",),
        _BEB0, "manifest times vs git log (PLAN_v1 sec. 3.1); the build of session_run3x",
        _KILLED.format("run3_20261023/run3/run3.log:4") + "; plan matched by condition id",
    ),
    LegacySession(
        "legacy_run3x", "run3_20261023/run3/session_run3x", "bk:run3_20261023/run3/plan_run3_extra.json",
        ("board_run3",), _BEB0, _FROM_SESSION,
    ),
    LegacySession(
        "legacy_run3_nogate", "run3_20261023/run3/session_run3_nogate",
        "bk:run3_20261023/run3/plan_run3_nogate.json", ("board_run3",), _BA6F, _FROM_SESSION,
    ),
    LegacySession(
        "legacy_run3lp", "run3lp_20261026_full/run3lp/session_run3lp",
        "bk:run3lp_20261026_full/run3lp/plan_run3lp.json", ("board_run3lp",), _B7CD, _FROM_SESSION,
        "not imported: session_run3lp_eslp (empty aborted session) and plan_run3lp_eslp.json (PLAN_v1_1 minor 15)",
    ),
    LegacySession(
        "legacy_run3dl_201", "run3dl_20261028/run3dl/session_run3dl_201",
        "bk:run3dl_20261028/run3dl/plan_run3dl_201.json", ("tgz_run3dl",), _B7CD,
        "run3dl_20261028/run3dl/run3dl_chain.sh:3 (board code 7cd1616, clean)",
        _KILLED.format("run3dl_20261028/run3dl/run3dl_201.log:4") + "; plan matched by condition id",
    ),
    LegacySession(
        "legacy_run3dl_670", "run3dl_20261028/run3dl/session_run3dl_670",
        "bk:run3dl_20261028/run3dl/plan_run3dl_670.json", ("tgz_run3dl",), _B7CD, _FROM_SESSION,
    ),
)  # fmt: skip
_ROW_HEAD = ("condition_id", "req_id", "family")
_ROW_TAIL = (
    "t_arrival_ns", "t_arrival_actual_ns", "t_deadline_ns", "t_admit_ns", "t_srv_recv_ns", "t_start_ns",
    "t_end_ns", "t_done_ns", "n_in_service_at_admit", "queue_len_at_arrival", "reached", "completion",
    "outcome", "tokens_done", "ckpt",
)  # fmt: skip
_MANIFEST_FIELDS = (
    "condition_id", "mode", "arm", "gpu_mhz", "emc_mhz", "t_wall_start_ns", "t_mono_start_ns", "t_mono_end_ns",
    "settle_s", "valid", "invalid_reason", "board_readback", "repeat", "n_requests", "n_warmup", "seed",
    "workload", "cell", "split",
)  # fmt: skip


# ------------------------------------------------------------------------------------------- legacy mapping
def map_legacy_row(row: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return a legacy request row in the RequestRow fields (legacy exp2/analyze/run3.py:53-60).

    arrival_type_id = req_type_id if present, else type_id; run_type_id = type_id when t_admit_ns is set, else
    None; pauses = the legacy pauses (absent = not an LP method). Dropped: exit, klass, target, server, policy,
    policy_spec, f_mhz, seed, mode.

    Args:
        row: One legacy requests.jsonl row.
        manifest: The legacy manifest (or plan condition) of the row; condition_id and mode must match.

    Raises:
        ContractError: The row belongs to another condition or mode.
        KeyError: A legacy row field is missing.
    """
    if row["condition_id"] != manifest["condition_id"] or row["mode"] != manifest["mode"]:
        raise ContractError(
            f"row {row['req_id']} of {row['condition_id']}/{row['mode']} is not of {manifest['condition_id']}"
        )
    out = {k: row[k] for k in _ROW_HEAD}
    out["arrival_type_id"] = row.get("req_type_id", row["type_id"])
    out["run_type_id"] = row["type_id"] if row["t_admit_ns"] is not None else None
    out.update((k, row[k]) for k in _ROW_TAIL)
    out.update(pauses=row.get("pauses"), is_warmup=row["is_warmup"], err=row["err"])
    return out


def method_from_legacy(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return the MethodConfig dict of legacy policy params: exit_rule -> rule; the LP flag is False if absent."""
    out = {"rule": params["exit_rule"], **{k: v for k, v in params.items() if k != "exit_rule"}}
    if out["rule"] in ("edgeserving", "coexit"):
        out.setdefault("preempt_llama_at_token", False)  # builds before 7cd1616 had no limited preemption
    return out


def manifest_from_legacy(legacy: Mapping[str, Any], plan_condition: Mapping[str, Any] | None) -> Manifest:
    """Return the Manifest of a legacy exp2.manifest/1 dict; an open one takes deadlines_s from its plan condition.

    Raises:
        ContractError: Wrong schema, an open manifest without a plan condition, or a Manifest rule fails.
    """
    cid = legacy.get("condition_id")
    if legacy.get("schema") != "exp2.manifest/1":
        raise ContractError(f"manifest {cid}: schema must be 'exp2.manifest/1', got {legacy.get('schema')!r}")
    out = {k: legacy[k] for k in _MANIFEST_FIELDS}
    if legacy["mode"] == "open":
        if plan_condition is None:
            raise ContractError(f"manifest {cid}: an open manifest needs its plan condition (deadlines_s)")
        out["method"] = legacy["policy_key"]
        out["method_config"] = method_from_legacy(legacy["policy_spec"]["params"])
        out["deadlines_s"] = plan_condition["deadlines_s"]
    return validate(Manifest, out, f"legacy manifest {cid}")


def check_rows(
    lines: Iterable[str], manifest: Manifest, legacy: Mapping[str, Any] | None, where: str
) -> list[int]:
    """Validate every row as a RequestRow (a legacy row is mapped first); return [valid, invalid].

    The first error of the file is logged as one "invalid_rows" warning (never one event per row).
    """
    lp = bool(getattr(manifest.method_config, "limited_preemption", False))
    ctx = {"mode": manifest.mode, "lp": lp}
    counts, first = [0, 0], None
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            RequestRow.model_validate(row if legacy is None else map_legacy_row(row, legacy), context=ctx)
            counts[0] += 1
        except (ValueError, KeyError, TypeError) as err:
            counts[1] += 1
            first = first or f"{where}:{n}: {err}"
    if first:
        log.warning("invalid_rows", extra={"fields": {"file": where, "invalid": counts[1], "first": first}})
    return counts


# ------------------------------------------------------------------------------------------- references
def _list_refs(text: str, root: str) -> Iterable[tuple[str, str]]:
    """Yield (path below BK, sha256) of a sha256sum list whose paths are relative to root."""
    for line in text.splitlines():
        if line.strip():
            sha, path = line.split(None, 1)
            path = path.strip().lstrip("*")
            while path.startswith("./"):
                path = path[2:]
            yield posixpath.normpath(posixpath.join(root, path)), sha


def _tgz_refs(path: Path, root: str) -> Iterable[tuple[str, str]]:
    """Yield (path below BK, sha256) of the kept members of a tgz (read in memory, nothing is extracted)."""
    names = (*KEEP_CONDITION, *(posixpath.basename(k) for k in KEEP_TOP))
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            fh = tf.extractfile(member) if member.isfile() else None
            if fh is not None and posixpath.basename(member.name) in names:
                name = member.name.replace("\\", "/").lstrip("./")
                yield posixpath.normpath(posixpath.join(root, name)), hashlib.sha256(fh.read()).hexdigest()


def load_refs(legacy_root: Path) -> dict[str, list[tuple[str, str]]]:
    """Return {path below BK: [(reference name, sha256), ...]} over every reference of REFS."""
    out: dict[str, list[tuple[str, str]]] = {}
    for name, ref in REFS.items():
        path = legacy_root / ref.path
        if ref.kind == "tgz":
            pairs = _tgz_refs(path, ref.root)
        else:
            pairs = _list_refs(path.read_text(encoding="utf-8"), ref.root)
        for key, sha in pairs:
            out.setdefault(key, []).append((name, sha))
    return out


def _verified(key: str, sha: str, refs: Refs, prefer: tuple[str, ...]) -> tuple[str, str | None, list[str]]:
    """Return (verified_by, reference path, mismatches) of one file; every reference that lists it must agree."""
    hits = refs.get(key, [])
    bad = [f"{key}: sha256 {sha} differs from {REFS[n].path} ({want})" for n, want in hits if want != sha]
    if not hits:
        return "none", None, bad
    name = next((n for n in prefer if any(h[0] == n for h in hits)), hits[0][0])
    return REFS[name].kind, REFS[name].path, bad


# ------------------------------------------------------------------------------------------- files
def _write_once(path: Path, data: bytes, gz: bool) -> None:
    """Write data (gzip when gz) unless the file exists; an existing file must hold the same content."""
    if path.exists():
        if sha256_content(path) != hashlib.sha256(data).hexdigest():
            raise ContractError(f"{path} exists with other content; it is never rewritten")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as raw:
        if gz:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as fh:
                fh.write(data)
        else:
            raw.write(data)
    os.replace(tmp, path)


def _write_sums(dest: Path, sums: Mapping[str, str]) -> None:
    text = "".join(f"{sha}  {path}\n" for path, sha in sorted(sums.items()))
    _write_once(dest / SUMS, text.encode("utf-8"), gz=False)


def read_sums(run_dir: Path) -> dict[str, str]:
    """Return {original relative path: sha256} of the SHA256SUMS of an imported run."""
    return dict(_list_refs((run_dir / SUMS).read_text(encoding="utf-8"), ""))


def stored_name(rel: str) -> str:
    """Return the stored name of an original relative path: requests.jsonl and clocks.csv are gzipped."""
    gz = rel == "telemetry/clocks.csv" or posixpath.basename(rel) == "requests.jsonl"
    return rel + ".gz" if gz else rel


def _is_condition_file(rel: str) -> bool:
    parts = rel.split("/")
    return len(parts) == 2 and parts[0] not in ("telemetry", "servers") and parts[1] in KEEP_CONDITION


def _session_files(src: Path) -> tuple[list[str], list[str]]:
    """Return (kept relative paths sorted, excluded globs used); a file in neither list is an error."""
    kept, used = [], set()
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = path.relative_to(src).as_posix()
        if rel in KEEP_TOP or _is_condition_file(rel):
            kept.append(rel)
            continue
        glob = next((g for g, _ in EXCLUDED if fnmatchcase(rel, g)), None)
        if glob is None:
            raise ContractError(f"{path}: not a kept file and not in an excluded glob")
        used.add(glob)
    return kept, sorted(used)


# ------------------------------------------------------------------------------------------- legacy import
@dataclasses.dataclass
class _State:
    """What the import of one legacy session collects while it walks the files."""

    files: list[ImportedFile] = dataclasses.field(default_factory=list)
    sums: dict[str, str] = dataclasses.field(default_factory=dict)
    manifests: dict[str, tuple[dict[str, Any], Manifest]] = dataclasses.field(default_factory=dict)
    rows: list[int] = dataclasses.field(default_factory=lambda: [0, 0])
    fatal: list[str] = dataclasses.field(default_factory=list)
    """Reference or plan mismatches: the session is left incomplete (no import.json)."""
    problems: list[str] = dataclasses.field(default_factory=list)
    """Facts recorded in import.json that fail the DoD: unverified files, invalid rows."""


def _check_condition(legacy: Mapping[str, Any], cond: Mapping[str, Any] | None) -> list[str]:
    """Return the fields of a legacy manifest that differ from its plan condition (policy == policy_spec)."""
    cid = legacy["condition_id"]
    if cond is None:
        return [f"{cid}: not a condition of the plan"]
    bad = [k for k in cond if k in legacy and legacy[k] != cond[k]]
    bad += ["policy_spec"] if "policy" in cond and legacy.get("policy_spec") != cond["policy"] else []
    return [f"{cid}: manifest {k} differs from the plan" for k in bad]


def _take_manifest(cid: str, data: bytes, plan_conds: Mapping[str, Any], st: _State) -> None:
    legacy = json.loads(data)
    cond = plan_conds.get(legacy["condition_id"])
    st.fatal += _check_condition(legacy, cond)
    st.fatal += (
        [f"{cid}: manifest condition_id {legacy['condition_id']}"] if legacy["condition_id"] != cid else []
    )
    try:
        st.manifests[cid] = (legacy, manifest_from_legacy(legacy, cond))
    except ContractError as err:
        st.fatal.append(f"{cid}/manifest.json: {err}")


def _take_rows(cid: str, data: bytes, st: _State) -> None:
    if cid not in st.manifests:
        st.fatal.append(f"{cid}/requests.jsonl: no valid manifest.json next to it")
        return
    legacy, manifest = st.manifests[cid]
    valid, invalid = check_rows(data.decode("utf-8").splitlines(), manifest, legacy, f"{cid}/requests.jsonl")
    st.rows = [st.rows[0] + valid, st.rows[1] + invalid]


def _take_file(
    s: LegacySession, rel: str, ctx: tuple[Path, Path, Refs, Mapping[str, Any]], st: _State
) -> None:
    """Copy one session file once it matches its references, then check the manifest or rows it holds."""
    src, dest, refs, plan_conds = ctx
    data = (src / rel).read_bytes()
    sha, key, stored = hashlib.sha256(data).hexdigest(), posixpath.join(s.source, rel), stored_name(rel)
    kind, ref, mismatches = _verified(key, sha, refs, s.refs)
    st.fatal += mismatches
    st.problems += [f"{key}: no reference lists this file"] if kind == "none" else []
    if mismatches:
        return  # a file that differs from a reference is never copied
    _write_once(dest / stored, data, gz=stored != rel)
    st.files.append(
        ImportedFile(path=rel, bytes=len(data), sha256=sha, stored_as=stored, verified_by=kind, ref=ref)
    )
    st.sums[rel] = sha
    cid, _, name = rel.rpartition("/")
    if name == "manifest.json":
        _take_manifest(cid, data, plan_conds, st)
    elif name == "requests.jsonl":
        _take_rows(cid, data, st)


def _history(legacy_root: Path, names: tuple[str, ...]) -> tuple[str, ...]:
    """Describe the copy-check files of a session (run1: check1, refetch, check2) by sha256 and line counts."""
    out = []
    for name in names:
        data = (legacy_root / name).read_bytes()
        lines = data.decode("utf-8").splitlines()
        n_failed = sum("FAILED" in line for line in lines)
        sha = hashlib.sha256(data).hexdigest()
        out.append(f"{name}: sha256 {sha}, {len(data)} bytes, {len(lines)} lines, {n_failed} with FAILED")
    return tuple(out)


def _session_checks(
    s: LegacySession, plan: Mapping[str, Any], session: Mapping[str, Any] | None
) -> list[str]:
    """Return the mismatches of session.json against the plan sha256 and the build commit of the table."""
    if session is None:
        return []  # the plan was matched condition by condition (_check_condition)
    bad = (
        [] if session["plan_sha256"] == plan["sha256"] else [f"{s.run_id}: session.json plan_sha256 != plan"]
    )
    commit = session["git"]["commit"]
    return bad + (
        [f"{s.run_id}: session.json git.commit {commit} != {s.build_commit}"]
        if commit != s.build_commit
        else []
    )


def _import_session(s: LegacySession, local: LaptopLocal, refs: Refs, dest: Path) -> list[str]:
    """Import one legacy session; return its problems (any fatal one leaves the session without import.json)."""
    src = local.legacy_root / s.source
    root, _, rel = s.plan.partition(":")
    plan_bytes = (
        ((local.legacy_repo / FROZEN_RUN2) if root == "fr" else local.legacy_root).joinpath(rel).read_bytes()
    )
    plan = json.loads(plan_bytes)
    kept, used = _session_files(src)
    st = _State()
    for name in kept:
        _take_file(s, name, (src, dest, refs, {c["condition_id"]: c for c in plan["conditions"]}), st)
    session = json.loads((src / "session.json").read_bytes()) if "session.json" in kept else None
    st.fatal += _session_checks(s, plan, session) + ([] if st.manifests else [f"{s.run_id}: no manifest"])
    if st.fatal:
        return st.fatal + st.problems
    _write_once(dest / "plan.json", plan_bytes, gz=False)
    st.sums["plan.json"] = hashlib.sha256(plan_bytes).hexdigest()
    _write_sums(dest, st.sums)
    record = LegacyImport(
        run_id=s.run_id, source_dir=s.source, build_commit=s.build_commit,
        build_dirty=None if session is None else session["git"]["dirty"], build_evidence=s.build_evidence,
        plan_file=s.plan, plan_sha256=st.sums["plan.json"], has_session_json=session is not None,
        files=tuple(st.files), excluded=tuple(ExcludedGlob(glob=g, reason=dict(EXCLUDED)[g]) for g in used),
        history=_history(local.legacy_root, s.history), rows_valid=st.rows[0], rows_invalid=st.rows[1],
        notes=s.notes,
    )  # fmt: skip
    write_json_atomic(dest / IMPORT, record.model_dump(mode="json"))
    return st.problems + ([f"{s.run_id}: {st.rows[1]} invalid rows"] if st.rows[1] else [])


# ------------------------------------------------------------------------------------------- legacy verify
def _file_problems(dest: Path, imp: LegacyImport, sums: Mapping[str, str], refs: Refs) -> list[str]:
    """Check every import.json file against SHA256SUMS and against every reference that lists it."""
    by_path = {r.path: n for n, r in REFS.items()}
    out = []
    for f in imp.files:
        key = posixpath.join(imp.source_dir, f.path)
        kind, ref, mismatches = _verified(key, f.sha256, refs, (by_path.get(f.ref or ""),))
        out += mismatches + ([f"{key}: no reference lists this file"] if kind == "none" else [])
        out += (
            [f"{key}: import.json says {f.verified_by} {f.ref}"]
            if (kind, ref) != (f.verified_by, f.ref)
            else []
        )
        out += [f"{dest}/{f.path}: import.json sha256 != {SUMS}"] if sums.get(f.path) != f.sha256 else []
    return out


def verify_session(dest: Path, refs: Refs) -> list[str]:
    """Check one imported session: import.json, SHA256SUMS, the stored bytes, the references, invalid rows."""
    if not (dest / IMPORT).is_file():
        return [f"{dest}: no {IMPORT} (not imported, or the import stopped)"]
    imp = validate(LegacyImport, json.loads((dest / IMPORT).read_text(encoding="utf-8")), str(dest / IMPORT))
    sums = read_sums(dest)
    out = [] if sums.get("plan.json") == imp.plan_sha256 else [f"{dest}: plan.json sha256 != import.json"]
    if set(sums) != {f.path for f in imp.files} | {"plan.json"}:
        out.append(f"{dest}: {SUMS} paths != import.json files + plan.json")
    out += _file_problems(dest, imp, sums, refs)
    out += [
        f"{dest}/{stored_name(r)}: content != {SUMS}"
        for r, sha in sums.items()
        if sha256_content(dest / stored_name(r)) != sha
    ]
    stored = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    extra = sorted(stored - {stored_name(r) for r in sums} - {SUMS, IMPORT})
    out += [f"{dest}: files outside {SUMS}: {extra}"] if extra else []
    return out + ([f"{dest}: {imp.rows_invalid} invalid rows"] if imp.rows_invalid else [])


def ingest_legacy(local: LaptopLocal, verify: bool, raw_dir: Path = RAW_DIR) -> int:
    """Import every session of SESSIONS into raw_dir/<run_id>; verify=True only checks what is there.

    A session that already has import.json is verified, never rewritten. Returns 0 when every check passed,
    else 1; each problem is logged as an "ingest_problem" error event.
    """
    t0 = time.perf_counter()
    log.info("ingest_start", extra={"fields": {"verify": verify, "raw_dir": str(raw_dir)}})
    refs = load_refs(local.legacy_root)
    n_problems = 0
    for s in SESSIONS:
        dest, t1 = raw_dir / s.run_id, time.perf_counter()
        check_only = verify or (dest / IMPORT).is_file()
        problems = verify_session(dest, refs) if check_only else _import_session(s, local, refs, dest)
        for p in problems:
            log.error("ingest_problem", extra={"fields": {"run_id": s.run_id, "problem": p}})
        n_problems += len(problems)
        fields = {"run_id": s.run_id, "problems": len(problems), "wall_s": round(time.perf_counter() - t1, 3)}
        log.info("session_verified" if check_only else "session_imported", extra={"fields": fields})
    log.info(
        "ingest_end", extra={"fields": {"problems": n_problems, "wall_s": round(time.perf_counter() - t0, 3)}}
    )
    return int(n_problems > 0)


# ------------------------------------------------------------------------------------------- new runs
def _run_files(src: Path) -> list[str]:
    """Return the relative paths of a new run that are imported; power.csv, servers/ and others are skipped."""
    out, skipped = [], []
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = path.relative_to(src).as_posix()
        keep = rel in RUN_TOP or rel in KEEP_TOP[1:] or _is_condition_file(rel)
        (out if keep else skipped).append(rel)
    if skipped:
        log.info("ingest_run_skip", extra={"fields": {"run": str(src), "skipped": skipped}})
    return out


def scrub_home_paths(data: bytes) -> tuple[bytes, int]:
    """Return (data with every HOME_PATH match replaced by HOME_PATH_REPLACEMENT, number of matches)."""
    return HOME_PATH.subn(HOME_PATH_REPLACEMENT, data)


def ingest_run(src: Path, dest: Path) -> int:
    """Import a finished board run (DONE.json present) into dest/<run_id>; return 0 when every check passed.

    requests.jsonl and clocks.csv are gzipped once; telemetry/power.csv and servers/ are skipped. Every file that
    DONE.json lists must match its sha256 (checked on the original bytes), every manifest must be a Manifest and
    every row a RequestRow. Every other file is stored through scrub_home_paths; SHA256SUMS holds the sha256 of
    the bytes as stored (uncompressed) and scrubbed.json the original sha256 of each scrubbed file.

    Raises:
        ContractError: No DONE.json, or run.json is not a RunManifest.
    """
    run = RunDir(Path(src))
    done = read_done(run)
    if done is None:
        raise ContractError(f"{src}: no DONE.json; a run is imported only after it has ended")
    meta = validate(RunManifest, json.loads(run.run_json.read_text(encoding="utf-8")), str(run.run_json))
    out, sums, problems, rows = Path(dest) / meta.run_id, {}, [], [0, 0]
    scrubbed: dict[str, dict[str, Any]] = {}
    for rel in _run_files(run.root):
        data = (run.root / rel).read_bytes()
        original = hashlib.sha256(data).hexdigest()
        problems += [f"{rel}: sha256 != DONE.json"] if done.sha256.get(rel, original) != original else []
        gz = stored_name(rel) != rel
        stored, n = (data, 0) if gz else scrub_home_paths(data)
        if n:
            scrubbed[rel] = {"original_sha256": original, "replacements": n}
        sums[rel] = original if not n else hashlib.sha256(stored).hexdigest()
        _write_once(out / stored_name(rel), stored, gz=gz)
        if rel.endswith("/requests.jsonl"):
            cid = rel.rpartition("/")[0]
            manifest = validate(Manifest, json.loads((run.root / cid / "manifest.json").read_bytes()), cid)
            counts = check_rows(data.decode("utf-8").splitlines(), manifest, None, rel)
            rows = [rows[0] + counts[0], rows[1] + counts[1]]
    _write_sums(out, sums)
    if scrubbed:
        text = json.dumps(scrubbed, indent=2, sort_keys=True) + "\n"
        _write_once(out / SCRUBBED, text.encode("utf-8"), gz=False)
    problems += [f"{rows[1]} invalid rows"] if rows[1] else []
    for p in problems:
        log.error("ingest_problem", extra={"fields": {"run_id": meta.run_id, "problem": p}})
    fields = {
        "run_id": meta.run_id, "rows_valid": rows[0], "status": done.status, "problems": len(problems),
        "scrubbed": sorted(scrubbed),
    }  # fmt: skip
    log.info("run_imported", extra={"fields": fields})
    return int(bool(problems))
