"""One-time generator of the runtime fixtures (slice S0.4a). It runs the OLD code from git-archive extracts.

    python tools/legacy/fx_runtime.py       (reads configs/laptop_local.toml: legacy_repo, legacy_code)

Each extract runs in its own process: ``python -I -B fx_runtime.py --worker <extract dir>`` puts the extract first
on sys.path, reads one JSON task from stdin and writes one JSON result to stdout. Data inputs come from FR
(<legacy_repo>/exp2/frozen/run2, sha256 checked against freeze.json), never from an extract (CRLF text files).

Fixtures in tests/fixtures/legacy/ (gzipped JSON lines, sorted keys, gzip mtime 0 and filename ""):

decisions_<method>.jsonl.gz: 2000 seeded views per method (build 7cd1616, FR types.json, FR M1, f 1020 MHz)
    view   legacy DispatchView.to_json (contracts.py:865-867)
    lp     null without preemption, else {"paused": {req_id: tokens_done}, "pause_pending": [req_id],
           "paused_ns": {req_id: ns}}, set on the policy before the call
    out    admit_exits = ExitPolicy.admit_exits(view) as [[req_id, run_type_id]]; pause_ids = ExitPolicy.pause_ids on
           the view after the admits (built as policies.py:279-294), [] without preemption. One ExitPolicy per
           method serves all its views (it keeps only memo caches between calls)
sequences_<method>.jsonl.gz: 7 cells (plan_run3.CELLS) x 5 seeds (plan_run3.SEED + 0..4), 60 requests each
    events     [kind, payload, now_ns, lp] per AdmissionCore call: arrive (QueuedReq.to_json), done (req_id),
               tick (null); lp = the policy LP state just before the call (null without preemption)
    decisions  the Decision of each event (policies.py:211-218, tuples as lists)
    Recorded while the old Dispatcher runs the schedule in VirtualLPDispatcher (test_dispatcher_lp.py:30):
    service = tau p50 of the run type at f_max, LLaMA token by token, family deadlines plan_run3.DEADLINES_S
serving_disp.jsonl.gz: one line per (scenario, method); types = TAU_S fakes (test_dispatcher_lp.py:20), FR M1
    scenario   {name, cond (the full condition), rig (VirtualLPDispatcher kwargs; done_hook "drop_pauses" is
               test_dispatcher_lp.py:274)}; schedule = the items given to run_open (ns after t0)
    rows       requests.jsonl in file order (legacy rows); ctl = VirtualLPDispatcher.ctl [[op, req_id, t_ns]]
    sent       {family: every message the dispatcher sent}; summary = run_open result (virtual clock)
serving_srv.jsonl.gz: one line per scenario (rig of test_serve_server_lp.py:24-49)
    scenario   {name, family, exit, seg_ms, adapter "fake" | "boom_at_5" (:222), close_peer}
    inbox      [[t_ms, message]] in delivery order; a string message is sent as raw UTF-8 bytes
    sent, n_poll, return ("stop", "disconnect" or "raise:ValueError"; any other exception stops the tool)

Printed: lines, bytes and sha256 per file, the c1x table (eb0447f and a6fccb3 admit_exits on the same views versus
7cd1616), the plan_run1 verdict (131f1f1 plan_run1.main with its CLI defaults versus FR plans/plan_run1_3fam.json)
and the wall time.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import tomllib

CX = Path(__file__).resolve().parents[2]
OUT_DIR = CX / "tests" / "fixtures" / "legacy"
LOCAL = CX / "configs" / "laptop_local.toml"
BUILD, C1X_BUILDS, PLAN_BUILD = "7cd1616", ("eb0447f", "a6fccb3"), "131f1f1"
FR_SHA = {  # freeze.json inputs, as in data/frozen/SOURCES.toml
    "types.json": "efee085624b9a18b9639bb05a99d8eb8086cc9fc99f4c64f4d8f050dfa47dcc3",
    "slowdown.json": "80b9eb5f7ed398398f762ef84cb9167e7e6910f2cb2e69be0dc4e1c4c3180e55",
}
# The 8 board methods: exits.py:52-55 METHODS + coexit_nogate + LP_METHODS (greedy_gate never ran on the board).
METHODS = (
    "all_final",
    "all_early",
    "edgeserving",
    "greedy",
    "coexit",
    "coexit_nogate",
    "edgeserving_lp",
    "coexit_lp",
)
F_MHZ = 1020  # plan_run3.py:54
NS, MS = 1_000_000_000, 1_000_000
ORIGIN = 7_000_000_000  # virtual clock origin, test_serve_dispatcher.py:40
N_VIEWS, VIEW_SEED, T_BASE_NS = 2000, 20261116, 1_000 * NS
P_IDLE, P_BUSY = 0.3, 0.45  # view: nothing in service; one family has a job in service
N_SEQ, N_REPS, N_MIXB = 60, 5, 24
SRV_SEED, N_SRV_LLAMA, N_SRV_OTHER = 20261117, 24, 6
PLAN_RUN1_ARGV = ["--exits", "bert=5,23", "llama=3,15", "yolo=1,5"]  # session exits of plan_run1_3fam.json
DL_S = {"bert": 0.1, "yolo": 0.1, "llama": 3.35}  # test_dispatcher_exits.py:21 = plan_run3.DEADLINES_S
SRV_DEFAULTS = {"family": "llama", "exit": 15, "seg_ms": 100.0, "adapter": "fake", "close_peer": False}

_L, _B = ("L", "llama:15", 0, 5000), ("b", "bert:23", 250, 4000)
# (name, items (req_id, type_id, t_ms, deadline_ms), cond kwargs, rig kwargs) of the old dispatcher tests
FIXED_DISP = (
    # test_dispatcher_lp.py:167-324
    ("lp_short_waits_for_llama", (_L, _B), {}, {}),
    (
        "lp_llama_admitted_while_short_waits",
        (("b0", "bert:23", 0, 1_000_000), ("L", "llama:15", 10, 3410), ("b1", "bert:23", 20, 1_000_020)),
        {},
        {},
    ),
    (
        "lp_second_short_while_pending",
        (_L, ("b1", "bert:23", 250, 4000), ("b2", "bert:5", 270, 4000)),
        {},
        {},
    ),
    ("lp_done_while_pending", (_L, ("b", "bert:23", 3150, 4000)), {}, {}),
    ("lp_short_expires_while_pending", (_L, ("b", "bert:23", 250, 290)), {}, {}),
    ("lp_resume_lag", (_L, _B), {}, {"resume_lag_ns": 2 * MS}),
    ("lp_done_without_pauses", (_L, _B), {}, {"done_hook": "drop_pauses"}),
    (
        "lp_paused_past_hang_timeout",
        (("L", "llama:15", 0, 300_000), ("b1", "bert:23", 250, 400_000), ("b2", "bert:23", 50_000, 400_000)),
        {},
        {"service": {"bert:23": 100 * NS}},
    ),
    (
        "lp_server_dies_while_paused",
        (_L, _B, ("L2", "llama:15", 1000, 6000)),
        {},
        {"die_at_ns": ORIGIN + 350 * MS},
    ),
    # test_dispatcher_exits.py:36-137
    ("ex_one_request", (("r1", "bert:23", 0, 100),), {}, {}),
    (
        "ex_three_families",
        (("r1", "bert:23", 0, 100), ("r2", "yolo:5", 1, 101), ("r3", "llama:15", 2, 3352)),
        {},
        {},
    ),
    ("ex_expired_in_queue", (("r1", "bert:23", 0, 100), ("r2", "bert:23", 5, 15)), {}, {}),
    (
        "ex_family_deadlines",
        (("r1", "bert:23", 3, None), ("r2", "yolo:5", 9, 777), ("r3", "llama:15", 12, None)),
        {"deadlines_s": DL_S},
        {},
    ),
    ("ex_truncated", (("r1", "bert:23", 0, 15),), {}, {"truncate": True}),
)


# ================================================================================================ parent
def main() -> int:
    """Run every worker, write the fixtures and print the report."""
    t0 = time.perf_counter()
    local = tomllib.loads(LOCAL.read_text(encoding="utf-8"))
    code, fr = Path(local["legacy_code"]), Path(local["legacy_repo"]) / "exp2" / "frozen" / "run2"
    inputs = {name.removesuffix(".json"): _read_fr(fr / name, sha) for name, sha in FR_SHA.items()}
    jobs = {"decisions": BUILD, "sequences": BUILD, "serving": BUILD, "plan_run1": PLAN_BUILD}
    with ThreadPoolExecutor(max_workers=len(jobs) + len(C1X_BUILDS)) as pool:
        futs = {
            job: pool.submit(_run_worker, code / sha, {"task": job, **inputs}) for job, sha in jobs.items()
        }
        dec = futs["decisions"].result()[0]
        views = {m: [[x["view"], x["lp"]] for x in lines] for m, lines in dec.items()}
        for build in C1X_BUILDS:
            futs[f"admits_{build}"] = pool.submit(
                _run_worker, code / build, {"task": "admits", **inputs, "views": views}
            )
        res = {job: fut.result() for job, fut in futs.items()}
    files = _write_all(dec, res["sequences"][0], res["serving"][0])
    c1x = _c1x(dec, {b: res[f"admits_{b}"][0] for b in C1X_BUILDS})
    verdict = _plan_verdict(res["plan_run1"][0], fr / "plans" / "plan_run1_3fam.json")
    _report(files, c1x, verdict, {job: r[1] for job, r in res.items()}, time.perf_counter() - t0)
    return 0


def _read_fr(path: Path, sha: str):
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha:
        raise RuntimeError(f"{path}: sha256 {got} != freeze.json {sha}")
    return json.loads(raw)


def _run_worker(root: Path, task: dict):
    """-> (worker result, wall seconds). The worker is this file in a fresh isolated interpreter."""
    t0 = time.perf_counter()
    argv = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", str(root)]
    proc = subprocess.run(argv, input=json.dumps(task).encode("utf-8"), capture_output=True, check=False)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-4000:]
        raise RuntimeError(f"worker {root.name} {task['task']} exit {proc.returncode}:\n{tail}")
    return json.loads(proc.stdout), time.perf_counter() - t0


def _write_all(dec: dict, seq: dict, serving: dict) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    named = [(f"decisions_{m}.jsonl.gz", dec[m]) for m in METHODS]
    named += [(f"sequences_{m}.jsonl.gz", seq[m]) for m in METHODS]
    named += [("serving_disp.jsonl.gz", serving["disp"]), ("serving_srv.jsonl.gz", serving["srv"])]
    return {name: _write(OUT_DIR / name, lines) for name, lines in named}


def _write(path: Path, lines: list) -> tuple:
    """Write gzipped JSON lines byte-identically on every run. -> (lines, bytes, sha256 file, sha256 raw)."""
    raw = "".join(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for x in lines)
    raw = raw.encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=0) as gz:
        gz.write(raw)
    data = buf.getvalue()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return len(lines), len(data), hashlib.sha256(data).hexdigest(), hashlib.sha256(raw).hexdigest()


def _c1x(dec: dict, olds: dict) -> list:
    """[(build, method, equal views, views)]: admit_exits of an older build versus 7cd1616 on the same views."""
    table = []
    for build, res in olds.items():
        for method, admits in res.items():
            ref = [x["out"]["admit_exits"] for x in dec[method]]
            table.append((build, method, sum(a == b for a, b in zip(admits, ref, strict=True)), len(ref)))
    return table


def _plan_verdict(built: dict, ref_path: Path) -> dict:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    bc, rc = built["conditions"], ref["conditions"]
    diff = next((i for i, (a, b) in enumerate(zip(bc, rc, strict=False)) if a != b), None)
    return {
        "conditions_equal": bc == rc,
        "n_conditions": [len(bc), len(rc)],
        "first_differing_condition": diff,
        "plan_equal_without_sha256": {k: v for k, v in built.items() if k != "sha256"}
        == {k: v for k, v in ref.items() if k != "sha256"},
        "sha256_equal": built.get("sha256") == ref.get("sha256"),
    }


def _report(files: dict, c1x: list, verdict: dict, jobs: dict, wall_s: float) -> None:
    print(f"{'file':32} {'lines':>5} {'bytes':>8}  sha256 (file bytes) / sha256 (uncompressed)")
    for name, (n, size, sha, sha_raw) in files.items():
        print(f"{name:32} {n:5d} {size:8d}  {sha} / {sha_raw}")
    print("c1x: admit_exits equal to 7cd1616 on the same views")
    for build, method, equal, total in c1x:
        print(f"  {build} {method:14} {equal}/{total} = {100.0 * equal / total:.2f} %")
    print("plan_run1 (131f1f1 plan_run1.main, CLI defaults) vs FR plans/plan_run1_3fam.json:")
    print("  " + json.dumps(verdict, sort_keys=True))
    print("worker wall s: " + ", ".join(f"{job} {s:.1f}" for job, s in jobs.items()))
    print(f"total wall s: {wall_s:.1f}")


# ================================================================================================ worker
def worker(root: str) -> int:
    """Run one task on the extract at `root` (first on sys.path); JSON task on stdin, JSON result on stdout."""
    sys.path.insert(0, root)
    task = json.loads(sys.stdin.buffer.read())
    with contextlib.redirect_stdout(sys.stderr):
        result = TASKS[task["task"]](task)
    sys.stdout.write(json.dumps(result, separators=(",", ":"), allow_nan=False))
    return 0


def _old_inputs(task: dict, table=None):
    """(TypeTable, M1) of the old build; table defaults to FR types.json."""
    from exp2 import contracts
    from exp2.model import slowdown

    table = table or contracts.TypeTable.from_json(task["types"])
    return table, slowdown.from_json(task["slowdown"], table)


def _specs(exits) -> dict:
    """The widest spec set the build has: board_specs (7cd1616), run3_specs (a6fccb3) or pilot_specs (eb0447f)."""
    for name in ("board_specs", "run3_specs", "pilot_specs"):
        fn = getattr(exits, name, None)
        if fn is not None:
            return fn(F_MHZ)
    raise RuntimeError("exits has no spec builder")


def _set_lp(pol, lp) -> None:
    if lp is not None:
        pol.paused, pol.pause_pending = dict(lp["paused"]), set(lp["pause_pending"])
        pol.paused_ns = dict(lp["paused_ns"])


def _after(contracts, view, pairs):
    """The view after the admits, as AdmissionCore._step builds it (policies.py:279-294)."""
    by_id = {q.req_id: q for q in view.queue}
    admitted = []
    for rid, run in pairs:
        q = by_id[rid]
        admitted.append(contracts.InServiceReq(rid, run, q.family, q.klass, view.now_ns, q.t_deadline_ns))
    taken = {rid for rid, _ in pairs}
    queue = [q for q in view.queue if q.req_id not in taken]
    return contracts.DispatchView(view.now_ns, queue, list(view.in_service) + admitted, view.f_current_mhz)


def _decide(contracts, pol, view_json: dict, lp) -> dict:
    _set_lp(pol, lp)
    view = contracts.DispatchView.from_json(view_json)
    if view.to_json() != view_json:
        raise RuntimeError(f"view does not round-trip through the legacy DispatchView: {view_json}")
    pairs = [list(p) for p in pol.admit_exits(view)]
    preempt = getattr(pol, "preempt", False)
    pause_ids = list(pol.pause_ids(_after(contracts, view, pairs))) if preempt else []
    return {"admit_exits": pairs, "pause_ids": pause_ids}


# ------------------------------------------------------------------------------------------------ c1 views
def _gen_views(ctx, lp: bool, seed: int) -> list:
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(seed))
    return [_gen_view(ctx, rng, lp, i) for i in range(N_VIEWS)]


def _gen_view(ctx, rng, lp: bool, i: int):
    """-> (view json, lp state or None). Board-like: one job per family, queue in arrival order, deadlines set."""
    now = T_BASE_NS + i * 10 * NS + int(rng.integers(NS))
    state = {"paused": {}, "pause_pending": [], "paused_ns": {}}
    busy = [] if rng.random() < P_IDLE else [fam for fam in ctx.menu if rng.random() < P_BUSY]
    in_service = [_gen_job(ctx, rng, now, fam, state if lp else None) for fam in busy]
    view = {
        "now_ns": now,
        "f_current_mhz": F_MHZ,
        "queue": _gen_queue(ctx, rng, now),
        "in_service": in_service,
    }
    return view, (state if lp else None)


def _gen_job(ctx, rng, now: int, fam: str, state):
    """One job in service at the floor or target type; admitted up to 1.5 tau p95 ago, deadline near or past."""
    tid = ctx.menu[fam][int(rng.integers(2))]
    t_admit = now - int(rng.random() * 1.5 * ctx.table.tau(tid, F_MHZ, "p95") * NS)
    d_ns = ctx.dl_ns[fam]
    t_deadline = t_admit - int(rng.random() * 0.5 * d_ns) + d_ns
    rid = f"s_{fam}"
    if state is not None and fam == "llama":
        _gen_lp(ctx, rng, rid, state)
    klass = ctx.table.get(tid).klass
    return {
        "req_id": rid,
        "type_id": tid,
        "family": fam,
        "klass": klass,
        "t_admit_ns": t_admit,
        "t_deadline_ns": t_deadline,
    }


def _gen_lp(ctx, rng, rid: str, state: dict) -> None:
    """LLaMA state: 0 running, 1 running after a resume, 2 pause pending, 3 paused at an on-time non-last token."""
    kind = int(rng.integers(4))
    if kind == 1 or (kind > 1 and rng.random() < 0.5):
        state["paused_ns"][rid] = int(rng.integers(1, NS // 2))
    if kind == 2:
        state["pause_pending"].append(rid)
    elif kind == 3:
        state["paused"][rid] = int(rng.integers(1, ctx.tokens))


def _gen_queue(ctx, rng, now: int) -> list:
    """0-6 mix-B arrivals that waited up to 0.99 of their family deadline (AdmissionCore drops now >= deadline)."""
    n = int(rng.integers(7))
    picks = rng.choice(len(ctx.mix), size=n, p=[p for _, p in ctx.mix])
    items = []
    for j in picks:
        tid = ctx.mix[int(j)][0]
        fam = tid.split(":")[0]
        items.append((now - int(rng.random() * 0.99 * ctx.dl_ns[fam]), tid, fam))
    items.sort()
    return [
        {
            "req_id": f"q{k:02d}",
            "type_id": tid,
            "family": fam,
            "klass": ctx.table.get(tid).klass,
            "t_arrival_ns": t,
            "t_deadline_ns": t + ctx.dl_ns[fam],
            "k_override": None,
        }
        for k, (t, tid, fam) in enumerate(items)
    ]


def _task_decisions(task: dict) -> dict:
    from exp2 import contracts, exits
    from exp2.model import coexit_pilot, plan_run3

    table, sd = _old_inputs(task)
    specs = _specs(exits)
    menu = {
        f: (contracts.type_id(f, lo), contracts.type_id(f, hi)) for f, (lo, hi) in contracts.EXIT_MENU.items()
    }
    ctx = SimpleNamespace(
        table=table,
        menu=menu,
        mix=coexit_pilot.MIXES["B"],
        tokens=table.llama_tokens,
        dl_ns={f: round(s * NS) for f, s in plan_run3.DEADLINES_S.items()},
    )
    out = {}
    for k, method in enumerate(METHODS):
        pol = exits.ExitPolicy(specs[method], table, sd)
        views = _gen_views(ctx, bool(pol.preempt), VIEW_SEED + k)
        out[method] = [{"view": v, "lp": lp, "out": _decide(contracts, pol, v, lp)} for v, lp in views]
    return out


def _task_admits(task: dict) -> dict:
    """c1x: admit_exits of an older build on the views of 7cd1616, for the methods the build has."""
    from exp2 import contracts, exits

    table, sd = _old_inputs(task)
    specs = _specs(exits)
    out = {}
    for method in METHODS:
        if method in specs:
            pol = exits.ExitPolicy(specs[method], table, sd)
            out[method] = [_decide(contracts, pol, v, lp)["admit_exits"] for v, lp in task["views"][method]]
    return out


# ------------------------------------------------------------------------------------------------ c1 sequences
def _rig_modules() -> SimpleNamespace:
    from exp2 import exits
    from exp2.serve import dispatcher
    from exp2.tests import test_dispatcher_lp, test_serve_dispatcher

    if test_serve_dispatcher.ORIGIN != ORIGIN:
        raise RuntimeError("the virtual clock origin of the old rig changed")
    return SimpleNamespace(
        exits=exits, dispatcher=dispatcher, lp_rig=test_dispatcher_lp, rig=test_serve_dispatcher
    )


def _lp_state(policy):
    if not getattr(policy, "preempt", False):
        return None
    return {
        "paused": dict(policy.paused),
        "pause_pending": sorted(policy.pause_pending),
        "paused_ns": dict(policy.paused_ns),
    }


def _decision(dec) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(dec).items()}


def _recorder(base, log: list):
    """AdmissionCore subclass that logs ([kind, payload, now_ns, lp before], decision) for every call."""

    class Recorder(base):
        def _record(self, event, call, *args):
            lp = _lp_state(self.policy)
            dec = call(*args)
            log.append(([*event, lp], _decision(dec)))
            return dec

        def arrive(self, req, now_ns):
            return self._record(["arrive", req.to_json(), now_ns], super().arrive, req, now_ns)

        def done(self, req_id, now_ns):
            return self._record(["done", req_id, now_ns], super().done, req_id, now_ns)

        def tick(self, now_ns):
            return self._record(["tick", None, now_ns], super().tick, now_ns)

    return Recorder


def _sequence(ctx, cid: str, seed: int, sched: list, deadlines: dict, method: str) -> dict:
    log = []
    ctx.dispatcher.AdmissionCore = _recorder(ctx.base, log)
    try:
        d = ctx.lp_rig.VirtualLPDispatcher(ctx.table)
        pol = ctx.exits.ExitPolicy(ctx.specs[method], ctx.table, ctx.sd)
        cond = ctx.rig.cond_of(condition_id=f"{cid}_{method}_s{seed}", deadlines_s=deadlines, seed=seed)
        d.run_open(cond, sched, pol, ctx.out)
    finally:
        ctx.dispatcher.AdmissionCore = ctx.base
    return {"cell": cid, "seed": seed, "events": [e for e, _ in log], "decisions": [x for _, x in log]}


def _task_sequences(task: dict) -> dict:
    from exp2 import arrivals, contracts
    from exp2.model import coexit_pilot, plan_run3

    m = _rig_modules()
    table, sd = _old_inputs(task)
    ctx = SimpleNamespace(
        **vars(m), table=table, sd=sd, specs=_specs(m.exits), base=m.dispatcher.AdmissionCore
    )
    out = {method: [] for method in METHODS}
    with tempfile.TemporaryDirectory() as tmp:
        ctx.out = os.path.join(tmp, "run")
        for cell in plan_run3.CELLS:
            wl = coexit_pilot._workload(*cell, table)
            fams = sorted({contracts.parse_type_id(t)[0] for t in wl["types"]})
            deadlines = {f: plan_run3.DEADLINES_S[f] for f in fams}
            for rep in range(N_REPS):
                seed = plan_run3.SEED + rep
                sched = arrivals.schedule(wl, N_SEQ, seed)
                for method in METHODS:
                    out[method].append(
                        _sequence(ctx, plan_run3.cell_id(*cell), seed, sched, deadlines, method)
                    )
    return out


# ------------------------------------------------------------------------------------------------ c5 dispatcher
def _drop_pauses(done: dict) -> dict:
    """done_hook of test_dispatcher_lp.py:274-277."""
    done = dict(done)
    done.pop("pauses", None)
    return done


HOOKS = {"drop_pauses": _drop_pauses}


def _mixb_scenarios(ctx) -> list:
    """The 40-request mix-B schedule of test_dispatcher_exits.py:140-148 and N_MIXB seeded ones (30-60 requests)."""
    from exp2 import arrivals, contracts
    from exp2.model import coexit_pilot

    mix = coexit_pilot.MIXES["B"]
    runs = [("ex_coexit_mix_b", 40, 0.9, 1.0, 20261022)]
    runs += [
        (
            f"mixb_s{i:02d}",
            30 + (7 * i) % 31,
            (0.6, 0.9, 1.2)[i % 3],
            2.0 if i % 4 == 3 else 1.0,
            20261022 + i,
        )
        for i in range(N_MIXB)
    ]
    out = []
    for name, n, rho, cv, seed in runs:
        wl = {
            "name": "mixB",
            "types": [t for t, _ in mix],
            "probs": [p for _, p in mix],
            "rho": rho,
            "arrival": "poisson" if cv == 1.0 else "gamma",
            "cv_a": cv,
        }
        wl["rate_per_s"] = contracts.rate_for_load(rho, wl, ctx.table)
        cond = {"condition_id": name, "deadlines_s": DL_S, "seed": seed, "n_warmup": 5}
        out.append((name, arrivals.schedule(wl, n, seed), cond, {}))
    return out


def _disp_line(ctx, scenario: tuple, method: str) -> dict:
    name, sched, cond_kw, rig_kw = scenario
    kw = dict(rig_kw)
    if "done_hook" in kw:
        kw["done_hook"] = HOOKS[kw["done_hook"]]
    d = ctx.lp_rig.VirtualLPDispatcher(ctx.table, **kw)
    cond = ctx.rig.cond_of(**cond_kw)
    summary = d.run_open(cond, sched, ctx.exits.ExitPolicy(ctx.specs[method], ctx.table, ctx.sd), ctx.out)
    rows = [json.loads(x) for x in Path(ctx.out, "requests.jsonl").read_text(encoding="utf-8").splitlines()]
    return {
        "scenario": {"name": name, "cond": cond, "rig": rig_kw},
        "method": method,
        "schedule": sched,
        "rows": rows,
        "ctl": [list(c) for c in d.ctl],
        "sent": {fam: a.sent_msgs() for fam, (a, _b) in d.pairs.items() if a.sent},
        "summary": summary,
    }


def _task_serving(task: dict) -> dict:
    from exp2 import contracts
    from exp2.tests import mocks

    m = _rig_modules()
    klass = m.lp_rig.KLASS
    spec = {
        t: {"tau": tau, "klass": klass[contracts.parse_type_id(t)[0]]} for t, tau in m.lp_rig.TAU_S.items()
    }
    table, sd = _old_inputs(task, mocks.make_types(spec))
    ctx = SimpleNamespace(**vars(m), table=table, sd=sd, specs=m.exits.board_specs(F_MHZ))
    fixed = [(name, [m.rig.item(*it) for it in items], cond, rig) for name, items, cond, rig in FIXED_DISP]
    with tempfile.TemporaryDirectory() as tmp:
        ctx.out = os.path.join(tmp, "run")
        disp = [_disp_line(ctx, sc, method) for sc in fixed + _mixb_scenarios(ctx) for method in METHODS]
    return {"disp": disp, "srv": _srv_lines()}


# ------------------------------------------------------------------------------------------------ c5 server
def _srv_fixed(s) -> list:
    """(name, options, inbox) of the old server tests, test_serve_server_lp.py:74-251."""
    run, pause, resume, stop, ping = s.run, s.pause, s.resume, s.STOP, {"op": "ping"}
    bert = {"family": "bert", "exit": 11, "seg_ms": 10.0}
    return [
        ("pause_resume", {}, [(0, run()), (250, pause()), (400, resume()), (5000, stop)]),
        ("pause_at_prefill_token", {}, [(0, run()), (50, pause()), (150, resume()), (9000, stop)]),
        ("pause_before_last_token", {}, [(0, run()), (3050, pause()), (3150, resume()), (9000, stop)]),
        ("no_pause_at_last_token", {}, [(0, run()), (3150, pause()), (5000, stop)]),
        ("no_pause_after_late_token", {}, [(0, run(deadline_ms=250)), (220, pause()), (5000, stop)]),
        (
            "resume_after_deadline",
            {},
            [(0, run(deadline_ms=1000)), (250, pause()), (1500, resume()), (5000, stop)],
        ),
        (
            "two_pauses",
            {},
            [(0, run()), (250, pause()), (400, resume()), (650, pause()), (1000, resume()), (9000, stop)],
        ),
        (
            "stale_other_request",
            {},
            [(0, pause("r0")), (0, run()), (150, pause("r0")), (150, resume("r0")), (5000, stop)],
        ),
        (
            "duplicate_pause_foreign_resume",
            {},
            [(0, run()), (250, pause()), (350, pause()), (360, resume("r0")), (400, resume()), (5000, stop)],
        ),
        ("resume_without_pause", {}, [(0, run()), (150, resume()), (5000, stop)]),
        (
            "ping_at_boundary_and_paused",
            {},
            [(0, run()), (150, ping), (250, pause()), (350, ping), (400, resume()), (5000, stop)],
        ),
        ("stop_while_paused", {}, [(0, run()), (250, pause()), (350, stop)]),
        ("dispatcher_gone_while_paused", {"close_peer": True}, [(0, run()), (250, pause())]),
        ("backlog_run_and_stop", {}, [(0, run()), (150, run("r2")), (150, stop)]),
        ("unknown_op_at_boundary", {}, [(0, run()), (150, {"op": "launch"}), (5000, stop)]),
        ("unparseable_at_boundary", {}, [(0, run()), (150, "not json"), (5000, stop)]),
        (
            "adapter_error_after_resume",
            {"adapter": "boom_at_5"},
            [(0, run()), (250, pause()), (400, resume()), (5000, stop)],
        ),
        ("bert_never_polls", bert, [(0, run(type_id="bert:11", deadline_ms=None)), (5, ping), (100, stop)]),
        ("bert_refuses_pause", bert, [(0, pause()), (100, stop)]),
    ]


def _ctl_msgs(s, rng, rid: str, t: int, span: int) -> list:
    """One random ping, resume, or pause (usually followed by its resume) during the run that starts at t."""
    tp = t + int(rng.integers(span))
    op = int(rng.integers(3))
    if op == 2:
        return [(tp, {"op": "ping"})]
    target = rid if rng.random() < 0.85 else "r0"
    if op == 1:
        return [(tp, s.resume(target))]
    msgs = [(tp, s.pause(target))]
    if rng.random() < 0.8:
        msgs.append((tp + int(rng.integers(20, 600)), s.resume(target)))
    return msgs


def _llama_inbox(s, rng, type_id: str, seg_ms: float) -> list:
    inbox, t, span = [], 0, int(s.contracts.LLAMA_TOKENS * seg_ms)
    for k in range(1 + int(rng.integers(3))):
        rid = f"r{k + 1}"
        deadline = None if rng.random() < 0.25 else t + int(rng.integers(800, 4000))
        inbox.append((t, s.run(rid, type_id, deadline)))
        for _ in range(int(rng.integers(4))):
            inbox += _ctl_msgs(s, rng, rid, t, span)
        t += span + int(rng.integers(500))
    inbox.append((t + 20_000, s.STOP))
    return sorted(inbox, key=lambda x: x[0])


def _plain_inbox(s, rng, type_id: str) -> list:
    inbox, t = [], 0
    for k in range(1 + int(rng.integers(3))):
        deadline = None if rng.random() < 0.3 else t + int(rng.integers(30, 120))
        inbox.append((t, s.run(f"r{k + 1}", type_id, deadline)))
        if rng.random() < 0.5:
            inbox.append((t + int(rng.integers(1, 60)), {"op": "ping"}))
        t += int(rng.integers(20, 120))
    inbox.append((t + 1000, s.STOP))
    return sorted(inbox, key=lambda x: x[0])


def _srv_seeded(s) -> list:
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(SRV_SEED))
    out = []
    for i in range(N_SRV_LLAMA):
        ex, seg = (15, 3)[i % 2], (100.0, 50.0)[(i // 2) % 2]
        out.append((f"llama_s{i:02d}", {"exit": ex, "seg_ms": seg}, _llama_inbox(s, rng, f"llama:{ex}", seg)))
    for i in range(N_SRV_OTHER):
        fam, ex = (("bert", 23), ("yolo", 5))[i % 2]
        out.append(
            (
                f"{fam}_s{i:02d}",
                {"family": fam, "exit": ex, "seg_ms": 10.0},
                _plain_inbox(s, rng, f"{fam}:{ex}"),
            )
        )
    return out


def _srv_line(s, name: str, opts: dict, inbox: list) -> dict:
    o = {**SRV_DEFAULTS, **opts}
    adapter = s.BoomAt5 if o["adapter"] == "boom_at_5" else s.FakeAdapter
    srv, conn = s.make(o["family"], o["exit"], o["seg_ms"], adapter)
    for t_ms, msg in inbox:
        conn.at(t_ms, msg.encode("utf-8") if isinstance(msg, str) else msg)
    if o["close_peer"]:
        conn._peer.close()
    try:
        ret = srv.serve(conn)
    except ValueError:  # unknown op or unparseable message (the old tests pin ValueError)
        ret = "raise:ValueError"
    return {
        "scenario": {"name": name, **o},
        "inbox": [list(x) for x in inbox],
        "sent": conn.sent_msgs(),
        "n_poll": conn.n_poll,
        "return": ret,
    }


def _srv_lines() -> list:
    from exp2.tests import test_serve_server_lp as s

    return [_srv_line(s, *sc) for sc in _srv_fixed(s) + _srv_seeded(s)]


# ------------------------------------------------------------------------------------------------ plan_run1
def _task_plan_run1(task: dict) -> dict:
    """The plan the old CLI writes with --exits of plan_run1_3fam.json and every other option at its default."""
    from exp2.model import plan_run1

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "plan.json")
        rc = plan_run1.main([*PLAN_RUN1_ARGV, "--out", out])
        if rc != 0:
            raise RuntimeError(f"plan_run1.main exit {rc}")
        return json.loads(Path(out).read_text(encoding="utf-8"))


TASKS = {
    "decisions": _task_decisions,
    "admits": _task_admits,
    "sequences": _task_sequences,
    "serving": _task_serving,
    "plan_run1": _task_plan_run1,
}

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sys.exit(worker(sys.argv[2]))
    sys.exit(main())
