"""One-time generator of the tier-B golden copy and the figure fixtures (slice S0.4c).

Contract: PLAN_v1 sec. 2.10 (figdata), 2.11 (SCOPE), 3.4 (golden files), 4(b) (tier B) and PLAN_v1_1 minor 9, 12.
Run once from the repository root; the paths of this laptop come from configs/laptop_local.toml:

    PYTHONDONTWRITEBYTECODE=1 "$PY" -I tools/legacy/fx_golden.py

Writes
    tests/golden/legacy/<set>/<file>          verbatim copies of the legacy derived files (gzip above 1 MB)
    tests/fixtures/legacy/figdata/<fig>.json  the old figure functions of extract dfb57f0 on the legacy data
    tests/golden/legacy/SCOPE.toml            what tier B compares: columns, order, tolerance, exclusions
    tests/golden/legacy/SHA256SUMS            sha256 (uncompressed bytes) of every file above

Data inputs come from BK (legacy_root) and FR (legacy_repo/exp2/frozen/run2), never from the extract: git archive
wrote the extract's text files with CRLF. Only the old Python code is imported from the extract. Every FR input is
checked against data/frozen/SOURCES.toml first. No figure file is drawn (matplotlib Agg, data functions only).
"""

import csv
import gzip
import hashlib
import importlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tomllib

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "tests" / "golden" / "legacy"
FIGDATA = ROOT / "tests" / "fixtures" / "legacy" / "figdata"
EXTRACT = "dfb57f0"
GZ_ABOVE = 1_000_000  # bytes; "gz above 1 MB" (PLAN_v1 sec. 3.4)
ANLP = "run3lp_20261026_full/run3lp/analysis_run3lp_all_nowarm"
AN3 = "run3_20261023/run3/analysis_run3_all"
DL = "run3dl_20261028/run3dl/analysis_run3dl_{}_nowarm"
S3 = (
    "session_run3",
    "session_run3x",
    "session_run3_nogate",
)  # quality_sens --sessions (provenance TH, 154 runs)
DL201 = "run3dl_20261028/run3dl/session_run3dl_201"
LP_CASE = (("CoExit", "dl201_B_p_rho090_coexit_r0"), ("CoExit-LP", "dl201_B_p_rho090_coexit_lp_r0"))
LP_REQ = "r000434"  # exp2-method-grounding CONTEXT.md:839
BOARD_FILES = ("runs.csv", "reps.csv", "summary.csv", "lp.csv")
BOARD_SETS = (("main", ANLP), ("dl201", DL.format("201")), ("dl670", DL.format("670")))
FR_INPUTS = ("run1_csv/corun.csv", "run1_csv/corun_samples.csv", "types.json", "slowdown.json")
PROFILING_CSV = ("corun", "corun_samples", "solo", "solo_samples", "ckpt", "mem")
# --------------------------------------------------------------------------------------------- exclusion reasons
NO_READER = (
    "Not read by any paper script: grep of idea r1/{a1_stats,a2_requests,a3_profiling,dl_stats}.py, "
    "lp_results/lp_paired.py, notes/provenance/RESULTS*_PROVENANCE.md and exp2/analyze/{figures,fig_run3,"
    "quality_sens,fig_lp_case,screen}.py, exp2/model/{build_types,slowdown}.py at dfb57f0"
)
SESSION = (
    "Legacy session label (session.json session_id, else the session folder name). Not printed and not "
    "plotted; the new build names runs by run_id (legacy_<session>). Row order and condition_id identify "
    "the row"
)
METRICS = (
    NO_READER + ". core.metrics computes it next to the compared columns; test_dod_simulator d2 compares "
)
METRICS += "whole simulator rows"
RUNTIME = (
    "Copy of the run wall time (run3.py:196, sim_runtime_s=run['wall_s']); runs.csv wall_s is compared. "
    "Provenance uses it only to leave it out of a row comparison (RESULTS_RUN3_PROVENANCE.md:453)"
)
BOOT = "Bootstrap CI (closed_loop.py B=1000, seed 0). Not printed; analysis/profiling.py drops it (PLAN_v1 sec. 1.3)"
ESS = "Effective sample size. Not printed; analysis/profiling.py drops it (PLAN_v1 sec. 1.3)"
POWER = (
    "Energy or power. The paper reports latency only; analysis/profiling.py drops it (PLAN_v1 sec. 1.3). Only "
    "readers: Run 2 figures (figures.py gamma_table :161, fig_power :365)"
)
SOLO_P50 = (
    "Only reader is figures.py:339 (fig_solo_time, not a paper figure). tab:setup-dnns uses types.json tau_s, "
    "built from solo_samples.csv (build_types.py:74-78)"
)
EXCLUDE = {
    "runs.csv": {"session_id": SESSION},
    "reps.csv": {
        c: METRICS
        for c in ("n_success", "p95_R_s", "mean_R_s", "n_complete_late", "n_truncated", "n_miss", "n_expired")
    }
    | {"sim_runtime_s": RUNTIME},
    "summary.csv": {},
    "lp.csv": {"session_id": SESSION},
    "theta_sensitivity.csv": {},
    "corun.csv": {
        "s_mean": NO_READER,
        "s_p95": NO_READER,
        "s_p50_lo": BOOT,
        "s_p50_hi": BOOT,
        "ess": ESS,
        "energy_j": POWER,
        "p_board_w": POWER,
    },
    "corun_samples.csv": {},
    "solo.csv": {
        "tau_p50": SOLO_P50,
        "tau_mean": NO_READER,
        "tau_p95": NO_READER,
        "tau_p50_lo": BOOT,
        "tau_p50_hi": BOOT,
        "ess": ESS,
        "p_board_w": POWER,
    },
    "solo_samples.csv": {},
    "ckpt.csv": {},
    "mem.csv": {},
}
KEY = {
    "runs.csv": ["condition_id"],
    "lp.csv": ["condition_id"],
    "reps.csv": ["method", "mix", "arrival", "rho", "rep", "family"],
    "summary.csv": ["method", "mix", "arrival", "rho", "deadline_scale", "family"],
    "theta_sensitivity.csv": ["kind", "mix", "arrival", "rho", "method", "other", "rep", "theta"],
    "corun.csv": ["cell_id", "f_mhz", "repeat", "type_id"],
    "corun_samples.csv": ["cell_id", "f_mhz", "repeat"],
    "solo.csv": ["type_id", "f_mhz", "repeat"],
    "solo_samples.csv": ["type_id", "f_mhz", "repeat"],
    "ckpt.csv": ["type_id", "f_mhz", "ckpt"],
    "mem.csv": ["family", "exit"],
}
LEGACY_TYPES = {
    "provenance": (
        "Build provenance (source file names and shas, legacy minor 4). The new build hashes its own profiling "
        "CSVs, which drop the energy, bootstrap and ess columns; not read at run time"
    ),
    "alpha": "Legacy-only key (alpha of the dropped power path, O13); dropped by TypeTable.from_legacy",
    "heldout_level_mhz": "Legacy-only key (null in the frozen file); dropped by TypeTable.from_legacy",
    "types[].klass": "Legacy-only key (short/long class of the dropped split_classes); dropped by from_legacy",
}
M4_REL = 1e-6  # M4 is the MLP: never printed (PLAN_v1 sec. 2.11)


# --------------------------------------------------------------------------------------------- small helpers
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _put(path: Path, data: bytes) -> tuple[str, str]:
    """Write data verbatim, gzipped (mtime 0, level 9) above GZ_ABOVE. -> (logical repo path, sha of data)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(data) > GZ_ABOVE:
        with (
            open(path.with_name(path.name + ".gz"), "wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz,
        ):
            gz.write(data)
    else:
        path.write_bytes(data)
    return _rel(path), _sha(data)


def _read(path: Path) -> bytes:
    """Bytes of path, or the uncompressed bytes of path.gz when only that exists."""
    if path.exists():
        return path.read_bytes()
    return gzip.decompress(path.with_name(path.name + ".gz").read_bytes())


def _rows(path: Path) -> list[dict]:
    """csv.DictReader rows (strings), as the old figures._csv reads them."""
    return list(csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8"), newline="")))


def _plain(v):
    """JSON value of v: numpy scalars become Python numbers, booleans become 0/1 (SCOPE figdata rule)."""
    v = v.item() if hasattr(v, "item") else v
    return int(v) if isinstance(v, bool) else v


def _figdata(name: str, source: list[str], inputs: list[str], header: list[str], rows: list[list]) -> dict:
    """One figdata fixture: every row has one value per header column (None = empty CSV cell)."""
    assert all(len(r) == len(header) for r in rows), name
    return {
        "figure": name,
        "source": source,
        "inputs": inputs,
        "header": header,
        "rows": [[_plain(v) for v in r] for r in rows],
    }


def _union(header: list[str], part: str, **cells) -> list:
    """Row of a union header: the named cells, None elsewhere, column 'part' = part."""
    assert set(cells) <= set(header), (part, set(cells) - set(header))
    return [part if c == "part" else cells.get(c) for c in header]


# --------------------------------------------------------------------------------------------- inputs
def _paths() -> SimpleNamespace:
    """BK, FR and the legacy code root from configs/laptop_local.toml."""
    loc = tomllib.loads((ROOT / "configs" / "laptop_local.toml").read_text(encoding="utf-8"))
    return SimpleNamespace(
        bk=Path(loc["legacy_root"]),
        fr=Path(loc["legacy_repo"]) / "exp2" / "frozen" / "run2",
        repo=Path(loc["legacy_repo"]),
        code=Path(loc["legacy_code"]) / EXTRACT,
    )


def _check_fr(fr: Path) -> None:
    """Every FR input has the sha of its verbatim copy in data/frozen (SOURCES.toml), so no CRLF copy is read."""
    want = {
        f["path"]: f["sha256"]
        for f in tomllib.loads((ROOT / "data" / "frozen" / "SOURCES.toml").read_text(encoding="utf-8"))[
            "file"
        ]
    }
    bad = [p for p in FR_INPUTS if _sha((fr / p).read_bytes()) != want[p]]
    if bad:
        raise SystemExit(f"FR input differs from data/frozen/SOURCES.toml: {bad}")


def _legacy(code: Path) -> SimpleNamespace:
    """Old modules of the extract (put first on sys.path; never the monorepo exp2). No .pyc is written into the
    extract (-I ignores PYTHONDONTWRITEBYTECODE)."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code))
    names = {
        "contracts": "exp2.contracts",
        "figures": "exp2.analyze.figures",
        "fig_run3": "exp2.analyze.fig_run3",
        "quality_sens": "exp2.analyze.quality_sens",
        "fig_lp_case": "exp2.analyze.fig_lp_case",
        "pilot": "exp2.model.coexit_pilot",
    }
    mods = {k: importlib.import_module(v) for k, v in names.items()}
    outside = [
        m.__file__ for m in mods.values() if not Path(m.__file__).resolve().is_relative_to(code.resolve())
    ]
    if outside:
        raise SystemExit(f"old module imported from outside {code}: {outside}")
    return SimpleNamespace(**mods)


# --------------------------------------------------------------------------------------------- golden copy
def copy_golden(p: SimpleNamespace) -> dict[str, str]:
    """Copy the legacy derived files (PLAN_v1 sec. 3.4). -> {logical path: sha256}."""
    pairs = [(f"{s}/{f}", p.bk / src / f) for s, src in BOARD_SETS for f in BOARD_FILES]
    pairs.append(
        ("theta/theta_sensitivity.csv", p.repo / "idea" / "exp2_queue_or_run" / "theta_sensitivity.csv")
    )
    pairs += [
        (f"sim_v2/{f}", p.bk / "coexit_pilot_20261022_v2" / f)
        for f in ("reps.csv", "summary.csv", "meta.json")
    ]
    return dict(_put(GOLD / dst, src.read_bytes()) for dst, src in pairs)


# --------------------------------------------------------------------------------------------- figdata: profiling
def profiling_figdata(old: SimpleNamespace, fr: Path) -> list[dict]:
    """fig_capacity, fig_slowdown_sets and fig_slowdown_fit from FR run1_csv, types.json and slowdown.json."""
    fg = old.figures
    corun = _rows(fr / "run1_csv" / "corun.csv")
    samples = _rows(fr / "run1_csv" / "corun_samples.csv")
    cap = fg.capacity_table(corun)
    by_set = fg.slowdown_by_set(corun, samples)
    src = "FR/run1_csv/corun.csv"
    return [
        _figdata(
            "fig_capacity",
            ["exp2/analyze/figures.py:153 capacity_table (drawn by fig_capacity :223)"],
            [src],
            ["A", "f_mhz", "c"],
            [[a, f, cap[(a, f)]] for a, f in sorted(cap)],
        ),
        _figdata(
            "fig_slowdown_sets",
            [("exp2/analyze/figures.py:485 slowdown_by_set (drawn by fig_slowdown_sets :593)")],
            [src, "FR/run1_csv/corun_samples.csv"],
            ["A", "family", "n", "s_median"],
            [[a, fam, *by_set[(a, fam)]] for a, fam in sorted(by_set)],
        ),
        _slowdown_fit(
            fg,
            corun,
            samples,
            json.loads((fr / "types.json").read_bytes()),
            json.loads((fr / "slowdown.json").read_bytes()),
        ),
    ]


def _slowdown_fit(fg, corun: list[dict], samples: list[dict], types: dict, sd: dict) -> dict:
    """fig_slowdown_fit: histogram counts, model lines, bound points and LOCO predictions in one union table."""
    header = [
        "part",
        "family",
        "n_set",
        "bin_lo",
        "bin_hi",
        "count",
        "s_model",
        "A",
        "f_mhz",
        "c",
        "c_bar",
        "cell_id",
        "type_id",
        "s_p50",
        "pred_m0",
        "pred_m1",
    ]
    smp = fg.slowdown_samples(corun, samples)
    allv = [s for v in smp.values() for s in v]
    edges = (
        np.arange(
            int(np.floor(min([*allv, 1.0]) / fg.SLOWDOWN_BIN)),  # figures.py:524-525
            int(np.ceil(max(allv) / fg.SLOWDOWN_BIN)) + 1,
        )
        * fg.SLOWDOWN_BIN
    )
    rows = []
    for fam in fg.SLOWDOWN_ROWS:
        beta = float(sd["params"]["beta"][f"{fam}|{fg.SLOWDOWN_F}"])
        for n in fg.SET_SIZE_COLOR:
            v = smp.get((fam, n), [])
            counts = np.histogram(v, bins=edges)[0] if v else np.zeros(len(edges) - 1, dtype=int)
            rows += [
                _union(
                    header,
                    "hist",
                    family=fam,
                    n_set=n,
                    bin_lo=float(edges[k]),
                    bin_hi=float(edges[k + 1]),
                    count=int(c),
                )
                for k, c in enumerate(counts)
            ]
            rows.append(
                _union(header, "line", family=fam, n_set=n, count=len(v), s_model=1.0 + beta * (n - 1))
            )
    rows += [
        _union(header, "bound", A=a, f_mhz=f, c=c, c_bar=cb) for a, f, c, cb in fg.bound_points(corun, types)
    ]
    rows += [
        _union(header, "loco", cell_id=cell, type_id=tid, f_mhz=f, s_p50=y, pred_m0=p0, pred_m1=p1)
        for cell, tid, f, y, p0, p1 in fg.loco_predictions(corun)
    ]
    source = [
        (
            "exp2/analyze/figures.py:472 slowdown_samples, binned on the edges of fig_slowdown_fit :523-525 "
            "(np.histogram, as matplotlib hist :543)"
        ),
        ("figures.py:544 model line 1 + beta (n - 1), beta of slowdown.json"),
        "figures.py:454 bound_points",
        ("figures.py:409 loco_predictions (takeaway and notes, :511-519)"),
    ]
    inputs = ["FR/run1_csv/corun.csv", "FR/run1_csv/corun_samples.csv", "FR/types.json", "FR/slowdown.json"]
    return _figdata("fig_slowdown_fit", source, inputs, header, rows)


# --------------------------------------------------------------------------------------------- figdata: board runs
def run3_figdata(old: SimpleNamespace, bk: Path) -> list[dict]:
    """fig_run3_main (summary_table) and fig_tradeoff (tradeoff_table) of analysis_run3lp_all_nowarm."""
    fr3 = old.fig_run3
    tab = fr3.summary_table(bk / ANLP)

    def six(t):
        return {k: {m: v for m, v in d.items() if m in fr3.METHODS} for k, d in t.items()}

    if six(tab) != six(fr3.summary_table(bk / AN3)):  # the paper figure was drawn from AN3 (CC-anl sec. A)
        raise SystemExit(
            "summary_table of analysis_run3lp_all_nowarm differs from analysis_run3_all (6 methods)"
        )
    cols = list(fr3.SUMMARY_NUM)
    main = [
        [*k, m, *(v[c] for c in cols)]
        for k in sorted(tab)
        for m, v in sorted(tab[k].items())
        if m in fr3.METHODS
    ]
    trade = fr3.tradeoff_table(bk / ANLP)
    cells = [("B", a, rho) for a, rho in fr3.TRADEOFF_CELLS if ("B", a, rho) in trade]
    tcols = ["n", *cols]
    rows = [
        [*k, m, *(v[c] for c in tcols)]
        for k in sorted(cells)
        for m, v in sorted(trade[k].items())
        if m in fr3.TRADEOFF_METHODS
    ]
    return [
        _figdata(
            "fig_run3_main",
            [
                (
                    "exp2/analyze/fig_run3.py:71 summary_table, methods METHODS :34 (drawn by "
                    "fig_run3_main :235)"
                )
            ],
            [f"BK/{ANLP}/summary.csv"],
            ["mix", "arrival", "rho", "method", *cols],
            main,
        ),
        _figdata(
            "fig_tradeoff",
            [
                (
                    "exp2/analyze/fig_run3.py:487 tradeoff_table, mix B cells TRADEOFF_CELLS :483, "
                    "methods TRADEOFF_METHODS :482 (drawn by fig_tradeoff :513)"
                )
            ],
            [f"BK/{ANLP}/reps.csv"],
            ["mix", "arrival", "rho", "method", *tcols],
            rows,
        ),
    ]


def theta_figdata(old: SimpleNamespace, bk: Path, theta_csv: bytes) -> dict:
    """fig_run3_theta: the rows of quality_sens.table that fig_theta draws. The whole table must equal the copied
    theta_sensitivity.csv byte for byte (same code, same sessions)."""
    qs, pilot = old.quality_sens, old.pilot
    table = qs.table(qs.load_runs([bk / "run3_20261023" / "run3" / s for s in S3]))
    buf = io.StringIO(newline="")
    wr = csv.writer(buf, lineterminator="\n")  # = quality_sens._write :181-187, in memory
    wr.writerow(qs.COLS)
    wr.writerows([pilot._fmt(r[c]) for c in qs.COLS] for r in table)
    if buf.getvalue().encode("utf-8") != theta_csv:
        raise SystemExit("quality_sens.table on the run3 sessions differs from theta_sensitivity.csv")
    drawn = [
        r
        for r in table
        if (r["mix"], r["arrival"], r["rho"]) in qs.FIG_CELLS
        and (
            (r["kind"] == "mean" and r["method"] in qs.METHODS)
            or (r["kind"] == "theta_star" and r["other"] == "all_early")
        )
    ]
    return _figdata(
        "fig_run3_theta",
        [
            (
                "exp2/analyze/quality_sens.py:144 table, rows drawn by fig_theta :192-225 "
                "(kind mean of METHODS, theta_star vs all_early, cells FIG_CELLS :48)"
            )
        ],
        [f"BK/run3_20261023/run3/{s}" for s in S3],
        list(qs.COLS),
        [[r[c] for c in qs.COLS] for r in drawn],
    )


def lp_case_figdata(old: SimpleNamespace, bk: Path) -> dict:
    """fig_lp_case: fig_lp_case.case of LLaMA request LP_REQ in the CoExit and CoExit-LP runs at 2.01 s."""
    header = [
        "panel",
        "part",
        "req_id",
        "family",
        "exit",
        "final",
        "t0_s",
        "t1_s",
        "sub",
        "deadline_s",
        "paused_ms",
        "outcome",
        "reached",
        "target",
        "on_time",
    ]
    rows, inputs = [], []
    for panel, cid in LP_CASE:
        path = bk / DL201 / cid / "requests.jsonl"
        inputs.append(f"BK/{DL201}/{cid}/requests.jsonl")
        c = old.fig_lp_case.case(old.contracts.read_requests(path), LP_REQ)
        rows.append(
            _union(
                header,
                "llama",
                panel=panel,
                req_id=LP_REQ,
                family="llama",
                exit=c["exit"],
                final=c["final"],
                t0_s=c["start"],
                t1_s=c["end"],
                deadline_s=c["deadline"],
                paused_ms=c["paused_ms"],
                outcome=c["outcome"],
                reached=c["reached"],
                target=c["target"],
                on_time=c["on_time"],
            )
        )
        rows += [
            _union(header, part, panel=panel, t0_s=a, t1_s=b) for part in ("run", "pause") for a, b in c[part]
        ]
        rows += [
            _union(
                header,
                "other",
                panel=panel,
                req_id=o["req_id"],
                family=o["family"],
                exit=o["exit"],
                final=o["final"],
                t0_s=o["t0"],
                t1_s=o["t1"],
                sub=o["sub"],
            )
            for o in c["others"]
        ]
    return _figdata(
        "fig_lp_case",
        [
            (
                f"exp2/analyze/fig_lp_case.py:39 case, --req {LP_REQ}, labels CoExit and "
                "CoExit-LP (exp2-method-grounding CONTEXT.md:839)"
            )
        ],
        inputs,
        header,
        rows,
    )


def _dump(d: dict) -> str:
    """Figdata JSON text: the metadata indented, then one row per line (text-diffable)."""
    head = json.dumps({k: v for k, v in d.items() if k != "rows"}, indent=1, allow_nan=False)
    rows = ",\n  ".join(json.dumps(r, allow_nan=False) for r in d["rows"])
    text = head[:-2] + ',\n "rows": [\n  ' + rows + "\n ]\n}\n"
    assert json.loads(text) == d, d["figure"]
    return text


# --------------------------------------------------------------------------------------------- SCOPE.toml
ORDER = {
    "board": (
        "Golden row order = legacy writer order: exp2/analyze/run3.py:212-216 at dfb57f0; the runs of the set "
        "in configs/analysis.toml order, condition folders by name, later copies kept 0 (run3.py:204-209)"
    ),
    "profiling": "Golden row order = legacy writer order: exp2/analyze/closed_loop.py:322-326 at dfb57f0",
    "theta": "Golden row order = quality_sens.table order: exp2/analyze/quality_sens.py:144-178 at dfb57f0",
    "figdata": "Row by row in the order of the fixture rows (the order the old function returns, see source)",
}
FIG_STEP = {
    "fig_capacity": "figures_capacity",
    "fig_slowdown_sets": "figures_slowdown",
    "fig_slowdown_fit": "figures_slowdown",
    "fig_run3_main": "figures_main_runs",
    "fig_tradeoff": "figures_main_runs",
    "fig_run3_theta": "figures_theta",
    "fig_lp_case": "figures_lp_case",
}
FIG_PARTS = {
    "fig_capacity": "One row per (set A, GPU frequency f_mhz), sorted by (A, f_mhz): c = capacity_table value",
    "fig_slowdown_sets": (
        "One row per (set A, family) at 1020 MHz, sorted by (A, family): n = requests, s_median "
        "= statistics.median of their slowdown"
    ),
    "fig_slowdown_fit": (
        "part hist: family, n_set, bin_lo, bin_hi, count (every bin of the common edges, families "
        "SLOWDOWN_ROWS, n_set 2 then 3). part line: family, n_set, count = requests, s_model = "
        "1 + beta (n_set - 1). part bound: A, f_mhz, c, c_bar (bound_points order). part loco: "
        "cell_id, type_id, f_mhz, s_p50, pred_m0, pred_m1 (loco_predictions order)"
    ),
    "fig_run3_main": (
        "One row per (cell, method) of METHODS, sorted by (mix, arrival, rho, method); family all, "
        "deadline scale 1.0"
    ),
    "fig_tradeoff": (
        "One row per (mix B cell of TRADEOFF_CELLS, method of TRADEOFF_METHODS), sorted by (mix, "
        "arrival, rho, method); n = repeats"
    ),
    "fig_run3_theta": (
        "Rows of quality_sens.table drawn by fig_theta, in table order: kind mean (methods METHODS) "
        "and kind theta_star (other all_early), cells FIG_CELLS; value 'none' = no break-even"
    ),
    "fig_lp_case": (
        "Per panel (CoExit, then CoExit-LP): part llama (t0_s = start, t1_s = end of the LLaMA "
        "request), then part run and part pause segments (t0_s, t1_s), then part other (BERT and YOLO "
        "bars, case order). Times in s since the LLaMA arrival; final and on_time are 0/1"
    ),
}
SCOPE_HEAD = """\
# Tier-B scope (DoD 5): what tests/golden/test_dod_tier_b.py compares. Written by tools/legacy/fx_golden.py
# (S0.4c, PLAN_v1 sec. 2.11, 4(b); PLAN_v1_1 minor 9, 12). Never edited by hand: regenerate, then SHA256SUMS changes.
#
# Rules
# - new = build output, golden = reference. A missing new file fails through conftest.need with its build command.
# - csv: header columns = columns + exclude (each exclusion with its reason). The new file must hold every compared
#   column (extra or missing excluded columns are allowed). Same row count, same row order, compared cell by cell.
#   Cell rule (by the golden text): empty == empty; integer literal == integer literal exactly; other numbers
#   math.isclose(rel, abs); anything else string-exact.
# - json: the golden file goes through records.<model>.from_legacy (model given) and the new file through
#   records.<model>.model_validate, both model_dump(mode="json"); then recursive compare with the same leaf rule.
#   exclude/rel keys are paths: "a.b", "types[].klass" ([] = every list item).
# - figdata: the S21 contract (PLAN_v1_1 minor 9). outputs/figdata/<figure>.csv has exactly the header `columns`
#   and one CSV row per fixture row. Fixture null -> empty cell; int -> integer literal; float -> isclose;
#   string -> exact. Booleans are written as 0/1. `parts` says what each row holds.
# - Default tolerance [default]: ints and strings exact, floats rel 1e-9 abs 1e-12. [entry.rel] overrides per column
#   or path. M4 (the MLP) uses rel 1e-6 (never printed). selection.selected must be "M1" (golden value).
# - The legacy slowdown.json holds the parameters and residuals of the selected model M1 only. The M2, M3 and M4
#   parameters and residuals are not stored and not compared (PLAN_v1_1 minor 12); M4lin held-out MAPE is tier A.
# - sim_v2/ (reps.csv, summary.csv, meta.json of BK coexit_pilot_20261022_v2) is the d1 reference of
#   test_dod_simulator.py, not a tier-B entry. family_counts.csv and loco.csv have no legacy source (PLAN_v1_1 N4).
"""


def _csv_header(path: Path) -> list[str]:
    return next(csv.reader(io.StringIO(_read(path).decode("utf-8"), newline="")))


def _csv_entry(eid: str, group: str, step: str, new: str, golden: str, source: str) -> dict:
    """SCOPE entry of a CSV pair: columns = golden header minus the excluded columns."""
    name = Path(golden).name
    head, excl = _csv_header(ROOT / golden), EXCLUDE[name]
    assert set(excl) <= set(head), (golden, set(excl) - set(head))
    return {
        "id": eid,
        "group": group,
        "kind": "csv",
        "step": step,
        "new": new,
        "golden": golden,
        "source": source,
        "key": KEY[name],
        "order": ORDER[group],
        "columns": [c for c in head if c not in excl],
        "exclude": excl,
    }


def scope_entries(figs: list[dict]) -> list[dict]:
    """Every tier-B entry: board sets, profiling CSV and JSON, theta, figdata (PLAN_v1 sec. 4(b))."""
    out = [
        _csv_entry(
            f"board-{s}-{f}",
            "board",
            f"board_{s}",
            f"outputs/derived/{s}/{f}",
            f"tests/golden/legacy/{s}/{f}",
            f"BK/{src}/{f}",
        )
        for s, src in BOARD_SETS
        for f in BOARD_FILES
    ]
    out += [
        _csv_entry(
            f"profiling-{n}.csv",
            "profiling",
            "profiling",
            f"outputs/derived/profiling/{n}.csv",
            f"data/frozen/run1_csv/{n}.csv",
            f"FR/run1_csv/{n}.csv",
        )
        for n in PROFILING_CSV
    ]
    js = (
        ("types.json", "types", "TypeTable", LEGACY_TYPES, {}),
        (
            "slowdown.json",
            "slowdown",
            "SlowdownFile",
            {},
            {"heldout_mape.M4": M4_REL, "selection.loco_mdape.M4": M4_REL},
        ),
        ("slowdown_heldout_cells.json", "slowdown", "", {}, {"M4": M4_REL}),
    )
    out += [
        {
            "id": f"profiling-{n}",
            "group": "profiling",
            "kind": "json",
            "step": step,
            "model": model,
            "new": f"outputs/derived/profiling/{n}",
            "golden": f"data/frozen/{n}",
            "source": f"FR/{n}",
            "exclude": excl,
            "rel": rel,
        }
        for n, step, model, excl, rel in js
    ]
    out.append(
        _csv_entry(
            "theta-theta_sensitivity.csv",
            "theta",
            "numbers_theta",
            "outputs/derived/theta/theta_sensitivity.csv",
            "tests/golden/legacy/theta/theta_sensitivity.csv",
            "R/idea/exp2_queue_or_run/theta_sensitivity.csv (owner: Boleh disalin)",
        )
    )
    out += [
        {
            "id": f"figdata-{d['figure']}",
            "group": "figdata",
            "kind": "figdata",
            "step": FIG_STEP[d["figure"]],
            "new": f"outputs/figdata/{d['figure']}.csv",
            "golden": f"tests/fixtures/legacy/figdata/{d['figure']}.json",
            "source": "; ".join(d["source"]),
            "order": ORDER["figdata"],
            "parts": FIG_PARTS[d["figure"]],
            "columns": d["header"],
        }
        for d in figs
    ]
    return out


def _tv(v) -> str:
    """TOML text of a string, float or list of strings."""
    if isinstance(v, list):
        return "[\n" + "".join(f"    {json.dumps(x)},\n" for x in v) + "]"
    return repr(v) if isinstance(v, float) else json.dumps(v)


def scope_toml(entries: list[dict]) -> str:
    """SCOPE.toml text; tomllib reads it back to the same entries (checked by main)."""
    out = [SCOPE_HEAD.rstrip("\n"), "", "[default]", "rel = 1e-09", "abs = 1e-12"]
    for e in entries:
        out += ["", "[[entry]]"] + [f"{k} = {_tv(v)}" for k, v in e.items() if not isinstance(v, dict)]
        for k, v in e.items():
            if isinstance(v, dict) and v:
                out += [f"[entry.{k}]"] + [f"{json.dumps(kk)} = {_tv(vv)}" for kk, vv in v.items()]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    """Copy the golden files, write the figdata fixtures, SCOPE.toml and SHA256SUMS."""
    p = _paths()
    _check_fr(p.fr)
    sums = copy_golden(p)
    old = _legacy(p.code)
    figs = [
        *profiling_figdata(old, p.fr),
        *run3_figdata(old, p.bk),
        theta_figdata(old, p.bk, _read(GOLD / "theta" / "theta_sensitivity.csv")),
        lp_case_figdata(old, p.bk),
    ]
    sums.update(_put(FIGDATA / f"{d['figure']}.json", _dump(d).encode("utf-8")) for d in figs)
    entries = scope_entries(figs)
    text = scope_toml(entries)
    back = tomllib.loads(text)["entry"]
    assert back == [{k: v for k, v in e.items() if v != {}} for e in entries], "SCOPE.toml round trip"
    sums.update([_put(GOLD / "SCOPE.toml", text.encode("utf-8"))])
    (GOLD / "SHA256SUMS").write_bytes(
        "".join(f"{sha}  {path}\n" for path, sha in sorted(sums.items())).encode()
    )
    for d in figs:
        print(f"figdata {d['figure']}: {len(d['rows'])} rows")
    print(f"SHA256SUMS: {len(sums)} files; SCOPE.toml: {len(entries)} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
