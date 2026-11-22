"""Board telemetry sampler: telemetry/clocks.csv, telemetry/power.csv (VDD_IN rail) and telemetry/meta.json.

    python -m coexit.board.telemetry --out DIR --clocks-hz HZ [--hz HZ] [--duration S]
                                     [--sysfs-root /] [--no-tegrastats]

The session starts it with session.clocks_hz and session.power_hz (no --hz when power_hz is None: no power.csv
and no VDD_IN search), with a stdin pipe. It stops on stdin EOF, on SIGTERM or when --duration expires. Rows are
flushed every 5 s and on exit.

| File | Rate | Columns |
|---|---|---|
| clocks.csv | --clocks-hz | CLOCKS_COLS, then temp_<zone>_mc sorted (GPU and EMC clocks, memory, swap, faults) |
| power.csv | --hz | POWER_COLS; not imported by the analysis (PLAN_v1 O5) |
| meta.json | start and exit | JSON list, one coexit.telemetry_meta/1 entry per attempt (rail, rates, zones, ...) |

A resumed run starts the sampler again in the same directory. It never overwrites an earlier attempt: a CSV that
exists and is not empty must have the same header, and the new rows are appended without a second header. A
different header is refused (exit code 2) before any file is written. A partial last row of a killed attempt
is cut off. Each meta.json entry holds its ``attempt`` index and ``first_row``: the index of its first data row
in each CSV, so the analysis can split the rows per attempt.

The VDD_IN channel is found by its label, never by its position. EMC comes from tegrastats, which prints EMC_FREQ
only for root on JetPack 6, so a non-root sampler runs ``sudo -n tegrastats``. Without a sudoers line for it
the emc_mhz column stays empty and one warning is logged. Events go to stderr (the nohup log), one text line each.
Exit codes: 0 done, 2 usage error, VDD_IN not found or a refused earlier file. Standard library only (3.10).
Ported from the legacy exp2/board/telemetry.py of build 7cd1616 (:1-426): same columns and meta keys.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coexit.shared.files import write_json_atomic
from coexit.shared.logs import ROOT_LOGGER, TextFormatter

log = logging.getLogger("coexit.board.telemetry")  # not __name__: under `python -m` that is "__main__"

SCHEMA = "coexit.telemetry_meta/1"
POWER_COLS = ("t_mono_ns", "t_wall_ns", "vdd_in_mv", "vdd_in_ma", "vdd_in_mw")
CLOCKS_COLS = (
    "t_mono_ns",
    "t_wall_ns",
    "gpu_cur_hz",
    "gpu_min_hz",
    "gpu_max_hz",
    "gpu_load_permille",
    "emc_mhz",
    "mem_available_kb",
    "cpu0_cur_khz",
    "swap_total_kb",
    "swap_free_kb",
    "pgmajfault",
)  # legacy contracts.py:1048-1050; then temp_<zone>_mc, sorted
RAIL_LABEL = "VDD_IN"
FLUSH_EVERY_NS = 5_000_000_000  # legacy telemetry.py:28
_GPU_DEVFREQ = re.compile(r"gpu|ga10b|gv11b|gp10b")
_EMC_FREQ = re.compile(r"EMC_FREQ\s+[\d.]+%@(\d+(?:\.\d+)?)")


class TelemetryError(RuntimeError):
    """A required source is missing (VDD_IN); the CLI turns this into exit code 2."""


def parse_emc_mhz(line: str) -> float | None:
    """Return the EMC frequency in MHz of a tegrastats line (``EMC_FREQ 12%@3199``), or None."""
    m = _EMC_FREQ.search(line)
    return float(m.group(1)) if m else None


def _read_text(path: Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except (OSError, ValueError, TypeError):  # TypeError: an offline thermal zone (cv*) reads as EAGAIN
        return None


def _read_int(path: Path) -> int | None:
    text = _read_text(path)
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _natural_sort_key(p: Path) -> tuple[int, str]:
    return (len(p.name), p.name)


def _board_path(root: Path, path: Path) -> str:
    """Return the path as the board sees it: POSIX, leading slash, relative to the sysfs root."""
    return "/" + Path(path).relative_to(root).as_posix()


def _json_number(x: float | None) -> float | int | None:
    """20.0 -> 20, so the JSON reads like the legacy meta.json."""
    return x if x is None else (int(x) if float(x).is_integer() else x)


class PowerRail:
    """One INA3221 channel: its mV and mA files and the hwmon settings."""

    def __init__(self, root: Path, hwmon_dir: Path, channel: int) -> None:
        self.dir = Path(hwmon_dir)
        self.channel = channel
        self.mv_path = self.dir / f"in{channel}_input"
        self.ma_path = self.dir / f"curr{channel}_input"
        self.board_path = _board_path(root, self.dir)
        self.update_interval_ms = _read_int(self.dir / "update_interval")
        self.samples = _read_int(self.dir / "samples")

    def meta(self) -> dict[str, Any]:
        """Return the vdd_in block of meta.json."""
        return {
            "hwmon": self.board_path,
            "channel": self.channel,
            "label": RAIL_LABEL,
            "update_interval_ms": self.update_interval_ms,
            "samples": self.samples,
        }


def find_vdd_in(root: Path) -> PowerRail:
    """Locate the INA3221 channel labelled VDD_IN.

    Raises:
        TelemetryError: No such channel exists.
    """
    root = Path(root)
    hwmons = sorted((root / "sys/class/hwmon").glob("hwmon*"), key=_natural_sort_key)
    candidates = [d for d in hwmons if _read_text(d / "name") == "ina3221"]
    candidates += sorted((root / "sys/bus/i2c/drivers/ina3221").glob("*/hwmon/*"), key=_natural_sort_key)
    for d in candidates:
        for label_file in sorted(d.glob("in*_label"), key=_natural_sort_key):
            m = re.fullmatch(r"in(\d+)_label", label_file.name)
            if m and _read_text(label_file) == RAIL_LABEL:
                rail = PowerRail(root, d, int(m.group(1)))
                if rail.mv_path.is_file() and rail.ma_path.is_file():
                    return rail
    raise TelemetryError(
        f"no {RAIL_LABEL} rail found: looked for an in*_label equal to {RAIL_LABEL} on every hwmon named "
        f"ina3221 under {root / 'sys/class/hwmon'} and on {root / 'sys/bus/i2c/drivers/ina3221'}/*/hwmon/*"
    )


def _find_zones(root: Path) -> list[tuple[str, str, Path]]:
    """Return [(column, zone type, temp path)] sorted by column; a duplicate type gets the zone index."""
    zones = []
    for d in sorted((Path(root) / "sys/class/thermal").glob("thermal_zone*"), key=_natural_sort_key):
        ztype = _read_text(d / "type")
        if ztype:
            stem = re.sub(r"[^a-z0-9_]", "_", ztype.lower())
            zones.append((stem, ztype, d / "temp", d.name[len("thermal_zone") :]))
    counts: dict[str, int] = {}
    for stem, *_ in zones:
        counts[stem] = counts.get(stem, 0) + 1
    out = []
    for stem, ztype, temp, idx in zones:
        name = stem if counts[stem] == 1 else f"{stem}_{idx}"
        out.append((f"temp_{name}_mc", ztype, temp))
    return sorted(out, key=lambda z: z[0])


def _find_gpu(root: Path) -> tuple[Path | None, Path | None]:
    for d in sorted((Path(root) / "sys/class/devfreq").glob("*"), key=_natural_sort_key):
        if _GPU_DEVFREQ.search(d.name):
            load = next((p for p in (d / "device/load", d / "load") if p.is_file()), None)
            return d, load
    return None, None


def _next_wait(next_tick: int, period: int, now: int, deadline: int | None) -> tuple[int, int]:
    """Return (next tick, ns to wait). A stalled loop skips the missed ticks and never bursts."""
    next_tick += period
    if next_tick <= now:
        next_tick += ((now - next_tick) // period + 1) * period
    wait = next_tick - now
    if deadline is not None:
        wait = min(wait, deadline - now)
    return next_tick, max(wait, 0)


def _resume_point(path: Path, header: Sequence[str]) -> tuple[int, int] | None:
    """Return None for an absent or empty CSV, else (complete data rows, bytes up to the last complete row).

    Raises:
        TelemetryError: The file of an earlier attempt holds other columns (or no complete header line).
    """
    if not path.is_file() or path.stat().st_size == 0:
        return None
    with open(path, "rb") as fh:
        head = fh.readline()
        rows, good = 0, len(head)
        for line in fh:
            if not line.endswith(b"\n"):
                break
            rows, good = rows + 1, good + len(line)
    got = next(csv.reader([head.decode("utf-8", "replace")]), [])
    if not head.endswith(b"\n") or got != list(header):
        raise TelemetryError(
            f"{path} of an earlier attempt holds the columns {got}, this attempt writes {list(header)}; "
            "refusing to append (move the file away to start a new one)"
        )
    return rows, good


def _prior_attempts(path: Path) -> list[Any]:
    """Return the attempt entries of an existing meta.json (a JSON list), or [] when there is none.

    Raises:
        TelemetryError: meta.json exists but is not a JSON list.
    """
    if not path.is_file():
        return []
    try:
        prior = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise TelemetryError(f"{path} is not JSON ({exc}); refusing to append") from exc
    if not isinstance(prior, list):
        raise TelemetryError(f"{path} is not a JSON list of attempts; refusing to append")
    return prior


class Telemetry:
    """The sampler. hz None = no power sampler; the loop then ticks at clocks_hz."""

    def __init__(
        self, out_dir: Path, root: Path, hz: float | None, clocks_hz: float, tegrastats_argv: list[str] | None
    ) -> None:
        self.out = Path(out_dir)
        self.root = Path(root)
        self.hz = hz
        self.clocks_hz = clocks_hz
        self.tegrastats_argv = tegrastats_argv
        self.stop_reason: str | None = None
        self._stop = threading.Event()
        self._warned: set[str] = set()
        self._files: list[io.TextIOBase] = []
        self._emc: float | None = None
        self._emc_seen = False
        self._tegra: subprocess.Popen[str] | None = None
        self._tegra_thread: threading.Thread | None = None
        self._closing = False
        self._n = 0
        self._t_first: int | None = None
        self._t_last: int | None = None
        self._prior: list[Any] = []
        self._first_row: dict[str, int] = {}

    # ---- control
    def request_stop(self, reason: str) -> None:
        """Stop the loop at its next tick; the first reason wins."""
        if not self._stop.is_set():
            self.stop_reason = reason
            self._stop.set()

    def _warn_once(self, key: str, what: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            log.warning("warning", extra={"fields": {"what": what}})

    # ---- tegrastats (EMC)
    def _start_tegrastats(self) -> None:
        if not self.tegrastats_argv:
            return
        try:
            self._tegra = subprocess.Popen(
                self.tegrastats_argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                text=True,
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            self._warn_once("tegra", f"tegrastats could not start ({exc}); emc_mhz stays empty")
            return
        self._tegra_thread = threading.Thread(target=self._pump_tegrastats, args=(self._tegra,), daemon=True)
        self._tegra_thread.start()

    def _pump_tegrastats(self, proc: subprocess.Popen[str]) -> None:
        try:
            for line in proc.stdout:
                emc = parse_emc_mhz(line)
                if emc is not None:
                    self._emc, self._emc_seen = emc, True
        except (OSError, ValueError):
            pass
        if not self._closing:  # tegrastats ended by itself: do not keep a stale value
            self._emc = None
            self._warn_once("tegra_died", "tegrastats exited early; emc_mhz is empty from now on")

    def _stop_tegrastats(self) -> None:
        proc = self._tegra
        if proc is None:
            return
        self._closing = True
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if self._tegra_thread is not None:
            self._tegra_thread.join(timeout=1)
        proc.stdout.close()
        if not self._emc_seen:
            self._warn_once("tegra_no_emc", "tegrastats produced no EMC_FREQ value; emc_mhz stays empty")

    # ---- sampling
    def _power_row(self, t: int, wall: int) -> list[object] | None:
        mv, ma = _read_int(self.rail.mv_path), _read_int(self.rail.ma_path)
        if mv is None or ma is None:
            bad = self.rail.mv_path if mv is None else self.rail.ma_path
            self._warn_once("rail", f"cannot read {bad}; power rows are skipped until it can be read")
            return None
        return [t, wall, mv, ma, f"{mv * ma / 1000:.3f}"]

    def _sample_power(self, writer: Any, t: int, wall: int) -> None:
        row = self._power_row(t, wall)
        if row is None:
            return
        writer.writerow(row)
        self._n += 1
        self._t_last = t
        if self._t_first is None:
            self._t_first = t

    def _proc_values(self, name: str, keys: Sequence[str]) -> list[str | None]:
        """Return the second word of the first line of /proc/<name> that starts with each key (None if absent)."""
        found: dict[str, str] = {}
        for line in (_read_text(self.root / "proc" / name) or "").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in keys:
                found.setdefault(parts[0], parts[1])
        return [found.get(k) for k in keys]

    def _clocks_row(self, t: int, wall: int) -> list[object]:
        dev = self.gpu_dir
        mem_avail, swap_total, swap_free = self._proc_values(
            "meminfo", ("MemAvailable:", "SwapTotal:", "SwapFree:")
        )
        (faults,) = self._proc_values("vmstat", ("pgmajfault",))
        cells = [
            *((_read_int(dev / n) if dev else None) for n in ("cur_freq", "min_freq", "max_freq")),
            _read_int(self.gpu_load) if self.gpu_load else None,
            None if self._emc is None else f"{self._emc:g}",
            mem_avail,
            _read_int(self.root / "sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
            swap_total,
            swap_free,
            faults,
            *(_read_int(path) for _, _, path in self.zones),
        ]
        return [t, wall, *("" if c is None else c for c in cells)]

    # ---- meta
    def _write_meta(self) -> None:
        """Write meta.json atomically at start and at exit: the earlier attempts, then this one."""
        achieved = 0.0
        if self._n >= 2 and self._t_last > self._t_first:
            achieved = (self._n - 1) / ((self._t_last - self._t_first) / 1e9)
        meta = {
            "schema": SCHEMA,
            "attempt": len(self._prior),
            "first_row": self._first_row,
            "vdd_in": None if self.rail is None else self.rail.meta(),
            "target_hz": _json_number(self.hz),
            "achieved_hz": achieved,
            "clocks_target_hz": _json_number(self.clocks_hz),
            "devfreq": _board_path(self.root, self.gpu_dir) if self.gpu_dir else None,
            "emc_source": "tegrastats" if self._emc_seen else None,
            "thermal_zones": [ztype for _, ztype, _ in self.zones],
            "boot_id": _read_text(self.root / "proc/sys/kernel/random/boot_id"),
            "t_mono_start_ns": self.t_mono_start,
            "t_wall_start_ns": self.t_wall_start,
            "n_rows": self._n,
        }
        write_json_atomic(self.out / "meta.json", [*self._prior, meta])

    # ---- files of earlier attempts and the main loop
    def _headers(self) -> dict[str, list[str]]:
        headers = {"clocks.csv": [*CLOCKS_COLS, *(c for c, _, _ in self.zones)]}
        if self.rail is not None:
            headers["power.csv"] = list(POWER_COLS)
        return headers

    def _prepare(self) -> dict[str, bool]:
        """Check every file of an earlier attempt before anything is written; return {csv: append}.

        A partial last row (the sampler was killed in the middle of a write) is cut off, with a warning.

        Raises:
            TelemetryError: A CSV holds other columns, or meta.json is not a JSON list of attempts.
        """
        points = {name: _resume_point(self.out / name, header) for name, header in self._headers().items()}
        self._prior = _prior_attempts(self.out / "meta.json")
        for name, point in points.items():
            path = self.out / name
            if point is not None and path.stat().st_size > point[1]:
                self._warn_once(
                    name, f"{path}: cut a partial last row of {path.stat().st_size - point[1]} bytes"
                )
                with open(path, "r+b") as fh:
                    fh.truncate(point[1])
        self._first_row = {name: 0 if point is None else point[0] for name, point in points.items()}
        return {name: point is not None for name, point in points.items()}

    def _open_csv(self, stack: contextlib.ExitStack, name: str, append: bool) -> Any:
        """Open one CSV for appending; a new file gets the header first."""
        fh = stack.enter_context(open(self.out / name, "a", encoding="utf-8", newline=""))  # noqa: SIM115 - the stack closes it
        self._files.append(fh)
        writer = csv.writer(fh, lineterminator="\n")
        if not append:
            writer.writerow(self._headers()[name])
            fh.flush()
        return writer

    def run(self, duration_s: float | None = None) -> int:
        """Sample until stopped or until duration_s has passed; return the number of power rows.

        Raises:
            TelemetryError: hz is set and no VDD_IN rail exists, or a file of an earlier attempt does not fit
                (both raised before any file is written).
        """
        self.rail = None if self.hz is None else find_vdd_in(self.root)
        self.gpu_dir, self.gpu_load = _find_gpu(self.root)
        if self.gpu_dir is None:
            self._warn_once("gpu", "no GPU devfreq node found; gpu_* columns stay empty")
        self.zones = _find_zones(self.root)
        self.out.mkdir(parents=True, exist_ok=True)
        append = self._prepare()
        self.t_mono_start, self.t_wall_start = time.monotonic_ns(), time.time_ns()
        self._write_meta()
        rail = None if self.rail is None else f"{self.rail.board_path} in{self.rail.channel}"
        fields = {"vdd_in": rail, "hz": self.hz, "clocks_hz": self.clocks_hz, "attempt": len(self._prior)}
        log.info("telemetry_start", extra={"fields": {**fields, "first_row": self._first_row}})
        self._start_tegrastats()
        try:
            with contextlib.ExitStack() as stack:
                clocks = self._open_csv(stack, "clocks.csv", append["clocks.csv"])
                power = None if self.rail is None else self._open_csv(stack, "power.csv", append["power.csv"])
                self._loop(power, clocks, duration_s)
        finally:
            self._stop_tegrastats()
            self._write_meta()
        stop = {"reason": self.stop_reason or "duration reached", "power_rows": self._n}
        log.info("telemetry_stop", extra={"fields": stop})
        return self._n

    def _loop(self, power: Any, clocks: Any, duration_s: float | None) -> None:
        period = round(1e9 / (self.hz or self.clocks_hz))
        clocks_period = round(1e9 / self.clocks_hz)
        t0 = self.t_mono_start
        deadline = None if duration_s is None else t0 + round(duration_s * 1e9)
        next_tick = next_clocks = last_flush = t0
        while not self._stop.is_set():
            now = time.monotonic_ns()
            if deadline is not None and now >= deadline:
                break
            wall = time.time_ns()
            if power is not None:
                self._sample_power(power, now, wall)
            if now >= next_clocks:
                clocks.writerow(self._clocks_row(now, wall))
                next_clocks = max(next_clocks + clocks_period, now + 1)
            if now - last_flush >= FLUSH_EVERY_NS:
                for fh in self._files:
                    fh.flush()
                last_flush = now
            next_tick, wait_ns = _next_wait(next_tick, period, time.monotonic_ns(), deadline)
            self._stop.wait(wait_ns / 1e9)


def _positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return value


def _watch_stdin(fd: int, tele: Telemetry) -> None:
    """Stop the sampler when the parent closes our stdin. Raw os.read: no buffered-reader lock at exit."""
    while True:
        try:
            data = os.read(fd, io.DEFAULT_BUFFER_SIZE)
        except OSError:
            return  # stdin unusable: do not stop on it
        if not data:
            tele.request_stop("stdin EOF")
            return


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m coexit.board.telemetry", description="Board clock and power sampler"
    )
    p.add_argument("--out", required=True, help="directory for clocks.csv, power.csv, meta.json")
    p.add_argument("--clocks-hz", type=_positive, required=True, help="session.clocks_hz")
    p.add_argument("--hz", type=_positive, default=None, help="session.power_hz; absent = no power.csv")
    p.add_argument(
        "--duration", type=_positive, default=None, help="seconds; absent = until stdin EOF or SIGTERM"
    )
    p.add_argument("--sysfs-root", default="/")
    p.add_argument("--no-tegrastats", action="store_true")
    return p


def _tegrastats_argv(clocks_hz: float) -> list[str] | None:
    exe = shutil.which("tegrastats")
    if not exe:
        return None
    argv = [exe, "--interval", str(max(100, round(1000 / clocks_hz)))]
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        argv = [
            "sudo",
            "-n",
            *argv,
        ]  # EMC_FREQ is printed only for root on JetPack 6 (board check 2026-10-20)
    return argv


def main(argv: Sequence[str] | None = None) -> int:
    """Run the sampler CLI; return the exit code (0 done, 2 VDD_IN not found or a refused earlier file)."""
    args = _parser().parse_args(argv)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(TextFormatter())
    logging.getLogger(ROOT_LOGGER).addHandler(console)
    logging.getLogger(ROOT_LOGGER).setLevel(logging.INFO)
    tegra = None if args.no_tegrastats else _tegrastats_argv(args.clocks_hz)
    tele = Telemetry(Path(args.out), Path(args.sysfs_root), args.hz, args.clocks_hz, tegra)
    with contextlib.suppress(AttributeError, ValueError, OSError):
        threading.Thread(target=_watch_stdin, args=(sys.stdin.fileno(), tele), daemon=True).start()
    previous = None
    with contextlib.suppress(ValueError):  # ValueError: not the main thread
        previous = signal.signal(signal.SIGTERM, lambda signum, frame: tele.request_stop("SIGTERM"))
    try:
        tele.run(args.duration)
    except TelemetryError as exc:
        log.error("error", extra={"fields": {"what": str(exc)}})
        return 2
    except KeyboardInterrupt:
        log.warning("warning", extra={"fields": {"what": "interrupted"}})
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
