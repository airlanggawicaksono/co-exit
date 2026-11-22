"""Board clocks through the root helper: power mode, jetson_clocks store and restore, GPU pin, EMC lock, snapshot.

Every state change is read back. ValueError means the request itself is wrong (raised before any write).
ClockError means the board did not do what was asked (never swallowed here). Only the arm ``pinned`` exists:
417 of 417 legacy plan conditions pin the GPU (PLAN_v1 sec. 1.3). The session calls, in this order::

    board = BoardClocks(open_root_helper(...))
    board.ensure_power_mode(device.power_mode_id); board.snapshot(); board.store_jetson_clocks()
    board.pin(cond.gpu_mhz, device.emc_mhz)            # once per idle window and per condition
    board.restore_jetson_clocks(); board.snapshot(); board.close()

The jetson_clocks store is one fixed root-owned file (root_helper.JETSON_CLOCKS_STORE). Restore needs a store by
the same BoardClocks, so a run never restores a file that another run wrote. Ported from the legacy exp2/board/clocks.py of
build 7cd1616 (:30-203) without the governor and stock arms, the boot_id file and the CLI.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from coexit.board.root_helper import BOOT_ID, BWMGR_HALT, DEVFREQ_DIR, EMC_DIR, JETSON_CLOCKS_STORE
from coexit.board.root_helper_client import RootHelper
from coexit.core.config import ORIN_NANO_EMC_LOCKABLE_MHZ
from coexit.core.request_types import ClockError

log = logging.getLogger(__name__)

DEVFREQ = DEVFREQ_DIR + "/"
EMC = EMC_DIR + "/"
HZ_PER_MHZ = 1_000_000
GPU_SNAP_TOL_HZ = HZ_PER_MHZ  # a requested level snaps to a table level within 1 MHz
EMC_READBACK_TOL_HZ = HZ_PER_MHZ
CUR_FREQ_DELAY_S = 0.05  # cur_freq is read this long after the min/max writes (legacy clocks.py:27)
RUN_TIMEOUT_S = (
    30.0  # nvpmodel -q and jetson_clocks; nvpmodel -m gets twice this (legacy sysfs.py:159, clocks.py:75)
)


def parse_power_mode(text: str) -> tuple[str, int]:
    """Return (name, id) from `nvpmodel -q` output: "NV Power Mode: NAME", then the id on the next line.

    Raises:
        ClockError: The output has no such pair.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if "NV Power Mode" not in ln:
            continue
        rest = lines[i + 1 :]
        name = ln.split(":")[-1].strip()
        if not name and rest:
            name, rest = rest[0], rest[1:]
        if name and rest and rest[0].isdigit():
            return name, int(rest[0])
    raise ClockError(f"cannot parse `nvpmodel -q` output: {text!r}")


class BoardClocks:
    """Board control on top of a started RootHelper."""

    def __init__(self, helper: RootHelper) -> None:
        self.helper = helper
        self._stored = False

    # ---- helpers
    def _write_checked(self, path: str, value: int) -> None:
        """Write, then compare the content that the helper read back right after the write."""
        got = self.helper.write(path, value)
        if got.strip() != str(value):
            raise ClockError(f"{path}: wrote {value!r}, read back {got!r}")

    def _read_int(self, path: str) -> int:
        return int(self.helper.read(path).split()[0])

    def _run_ok(self, argv: list[str], timeout_s: float = RUN_TIMEOUT_S) -> str:
        rc, out = self.helper.run(argv, timeout_s=timeout_s)
        if rc != 0:
            raise ClockError(f"`{' '.join(argv)}` failed with rc={rc}: {out.strip()}")
        return out

    # ---- power mode
    def _power_mode(self) -> tuple[str, int]:
        return parse_power_mode(self._run_ok(["nvpmodel", "-q"]))

    def ensure_power_mode(self, mode_id: int) -> None:
        """Switch to power mode mode_id (DeviceConfig.power_mode_id) unless the board is already in it."""
        _, cur = self._power_mode()
        if cur == mode_id:
            return
        self._run_ok(["nvpmodel", "-m", str(mode_id)], timeout_s=2 * RUN_TIMEOUT_S)
        name, cur = self._power_mode()
        if cur != mode_id:
            raise ClockError(f"power mode is {name} ({cur}) after `nvpmodel -m {mode_id}`")

    # ---- jetson_clocks
    def store_jetson_clocks(self) -> None:
        """Save the clock state of the board to the fixed root-owned store file."""
        self._run_ok(["jetson_clocks", "--store", JETSON_CLOCKS_STORE])
        self._stored = True

    def restore_jetson_clocks(self) -> None:
        """Restore the clock state that store_jetson_clocks of this BoardClocks saved.

        Raises:
            ClockError: This BoardClocks stored nothing, or jetson_clocks failed.
        """
        if not self._stored:
            raise ClockError(f"refusing to restore {JETSON_CLOCKS_STORE}: this run did not store it")
        self._run_ok(["jetson_clocks", "--restore", JETSON_CLOCKS_STORE])

    # ---- GPU
    def _gpu_levels_hz(self) -> list[int]:
        return sorted(int(x) for x in self.helper.read(DEVFREQ + "available_frequencies").split())

    def _snap_gpu(self, mhz: float) -> int:
        levels = self._gpu_levels_hz()
        want = float(mhz) * HZ_PER_MHZ
        best = min(levels, key=lambda hz: abs(hz - want))
        if abs(best - want) > GPU_SNAP_TOL_HZ:
            raise ValueError(f"GPU level {mhz} MHz is not in the table {[hz // HZ_PER_MHZ for hz in levels]}")
        return best

    def _pin_gpu(self, mhz: float) -> int:
        """Pin min_freq = max_freq = one table level; keep min <= max after every write. Return cur_freq in MHz."""
        hz = self._snap_gpu(mhz)
        order = (
            ("max_freq", "min_freq")
            if hz >= self._read_int(DEVFREQ + "min_freq")
            else ("min_freq", "max_freq")
        )
        for name in order:
            self._write_checked(DEVFREQ + name, hz)
        got = (self._read_int(DEVFREQ + "min_freq"), self._read_int(DEVFREQ + "max_freq"))
        if got != (hz, hz):
            raise ClockError(f"GPU range reads back {got[0]}..{got[1]} Hz, wanted {hz}..{hz} Hz")
        time.sleep(CUR_FREQ_DELAY_S)
        cur = self._read_int(DEVFREQ + "cur_freq")
        if cur != hz:
            raise ClockError(f"GPU cur_freq is {cur} Hz {CUR_FREQ_DELAY_S * 1000:g} ms after pinning {hz} Hz")
        return round(cur / HZ_PER_MHZ)

    # ---- EMC
    def _check_emc(self, mhz: float) -> int:
        if float(mhz) not in ORIN_NANO_EMC_LOCKABLE_MHZ:
            raise ValueError(f"EMC {mhz} MHz is not lockable; use one of {ORIN_NANO_EMC_LOCKABLE_MHZ}")
        hz = round(float(mhz) * HZ_PER_MHZ)
        lo, hi = self._read_int(EMC + "min_rate"), self._read_int(EMC + "max_rate")
        if not lo <= hz <= hi:
            raise ValueError(f"EMC {mhz} MHz is outside this board's range {lo / 1e6:g}..{hi / 1e6:g} MHz")
        return hz

    def _lock_emc(self, hz: int) -> float:
        for path in (EMC + "mrq_rate_locked", EMC + "state", BWMGR_HALT):
            self._write_checked(path, 1)
        self._write_checked(EMC + "rate", hz)
        got = self._read_int(EMC + "rate")
        if abs(got - hz) > EMC_READBACK_TOL_HZ:
            raise ClockError(f"EMC rate reads {got} Hz after locking {hz} Hz")
        return got / HZ_PER_MHZ

    # ---- arm and state
    def pin(self, gpu_mhz: int, emc_mhz: float) -> dict[str, Any]:
        """Apply the arm pinned: GPU at one level, EMC locked. Validate both before the first write.

        Returns:
            The read-back summary {"arm": "pinned", "gpu_mhz": int, "emc_mhz": float} (Manifest.board_readback).
        """
        self._snap_gpu(gpu_mhz)
        emc_hz = self._check_emc(emc_mhz)
        back = {"arm": "pinned", "gpu_mhz": self._pin_gpu(gpu_mhz), "emc_mhz": self._lock_emc(emc_hz)}
        log.info("clocks_set", extra={"fields": back})
        return back

    def snapshot(self) -> dict[str, Any]:
        """Return power mode, boot id, GPU range and EMC state as read now (RunManifest board devfreq)."""
        name, mode_id = self._power_mode()
        ints = {
            "gpu_min_hz": DEVFREQ + "min_freq",
            "gpu_max_hz": DEVFREQ + "max_freq",
            "gpu_cur_hz": DEVFREQ + "cur_freq",
            "emc_rate_hz": EMC + "rate",
            "emc_min_rate_hz": EMC + "min_rate",
            "emc_max_rate_hz": EMC + "max_rate",
            "emc_mrq_rate_locked": EMC + "mrq_rate_locked",
            "emc_state": EMC + "state",
            "bwmgr_halt": BWMGR_HALT,
        }
        snap: dict[str, Any] = {"power_mode_name": name, "power_mode_id": mode_id}
        snap["boot_id"] = self.helper.read(BOOT_ID)
        snap.update({key: self._read_int(path) for key, path in ints.items()})
        return snap

    def close(self) -> None:
        """Stop the root helper."""
        self.helper.close()
