"""Fake Jetson board tree for ``dry-run`` and the tests. Standard library only (Python 3.10).

`make_dry_root` builds, under a directory DIR, the files that the board code reads and writes. Every board path P
maps to DIR + P, so "/sys/class/devfreq/17000000.gpu/cur_freq" lives at DIR/sys/class/devfreq/17000000.gpu/cur_freq.
File contents are text, as in sysfs.

| Files under DIR | Content |
|---|---|
| sys/class/devfreq/17000000.gpu/{available_frequencies, min_freq, max_freq, cur_freq} | Hz, from the device levels |
| sys/class/devfreq/17000000.gpu/{governor, load, device/load}, sys/devices/platform/17000000.gpu/load | load permille |
| sys/class/hwmon/hwmon3: name ina3221, in1..3_label, in1..3_input (mV), curr1..3_input (mA) | VDD_IN on in2 |
| sys/class/hwmon/hwmon0 (pwm-fan), hwmon1 (name nvme, with a VDD_IN label: a decoy) | |
| sys/class/thermal/thermal_zone{0,1,2}/{type, temp} | milli-degC; the zone types are not sorted |
| sys/devices/system/cpu/cpu0/cpufreq/{scaling_cur_freq, cpuinfo_cur_freq, scaling_min_freq, scaling_max_freq} | kHz |
| proc/meminfo, proc/sys/kernel/random/boot_id | |
| sys/kernel/debug/bpmp/debug/clk/emc/{rate, min_rate, max_rate, mrq_rate_locked, state}, bwmgr/bwmgr_halt | Hz |
| etc/nv_tegra_release, etc/nvpmodel_state | power mode id 1 = 25W, the board default |

The three INA3221 channels hold different values (VDD_IN 5072 mV and 1203 mA, so 6101.616 mW), so a reader that
hard-codes hwmon1 or in1 gets a wrong number. The start state mirrors a stock board: GPU min_freq = lowest level,
max_freq = cur_freq = highest level, EMC at max_rate, mrq_rate_locked 0, state 1, bwmgr_halt 0.
Ported from the legacy exp2/board/dryroot.py of build 7cd1616 (:1-116). The GPU levels now come from the device
config, and the EMC range is the lockable range of coexit.core.config.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from coexit.board.root_helper import BOOT_ID, BWMGR_HALT, DEVFREQ_DIR, EMC_DIR, NVPMODEL_STATE
from coexit.core.config import ORIN_NANO_EMC_LOCKABLE_MHZ

_GPU = DEVFREQ_DIR.lstrip("/")
_EMC = EMC_DIR.lstrip("/")
_INA = "sys/class/hwmon/hwmon3"
_CPU = "sys/devices/system/cpu/cpu0/cpufreq"
_MEMINFO = (
    "MemTotal:        7803652 kB\n"
    "MemFree:         3012344 kB\n"
    "MemAvailable:    5234180 kB\n"
    "Buffers:           98276 kB\n"
    "Cached:          2110532 kB"
)
_FIXED = (
    (f"{_GPU}/governor", "nvhost_podgov"),
    (f"{_GPU}/load", "273"),
    (f"{_GPU}/device/load", "273"),
    ("sys/devices/platform/17000000.gpu/load", "273"),
    (f"{_INA}/name", "ina3221"),
    (f"{_INA}/in1_label", "VDD_CPU_GPU_CV"),
    (f"{_INA}/in1_input", "4961"),
    (f"{_INA}/curr1_input", "417"),
    (f"{_INA}/in2_label", "VDD_IN"),
    (f"{_INA}/in2_input", "5072"),
    (f"{_INA}/curr2_input", "1203"),
    (f"{_INA}/in3_label", "VDD_SOC"),
    (f"{_INA}/in3_input", "4830"),
    (f"{_INA}/curr3_input", "88"),
    (f"{_INA}/update_interval", "1"),
    (f"{_INA}/samples", "4"),
    ("sys/class/hwmon/hwmon0/name", "pwm-fan"),
    ("sys/class/hwmon/hwmon1/name", "nvme"),
    ("sys/class/hwmon/hwmon1/in1_label", "VDD_IN"),
    ("sys/class/hwmon/hwmon1/in1_input", "7"),
    ("sys/class/hwmon/hwmon1/curr1_input", "9"),
    ("sys/class/thermal/thermal_zone0/type", "gpu-thermal"),
    ("sys/class/thermal/thermal_zone0/temp", "43500"),
    ("sys/class/thermal/thermal_zone1/type", "cpu-thermal"),
    ("sys/class/thermal/thermal_zone1/temp", "45000"),
    ("sys/class/thermal/thermal_zone2/type", "tj-thermal"),
    ("sys/class/thermal/thermal_zone2/temp", "46000"),
    (f"{_CPU}/scaling_cur_freq", "1497600"),
    (f"{_CPU}/cpuinfo_cur_freq", "1497600"),
    (f"{_CPU}/scaling_min_freq", "729600"),
    (f"{_CPU}/scaling_max_freq", "1497600"),
    ("proc/meminfo", _MEMINFO),
    (BOOT_ID.lstrip("/"), "dry-boot"),
    (f"{_EMC}/mrq_rate_locked", "0"),
    (f"{_EMC}/state", "1"),
    (BWMGR_HALT.lstrip("/"), "0"),
    (
        "etc/nv_tegra_release",
        "# R36 (release), REVISION: 4.0, GCID: dry-root, BOARD: generic, EABI: aarch64, DATE: dry-root",
    ),
    (NVPMODEL_STATE.lstrip("/"), "1"),
)


def _mhz_as_hz_text(mhz: float) -> str:
    return str(round(mhz * 1e6))


def make_dry_root(root: str | os.PathLike[str], gpu_levels_mhz: Sequence[int]) -> Path:
    """Create the fake board tree under root (created if missing) and return root as a Path.

    Args:
        root: Directory of the fake tree.
        gpu_levels_mhz: GPU levels of the device (DeviceConfig.gpu_levels_mhz), in any order.

    Raises:
        ValueError: gpu_levels_mhz is empty.
    """
    levels = sorted(int(m) for m in gpu_levels_mhz)
    if not levels:
        raise ValueError("gpu_levels_mhz is empty")
    emc_lo, emc_hi = min(ORIN_NANO_EMC_LOCKABLE_MHZ), max(ORIN_NANO_EMC_LOCKABLE_MHZ)
    files = (
        *_FIXED,
        (f"{_GPU}/available_frequencies", " ".join(_mhz_as_hz_text(m) for m in levels)),
        (f"{_GPU}/min_freq", _mhz_as_hz_text(levels[0])),
        (f"{_GPU}/max_freq", _mhz_as_hz_text(levels[-1])),
        (f"{_GPU}/cur_freq", _mhz_as_hz_text(levels[-1])),
        (f"{_EMC}/rate", _mhz_as_hz_text(emc_hi)),
        (f"{_EMC}/min_rate", _mhz_as_hz_text(emc_lo)),
        (f"{_EMC}/max_rate", _mhz_as_hz_text(emc_hi)),
    )
    out = Path(root)
    for rel, text in files:
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return out
