"""Shared style and output of the paper figures (PLAN_v1 sec. 2.6 and 6; legacy exp2/analyze/figures.py:35-133, :749).

```
figure module run(ctx) --apply_style(kind, ctx.cfg.figure)--> draw with pyplot --save(...)-+--> paper/figs/<name>.pdf
                                                                                           +--> outputs/figdata/<name>.csv
```

Style values (font sizes, PDF font type) come from configs/analysis.toml [figure]; this module holds no number knob.
The names and colours of the DNNs and of the methods are shared by every figure module, so they live here (legacy
figures.py:44-45, :61 and fig_run3.py:34-46). A PDF holds no creation date, creator or producer, so a rebuild writes
the same bytes (PLAN_v1 sec. 6). One version: every save overwrites the previous files.
"""

from __future__ import annotations

import io
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from coexit.core.config import FigureStyle
from coexit.shared.files import write_csv_atomic

log = logging.getLogger(__name__)

Kind = Literal["base", "print", "heatmap"]
"""base: legacy _style (figures.py:80-84); print: PRINT_RC (:748-750); heatmap: the heatmap rc (:267)."""

FIGS_DIR = "paper/figs"
FIGDATA_DIR = "outputs/figdata"
_SIZE_KEYS = (
    "font.size",
    "axes.titlesize",
    "axes.labelsize",
    "xtick.labelsize",
    "ytick.labelsize",
    "legend.fontsize",
)
_PDF_METADATA = {"CreationDate": None, "Creator": None, "Producer": None}

GRID_GREY = "#BDBDBD"
FAMILY_NAME = {"bert": "BERT", "llama": "LLaMA", "yolo": "YOLO"}
FAMILY_COLOR = {"bert": "#0072B2", "llama": "#D55E00", "yolo": "#009E73"}  # Okabe-Ito, one hue per DNN

# Paper names of the methods (PAPER_CONTRACT_COEXIT.md sec. 6, STORY_LP_CONTRACT.md sec. 10 and 12). METHODS are the
# six methods of the main runs in legend order; the two limited-preemption methods are drawn in fig_tradeoff only.
METHODS = ("all_final", "all_early", "edgeserving", "greedy", "coexit", "coexit_nogate")
LP_METHODS = ("edgeserving_lp", "coexit_lp")
METHOD_NAME = {
    "all_final": "All-Final",
    "all_early": "All-Early",
    "edgeserving": "EdgeServing",
    "greedy": "Deadline-Greedy",
    "coexit": "CoExit",
    "coexit_nogate": "CoExit-Unrestricted",
    "edgeserving_lp": "EdgeServing-LP",
    "coexit_lp": "CoExit-LP",
}
# (colour, marker, line style, marker face colour; None = the colour). CoExit-Unrestricted: dashed and hollow.
METHOD_STYLE = {
    "all_final": ("#E69F00", "s", "-", None),
    "all_early": ("#56B4E9", "o", "-", None),
    "edgeserving": ("#D55E00", "D", "-", None),
    "greedy": ("#009E73", "^", "-", None),
    "coexit": ("#000000", "*", "-", None),
    "coexit_nogate": ("#666666", "*", "--", "white"),
    "edgeserving_lp": ("#CC79A7", "D", "-", None),
    "coexit_lp": ("#0072B2", "*", "-", None),
}


def apply_style(kind: Kind, style: FigureStyle) -> None:
    """Reset matplotlib to its built-in defaults, select Agg, then apply the paper style of ``kind``.

    Call it before every figure: the result then depends neither on an earlier figure nor on a user matplotlibrc.

    Args:
        kind: "base" (every text at font_size_pt), "print" (print_font_size_pt) or "heatmap"
            (heatmap_font_size_pt).
        style: configs/analysis.toml [figure].
    """
    matplotlib.rcdefaults()
    matplotlib.use("Agg")
    size = {
        "base": style.font_size_pt,
        "print": style.print_font_size_pt,
        "heatmap": style.heatmap_font_size_pt,
    }
    plt.rcParams.update(
        {
            **dict.fromkeys(_SIZE_KEYS, size[kind]),
            "pdf.fonttype": style.pdf_fonttype,
            "ps.fonttype": style.pdf_fonttype,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def _cell(value: object) -> str:
    """Format one figdata cell (S0.6 contract): None -> "", bool -> 0/1, float -> repr, anything else -> str."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _write_bytes(path: Path, data: bytes) -> None:
    """Write data to <path>.tmp, then replace path with it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save(
    fig: Figure,
    name: str,
    data_rows: Sequence[Mapping[str, object]],
    header: Sequence[str],
    root: Path,
    *,
    tight: bool = True,
) -> int:
    """Write paper/figs/<name>.pdf and outputs/figdata/<name>.csv under root, then close the figure.

    Args:
        fig: The finished figure.
        name: Figure name, for example "fig_capacity".
        data_rows: The plotted data, one mapping per CSV row. A header column that a row does not hold is an empty
            cell. Values: None -> empty, bool -> 0/1, float -> repr, int and str as they are.
        header: CSV columns in order (the SCOPE.toml ``columns`` of the figure for tier B).
        root: Repository root (ctx.root).
        tight: True crops the page to the drawn content plus 0.1 in, as the legacy _save did (figures.py:104).
            False keeps the figure size as the page (legacy fig_lp_case.py:151, fig_coexit_overview.py:345).

    Returns:
        The number of CSV data rows.

    Raises:
        ValueError: A row holds a key that is not in header.
    """
    extra = sorted({key for row in data_rows for key in row} - set(header))
    if extra:
        raise ValueError(f"{name}: figdata keys {extra} are not in the header {list(header)}")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", metadata=_PDF_METADATA, bbox_inches="tight" if tight else None)
    plt.close(fig)
    _write_bytes(root / FIGS_DIR / f"{name}.pdf", buf.getvalue())
    rows = [{c: row.get(c) for c in header} for row in data_rows]
    write_csv_atomic(root / FIGDATA_DIR / f"{name}.csv", header, rows, _cell)
    log.info("figure", extra={"fields": {"figure": name, "rows": len(rows)}})
    return len(rows)
