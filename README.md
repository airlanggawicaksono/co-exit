# co-exit

CoExit: deadline-aware exit choice for early-exit DNNs that co-run on one embedded GPU (Jetson Orin Nano).
This repository holds only the code, data and paper of the CoExit study. Stub: the coordinator completes it in G4.

| Folder | Content |
|---|---|
| `src/coexit/core` | Pure logic (Python 3.10): configs, records, arrivals, slowdown, admission, exit policies, simulator |
| `src/coexit/shared` | Standard-library file I/O, run directory, manifest, logging |
| `src/coexit/board` | Jetson runtime (torch only inside `board/families`) |
| `src/coexit/analysis` | Laptop analysis: profiling, slowdown fit, board runs, every paper number, the 8 figures |
| `configs/` | Every experiment knob (TOML on the laptop, resolved JSON on the board) |
| `data/raw`, `data/frozen` | Legacy run data (gzip, SHA256SUMS) and the frozen model files |
| `paper/` | The newest paper. Kept on the laptop only, not tracked by git. The build overwrites `paper/numbers.tex` and `paper/figs/*.pdf` |
