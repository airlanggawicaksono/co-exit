# tests/golden: the numbers printed in the paper

This folder fixes every number that `paper/` prints, so the build can prove it reproduces them (DoD 4, tier A).

```
paper/*.tex --tokens.py--> 872 numeric tokens (stable index per tex file)
                                   |
         paper_numbers/<part>.toml: one entry per token (kind, printed, definition, source, module)
                                   |
   test_dod_golden_complete.py: every token has exactly one entry      (reads the repo only, never skips)
   test_dod_tier_a.py: data/config entry printed == outputs/derived/numbers/<module>.json printed
```

| File | Content | Writer |
|---|---|---|
| tokens.py | Tokenizer (port of the review tokenizer) and the reader of the part files | S0.3 lead |
| paper_numbers/<part>.toml | The entries of one part of the paper (11 files) | one S0.3 sub-agent each |
| test_dod_golden_complete.py | Completeness and format checks | S0.3 lead |
| test_dod_tier_a.py | Build output == golden printed | S0.3 lead |
| DISCREPANCIES.md | Decided differences (columns key ... owner) | coordinator only |
| legacy/ | Golden copies of derived files (tier B) | S0.4c |

## Commands

From the repository root, with `PY="C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe"`,
`PYTHONPATH=src` and `PYTHONDONTWRITEBYTECODE=1`:

| Check | Command |
|---|---|
| Completeness, all parts | `"$PY" -m pytest tests/golden/test_dod_golden_complete.py -q -p no:cacheprovider -rs` |
| Completeness, one part | `... test_dod_golden_complete.py -q -p no:cacheprovider -rs -k results_main` |
| Tier A, one numbers module | `"$PY" -m pytest tests/golden/test_dod_tier_a.py -q -p no:cacheprovider -rs -k "main_table:"` (keep the colon: `-k lp` alone also selects keys that contain "lp") |
| List the tokens of a file | `"$PY" -c "from tests.golden.tokens import tokens; [print(t.index, t.line, t.text) for t in tokens('sections/model.tex')]"` |

## Tokens

`tokens.py` finds every number of `main.tex` (abstract only) and `sections/*.tex` after it blanks comments,
`\label{}`, `\ref{}`, `\cite*{}`, `\includegraphics[...]{}`, `\begin{}`, `\end{}`, `\multicolumn{}`,
`\setlength{}`, `[width=...]` and `0.7\linewidth`-style widths. A number is a run of digits, with an optional
decimal part, that does not follow a letter, `_` or `\`. So `{3pt}` gives the token `3`, `V100` gives `00`,
`P95` gives `5` and `Python 3.10.12` gives `3.10` and `12`. Every token needs an entry, including these.

Token index = position of the token in its tex file, from 0. The counts of this paper copy are main.tex 7,
introduction 23, related 24, model 23, method 47, setup 125, results 599, discussion 12, conclusions 12 (872).

## Parts

| Part file | tex file | Lines | Tokens |
|---|---|---|---|
| abstract | main.tex | 21-23 | 0-6 |
| introduction | sections/introduction.tex | all | 0-22 |
| related | sections/related.tex | all | 0-23 |
| model | sections/model.tex | all | 0-22 |
| method | sections/method.tex | all | 0-46 |
| setup | sections/setup.tex | all | 0-124 |
| results_profiling | sections/results.tex | 1-32 (section start and \subsection results-char) | 0-62 |
| results_main | sections/results.tex | 33-110 (\subsection results-main) | 63-388 |
| results_lp | sections/results.tex | 111-145 (\subsection results-lp) | 389-472 |
| results_rest | sections/results.tex | 146-196 (results-deadline, -ablation, -theta, -overhead) | 473-598 |
| discussion_conclusions | sections/discussion.tex, sections/conclusions.tex | all | 0-11, 0-11 |

## Entry format

A part file holds `[[n]]` entries (one token each) and optional `[[table]]` entries (one regular table block).
Write `printed` and anything with a backslash as a TOML literal string: `printed = '-33.2^\dagger'`.

### [[n]]

| Field | Rule |
|---|---|
| key | `<part>.<name>`, characters `[a-z0-9_.]`, unique across all part files. Not on a ref entry |
| tex | `main.tex` or `sections/<name>.tex` |
| token | Token index in that tex file |
| line | Line of the token (checked exactly) |
| printed | The exact tex string of this one number, see below |
| kind | `data`, `config`, `cited`, `structural` or `ref` |
| module | data and config only: the numbers module that computes it, one of slowdown, capacity, setup, main_table, main_prose, requests, lp, deadline, theta (PLAN_v1 sec. 4a). The part file only decides where the entry lives; `module` decides who computes it |
| definition | Every kind except ref. Data: data set (runs or sessions), methods, cells, statistic, repeats, unit, rounding. An integer is rounded from the raw value, never from a printed value |
| source | data and config: old script path:line or provenance file:line (config: the config field or old constant). cited: the cite key. structural: optional |
| legacy | Optional: the old raw value, when known (number or string) |
| ref | ref only: the key whose printed string this token repeats |

Kinds:

| kind | Meaning | Example |
|---|---|---|
| data | Computed from measured data | `3.7` (MdAPE of the linear slowdown model) |
| config | A setting of the experiment or the analysis | `1020` (GPU clock), `0.1` (deadline), `95` (CI level) |
| cited | A number taken from another paper | `412` (Gandiva), `86.8` (ElasticBERT) |
| structural | Layout, names, equation constants, step numbers | `3` of `{3pt}`, `00` of `V100`, `1` of `1+\delta` |
| ref | A later print of a value that already has a key: same quantity and same printed string | `1020` in a caption |

### printed

`printed` is one number as the reader sees it: the token, plus a sign written directly before it (`-`, `+` or
`$-$`), plus a mark written directly after it (`^\dagger`, `^{\mathrm{ns}}`, `$^\dagger$`), plus leading
digits that the tokenizer cut off (`V100` -> `100`, `P95` -> `95`, `R36.5` -> `36.5`). It never holds `$`
delimiters around the number, `\pm`, `\%`, units, `~` or spaces, and never another token. The test checks that
`printed` matches `(\$-\$|[-+])?\d+(\.\d+)?(\^\\dagger|\^\{\\mathrm\{ns\}\}|\$\^\\dagger\$)?` and that it is
the tex text around its token. Examples: `$0.004 \pm 0.000^\dagger$` gives `0.004` and `0.000^\dagger`;
`$-1.3^{\mathrm{ns}}$` gives `-1.3^{\mathrm{ns}}`; `[$-12.0$, $+18.9$]` gives `-12.0` and `+18.9`;
`1 of 4$^\dagger$` gives `1` and `4$^\dagger$`; the range dash of `0.6--1.2` is not a sign.

### One key = one printed string

A key stands for one printed string. When the paper prints the same quantity with the same string again, the
later token is a ref entry (`kind = "ref"`, `ref = "<key>"`). It is counted, not computed again. Use a ref
only when the definition is the same: the minimum over cells is not the same quantity as the value of one cell,
even when both print `0.88`. A different string (`33.2` in prose, `-33.2^\dagger` in a table, `53.6` and `54`)
is a different key. Every abstract token has its own key, and other parts ref the abstract keys.

### [[table]]

A regular table block may use one `[[table]]` instead of one `[[n]]` per cell. The reader expands it into one
entry per cell with key `<key>.<row>.<col>`. The cells of row r are the tokens `first_tokens[r]`,
`first_tokens[r] + 1`, ... in column order, so a row label token (for example the `0.6` of `A, 0.6`) is not a
cell: give it its own `[[n]]` entry. All cells share `kind` (data or config), `module` and `source`.

```toml
[[table]]
key = "results_main.tab_main.viol"
tex = "sections/results.tex"
kind = "data"
module = "main_table"
source = "provenance RESULTS_RUN3_PROVENANCE.md:493-570 (tabs6.py)"
rows = ["a_0.6", "a_0.9"]
cols = ["all_final.mean", "all_final.hw"]
first_tokens = [118, 129]   # tokens 117 and 128 are the row labels 0.6 and 0.9 ([[n]] refs)
printed = [["0.541", "0.046"], ["0.707", "0.010"]]
# legacy = [[0.5412, 0.0461], [0.7069, 0.0103]]   (optional, same shape)

[table.definition]
"all_final.mean" = "Mean over repeats of the per-run violation ratio of All-Final in cell {row}, main runs, .3f"
"all_final.hw" = "Half-width (ci_hi - ci_lo)/2 of the 95% Student-t CI of that mean in cell {row}, .3f"
```

`[table.definition]` holds one template per column; `{row}` is replaced by the row label.

## Build output read by tier A

`outputs/derived/numbers/<module>.json` is a JSON list of PaperNumber objects, each with at least `key` and
`printed` (`[{"key": "...", "value": ..., "fmt": "...", "printed": "...", "source": "..."}, ...]`). The test
compares `printed` with the golden `printed` for every data and config entry of that module (test id
`<module>:<key>`). A missing file fails with the build command, never skips. A key with a row in
DISCREPANCIES.md whose `owner` column is filled is left out.

## When the paper changes

The owner overwrites files in `paper/`. Then the completeness test fails on purpose. Re-run the token listing,
update `TOKEN_COUNTS` and the part line ranges in test_dod_golden_complete.py, fix the token indices of the
affected part files and commit that alone. Never edit an entry only to make the test pass.
