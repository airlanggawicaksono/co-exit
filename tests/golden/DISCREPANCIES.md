# DISCREPANCIES: printed paper numbers that the code does not reproduce from raw values

Only the coordinator writes this file (PLAN_v1_1 B1). One row per golden key. `new` is filled after the build.
A row with the `owner` column filled is DECIDED (owner words verbatim + date) and its key leaves tier A
(tests/golden/test_dod_tier_a.py `decided_keys`). Phase 1 ends with 0 undecided rows and 0 "new-code bug" rows.
The golden file is never edited to make a test pass.

| key | paper | new | legacy_code | cause | evidence | proposal | owner |
|---|---|---|---|---|---|---|---|
| abstract.viol_gain_min_pp | 31 |  | -31.4667 (Deadline-Greedy, mix B) | definition: "both approaches" in main.tex:22 = co-running and pausing; 31 needs Deadline-Greedy, which the abstract does not name | ANLP_nowarm summary.csv d_viol_vs_edgeserving_mean, mix B: CoExit 34.4-53.6, CoExit-LP 33.0-51.9, EdgeServing-LP 33.2-49.8, Greedy 31.5-52.1 | change the paper to "33 to 54" (methods the abstract names) |  |
| discussion_conclusions.es_expired_share_b_pct | 46 |  | 682/1500 = 45.47 (fig6chk, mix B rho 0.9, reps 0-2) | definition: the sentence says "in mix B"; 5 reps give 46.00, all of mix B 46.43 | RESULTS_RUN3_PROVENANCE.md:741-752 (fig6chk a) | define it as all of mix B (46) or keep reps 0-2 and round to 45 |  |
| results_lp.es_lp_vs_es_llama_viol_b_min_pp | 4.2 |  | 4.149828 | rounding: printed from an already rounded 4.15 (double rounding) | a1_stats Q3 (CC-anl sec. A) | print 4.1 |  |
| results_profiling.bound_rank_corr | 0.94 |  | 0.9347271 | rounding: double rounding from 0.935; also referenced at introduction.tex:31 | a3_profiling Q4 (out.md:685-688) | print 0.93 |  |
| results_rest.h7_p_holm | 0.094 |  | 0.0934528 | rounding: double rounding from 0.0935 | dl_stats.py:63-115 | print 0.093 |  |
| setup.profiling_wall_h | 3.05 h |  | 10977 s = sum of the 228 fit conditions | definition: the table row speaks of profiling time; kept conditions 4.27 h, all conditions 5.14 h, session wall 5.40 h | a3_profiling Q5 (out.md:692); method.tex:24 references it | keep 3.05 h and name it "fit conditions" in the text, or print the session wall time |  |
| setup.plan_push_lead_min | 31 minutes |  | 31.86 min | rounding: 31 appears only by truncation | freeze.json created_utc vs the first run manifest | print 32 minutes |  |
| method.margin_same_decisions_max | 0.158 |  | exact range (0.01593, 0.15765] | rounding: the range end is rounded up | res6 K (RESULTS_RUN3_PROVENANCE.md:480-490) | keep 0.158 as the rounded end, or print 0.157 |  |
| tierB:profiling-slowdown.json+heldout_cells (M4 only) | M4 never printed | heldout_mape.M4 6.329682970041023, loco_mdape.M4 2.1305147467454866 | 6.34100747187852, 2.1734345454331696 (frozen, made on the board) | platform: 1500 Adam steps of the MLP amplify BLAS rounding (board aarch64 numpy 1.26.1 vs laptop AMD64 numpy 2.5.1) | legacy dfb57f0 fit_select run on the laptop = new build bitwise (S9 scratch legacy_m4.py); fit code unchanged since freeze (8ca1039 before 13ac3da); selection stays M1, M4lin 4.4866 -> 4.5 still equal | (a) run `build --step slowdown` on the board venv and expect the frozen values, or (b) exclude M4 values from tier B as PLAN_v1_1 minor 12 already says |  |
