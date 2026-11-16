# tools/legacy: one-time fixture generators that run the OLD code

Written by the coordinator in S0.6 (PLAN_v1 sec. 7.1). The tools are not packaged and are excluded from
vulture and coverage. They run the old exp2 code from git-archive extracts, never from the monorepo tree.

## Extracts (D:\earlyexit\coexit_legacy\<short sha>\exp2, made with `git archive --format=tar <sha> exp2`)

| Short | Full commit | Used for |
|---|---|---|
| 7cd1616 | 7cd16169b1fbdae68dc958746f987c903179c216 | runtime of the LP and deadline runs; c1, c5 fixtures |
| eb0447f | eb0447fc90135b2771f11a57419348339dd561bf | runtime of run3/run3x; c1x |
| a6fccb3 | a6fccb3d2d3e782deb382d48b07d66ab0a8d8773 | runtime of run3_nogate; c1x |
| 131f1f1 | 131f1f1a197aaba9d2e358f7f72b2da1cd5a57c6 | profiling build; plan_run1 verdict |
| dfb57f0 | dfb57f044f4786c1e865e93d7e834fba0f40c5eb | HEAD of the monorepo: simulator, analysis and figure functions |

Caution: the laptop has core.autocrlf=true, so text files inside the extracts are CRLF. Read data only
from FR (EarlyExitMonoRepo/exp2/frozen/run2) and BK (jetson_backup_20261020), never from an extract.
Running old code with `python -I` writes .pyc into the extract unless sys.dont_write_bytecode is set.

## Tools, commands, wall time (laptop, Python 3.13.13)

| Tool | Command (from CX) | Wall time | Result |
|---|---|---|---|
| fx_runtime.py | `"$PY" -B tools/legacy/fx_runtime.py` | 10.8 s and 19.2 s (two runs, identical bytes) | c1x: eb0447f and a6fccb3 equal 7cd1616 on 2000/2000 views per method; plan_run1 at 131f1f1 rebuilds FR plans/plan_run1_3fam.json exactly (215 conditions, same sha256) |
| fx_sim.py | `"$PY" tools/legacy/fx_sim.py` | 6.8 s and 7.5 s (identical bytes) | d1 subset (1 rep x 7 cells x 5 methods x scale 1.0) vs BK v2 reps.csv: 125/125 rows equal, 0 fields differ |
| fx_golden.py | `"$PY" -I tools/legacy/fx_golden.py` | 5.6 to 9.6 s (three runs, identical SHA256SUMS) | old quality_sens.table equals theta_sensitivity.csv byte for byte; summary_table of ANLP_nowarm equals AN3 on the 6 methods of fig_run3_main |

## Fixtures (sha256 of the file bytes and of the uncompressed bytes)

| File | Bytes | Lines | sha256 (file) | sha256 (uncompressed) |
|---|---|---|---|---|
| tests/fixtures/legacy/decisions_all_early.jsonl.gz | 144352 | 2000 | 2113c9d72f1c0d6081ceae7fc3524ab3dff495a2474c3076a51f3424838a19e4 | 03d8af20f4545d1da7904ec170b249b540554b7137fca828c8185f789c78522d |
| tests/fixtures/legacy/decisions_all_final.jsonl.gz | 143896 | 2000 | 18b2ea3950770f9dc550b80e0c008a36cfcfb2d7f23c2a9e1a59a15795163553 | a3f2b71590edc0427f04b3201ad0b442f22a8e0b04800e627e3f5881b07f93c9 |
| tests/fixtures/legacy/decisions_coexit.jsonl.gz | 146528 | 2000 | 653733a17895e43996e96be74d123d551e5055805c341a5c6384f3715045124a | 8f4197ad29066c78abd184dcb2a425d1966959bd8850e686a5593810ef3da474 |
| tests/fixtures/legacy/decisions_coexit_lp.jsonl.gz | 149290 | 2000 | 1e5ffa7d0502c95c23babba9bdcebcac9c16f7943d30252e361f5db512fb6985 | ac69b0ffd039273faa0b78e961dc3dbcfad2efc87c8c051a349ecfb63f6136b2 |
| tests/fixtures/legacy/decisions_coexit_nogate.jsonl.gz | 141553 | 2000 | bd98824c5d1eb00c4da8c3bd7d142c88604ad7853767d7eeca7ac11efe722350 | 98b937c4e66f200d54f52dd9f73b078a7a5e074d122a1654d7b2e6e309dac4da |
| tests/fixtures/legacy/decisions_edgeserving.jsonl.gz | 140891 | 2000 | 3a1c55c398d291a412cee1096522e093a0738c26017580ace4669239d32d604e | 3424ada80e9bab65df33b2b7661025b46c8f649d34d6214fcb4aa52fadd06136 |
| tests/fixtures/legacy/decisions_edgeserving_lp.jsonl.gz | 146942 | 2000 | 4612d613fb847273541b999a8624edc4f348ac40084496ecd3603f71afa24351 | 51be21647d5c331d252b9518af364b557acc4f30c69e415bb4952e6023ed43ed |
| tests/fixtures/legacy/decisions_greedy.jsonl.gz | 145996 | 2000 | d73ce72226200f03c684c3f71ca6b2c00d0282dc333301b86aa63d935d4bc9af | d9d6ed18dc2a50a5b99f4167385db80c234a9a1821b6ff9b8a07fa1f3e5ce2f4 |
| tests/fixtures/legacy/figdata/fig_capacity.json | 3250 | 76 | 34fc710d049d708c1fbf1f324498663b3467ac6bc7ea925afcf0b48038685750 | 34fc710d049d708c1fbf1f324498663b3467ac6bc7ea925afcf0b48038685750 |
| tests/fixtures/legacy/figdata/fig_lp_case.json | 2904 | 49 | 5c8de9cb26da147f561fa534145a1aed51d104d6cd8f7efa502bddb8239f4928 | 5c8de9cb26da147f561fa534145a1aed51d104d6cd8f7efa502bddb8239f4928 |
| tests/fixtures/legacy/figdata/fig_run3_main.json | 7043 | 65 | 87bd6a3076d1b96c5bcf64e05492b73f8dad73036a880fc8f22428c55acc971a | 87bd6a3076d1b96c5bcf64e05492b73f8dad73036a880fc8f22428c55acc971a |
| tests/fixtures/legacy/figdata/fig_run3_theta.json | 27272 | 230 | 06701c3cd1ac1e1e7cbdda4fa807a4ae0db5ca8f236ee7c7ece442d2ef015d3b | 06701c3cd1ac1e1e7cbdda4fa807a4ae0db5ca8f236ee7c7ece442d2ef015d3b |
| tests/fixtures/legacy/figdata/fig_slowdown_fit.json | 96954 | 785 | e52c089646ac3b95d34391cf4a441368777fb8d92f55ff1e10eeeeaf81a4e1ae | e52c089646ac3b95d34391cf4a441368777fb8d92f55ff1e10eeeeaf81a4e1ae |
| tests/fixtures/legacy/figdata/fig_slowdown_sets.json | 2930 | 66 | 7d7ca732c3c7fbe7f8b11a610dc6e6349b338ebde88a7988cdcb7ce9a0db2d4f | 7d7ca732c3c7fbe7f8b11a610dc6e6349b338ebde88a7988cdcb7ce9a0db2d4f |
| tests/fixtures/legacy/figdata/fig_tradeoff.json | 5615 | 56 | 0df44018ac17dc9a296596fddaadae4fddce8dd9213898f34b83e443b62c322e | 0df44018ac17dc9a296596fddaadae4fddce8dd9213898f34b83e443b62c322e |
| tests/fixtures/legacy/sequences_all_early.jsonl.gz | 66387 | 35 | 78a90b1cdf9dcc3af6659d3ee50d4630967efc1f44d2d8d54dd0101de3aacd3e | 105eeff563e9d383c316fc6875895d4b09587b04fe286fa3e966d1abde3331f0 |
| tests/fixtures/legacy/sequences_all_final.jsonl.gz | 66664 | 35 | 999a75a8e5ff75ab940f3209e97ad76eeb7d31b015395a0e80e489a8ebfb8030 | d8b6196d15530aa30aada8da4ab683c971c9876a42258aa6d8894cdf2a61b164 |
| tests/fixtures/legacy/sequences_coexit.jsonl.gz | 66719 | 35 | f1f1337ea32eecc4726391b34b09f567e8b2adf2216bd68c74dec24d94871fcb | bae39fb5b29da9869353dad39f1f284663c0c76cbc30261e6f2628f771a0e7f5 |
| tests/fixtures/legacy/sequences_coexit_lp.jsonl.gz | 83300 | 35 | 69a2eda0a6d027f85b5996ae9b091ce7d8be5432677f2671bd24d149f5b9cba3 | ecff677ae2e9740f754f56cd73fa3a6b537478f845443f4f04c9f07cda335593 |
| tests/fixtures/legacy/sequences_coexit_nogate.jsonl.gz | 67241 | 35 | c059023b61447f351249f5b6d6447b695a023c8a49ebef35d3f059b86771cb2a | ca62c70d71687ddf1d15973dd56bd3be912684440ec6c617e9ed7b436ea61ffd |
| tests/fixtures/legacy/sequences_edgeserving.jsonl.gz | 62173 | 35 | eab95c7f2c2f8840aec57ba768be8ed860835f601716115686a2d82239ca5c6d | de9b985ba6b019efbf32a1ceadb09878d0f103073e13df7599faacf67a525307 |
| tests/fixtures/legacy/sequences_edgeserving_lp.jsonl.gz | 83462 | 35 | 4ac36e9d6251c6d246e41e37e964e88ba2c54777e642b476e0e745f6a98a6b04 | 52e19f067c1aa8ac236f265ba72a55816b9b90ce41163d85bcd8f3d943822a7f |
| tests/fixtures/legacy/sequences_greedy.jsonl.gz | 67160 | 35 | a4bc1ab7d91c433748b443916a484e03d2a465391b10a6f6092506e91272ddf8 | 0d914280d2dcc9eca455bc0879089986331b5ae4d9debff19ba16ff99b8f6bdb |
| tests/fixtures/legacy/serving_disp.jsonl.gz | 1126991 | 312 | 838af3570ee2fb093ab473b6b1dada5c364b9d3157692428b03d894b5f4c99ee | eb8cea1e045d8d68a02215b1d2f934b70119c69b30198597d0dede159024f6c1 |
| tests/fixtures/legacy/serving_srv.jsonl.gz | 7607 | 49 | 76e40d0c9e084f39fe0449a1909a3e5e9ec1353f493647f367647eecc7639612 | c64de1d0b63d0cab441fbd852aa341b7e6df5722e72622890eb5f03838687e58 |
| tests/fixtures/legacy/sim_cells_off.jsonl.gz | 13982 | 330 | 0086165beed38abaa85008abb8c5f16e1e70ffc56f23e2c55856bcdbe156bd7a | 3b8e288a98c3acdd494d400ecd3992c2eb83c181d5b747d181599005d997270f |
| tests/fixtures/legacy/sim_cells_on.jsonl.gz | 14169 | 330 | 2259ddf74605237b412b993769c38991655c845ffc37f678c9648bd0d6fde6f5 | ee7d13d123738516e33adc91b7998e75c0091780149ed36a6b0031438d628296 |
| tests/fixtures/legacy/sim_m1_off.jsonl.gz | 13795 | 330 | 862ddd154be3684c61a63793b0b1b114cedf3491bd0a45eeed6620e15f2f8dc6 | 7596009f15b625386dae5698521d103ddc03b15595b39d62c9674a3a405c6952 |
| tests/fixtures/legacy/sim_m1_on.jsonl.gz | 14083 | 330 | e5f1d43a0fd465c5553316696763be819ac658c8aebbb50a513d26b1a57e9181 | df224d3d314bcf07794e7edc38d12cf5279a8a6ae160952c9bbb2bb63dd5348d |

Golden copies under tests/golden/legacy/ have their own SHA256SUMS (written by fx_golden.py).
