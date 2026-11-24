# Independent audit of `paper/paper.md` (2026-11-24)

Scope: manuscript at commit `acc80b4`. Numbers were recomputed from
`data/raw/*/results.jsonl`, `data/raw/bw_*.json`, `data/raw/split_overhead_*.json`,
`data/processed/predictions_committed.json` and the residual/evaluation files, with an
independent script (not `predict.py`). `RESULTS_SUMMARY.md` was used only to locate
numbers, never as proof. `paper.md`, `PREREGISTRATION.md` and `data/raw` were not edited.

Severity: **A** = must fix before submission (wrong or unsupported statement,
rule violation, unusable citation); **B** = should fix; **C** = minor.

---

## 1. Summary

- **Every headline number reproduces** from raw data: MAPE per model and method, H1
  margins (all and split-only), H2 half-point values, M3/M1 at the half point,
  session differences, CV median, P-state counts, calibration fit, bandwidths, `d`,
  `c_cpu`/`c_gpu`, the p8idle numbers and the mechanism (i) table. No wrong value
  was found in Tables 1–2 or the abstract.
- **Reproduction:** `python -m pytest -q` gives 39 passed. All reproduce commands
  run in a scratch copy produce byte-identical CSV, PNG, `final_analysis.json` and
  `RESULTS_SUMMARY.md`. The evaluation JSON files differ only in `created`,
  `repo_commit` and the absolute `predictions_file` path, and the PDF figures only
  in `CreationDate`.
- **Preregistration chronology holds.** The freeze (`1809b00`, 17 Nov 00:27:39)
  precedes the micro-benchmarks (00:27:58) and calibration (00:32:18). The
  predictions commit (`56e857a`, 18 Nov 00:08:33) precedes the first test run
  (00:08:43). The file's SHA-256 is unchanged since then (`b152518c…`). No script
  changed between the freeze and the predictions. After the freeze,
  `PREREGISTRATION.md` only gained lines (75 insertions, 0 deletions). Each raw
  `results.jsonl` was committed once and never modified.
- **Main problems:**
  - placeholders in Data and Code Availability, and no public repository;
  - the AI declaration has no verification statement;
  - a D1 verdict that rests on a threshold rule chosen after the data;
  - a Discussion sentence that contradicts the Results;
  - causal wording about the OEM power mode that the logged data do not carry;
  - several citations used for more than they say.

---

## 2. Findings ranked by severity

### A — must fix before submission

**A1. Placeholders: the repository link and the submitted commit.**
- Where: Data and Code Availability, "https://github.com/<USERNAME>/llm-roofline, commit [PLACEHOLDER: hash of the submitted version]".
- Evidence: `git remote -v` is empty, so no public repository exists yet. The handbook requires a public GitHub repository or a reviewer-accessible link.
- Fix:
  - create the public repository and push;
  - insert the real URL and the hash of the commit that matches the PDF;
  - open the link from a logged-out browser before uploading.

**A2. The AI declaration lacks the verification part the handbook requires.**
- Where: Declaration of Generative AI Use.
- Evidence: the handbook summary (`Research/Kaynak - Student Research Challenge - Handbook ve Brief Özeti.md`, Kurallar) requires tools, use **and verification**. Its model sentence ends "We independently verified sources, tested the code and checked all reported calculations and findings."
- The paper's declaration and `paper/AI_DECLARATION.md` both list tools and uses. They say only "I reviewed the manuscript and take responsibility". Nothing says what the author checked, even though the assistant found the sources, ran the sessions and wrote the analysis.
- The handbook title is "Declaration of Generative AI and AI-Assisted Technologies".
- Fix:
  - rename the section to that title;
  - add one or two sentences stating what Efe personally verified, for example: opened each cited source; re-ran `pytest` and the reproduce commands; checked Table 2 against `evaluation_final.json`.
  - Write only what is true; if something was not checked, say so.

**A3. The D1 verdict depends on a threshold rule chosen after the data.**
- Where: §3.6, "D1 slowed CPU-only token time by 1.83%, below the 5.10% threshold, so it does not support mechanism (ii)".
- Evidence: the preregistration (§6) says "a slowdown ... by more than the run-to-run spread (2 × CV) supports (ii)", without saying whose CV. The data are in `data/raw/20261120-044225_diagnostic/results.jsonl`:

  | Arm | Token time | CV of per-token time |
  |---|---|---|
  | control | 193.23 ms | 0.62 % |
  | GPU load | 196.77 ms | 2.55 % |

- `scripts/analysis.py` line 243 uses `2 * max(cv_c, cv_l)` = 5.10 %. That rule was first committed in `fb98d3f` (24 Nov), four days after the D1 runs (20 Nov).
- With the control's CV the threshold is 1.24 %, and the observed 1.83 % would **support** (ii). The verdict flips with an unregistered choice.
- Fix: report it openly and add a row to Table 3. For example: "D1: +1.83 %. The preregistration does not say whose CV sets the 2 × CV threshold. With the larger (load-arm) CV, 5.10 %, (ii) is not supported; with the control's CV, 1.24 %, it is. With one run per arm, D1 is inconclusive." Change "does not support" in §3.6 to "is inconclusive on" (ii).

**A4. §4.2 contradicts the Results.**
- Where: §4.2, "The largest errors came not from the CPU–GPU hand-off ... but from the bandwidth the driver makes available."
- Evidence: in the confirmatory data the largest errors come from the CPU side of the Q4_K_M models, as §4.1 itself says:
  - 14B ngl 0 to 28 sits at −4.7 to −6.4 %, all with the GPU in P0 except ngl 24.
  - Mechanism (i) explains ≤ 0.07 of the residual at the P0 configurations.
  - At the five P3 configurations it explains 0.27 to 0.62 (`residuals_final.csv`, `pstate_explained_frac`).
- The driver-bandwidth effect dominates only in the **exploratory** Turbo session.
- Fix: "In the confirmatory sessions the largest errors (about −5 %) came from the CPU side of the Q4_K_M models. In the exploratory session they came from the GPU's low-power states (P8/P5/P4), not from the hand-off (d = 22.9–23.2 µs per token)."

**A5. Causal claims about the OEM power mode rest on an observation that was not logged.**
- Where:
  - Abstract: "was absent because the laptop's power mode kept the idle GPU at full clocks".
  - §3.6: "because the GPU idled in P0".
  - §3.7: "the OEM performance mode sets the idle state: in 'Office', used for all confirmatory sessions ... in 'Turbo', used in the pilot".
  - §4.2: "depended on a vendor power mode".
  - Conclusion: "because the confirmatory GPU stayed in or near its full-clock state ... a vendor power mode decided that".
- Evidence:
  1. No run records the OEM mode. Nothing in `data/raw` holds the Office-vs-Turbo idle check (the Section 11 addition says only "checked today"). The pilot's mode is inferred from its 8501 MHz clock.
  2. The pre-run state cannot tell idle P0 from idle P8. `gpu_before` and the first eight `nvidia.csv` samples read P0 in all 55+55 test runs **and** in 17 of 18 p8idle runs, because the query wakes the GPU (Section 11, last note). The only discriminating datum is the P-state during generation: P0/P3 in the confirmatory sessions, P8/P5/P4 in p8idle.
  3. A second variable changed. The first p8idle note (`136c14b`, 12:37) says "the visible difference is that no external monitor is connected"; the OEM explanation was added 5 minutes later (`c54a870`).
  4. Turbo also changes CPU speed (+6.3 to +6.9 % CPU-only) and GPU clocks (8501 MHz). The two states differ in more than idle behaviour.
- The supported statement is: in the confirmatory sessions the GPU ran in P0/P3 during generation; in a later session in Turbo mode it ran in P8/P5/P4 at low ngl, and ngl 1 was 18.8–21.3 % slower than CPU-only.
- Fix: replace "because"/"sets"/"decided" with "coincided with". Add one sentence to §3.7: "The OEM mode was not logged per run; the Office/Turbo idle check was a manual observation, and the external monitor was also disconnected in that session."
- Abstract suggestion: "The pilot's slowdown at the first offloaded layer did not occur in the confirmatory sessions, where the GPU stayed in P0 during generation. An exploratory session in the vendor's Turbo mode, where the GPU dropped to low-power states, reproduced it (18.8 % to 21.3 % slower than CPU-only); clock scaling explained only part of it."

**A6. Over-length risk.**
- Evidence (whitespace tokens, equations and image links excluded):

  | Span | Words |
  |---|---|
  | Title to end of Conclusion, tables and captions included | 3021 |
  | Same span, tables excluded | 2747 |
  | Abstract | 178 |
  | Data availability | 84 |
  | AI declaration | 139 |
  | References | 554 |

- The handbook prefers ≤ 3,000 words including the abstract. With tables counted, the paper is just over.
- This is a soft limit ("tercihen"), so it may be B rather than A. Cutting about 60 words, for example the redundant "Table 3 Consequence" wording or §2.1's last sentence, removes the risk.
- Note: `acc80b4` says "main text under 3000 words"; that holds only if tables are not counted.

### B — should fix

**B1. M2 versus the 0.1 % expectation.**
- Where: §3.2, "M2 differed from M1 by at most 0.062%, 0.035% and 0.103% of token time; the preregistration expected under 0.1%."
- Evidence: 0.103 % (7B Q4_K_M, recomputed from `predictions_committed.json` over the 16 counted configurations) is **above** the 0.1 % expectation (prereg §2.3). The sentence reads as if the expectation held.
- Fix: "... 0.103 %; the preregistration expected under 0.1 %, met for two models and narrowly missed for 7B Q4_K_M."

**B2. H3 is restated more weakly than it was preregistered.**
- Where: §2.5, "M1 errors above 10% occur only in (a) ...".
- Evidence: prereg §3 says residuals above 10 % "are concentrated in four pre-named break regions". That is a prediction that such residuals exist and cluster there.
- The paper's "occur only in" makes H3 pass vacuously when no error exceeds 10 %. §3.4 and the Abstract are honest ("the predicted break regions did not appear"), but "H3 is not falsified" invites a reader to count H3 as passed.
- Fix:
  - quote the preregistered wording in §2.5;
  - in §3.4 write: "No M1 error exceeded 10 %, so the clause 'within ±10 % elsewhere' holds, but the predicted concentration of large errors in (a)–(d) did not occur. H3's substantive prediction is unsupported in the confirmatory data."
  - Optionally note that in the exploratory Turbo session errors above 10 % did occur at ngl 1–16, all inside regions (a) and (d).

**B3. Table 3 points to Section 11 for entries that are not there.**
- Where: Table 3 caption, "(details: PREREGISTRATION.md, section 11)".
- Evidence: the rows "CV quantity unspecified; two definitions used" and "First evaluation counted flagged runs" have no entry in Section 11. They are documented only in `data/processed/RESULTS_SUMMARY.md` (Limitations).
- The D1 threshold choice (A3) is listed nowhere.
- Fix: change the caption to "(details: PREREGISTRATION.md section 11 and data/processed/RESULTS_SUMMARY.md)" and add the D1 row.

**B4. The deviation notes contain timestamps that contradict the commit history.**
- Not in paper.md, but a marker comparing the two will see it.

  | Note | Stated time | Commit | Batch created | First run |
  |---|---|---|---|---|
  | `0ec079b` | "written on 2026-11-20 01:35" | 01:10:57 | 01:10:57 (`20261120-011057_pilot_state2_1120`) | 01:11:08 |
  | `c54a870` ("Addition ... still before the runs") | "12:45" | 12:42:40 | 12:42:40 | 12:43:03 |

- In both cases the commit precedes the first run, so "declared before running" (Table 3) is true by commit order. The stated clock times are wrong, and in the second case later than the batch start.
- Fix (Efe's decision; the preregistration is append-only): add a dated erratum line to Section 11 giving the correct commit times, or state in Table 3 "declared before running (commit precedes the first run by 11 s and 23 s)".

**B5. "Break point predicted correctly for both 7B models" overstates.**
- Where: §3.4.
- Evidence: `final_analysis.json` break_point.
  - 7B Q8_0: predicted 28, measured 29. It counts as correct only through the "borderline counts either way" rule (prereg §10), and the ngl 29 run is itself fallback-flagged.
  - 7B Q4_K_M: every configuration fits (largest estimate 4278 MiB of 7106), so the check is trivial.
- Fix: "For 7B Q8_0 the measured break point (ngl 29, a flagged run) differs from the predicted one (28) but lies in the borderline band, which the preregistered rule counts as correct. 7B Q4_K_M never approached the limit."

**B6. Figure 4 caption.**
- Where: Figure 4 caption, "In Turbo (squares), ngl 1 to 4 fall below 1.0".
- Evidence: 7B Q4_K_M ngl 4 is 1.049 (9.42 against 8.98 t/s, `20261124-124240_pilot_p8idle`). §3.7 correctly says it breaks even between 2 and 4.
- Fix: "ngl 1 and 2 (to 4 for the 7B Q8_0 and 14B models) fall below 1.0".

**B7. `figures/fig4_clocks.png` is cited as a file path.**
- Where: §3.6.
- Evidence: the figure is not included or numbered, so in the PDF the reference leads nowhere. The handbook asks for labelled figures and tables.
- Fix: drop the reference and describe the result in words, include it as a numbered figure, or say "repository figure fig4_clocks".

**B8. The models came from bartowski, not from Qwen's GGUF repositories.**
- Where: §2.2 and §2.4 say nothing about the model source. Data availability cites [21] (Qwen/Qwen2.5-7B-Instruct-GGUF) for the licence.
- Evidence: `models.json` gives `"repo": "bartowski/Qwen2.5-…-Instruct-GGUF"` for all six files. The files' quantisation (possibly importance-matrix Q4_K_M) is bartowski's, not Qwen's.
- Fix: in §2.4 add "GGUF files from the bartowski/Qwen2.5-*-Instruct-GGUF repositories on Hugging Face (SHA-256 in models.json)". Cite the base-model licence (Qwen2.5-7B-Instruct, Apache-2.0) instead of, or next to, the official GGUF card.

**B9. Citation wording that goes beyond the source.**
- Checked against the sources (see §5).
  - **[11]** "At batch size 1 the CPU and GPU parts run one after the other [11]". Gäßler's comments say a parallel CPU+GPU scheme "was slower than just running CPU and GPU sequentially", but say nothing about batch size 1.
    - Fix: "The CPU and GPU parts run one after the other; a maintainer found a parallel scheme slower [11]."
    - Also fix the title: "[FEATURE REQUEST] - Make MoE offloading offload real layers rather than groups of layers".
    - Note: in the same thread (28 Dec 2023) he wrote that "runtime decreases linearly with each offloaded layer". That is an informal statement of the additive model. Citing it in §1 strengthens honesty about novelty.
  - **[15]** It supports only "tied-embedding 0.5B to 3B" (Table 1 of the report), not "the VRAM copy of the embedding that llama.cpp keeps".
    - Fix: put [15] after "tied-embedding" and support the VRAM copy with the verbose logs (`docs/DESIGN_NOTES.md`, `env/README.md`).
  - **[7]** "which builds on llama.cpp" is not in the source. Its Sec. IV says larger models improve "roughly linearly".
    - Fix: "...throughput in Ollama does not scale linearly with the share of layers on the GPU, especially for smaller models, but proposed no performance model [7]." Name llama.cpp as Ollama's base without [7], or cite Ollama.
    - Add the published version: Proc. MAIN 2026, doi:10.1109/MAIN71116.2026.11622343.
  - **[8]** PowerInfer uses one profiled synchronisation cost, uniform across layers and charged once per layer.
    - Fix: "adds a single profiled CPU–GPU synchronisation cost per layer".
  - **[19]** Hoefler & Belli say to use the arithmetic mean only for costs and the harmonic mean for rates. They do not prescribe computing errors on time.
    - Fix: "Errors are on time per token, the cost metric, rather than on rate (cf. [19])".

**B10. The weight-format conclusion is stronger than one comparison allows.**
- Where: §4.1, "so the shortfall depends on the weight format".
- Evidence: there is one Q8_0 model against two Q4_K_M models. The calibration residuals at ngl 0 also grow with model size (0.5B +3.4/+0.2 %, 1.5B +1.1/−2.8 %, 3B −2.2/−3.8 %, 7B −2.1/−5.6 %; `predictions_committed.json` calibration_fit).
- Fix: "7B Q8_0, the same network in another format, does not show this (−0.82 % at ngl 0), which points to the weight format."

**B11. The 7B Q4_K_M half point ran in P3.**
- Where: §3.3 / Table 2.
- Evidence: ngl 12, 14 and 15 of 7B Q4_K_M ran at a 7001 MHz median memory clock (`residuals_final.csv`). That includes the H2 half point, ngl 15, and 14B ngl 24, the largest error (−6.41 %).
- This does not change H2 (−50.0 %), but the reader should know. Add half a sentence in §3.6.

### C — minor

- **C1.** §3.6 "P0 in 90 of the 100 runs used". The 100 runs include the 8 flagged runs that are not used for H1–H3; the counted runs are 92 (82 P0, 10 P3). Write "of the 100 completed runs".
- **C2.** Table 1 is captioned "independent inputs" but includes the fitted c_cpu and c_gpu. Write "Platform, independent inputs and fitted costs".
- **C3.** §2.4 "7.0 GiB of weights" and "4.1 GiB". These are bytes read per token, without the input embedding. The files are 8.10 and 4.68 GB. Write "7.0 GiB read per token".
- **C4.** §2.1 says `-ngl 1` "offloads only the output matrix, the largest single tensor". In Q8_0 7B, `token_embd` is the same size (152064 × 3584, q8_0), and the output unit also holds the final norm. Write "one of the two largest tensors" or drop the clause.
- **C5.** §2.6 / Eq. (3): for the Turbo session, the reference clocks (8001 MHz, 244.5 GB/s, f_sm 2520 MHz) come from the Office-mode test sessions. Prereg §4 says "f_mem,peak is the median memory clock of the full-offload P0 runs being evaluated", which was 8501 MHz in Turbo (`a972d9c`: 260.2 GB/s). The effect is small and in the direction of a larger Δt_i, so it does not change "under-predicts in P4", but it should be stated in §3.7.
- **C6.** §3.2 "execution is sequential, as M1 assumes". The model comparison is consistent with sequential execution but does not prove it. Write "consistent with sequential execution".
- **C7.** Table 3, "CPU-only 15.37 and 7.22 t/s vs 18.57 and 8.58": name the models (3B and 7B Q4_K_M).
- **C8.** Reference format, IEEE (allowed by the handbook):
  - [10] the original title has the typo "perfomance"; keep it with [sic].
  - [21], [22], [10], [11] use "(accessed …)" where IEEE uses "Accessed: Nov. 9, 2026."
  - [5] "G. Gerganov et al." is fine.
- **C9.** Committed `evaluation_*.json` and `predictions_committed.json` contain absolute paths with the Windows user name (`C:/Users/ankal/...`), and `evaluation_final.json` records `repo_commit: 136c14b-dirty`. This is harmless, but a public repository will show it.
- **C10.** `refs.bib` holds six entries that the paper does not cite (hennessy2019ca, llamabench_readme, hf_mixtral_disc9, intel_mlc, nvidia_kb5490, acm_badging). Two are marked PARTIAL. Remove them or leave the file out of the submission.
- **C11.** Figure 1 does not explain why M3 rises above the full-offload speed mid-sweep (max of the two device times drops below the GPU-only time plus overhead). Add half a sentence, and explain the grey band ("labelled exceeds at load") in the caption.

---

## 3. Number trace (all recomputed unless marked)

| Paper location | Value in paper | Recomputed | Source |
|---|---|---|---|
| Abstract, Table 2 | M1 MAPE 0.81 / 5.16 / 4.14 % | 0.81 / 5.16 / 4.14 | raw test jsonl + predictions_committed |
| Abstract, Table 2 | LIN 31.58 / 36.62 / 30.59 % | 31.58 / 36.62 / 30.59 | same |
| Table 2 | M2 0.78 / 5.14 / 4.10; M3 18.97 / 19.42 / 20.80 | same | same |
| Table 2 | margins 30.77 / 31.46 / 26.45 pp | same | same |
| Table 2 | n = 15 / 15 / 16 | 15 / 15 / 16 (16−1 flagged; 23−5 OOM−3 flagged; 16) | same |
| §3.2 | split-only margins 32.97 / 33.70 / 30.23 | same | same |
| §3.2 | M2−M1 max 0.062 / 0.035 / 0.103 % | same | predictions_committed |
| §3.2 | half point M3 16.5 / 20.0 / 21.3 %, M1 1.06 / 5.35 / 5.94 % | −16.54 / −19.97 / −21.30; −1.06 / −5.35 / −5.94 | same |
| Abstract, Table 2 | H2 9.36 vs 18.56 (49.6 %), 7.79 vs 15.84 (50.8 %), 15.47 vs 30.96 (50.0 %) | same | same |
| §3.3 | measured-endpoint shortfall 49.9 % / 49.4 % | 49.9 (endpoint flagged) / 49.4 | same |
| §3.2 | 55 configs, 5 OOM, 4 flagged, 46 left | same | same |
| §3.2 | H1 per session; with flagged 14B 4.91 % | day1 1.45/5.74/4.51 vs 32.02/37.01/30.84; day2 0.41/4.57/3.76 vs 31.18/36.22/30.34; incl. flagged 0.81/4.91/4.14 | evaluation_final_day1/day2/inclflagged (regenerated identically) |
| §3.1 | calibration MAPE 2.17 %, max 5.61 %, LOMO 2.95 % | 2.166, 5.61 (7B ngl 0 day2), 2.952 | predictions_committed parameter_sets.fixed |
| §3.1 | free-fit ratios 1.005 / 0.953 | 245.83/244.54 = 1.005; 37.88/39.73 = 0.953 | same |
| Table 1 | BW_gpu 244.5 GB/s, CV 0.01 % | median 244.537, CV 0.012 % | data/raw/bw_gpu_20261117-*.json |
| Table 1 | BW_cpu 39.7 GB/s, CV 3.37 %, range 39.0–43.6 | 39.734, 3.37 % (sample SD), 39.05–43.60 | data/raw/bw_cpu_6cpu_*.json |
| Table 1, §4.2 | d 23.2 µs (3584), 22.9 µs (5120) | 23.19, 22.92 | split_overhead_20261117-003217.json |
| Table 1 | c_cpu 82.7 µs, c_gpu 52.5 µs | 82.72, 52.53 | predictions_committed |
| Table 1 | driver 617.14, CUDA 12.4, DDR4-3200 2×16 GB | matches | env/nvidia-smi.txt, env/llamacpp_zip_sha256.txt, env/memory.txt (not recomputed) |
| §1 | 7106 MiB free | 7106 | load logs (vram_free_at_load_mib) |
| §2.4 | 7.0 / 8.0 / 4.1 GiB | 6.998 / 7.957 / 4.070 GiB (bytes read per token) | predictions_committed B_cpu at ngl 0 |
| §2.5, prereg | pilot −24 % / −19 %, P8 405 / P4 6001, 14B 5.56 t/s | taken from PREREGISTRATION.md (pilot data not recomputed) | — |
| §3.4 | max error (a) 5.32, (d) 6.41, regular 5.34 | same | residuals_final break_point column |
| §3.4 | final step 17.9 % vs 16.4 % | 17.94 vs 16.36 | same |
| §3.4 | break point 41 / 44 / first OOM 45; 350–500 MiB | 41 / 44 / 45; 7455−7106 = 349, 7623−7106 = 517 | final_analysis break_point |
| §3.5 | session median abs diff 1.49 / 1.35 / 0.98, max 3.43, day2 ≈ 1 % faster | 1.49 / 1.35 / 0.98, 3.43, mean −1.22 / −1.15 / −0.78 | raw |
| §3.5 | median run CV 0.61 % | 0.606 (100 runs) | raw |
| §3.5 | replica 48 / 50 within 2 %, default-profile 15 / 16 | 48/50 (7B Q4 ngl 26 +5.34, ngl 8 +2.31); 15/16 (7B Q4 ngl 15 −2.71) | raw state2 and maxperf |
| §3.6 | P0 90 / 100, P3 10 | 90 / 10 (of 100 completed; 82 / 10 of the 92 counted) | monitor_gen.pstate_mode |
| §3.6 | P3: 27–62 % explained, supported at 1 | 0.27–0.62, one ≥ 0.5 | residuals_final |
| §3.6 | 5.18 → 5.54 t/s, −12.45 vs −12.24 ms | same | raw |
| §3.6 | D1 1.83 % vs 5.10 % | 1.83; 5.10 = 2 × max CV (see A3) | diagnostic jsonl |
| §3.7 | 18 runs, 6 with CV > 3 % | 18; 6 (per-token-time CV) | p8idle jsonl |
| §3.7 | CPU-only +6.3 to +6.9 % | +6.3 / +6.9 / +6.4 | same |
| §3.7 | ngl 1: 4.33 vs 5.51 (21.3 %), 3.74 vs 4.62 (19.1 %), 7.29 vs 8.98 (18.8 %) | same | same |
| §3.7 | test sessions ngl 1 faster by 6.9 / 6.6 / 9.8 % | same | raw test |
| §3.7 | P8/P5 low ngl, P4 from ngl 8 (4 for 7B Q4_K_M); break-even 4–8 (2–4) | same | same |
| §3.7 | M1 5.8–25.1 % too fast; M1 + Δt_i −8.1 to +1.7 %; explained 55–104 %; P4 20–49 %, 2.8–10.7 vs 13.3–40.2 ms | all reproduced with Eq. (3) | same |
| §4.1 | within 6.41 %; too fast at 14/15, 15/15, 16/16 | same | raw |
| §4.1 | free-BW MAPE 1.94 / 1.71 %; 7B Q8_0 ngl 0 −0.82 % | same | raw |
| §4.3 | split-only 7B Q4_K_M 4.32 % | 4.32 | raw |
| §2.5 / Data availability | freeze 1809b00, 17 Nov; predictions 56e857a | git log: 17 Nov 00:27:39; 18 Nov 00:08:33 | git |
| Table 3 | 8001 vs 8501 MHz; 15.37 / 7.22 vs 18.57 / 8.58; 17 of 18 P0 | same | prereg §11; pilot_check1120(bg) jsonl; p8idle gpu_before |

---

## 4. Preregistration consistency (Section 11 checked entry by entry)

| Section 11 entry | Committed | Relevant runs | In paper? | Verdict |
|---|---|---|---|---|
| Freeze date 17 not 12 Nov | `1809b00` 17 Nov 00:27:39 | first confirmatory run 00:32:20 | Table 3 row 1 | OK |
| GPU clock state 8001 vs 8501 | `1809b00` | — | Table 3 row 2 | OK |
| CPU state 19–20 Nov / state2 replica ("written 01:35") | `0ec079b` 01:10:57 | state2 batch created 01:10:57, first run 01:11:08 | §3.5, Table 3 row 3 | Order OK; stated time 01:35 is wrong (B4) |
| Cause found: foreground launch | `f59f27f` 02:43:02 | test_day2 created 02:43:08, first run 02:43:17 | Table 3 row 3 | OK |
| Repeated runs, latest replaces median | `3a45007` 20 Nov | after both test sessions | Table 3 row 4 | OK; the rule change came after data, toward the preregistered intent |
| Maxperf batch is not maxperf | `3a45007` | batch 04:09 (after-the-fact note, not claimed before) | §3.6, Table 3 | OK |
| D2 skipped | `3a45007` | — | §3.6, Table 3 | OK |
| p8idle declared before runs | `136c14b` 12:37:00 | batch created 12:42:40, first run 12:43:03 | §3.7 "declared beforehand", Table 3 | OK |
| p8idle Turbo addition ("12:45, still before the runs") | `c54a870` 12:42:40 | same second as batch creation | not mentioned | Order OK; stated time wrong (B4) |
| p8idle note after runs (criterion failed) | `1422934` 13:26:37 | after runs | Table 3 last row | OK |
| *(not in §11)* CV definition | — | — | Table 3 row 5 | Caption misdirects (B3) |
| *(not in §11)* first evaluation counted flagged runs | `evaluation_20261120-045234.json` | — | Table 3 row 6 | Caption misdirects (B3) |
| *(not anywhere)* D1 threshold = 2 × max CV | `fb98d3f` 24 Nov | D1 run 20 Nov | no | **Undisclosed (A3)** |

Other preregistration checks:

- The paper's model forms (Eqs. 1–3), the 5 pp, 25 %, 10 %, 256 MiB, s ≤ 0.25, 50 % and 3 % thresholds, the half-point ngl 15 and 25, the exclusion rules, the fixed-bandwidth primary fit and the per-layer overhead all match prereg §§2–10.
- H1: the preregistration says "MAPE over configurations that fit in GPU memory", and §8.3 says "configurations that ran (not OOM)". The paper uses ran minus flagged. Borderline configurations (7B Q8_0 ngl 28, 14B ngl 41) are counted. Consistent with §8.3 and §9.
- "Region (d) and both mechanisms were added after the pilot, before any confirmatory run": `2d5a898` and `d06d173` on 9 Nov, before the freeze. OK.
- Evaluation code changes after `56e857a` (`git diff 56e857a HEAD -- scripts/predict.py`) are only the latest-run rule, the flagged exclusion, CV bookkeeping and `--tag`/`--include-flagged`. All are disclosed. No script changed between the freeze and the predictions commit.

---

## 5. Citations

All 22 references exist, and no DOI, volume or page number is wrong. Sources were read on 2026-11-24 from publisher PDFs, arXiv, Crossref, the GitHub API and the Hugging Face API.

| Ref | Status | Supporting passage / problem |
|---|---|---|
| [1] Pope 2023 | Verified | "At small batch sizes and sequence lengths, the time to load weights dominates" (Sec. 2) |
| [2] Yuan 2024 | Verified | "in the decode stage, all computations are memory-bound" (Sec. 2.2) |
| [3] Williams 2009 | Verified | "Attainable GFlops/sec = Min(Peak Floating Point Performance, Peak Memory Bandwidth x Operational Intensity)" |
| [4] Wulf 1995 | Verified metadata; partial | Their argument is latency/access time, not bandwidth. "A direct case" is loose; optionally "a bandwidth form of the memory wall". Official copy blocked (403), so an unofficial copy was read. |
| [5] llama.cpp b12224 | Verified | Release exists; commit 806b3c2…; 2026-11-09 |
| [6] Amdahl 1967 | Verified | "would then place an upper limit on throughput" (by analogy) |
| [7] Yildiz 2026 | Partial, metadata incomplete | Non-linearity confirmed (Sec. VI). "Builds on llama.cpp" is not in the source. Large models are near-linear. Published at MAIN 2026 (B9). |
| [8] PowerInfer | Partial | Bytes/bandwidth confirmed (Sec. 6.3.1). The sync cost is a single uniform profiled value (B9). No accuracy report, so "neither reports" holds. |
| [9] FlexGen | Verified | "Tpre = max(ctogp, gtocp, dtocp, ctodp, compp)" (Sec. 4.3); no predicted-vs-measured comparison found |
| [10] issue #25700 | Verified; title typo | Quotes the source comment "always keep it on the CPU". The original title spells "perfomance". |
| [11] issue #4667 | Partial; title incomplete | Sequential execution supported; "batch size 1" not (B9) |
| [12], [13] McCalpin | Verified | Format matches what the author requests at cs.virginia.edu/stream/ref.html |
| [14] GGUF docs | Verified | `gguf_tensor_info_t` with name, dims, type, offset; commit cd6d2b7 dated 2026-11-08 |
| [15] Qwen2.5 report | Partial | Table 1 gives tied embedding for 0.5B, 1.5B and 3B only; nothing about llama.cpp (B9) |
| [16] NVIDIA 546.01 | Verified | "Stable Diffusion significant performance reduction after driver update [4166994]", with a workaround link to KB 5490 (Sec. 3.1.2) |
| [17] Nosek 2018 | Verified | — |
| [18] Ernst 2023 | Verified | — |
| [19] Hoefler 2015 | Partial | Rule 3 concerns averaging (costs vs rates), not error computation (B9) |
| [20] ATSInfer | Verified | Fig. 4 caption: TPOT varies with "interference from background tasks and later degradation caused by a thermal wall" |
| [21] Qwen GGUF card | Verified, but not the source used | Apache-2.0; the files used are bartowski's (B8) |
| [22] Qwen Research License | Verified | "Release Date: September 19, 2024"; the 3B GGUF repo uses the same licence |

No reference needs removal; [7], [8], [11], [15] and [19] need rewording.

---

## 6. Course rules

Sources: README and `Research/Kaynak - Student Research Challenge - Handbook ve Brief Özeti.md`. These are vault summaries; the original handbook PDF was not reopened.

| Requirement | Status |
|---|---|
| Title, author, student ID | Present (ID 81051 not verified) |
| Abstract | Present, 178 words |
| Research question | Present (§1, bold) |
| Method (data, devices, software, procedure, comparison, controls) | Present |
| Results with labelled figures/tables, units, baseline, uncertainty | Present. Uncertainty is limited to IQR bars, CV and session spread; there are no intervals on MAPE (acceptable). `fig4_clocks.png` is referenced by path only (B7). |
| Discussion and limitations | Present |
| Conclusion | Present |
| References, one consistent style | IEEE (allowed); minor format issues (C8) |
| Distinguishing peer-reviewed, preprint and web sources | Partly. §2.1 flags llama.cpp sources as not peer-reviewed; arXiv entries are marked. |
| Data and Code Availability with repository link | **Placeholders (A1)** |
| AI declaration (tools, use, verification) | **Verification missing (A2)** |
| ≤ 3,000 words incl. abstract (preferred) | About 3,021 with tables, 2,747 without (A6) |
| No causal claims beyond the design | OEM-mode wording (A5), §4.1 format claim (B10) |

Remaining placeholders: `<USERNAME>` and `[PLACEHOLDER: hash of the submitted version]`. No others were found.

---

## 7. Readability (a computer-architecture reader new to llama.cpp)

Undefined or late-defined terms:

- GGUF (§2.3);
- KV cache (§2.3);
- "tied-embedding" (§2.3);
- LIN (Table 2 header);
- STREAM;
- "hand-off" (only implicit);
- P-state numbering (that a higher P number means lower power is never said);
- "flagged" (defined only by mechanism in §2.4);
- "maxperf" (§3.6);
- "Office"/"Turbo" (quoted vendor names);
- Q4_K_M and Q8_0 (block-quantisation formats; one clause would help);
- "duty cycle", which means the GPU's share of memory time here, not a utilisation fraction.

Sentences that needed a second reading:

- §2.3 "including the VRAM copy of the embedding that llama.cpp keeps for the tied-embedding 0.5B to 3B models".
- §3.2 "H1 holds for all three models, also on split configurations alone (...), on each session alone, and with flagged runs counted."
- §3.6 "At the five P3 configurations Δt_i explained 27% to 62% (supported at one) of residuals under 7% of token time, a weak test."
- §3.7 "explained 55% to 104% of the excess time (measured time minus what the session's ngl 0 and the P0 test ratio imply)". A worked example for one configuration would help.
- Table 3, "Experimenter error: its P8-before-loading criterion failed". "Its" refers back to the previous row.

Figures against text:

- Fig. 1: matches the caption. The grey band is not explained in the caption, and M3 overshooting full-offload speed is not explained (C11).
- Fig. 2: matches. All points are inside ±10 %.
- Fig. 3: "nearly all within ±2 %". Panel (a) has 5 of 46 points outside ±2 % (down to −3.43); panel (b) has 3 of 66.
- Fig. 4 (`fig5_p8idle.png`): caption error (B6). The blue M1 line is mostly hidden under the dashed test-session line, so the caption's "M1 rise[s] from the start" is hard to see.

---

## 8. Reproduction log

- `python -m pytest -q` (Python 3.10.11) gave **39 passed**, 1 deprecation warning. Run in a `git archive HEAD` copy; the code is identical to the repository.
- The eight reproduce commands from `RESULTS_SUMMARY.md` ran in that copy with exit code 0.
- Compared with the committed files:
  - all `residuals_*.csv`, `final_analysis.json`, `RESULTS_SUMMARY.md` and all five PNGs are byte-identical;
  - `evaluation_*.json` differ only in `created`, `repo_commit` and `predictions_file` (an absolute path);
  - the PDFs differ only in `CreationDate`.

---

## 9. Not checked

- The student ID, the university and course names, and the original handbook, brief and writing-guide files. I used the vault summaries.
- Whether the OEM mode was really "Office" in every confirmatory session and "Turbo" in the pilot (not logged), and the "about 11 s" idle-drop figure.
- That calibration and test batches were launched as background jobs (asserted in Section 11, not recorded).
- Pilot numbers (−24 %, −19 %, 5.56 t/s, P8/P4 clocks); taken from the preregistration, not recomputed.
- The GGUF byte tables against the model files (the model files are not in the repository).
- NVIDIA KB 5490 and the official copy of Wulf & McKee (HTTP 403).
- Whether "Claude Fable 5.1" is the correct product name for the AI declaration.
- How the Markdown renders to the final PDF (equations, table widths, figure placement).
