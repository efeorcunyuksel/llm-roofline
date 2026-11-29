# Does a two-bandwidth memory model predict llama.cpp speed under partial GPU offload?

**Efe Orçun Yüksel**, student ID 81051
Vistula University, Architecture of Computers, Student Research Challenge, November 2026

## Abstract

When a large language model (LLM) does not fit in an 8 GB laptop GPU, llama.cpp can split its layers between GPU memory and system RAM; intuition says speed then grows linearly with the GPU's share. I test an additive alternative: time per token is the bytes read from each memory over its bandwidth, plus a per-layer cost, calibrated only on single-device configurations, with predictions committed before testing. On one laptop and three Qwen2.5 models, its mean absolute percentage error was 0.81%, 5.16% and 4.14%, against 31.58%, 36.62% and 30.59% for the linear baseline; at half offload, measured speed was 49.6% to 50.8% below the baseline. No error exceeded 10%, so the predicted break regions did not appear; the GPU stayed at or near full power during generation. In an exploratory session in the vendor's "Turbo" mode, where the GPU dropped to low-power states, offloading one layer made generation 18.8% to 21.3% slower than CPU-only; clock scaling explained only part of this.

**Keywords:** LLM inference; memory bandwidth; partial GPU offload; llama.cpp; performance model; preregistration

## 1 Introduction

At batch size 1, an LLM generates each token by multiplying one activation vector with every weight matrix, so each weight is read once per token and memory traffic dominates the time [1], [2]. In roofline terms, bandwidth, not peak compute, sets the speed [3]: a bandwidth form of the memory wall [4].

The 8 GB GPU used here (7106 MiB free) cannot hold a 14-billion-parameter model at 4-bit precision. llama.cpp [5] then offers partial offload: `-ngl n` places n layer units in video memory (VRAM) and the rest in system RAM, which the central processing unit (CPU) reads far more slowly. The intuition that tokens per second (t/s) grows linearly with the GPU's share conflicts with Amdahl's argument [6]: the slow part bounds the total time. Yildiz et al. found that throughput in Ollama does not scale linearly with the share of layers on the GPU, especially for smaller models, but did not model it [7].

Hybrid systems place work using bytes-over-bandwidth costs, PowerInfer with a single profiled CPU–GPU synchronisation cost per layer [8], FlexGen with the maximum of overlapped transfer and compute times [9]; neither reports how well such costs predict speed. A llama.cpp maintainer wrote informally that runtime decreases linearly with each offloaded layer [10], which is the additive model; I found no preregistered out-of-sample test of it.

**Research question.** On one laptop, does an additive two-bandwidth model, calibrated only on single-device configurations, predict llama.cpp token-generation speed under partial GPU offload, and where does it fail? The answer tests a first-principles memory model on a split CPU–GPU system and tells 8 GB GPU owners what each layer buys.

## 2 Method

### 2.1 How llama.cpp splits a model

A model with n_layer transformer blocks has N = n_layer + 1 offloadable units: the blocks and an output unit (final norm and output matrix). In llama.cpp b12224 the output unit moves first, so ngl 1 offloads only it; full offload is ngl 29 for the 7B models. The input embedding stays in host memory [11]. The CPU and GPU parts run one after the other; a maintainer found a parallel scheme slower [10]. Verbose logs confirm these rules (`docs/DESIGN_NOTES.md`); the llama.cpp sources are not peer-reviewed.

### 2.2 Models

With n_g units on the GPU, n_c = N − n_g on the CPU, and B_gpu, B_cpu the weight bytes read per token from each memory, the primary model is

$$t_{M1}(n) = \frac{B_{gpu}}{BW_{gpu}} + \frac{B_{cpu}}{BW_{cpu}} + n_c\,c_{cpu} + n_g\,c_{gpu}, \tag{1}$$

where c_cpu and c_gpu are per-unit costs (kernel launches, synchronisation). M2 adds d, the measured cost of handing the activation vector between devices, whenever the model is split. M3 assumes the devices overlap:

$$t_{M2} = t_{M1} + d\,\mathbb{1}[0 < n_g < N], \qquad t_{M3} = \max\!\left(\frac{B_{gpu}}{BW_{gpu}}, \frac{B_{cpu}}{BW_{cpu}}\right) + n_c\,c_{cpu} + n_g\,c_{gpu}. \tag{2}$$

The linear baseline (LIN) interpolates t/s in n_g/N between the M1-predicted endpoints.

### 2.3 Independent inputs

BW_gpu and BW_cpu are medians of 10 read-only runs over 1 GiB: a PyTorch reduction on the GPU, and on the CPU a kernel modelled on the STREAM bandwidth benchmark [12], [13] with one thread per performance core (P-core). Bytes per token come from the tensor table of the GGUF file, llama.cpp's model format [14]. The 0.5B to 3B models tie input and output embeddings into one matrix [15]; per the logs, llama.cpp keeps an extra VRAM copy, which is counted. Key-value (KV) cache reads (stored attention state) are omitted. d is half the mean of 1000 activation round trips (Table 1).

*Table 1. Platform, measured inputs and fitted costs (CV: coefficient of variation).*

| Item | Value |
|---|---|
| Platform | i7-13700H; 2 × 16 GB DDR4-3200; RTX 4060 Laptop, 8 GB; Windows 11, driver 617.14 |
| BW_gpu | 244.5 GB/s (CV 0.01%) at 8001 MHz |
| BW_cpu | 39.7 GB/s (CV 3.37%, range 39.0–43.6) |
| d | 23.2 µs (hidden size 3584), 22.9 µs (5120) |
| c_cpu, c_gpu (fitted) | 82.7, 52.5 µs per unit |

### 2.4 Design

*Models and runs:* Qwen2.5-Instruct GGUF files quantised by bartowski on Hugging Face, in llama.cpp's 4-bit Q4_K_M and 8-bit Q8_0 block formats. Runs use the CUDA 12.4 build of `llama-bench -t 6 -C 0x555 --cpu-strict 1 -p 0 -n 128 -r 5 -fa off -nopo 1` (6 pinned threads, 128 tokens, no prompt, 5 repetitions), shuffled, default driver power management.

*Calibration:* 0.5B to 7B Q4_K_M, CPU-only (ngl 0) and fully offloaded, two sessions (16 points); only c_cpu and c_gpu are fitted.

*Test:* sweeps of 7B Q8_0 (7.0 GiB read per token, at the VRAM limit), 14B Q4_K_M (8.0 GiB, beyond it) and 7B Q4_K_M (4.1 GiB, control; endpoints shared with calibration): 55 configurations, run on 18 and 20 November and averaged.

*Controls:* In the pilot, the driver's system-memory fallback let 14B run fully offloaded at 5.56 t/s from system RAM (NVIDIA documents a related slowdown [16]); with it disabled, a configuration that does not fit fails with an out-of-memory (OOM) error, excluded from error metrics. Each configuration is labelled fits, borderline (within 256 MiB) or exceeds in advance; runs allocating more than the free VRAM at load are "flagged" as possible fallback and excluded from H1 to H3. Loggers record GPU clocks and performance state (P-state; P0 is full power, higher numbers mean lower clocks) every 200 ms; runs with CV above 3% are repeated once.

### 2.5 Preregistration and hypotheses

The analysis plan was frozen in `PREREGISTRATION.md` [17], [18] (commit 1809b00, 17 November 2026); predictions were committed before the first test run (56e857a). The pilot (excluded from all fits and tests) showed M1 errors of −24% at ngl 1 and −19% at ngl 14 for 7B Q8_0, with the GPU in P8 (405 MHz memory clock) and P4 (6001 MHz).

- **H1.** Per test model, M1's mean absolute percentage error (MAPE) is at least 5 percentage points (pp) below LIN's.
- **H2.** At the configuration closest to half the blocks on the GPU, measured t/s is at least 25% below LIN.
- **H3.** M1 residuals above 10% "are concentrated in" (a) ngl 1, (b) within 256 MiB of free VRAM, (c) the final step to full offload and (d) low GPU duty cycle, 0 < s ≤ 0.25, s being the GPU's share of predicted memory time; elsewhere they stay within ±10%.

Mechanism (i), a lightly used GPU held in a low P-state, was to be tested by the driver setting "Prefer maximum performance" ("maxperf") and D2 (locked clocks); (ii), a shared CPU/GPU power budget, by D1 (CPU-only, GPU busy). Region (d) and both mechanisms were added after the pilot, before any confirmatory run.

### 2.6 Analysis

Errors are on time per token, the cost metric, rather than on rate (cf. [19]): e = (t_pred − t_meas)/t_meas, negative when the model is too fast. Mechanism (i) predicts the extra time

$$\Delta t_i = B_{gpu}\left(\frac{f_{mem,peak}}{BW_{gpu}\,f_{mem}} - \frac{1}{BW_{gpu}}\right) + n_g\,c_{gpu}\left(\frac{f_{sm,peak}}{f_{sm}} - 1\right), \tag{3}$$

with f_mem and f_sm the median memory and streaming-multiprocessor clocks during generation and peaks from full-offload runs; (i) is supported where Δt_i explains at least half of the residual.

## 3 Results

### 3.1 Calibration, accuracy (H1, H2) and reproducibility

The fixed-bandwidth fit had a MAPE of 2.17% (largest error 5.61%) and a leave-one-model-out MAPE of 2.95%. Free-fitted bandwidths were 1.005 (GPU) and 0.953 (CPU) times the measured values.

Of 55 configurations, 5 ran out of memory and 4 were flagged, leaving 46 (Table 2, Figure 1). H1 holds for all three models. It also holds for split configurations alone (margins 32.97, 33.70 and 30.23 pp), per session, and with flagged runs. M2 differed from M1 by at most 0.062%, 0.035% and 0.103% of token time, narrowly missing the expected 0.1% bound for 7B Q4_K_M. At the half point M3 was 16.5%, 20.0% and 21.3% too fast and M1 1.06%, 5.35% and 5.94%, consistent with sequential execution. Measured speed there was about half of LIN, so H2 holds; with measured endpoints the shortfall was 49.9% (flagged endpoint) and 49.4% for the 7B models, undefined for 14B.

Reproducibility: between sessions the median absolute difference in token time was 1.49%, 1.35% and 0.98% (largest 3.43%); day 2 was about 1% faster. The median run CV was 0.61%. An exploratory replica matched the confirmatory mean within 2% at 48 of 50 configurations, a default-profile batch at 15 of 16.

*Table 2. MAPE (%) per method, H1 margin (pp), and H2 at the half point.*

| Model | n | M1 | M3 | LIN | H1 margin | H2: ngl, t/s vs LIN | below |
|---|---|---|---|---|---|---|---|
| 7B Q8_0 | 15 | 0.81 | 18.97 | 31.58 | 30.77 | 15: 9.36 vs 18.56 | 49.6% |
| 14B Q4_K_M | 15 | 5.16 | 19.42 | 36.62 | 31.46 | 25: 7.79 vs 15.84 | 50.8% |
| 7B Q4_K_M | 16 | 4.14 | 20.80 | 30.59 | 26.45 | 15: 15.47 vs 30.96 | 50.0% |

![Figure 1](figures/fig1_sweep.png)

*Figure 1. Measured t/s and predictions. M1 and M2 overlap on the convex measured curve; LIN (dotted) overshoots mid-sweep, and M3 (dash-dot) exceeds even full-offload speed, because the larger device time drops below the GPU-only time. Grey: labelled exceeds; hollow: flagged; x: OOM.*

### 3.2 Where the model breaks (H3) and the memory limit

No M1 error exceeded 10% (Figure 2). The clause "within ±10% elsewhere" holds, but the predicted concentration of large errors in (a) to (d) did not occur: H3's substantive prediction is unsupported in the confirmatory data. The largest errors were 5.32% in region (a) and 6.41% in (d), similar to the regular region (5.34%).

![Figure 2](figures/fig2_residuals.png)

*Figure 2. M1 error over ngl, regions shaded, ±10% dashed. All points lie in the band, mostly negative.*

Every OOM run was labelled exceeds; no run labelled fits failed. The 14B memory break point (largest ngl without OOM) was predicted at 41 and measured at 44 (flagged; first OOM 45), an estimate about 350 to 500 MiB conservative. For 7B Q8_0 the measured 29 (flagged) differs from the predicted 28 but is borderline, which the preregistered rule counts as correct. 7B Q4_K_M never approached the limit.

### 3.3 Mechanism checks

During generation the GPU was in P0 in 90 of the 100 completed runs and in P3 (7001 MHz) in 10, at five mid-sweep configurations including the 7B Q4_K_M half point and the largest error (14B ngl 24); the pilot's P8 and P4 did not occur. At the P3 configurations Δt_i accounted for 27% to 62% of the residual, reaching 50% once; with residuals under 7% of token time, this test is weak. The pilot's ngl 0 to 1 slowdown did not appear: 7B Q8_0 went from 5.18 to 5.54 t/s, −12.45 ms per token against −12.24 ms predicted.

The maxperf intervention was not carried out: unattended, the driver-profile import failed for lack of administrator elevation; the batch labelled maxperf ran under the default profile and passed its condition check only because the GPU was already in P0. D1 slowed CPU-only token time by 1.83%. The preregistered threshold, 2 × CV, does not say whose CV: with the load arm's it is 5.10% (not supported), with the control's 1.24% (supported). With one run per arm, D1 is inconclusive on (ii). D2 was skipped (it needed administrator rights), so (i) has no independent confirmatory test.

### 3.4 Exploratory session: low GPU power states

The confirmatory sessions ran in the laptop vendor's "Office" performance mode; the pilot, judging by its 8501 MHz memory clock, in "Turbo". An idle check on 24 November, observed but not saved, showed the idle GPU staying in P0 in Office and leaving it after about 11 s in Turbo; the mode was not logged per run, and that day's first note suspected the disconnected external monitor instead. An exploratory session, declared beforehand and outside H1 to H3, made 18 single runs in Turbo (ngl 0 to 16; six with CV above 3%). CPU-only runs were also 6.3% to 6.9% faster in Turbo, so runs are compared with ngl 0 of their session.

The GPU ran in P8 (405 MHz) or P5 (810 MHz) at low ngl and in P4 (6001 MHz) from ngl 8 (4 for 7B Q4_K_M). At ngl 1 every model was slower than CPU-only: 7B Q8_0 4.33 vs 5.51 t/s (21.3%), 14B 3.74 vs 4.62 (19.1%), 7B Q4_K_M 7.29 vs 8.98 (18.8%); in the confirmatory sessions this step was 6.9%, 6.6% and 9.8% faster. Offload broke even between ngl 4 and 8 (2 and 4 for 7B Q4_K_M; Figure 3).

The committed M1 was 5.8% to 25.1% too fast. A run's excess time is its measured time minus that implied by the session's ngl 0 and the confirmatory speed-up (7B Q8_0, ngl 1: 61.0 ms, of which Δt_i gives 45.0 ms). Without refitting, adding Δt_i brought the P8/P5 configurations to −8.1% to +1.7% and covered 55% to 104% of their excess, but in P4 only 20% to 49% (2.8 to 10.7 ms of 13.3 to 40.2 ms): mechanism (i) under-predicts the slowdown, mildly in P8/P5 and strongly in P4, where an unidentified cost acts.

![Figure 3](figures/fig5_p8idle.png)

*Figure 3. Exploratory: t/s relative to ngl 0 of the same session. Turbo runs (squares) fall below 1.0 at ngl 1 and 2 (to 4 for 7B Q8_0 and 14B); confirmatory runs (dots) and M1 (mostly hidden) rise. M1 + Δt_i (triangles) closes most of the gap in P8/P5, not P4. \*: CV > 3%.*

### 3.5 Deviations from the preregistration

*Table 3. Deviations (details: `PREREGISTRATION.md` section 11 and `data/processed/RESULTS_SUMMARY.md`).*

| Deviation | Consequence |
|---|---|
| Frozen 17, not 12 November | No confirmatory run in between |
| P0 clocks below the pilot's (8001 vs 8501 MHz) | BW_gpu re-measured; Eq. (3) reference from same sessions |
| Experimenter error: checks launched in the foreground of the assistant's editor session ran slower (CPU-only 3B and 7B Q4_K_M: 15.37 and 7.22 vs 18.57 and 8.58 t/s) | A night lost to a wrong diagnosis; day 2 run later, in the background |
| CV > 3% runs replaced by their repeat | Two day-1 runs |
| CV quantity unspecified: repeats decided on t/s, evaluation on token time | Two kept runs exceed 3% on one; verdicts unchanged |
| First evaluation counted flagged runs | Corrected (with them, 14B M1 MAPE 4.91%) |
| D1: whose CV unspecified; larger CV chosen after the data | D1 inconclusive |
| maxperf not carried out; D2 skipped | No independent test of (i) |
| Exploratory Turbo session, declared before the runs. Experimenter error: the session's P8-before-loading criterion failed because the query woke the GPU (P0 in 17 of 18) | Outside H1 to H3; P-state during generation used |
| Turbo-session Δt_i uses confirmatory reference clocks, not 8501 MHz | Δt_i slightly understated |

## 4 Discussion

### 4.1 Where the model holds

In the confirmatory sessions M1 was within 6.41% at every counted configuration, and too fast at 14 of 15, 15 of 15 and 16 of 16. For Q4_K_M the error is about −5% on the CPU-heavy side and shrinks toward full offload: the CPU part runs slower than the measured bandwidth implies, and free-fitted bandwidths lower the MAPE to 1.94% and 1.71%. 7B Q8_0, the same network in another format, does not show this (−0.82% at ngl 0), which points to the weight format; extra dequantisation work in 4-bit CPU kernels is one untested candidate. LIN fails for a reason M1 contains: time, not speed, falls roughly linearly as layers move.

### 4.2 GPU power management

In the confirmatory sessions the largest errors (about −5%) came from the CPU side of the Q4_K_M models; in the exploratory session they came from the GPU's low-power states, not from the hand-off (d = 22.9 to 23.2 µs per token). ATSInfer likewise reports that time per token varies with thermal state and background load [20]. If the exploratory result holds, a model calibrated at full clocks needs the P-state as an input, and clock scaling alone falls short in P4.

### 4.3 Limitations

One laptop, one llama.cpp build, one model family (Qwen2.5), two weight formats; generation only, at a 256-token context. M1 is about 5% optimistic on the CPU side for Q4_K_M. The 7B Q4_K_M endpoints coincide with calibration configurations (its split-only MAPE, 4.32%, avoids them). The 14B break point was predicted at ngl 41 but measured at 44. Four flagged runs are excluded (preregistration section 9) by a criterion that looks conservative here, leaving 7B Q8_0 without a counted full-offload point. Two CV definitions were used, and only two sessions, about 1% apart. Mechanism (i) lacks a confirmatory test; D1 is one run per arm. The exploratory session has single runs, six noisy, and differs in mode, CPU speed and monitor; the mode was never logged.

## 5 Conclusion

On this laptop the additive model predicted llama.cpp speed under partial offload with a MAPE of 0.81% to 5.16%, against 30.59% to 36.62% for linear interpolation. Its break regions did not appear; the GPU was in P0 or P3 during all confirmatory runs. In an exploratory session in another vendor mode, with the GPU in low-power states, offloading one layer cost 18.8% to 21.3% of CPU-only speed, which clock scaling explained only in part. The model is a good first estimate when the GPU runs at its calibrated clocks.

## Data and Code Availability

Code, raw logs, committed predictions, analysis and figures: <https://github.com/efeorcunyuksel/llm-roofline>, tag `submission` (the state this PDF was built from). Preregistration: `PREREGISTRATION.md` (freeze commit 1809b00); predictions: `data/processed/predictions_committed.json` (commit 56e857a). Every result in Section 3, its source file and the commands that reproduce it are listed in `data/processed/RESULTS_SUMMARY.md`; pilot and deviation figures are in `PREREGISTRATION.md`. The model files are bartowski's GGUF quantisations from the Hugging Face repositories bartowski/Qwen2.5-*-Instruct-GGUF; their SHA-256 values in `models.json` match the published files, and they are not redistributed. The Qwen2.5 weights are under the Apache License 2.0, as stated on Qwen's model cards [21], except 3B, which is under the Qwen Research License [22]. The code is under the MIT License.

## Declaration of Generative AI and AI-Assisted Technologies

I used Claude (Anthropic), through Claude Code, an agent that reads and writes files and runs commands on my computer. The use was extensive:

- **Planning:** experimental design, models, preregistered hypotheses, thresholds and controls.
- **Code:** writing, testing and debugging all measurement and analysis scripts.
- **Measurement:** launching and monitoring the measurement sessions on my laptop, including sessions run while I was away from the machine, and writing the deviation notes.
- **Analysis:** evaluation, statistics, figures and the results summary.
- **Literature:** finding sources and checking bibliographic data.
- **Writing:** drafting and editing this manuscript.

Verification: I read the full manuscript. On my own computer I ran the test suite and the evaluation from the raw data and compared the output with Table 2. Two further checks were carried out by the AI assistant in separate review passes, not by me by hand: recomputing the reported numbers from the raw files, and opening each cited source to compare it with the sentence that cites it (`paper/AUDIT.md`, `paper/CITATION_CHECK_2026-11-29.md`).

I chose the topic, with the course coordinator's approval, and own the hardware used for all measurements. I take responsibility for the content of the paper, the code and the data.

## References

[1] R. Pope *et al.*, "Efficiently scaling Transformer inference," in *Proc. Mach. Learn. Syst. (MLSys)*, vol. 5, 2023. [Online]. Available: https://arxiv.org/abs/2211.05102

[2] Z. Yuan *et al.*, "LLM inference unveiled: Survey and roofline model insights," 2024, *arXiv:2402.16363*.

[3] S. Williams, A. Waterman, and D. Patterson, "Roofline: An insightful visual performance model for multicore architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65–76, Apr. 2009, doi: 10.1145/1498765.1498785.

[4] W. A. Wulf and S. A. McKee, "Hitting the memory wall: Implications of the obvious," *ACM SIGARCH Comput. Archit. News*, vol. 23, no. 1, pp. 20–24, Mar. 1995, doi: 10.1145/216585.216588.

[5] G. Gerganov *et al.*, "llama.cpp," release b12224 (commit 806b3c2), Nov. 9, 2026. [Online]. Available: https://github.com/ggml-org/llama.cpp/releases/tag/b12224

[6] G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," in *Proc. AFIPS Spring Joint Comput. Conf.*, Atlantic City, NJ, USA, Apr. 1967, vol. 30, pp. 483–485, doi: 10.1145/1465482.1465560.

[7] M. Yildiz, P. Spadaccino, A. Rolich, F. Cuomo, and A. Baiocchi, "Towards multi-model LLM schedulers: Empirical insights into offloading and preemption," in *Proc. 2026 Mediterranean Artif. Intell. Netw. Conf. (MAIN)*, Palermo, Italy, Jul. 2026, pp. 1–10, doi: 10.1109/MAIN71116.2026.11622343.

[8] Y. Song, Z. Mi, H. Xie, and H. Chen, "PowerInfer: Fast large language model serving with a consumer-grade GPU," in *Proc. ACM SIGOPS 30th Symp. Operating Syst. Princ. (SOSP)*, Austin, TX, USA, 2024, pp. 590–606, doi: 10.1145/3694715.3695964.

[9] Y. Sheng *et al.*, "FlexGen: High-throughput generative inference of large language models with a single GPU," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, ser. PMLR, vol. 202, 2023, pp. 31094–31116.

[10] J. Gäßler, comments on issue #4667, "[FEATURE REQUEST] - Make MoE offloading offload real layers rather than groups of layers," *ggml-org/llama.cpp*, GitHub, Dec. 28–29, 2023. Accessed: Nov. 9, 2026. [Online]. Available: https://github.com/ggml-org/llama.cpp/issues/4667

[11] "Eval bug: Decreased perfomance [sic] because of input layers on CPU for AMD Strix Halo," issue #25700, *ggml-org/llama.cpp*, GitHub, Jul. 15, 2026. Accessed: Nov. 9, 2026. [Online]. Available: https://github.com/ggml-org/llama.cpp/issues/25700

[12] J. D. McCalpin, "Memory bandwidth and machine balance in current high performance computers," *IEEE Comput. Soc. Tech. Committee Comput. Archit. (TCCA) Newsl.*, pp. 19–25, Dec. 1995.

[13] J. D. McCalpin, "STREAM: Sustainable memory bandwidth in high performance computers," Univ. Virginia, Charlottesville, VA, USA, continually updated tech. rep., 1991–2007. [Online]. Available: https://www.cs.virginia.edu/stream/

[14] ggml-org, "GGUF," *ggml* documentation, docs/gguf.md, commit cd6d2b7, Nov. 8, 2026. [Online]. Available: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

[15] Qwen Team, A. Yang *et al.*, "Qwen2.5 technical report," 2024, *arXiv:2412.15115*.

[16] NVIDIA Corporation, "System memory fallback for Stable Diffusion," NVIDIA Support Knowledgebase, answer ID 5490, updated Oct. 31, 2023. Accessed: Nov. 29, 2026. [Online]. Available: https://nvidia.custhelp.com/app/answers/detail/a_id/5490

[17] B. A. Nosek, C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, "The preregistration revolution," *Proc. Natl. Acad. Sci. USA*, vol. 115, no. 11, pp. 2600–2606, 2018, doi: 10.1073/pnas.1708274114.

[18] N. A. Ernst and M. T. Baldassarre, "Registered reports in software engineering," *Empirical Softw. Eng.*, vol. 28, no. 2, Art. no. 55, 2023, doi: 10.1007/s10664-022-10277-5.

[19] T. Hoefler and R. Belli, "Scientific benchmarking of parallel computing systems: Twelve ways to tell the masses when reporting performance results," in *Proc. Int. Conf. High Perform. Comput., Netw., Storage Anal. (SC)*, Austin, TX, USA, 2015, pp. 1–12, doi: 10.1145/2807591.2807644.

[20] Y. Liu, H. Ye, M. Li, and W.-J. Li, "Automated tensor scheduling for hybrid CPU-GPU LLM inference on consumer devices," 2026, *arXiv:2607.10183*.

[21] Qwen, "Qwen2.5-7B-Instruct-GGUF," Hugging Face model card, Apache License 2.0. Accessed: Nov. 9, 2026. [Online]. Available: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF

[22] Alibaba Cloud, "Qwen RESEARCH LICENSE AGREEMENT," Sep. 19, 2024. Accessed: Nov. 9, 2026. [Online]. Available: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE
