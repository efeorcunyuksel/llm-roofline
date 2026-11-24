# Does a two-bandwidth memory model predict llama.cpp decoding speed under partial GPU offload?

**Efe Orçun Yüksel**, student ID 81051
Vistula University, Architecture of Computers, Student Research Challenge 2026
November 2026

## Abstract

When a large language model (LLM) does not fit in an 8 GB laptop GPU, llama.cpp keeps some layers in GPU memory and the rest in system RAM. A common intuition is that speed grows linearly with the share of layers on the GPU. I test an additive alternative: time per token is the bytes read from each memory over its bandwidth, plus a cost per layer, with bandwidths from micro-benchmarks, costs fitted only on single-device configurations, and predictions committed before testing. On one laptop and three Qwen2.5 models, the model's mean absolute percentage error was 0.81%, 5.16% and 4.14%, against 31.58%, 36.62% and 30.59% for the linear baseline; at half offload, measured speed was 49.6% to 50.8% below the baseline. No error exceeded 10%, so the preregistered break regions did not appear. A pilot slowdown at the first offloaded layer was absent because the laptop's power mode kept the idle GPU at full clocks. An exploratory session in another mode reproduced it (18.8% to 21.3% slower than CPU-only); clock scaling explained only part of it.

## 1 Introduction

At batch size 1, an LLM generates each token by multiplying one activation vector with every weight matrix, so each weight is read once per token and memory traffic dominates the time [1], [2]. In roofline terms, speed is set by memory bandwidth, not peak compute [3]: a direct case of the memory wall [4].

On laptops this meets a capacity limit: the GPU used here had 7106 MiB free, too little for a 14-billion-parameter model at 4-bit precision. llama.cpp [5] offers partial offload: `-ngl n` places n layer units in video memory (VRAM) and leaves the rest in system RAM, which the central processing unit (CPU) reads at a fraction of the GPU's bandwidth. The common intuition is that tokens per second (t/s) grows linearly with the share of layers on the GPU. Amdahl's argument predicts otherwise [6]: the part left on the slow device bounds the total time. Yildiz et al. found that throughput in Ollama, which builds on llama.cpp, does not scale linearly with the GPU share, but tested no model [7].

Hybrid systems use bytes-over-bandwidth costs for placement: PowerInfer adds a profiled per-layer synchronisation cost [8]; FlexGen overlaps transfers and compute and takes the maximum of their times [9]. Neither reports how well such costs predict speed, and I found no preregistered out-of-sample test of an additive two-bandwidth model for plain llama.cpp.

**Research question.** On one laptop, does an additive two-bandwidth model, calibrated only on configurations that run fully on one device, predict llama.cpp token-generation speed under partial GPU offload, and where does it fail?

The answer shows whether a first-principles memory model transfers to a split CPU–GPU system, and tells the owner of an 8 GB GPU what each offloaded layer buys.

## 2 Method

### 2.1 How llama.cpp splits a model

A model with n_layer transformer blocks has N = n_layer + 1 offloadable units: the blocks and an output unit (final norm and output matrix). In llama.cpp b12224 the output unit moves first, so `-ngl 1` offloads only the output matrix, the largest single tensor; full offload is ngl 29 for the 7B models. The input embedding stays in host memory [10]. I checked these rules against verbose logs (`docs/DESIGN_NOTES.md`). At batch size 1 the CPU and GPU parts run one after the other [11]. The llama.cpp sources cited are not peer-reviewed.

### 2.2 Models

With n_g units on the GPU and n_c = N − n_g on the CPU, and B_gpu, B_cpu the weight bytes read per token from each memory, the primary model is

$$t_{M1}(n) = \frac{B_{gpu}}{BW_{gpu}} + \frac{B_{cpu}}{BW_{cpu}} + n_c\,c_{cpu} + n_g\,c_{gpu}, \tag{1}$$

where c_cpu and c_gpu are per-unit costs (kernel launches, synchronisation). M2 adds a measured, never fitted hand-off cost d when the model is split; the overlap alternative M3 assumes concurrent devices:

$$t_{M2} = t_{M1} + d\,\mathbb{1}[0 < n_g < N], \qquad t_{M3} = \max\!\left(\frac{B_{gpu}}{BW_{gpu}}, \frac{B_{cpu}}{BW_{cpu}}\right) + n_c\,c_{cpu} + n_g\,c_{gpu}. \tag{2}$$

The baseline interpolates t/s linearly in n_g/N between the M1-predicted endpoints, so it is also out of sample.

### 2.3 Independent inputs

BW_gpu and BW_cpu are medians of 10 read-only runs over 1 GiB: a PyTorch reduction on the GPU, and a STREAM-style kernel [12], [13] with one thread per performance core (P-core). Bytes per token come from the GGUF tensor table [14], including the VRAM copy of the embedding that llama.cpp keeps for the tied-embedding 0.5B to 3B models [15]; KV-cache reads are left out. d is half the mean of 1000 activation round trips to the GPU.

*Table 1. Platform and independent inputs (CV: coefficient of variation).*

| Item | Value |
|---|---|
| Hardware | Intel Core i7-13700H; 2 × 16 GB DDR4-3200; RTX 4060 Laptop GPU, 8 GB |
| Software | Windows 11; NVIDIA driver 617.14; llama.cpp b12224 CUDA 12.4 build for all runs |
| BW_gpu | 244.5 GB/s (CV 0.01%), memory clock 8001 MHz |
| BW_cpu, 6 P-cores | 39.7 GB/s (CV 3.37%, range 39.0–43.6) |
| d | 23.2 µs (hidden size 3584), 22.9 µs (5120) |
| c_cpu, c_gpu (fitted) | 82.7 µs, 52.5 µs per unit |

### 2.4 Design

*Calibration:* Qwen2.5-Instruct 0.5B, 1.5B, 3B and 7B in the 4-bit Q4_K_M format, each CPU-only (ngl 0) and fully offloaded, in two sessions (16 points). Only c_cpu and c_gpu are fitted; a free-bandwidth fit is a diagnostic.

*Test:* `-ngl` sweeps of 7B in 8-bit Q8_0 (7.0 GiB of weights, at the VRAM limit), 14B Q4_K_M (8.0 GiB, beyond it) and 7B Q4_K_M (4.1 GiB, control): 55 configurations, each run in two sessions (18 and 20 November) and averaged. The control's endpoints are calibration configurations.

*Runs:* `llama-bench -t 6 -C 0x555 --cpu-strict 1 -p 0 -n 128 -r 5 -fa off -nopo 1`: 6 pinned threads, 128 tokens without prompt, 5 repetitions after warm-up, shuffled order, default driver power management.

*Controls:* In the pilot, with the driver's system-memory fallback enabled, 14B at full offload ran at 5.56 t/s from system memory instead of failing; NVIDIA's 546.01 release notes record a related slowdown and link a workaround [16]. With the fallback disabled, a configuration that does not fit fails with an out-of-memory (OOM) error, which marks a physical limit and is excluded from error metrics. Each configuration is labelled fits, borderline (within 256 MiB) or exceeds before the run; runs whose allocations exceed the free VRAM at load are flagged and reported apart. Loggers record GPU clocks and performance state (P-state) every 200 ms; a run with a CV above 3% is repeated once.

### 2.5 Preregistration and hypotheses

Hypotheses, thresholds, model form and analysis were frozen in `PREREGISTRATION.md` [17], [18] (commit 1809b00, 17 November 2026); predictions were committed before the first test run (56e857a). The pilot, which never enters calibration or evaluation, showed M1 errors of −24% at ngl 1 and −19% at ngl 14 for 7B Q8_0, with the GPU in low P-states: P8 (405 MHz memory clock) and P4 (6001 MHz).

- **H1.** Per test model, M1's mean absolute percentage error (MAPE) is at least 5 percentage points (pp) below the linear baseline's.
- **H2.** At the configuration closest to half of the blocks on the GPU, measured t/s is at least 25% below the baseline.
- **H3.** M1 errors above 10% occur only in (a) ngl 1; (b) configurations within 256 MiB of free VRAM; (c) the final step to full offload; (d) low GPU duty cycle, 0 < s ≤ 0.25, where s is the GPU's share of the memory time. Elsewhere errors stay within ±10%.

Named mechanisms: (i) the driver keeps a lightly used GPU in a low P-state, to be tested by the "Prefer maximum performance" driver setting and by diagnostic D2 (locked clocks); (ii) CPU and GPU share a power budget, tested by D1 (CPU-only with the GPU kept busy). Region (d) and both mechanisms were added after the pilot, before any confirmatory run.

### 2.6 Analysis

Errors are on time per token, not rate [19]: e = (t_pred − t_meas)/t_meas, negative when the model is too fast. For mechanism (i), the predicted extra time is

$$\Delta t_i = B_{gpu}\left(\frac{f_{mem,peak}}{BW_{gpu}\,f_{mem}} - \frac{1}{BW_{gpu}}\right) + n_g\,c_{gpu}\left(\frac{f_{sm,peak}}{f_{sm}} - 1\right), \tag{3}$$

with f_mem and f_sm the median memory and streaming-multiprocessor clocks during generation and peaks from full-offload runs. (i) is supported where Δt_i explains at least half of the residual.

## 3 Results

### 3.1 Calibration

The fixed-bandwidth fit had a MAPE of 2.17% (largest error 5.61%) and a leave-one-model-out MAPE of 2.95%. Free-fitted bandwidths were 1.005 (GPU) and 0.953 (CPU) times the measured ones.

### 3.2 Accuracy against the linear baseline (H1)

Of 55 configurations, 5 ran out of memory and 4 were flagged, leaving 46 (Table 2, Figure 1). H1 holds for all three models, also on split configurations alone (margins 32.97, 33.70 and 30.23 pp), on each session alone, and with flagged runs counted. M2 differed from M1 by at most 0.062%, 0.035% and 0.103% of token time; the preregistration expected under 0.1%. At the half point M3 was 16.5%, 20.0% and 21.3% too fast, M1 1.06%, 5.35% and 5.94%: execution is sequential, as M1 assumes.

*Table 2. MAPE (%) per method, and the H2 test at the half point.*

| Model | n | M1 | M2 | M3 | LIN | H1 margin (pp) | H2: t/s measured vs LIN | below LIN |
|---|---|---|---|---|---|---|---|---|
| 7B Q8_0 | 15 | 0.81 | 0.78 | 18.97 | 31.58 | 30.77 | ngl 15: 9.36 vs 18.56 | 49.6% |
| 14B Q4_K_M | 15 | 5.16 | 5.14 | 19.42 | 36.62 | 31.46 | ngl 25: 7.79 vs 15.84 | 50.8% |
| 7B Q4_K_M | 16 | 4.14 | 4.10 | 20.80 | 30.59 | 26.45 | ngl 15: 15.47 vs 30.96 | 50.0% |

![Figure 1](figures/fig1_sweep.png)

*Figure 1. Measured t/s (dots) and predictions. M1 and M2 overlap and follow the convex measured curve; the linear baseline (dotted) and M3 (dash-dot) overshoot mid-sweep. Hollow: flagged; crosses: OOM.*

### 3.3 Half point (H2)

Measured speed was about half the baseline (Table 2), so H2 holds. With measured endpoints the shortfall was 49.9% (flagged endpoint) and 49.4% for the 7B models, and undefined for 14B, whose full offload ran out of memory.

### 3.4 Where the model breaks (H3) and the memory limit

No M1 error exceeded 10% (Figure 2). H3 is not falsified; the predicted break regions did not appear. The largest error was 5.32% in region (a) and 6.41% in region (d), similar to the regular region (5.34%). At the final step of 7B Q4_K_M (ngl 28 to 29), speed rose 17.9% against 16.4% predicted.

![Figure 2](figures/fig2_residuals.png)

*Figure 2. M1 error over ngl, pre-named regions shaded, ±10% dashed. All points lie in the band; errors are negative almost everywhere and larger for Q4_K_M.*

Every OOM run was labelled exceeds; no run labelled fits failed. The memory break point was predicted correctly for both 7B models but not for 14B: predicted ngl 41, measured 44 (a flagged run; first OOM 45), so the estimate was conservative by about 350 to 500 MiB. The four flagged runs continue their neighbours' speed trend.

### 3.5 Reproducibility

The median absolute difference between sessions was 1.49%, 1.35% and 0.98% (largest 3.43%); day 2 was about 1% faster (Figure 3a). The median run CV was 0.61%. An exploratory replica agreed with the confirmatory mean within 2% at 48 of 50 configurations, a default-profile batch at 15 of 16 (Figure 3b).

![Figure 3](figures/fig3_sessions.png)

*Figure 3. (a) Day 2 minus day 1 token time; (b) two non-confirmatory batches against the confirmatory mean. Nearly all points lie within ±2%.*

### 3.6 Mechanism checks

The GPU was in P0 in 90 of the 100 runs used and in P3 (7001 MHz) in 10 (`figures/fig4_clocks.png`); the pilot's P8 and P4 states did not occur, because the GPU idled in P0. At the five P3 configurations Δt_i explained 27% to 62% (supported at one) of residuals under 7% of token time, a weak test. The pilot's ngl 0 to 1 slowdown did not appear: for 7B Q8_0, speed rose from 5.18 to 5.54 t/s, −12.45 ms per token against −12.24 ms predicted.

The intervention was not carried out: importing the driver profile needed administrator elevation, nobody was at the machine, and the import failed. The batch labelled maxperf ran under the default profile; its condition check passed only because the GPU already idled in P0. D1 slowed CPU-only token time by 1.83%, below the 5.10% threshold, so it does not support mechanism (ii) (one run per arm). D2 was skipped because locking clocks needed an administrator command, so mechanism (i) has no independent confirmatory test.

### 3.7 Exploratory session: a GPU that leaves P0 at idle

On 24 November I found that the laptop manufacturer's (OEM) performance mode sets the idle state: in "Office", used for all confirmatory sessions, the idle GPU stays in P0; in "Turbo", used in the pilot, it leaves P0 after about 11 s. An exploratory session, declared in the preregistration beforehand and outside H1 to H3, made 18 single runs in Turbo (ngl 0, 1, 2, 4, 8 and 15 or 16); six have a CV above 3%. CPU-only speed was 6.3% to 6.9% higher than in the test sessions, so each run is compared with ngl 0 of its own session (Figure 4).

At ngl 1 every model was slower than CPU-only: 7B Q8_0 4.33 against 5.51 t/s (21.3% slower), 14B 3.74 against 4.62 (19.1%), 7B Q4_K_M 7.29 against 8.98 (18.8%); in the test sessions this step was 6.9%, 6.6% and 9.8% faster. The GPU ran in P8 (405 MHz) or P5 (810 MHz) at low ngl and in P4 (6001 MHz) from ngl 8 (ngl 4 for 7B Q4_K_M). Offload broke even between ngl 4 and 8 (2 and 4 for 7B Q4_K_M).

The committed M1 was 5.8% to 25.1% too fast. Adding Δt_i at the measured clocks, without refitting, brought the P8/P5 configurations to −8.1% to +1.7% and explained 55% to 104% of the excess time (measured time minus what the session's ngl 0 and the P0 test ratio imply). In P4 it explained only 20% to 49% (2.8 to 10.7 ms against 13.3 to 40.2 ms). Mechanism (i) thus under-predicts the slowdown, mildly in P8/P5 and strongly in P4, where a cost outside Eq. (3) acts that these data do not identify.

![Figure 4](figures/fig5_p8idle.png)

*Figure 4. Exploratory: t/s relative to ngl 0 of the same session. In Turbo (squares), ngl 1 to 4 fall below 1.0, while the confirmatory sessions (dots) and M1 rise from the start. M1 + Δt_i (triangles) closes most of the gap in P8/P5, not in P4. * marks CV above 3%.*

### 3.8 Deviations from the preregistration

*Table 3. Deviations (details: `PREREGISTRATION.md`, section 11).*

| Deviation | Consequence |
|---|---|
| Frozen 17, not 12 November | No confirmatory run in between |
| P0 clocks below the pilot's (8001 vs 8501 MHz) | BW_gpu re-measured; Eq. (3) peaks from same sessions |
| Experimenter error: checks launched in the foreground of the assistant's editor session ran slower (CPU-only 15.37 and 7.22 t/s vs 18.57 and 8.58 in background) | A night lost to a wrong diagnosis; day 2 run later in the background |
| Repeated runs (CV > 3%) replaced by their repeat | Two day-1 runs |
| CV quantity unspecified; two definitions used | Two kept runs exceed 3% on one; no verdict changes |
| First evaluation counted flagged runs | Corrected; with them, 14B M1 MAPE 4.91% |
| Intervention not carried out; D2 skipped | No independent test of (i) |
| Exploratory session, declared before running | Outside H1 to H3 |
| Experimenter error: its P8-before-loading criterion failed (the query woke the GPU: P0 in 17 of 18 runs) | P-state during generation used |

## 4 Discussion

### 4.1 Where the model holds

In the confirmatory sessions the additive model predicted partial-offload speed within 6.41% at every counted configuration, with no parameter fitted on a split. The errors share a sign: M1 was too fast at 14 of 15, 15 of 15 and 16 of 16 configurations. For the Q4_K_M models the error is about −5% on the CPU-heavy side and shrinks toward full offload, so their CPU part runs slower than the measured bandwidth implies; free-fitted bandwidths lower their MAPE to 1.94% and 1.71%. 7B Q8_0 does not show this (−0.82% at ngl 0), so the shortfall depends on the weight format; extra dequantisation work in 4-bit CPU kernels is one untested candidate.

The linear intuition fails for a reason M1 contains: time, not speed, falls roughly linearly as layers move, so speed rises steeply only near full offload.

### 4.2 GPU power management

The largest errors came not from the CPU–GPU hand-off (d is 22.9 to 23.2 µs per token) but from the bandwidth the driver makes available. With the idle GPU held in P0, ngl 1 was faster than CPU-only by about the predicted saving; allowed to drop to P8, it was 18.8% to 21.3% slower. ATSInfer likewise reports that time per token varies with thermal state and background load [20]. A model calibrated at full clocks needs the power state as an input, and memory-clock scaling alone is not enough in P4. For owners of 8 GB GPUs, whether the first offloaded layers help or hurt depended on a vendor power mode.

### 4.3 Limitations

The study covers one laptop, one llama.cpp build, one model family (Qwen2.5) and two weight formats, generation only, at a 256-cell context. M1 is about 5% optimistic on the CPU side for Q4_K_M. The 7B Q4_K_M endpoints coincide with calibration configurations (its split-only MAPE, 4.32%, avoids them). The 14B break point was predicted at ngl 41 but measured at 44. Four flagged runs are excluded under preregistration section 9 by a criterion that looks conservative here, leaving 7B Q8_0 without a counted full-offload point. Two CV definitions were used, and only two sessions, about 1% apart. Mechanism (i) lacks a confirmatory test, D1 is one run per arm, and the exploratory session has single runs, six noisy.

## 5 Conclusion

On this laptop, an additive two-bandwidth model calibrated only on single-device configurations predicted llama.cpp speed under partial offload with a MAPE of 0.81% to 5.16%, against 30.59% to 36.62% for linear interpolation. Its break regions did not appear, because the confirmatory GPU stayed in or near its full-clock state. When the GPU could drop to low power states, offloading the first layer cost 18.8% to 21.3% of CPU-only speed, which clock scaling explained only in part. The model is a good first estimate when the GPU runs at its calibrated clocks; here a vendor power mode decided that.

## Data and Code Availability

Code, raw logs, committed predictions, analysis and figures: https://github.com/<USERNAME>/llm-roofline, commit [PLACEHOLDER: hash of the submitted version]. Preregistration: `PREREGISTRATION.md` (freeze commit 1809b00); predictions: `data/processed/predictions_committed.json` (commit 56e857a). Every result in Section 3, its source file and the commands that reproduce it are listed in `data/processed/RESULTS_SUMMARY.md`; pilot and deviation figures are in `PREREGISTRATION.md`. Model files are identified by SHA-256 in `models.json` and not redistributed; Qwen2.5 models are under the Apache License 2.0 [21], except 3B (Qwen Research License [22]). Code: MIT License.

## Declaration of Generative AI Use

I used an AI assistant, Claude (Anthropic; mainly Claude Fable 5.1 and Claude Opus 5.5, through Claude Code, an agent that reads and writes files and runs commands on my computer), extensively:

- **Planning:** experimental design, models, preregistered hypotheses, thresholds and controls.
- **Code:** writing, testing and debugging all measurement and analysis scripts.
- **Measurement:** launching and monitoring the measurement sessions on my laptop, including sessions run while I was away from the machine, and writing the deviation notes.
- **Analysis:** evaluation, statistics, figures and the results summary.
- **Literature:** finding sources and checking bibliographic data.
- **Writing:** drafting and editing this manuscript.

I chose the topic, with the course coordinator's approval, and own the hardware used for all measurements. I reviewed the manuscript and take responsibility for its content, code and data.

## References

[1] R. Pope *et al.*, "Efficiently scaling Transformer inference," in *Proc. Mach. Learn. Syst. (MLSys)*, vol. 5, 2023. [Online]. Available: https://arxiv.org/abs/2211.05102

[2] Z. Yuan *et al.*, "LLM inference unveiled: Survey and roofline model insights," 2024, *arXiv:2402.16363*.

[3] S. Williams, A. Waterman, and D. Patterson, "Roofline: An insightful visual performance model for multicore architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65–76, Apr. 2009, doi: 10.1145/1498765.1498785.

[4] W. A. Wulf and S. A. McKee, "Hitting the memory wall: Implications of the obvious," *ACM SIGARCH Comput. Archit. News*, vol. 23, no. 1, pp. 20–24, Mar. 1995, doi: 10.1145/216585.216588.

[5] G. Gerganov *et al.*, "llama.cpp," release b12224 (commit 806b3c2), Nov. 9, 2026. [Online]. Available: https://github.com/ggml-org/llama.cpp/releases/tag/b12224

[6] G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," in *Proc. AFIPS Spring Joint Comput. Conf.*, Atlantic City, NJ, USA, Apr. 1967, vol. 30, pp. 483–485, doi: 10.1145/1465482.1465560.

[7] M. Yildiz, P. Spadaccino, A. Rolich, F. Cuomo, and A. Baiocchi, "Towards multi-model LLM schedulers: Empirical insights into offloading and preemption," 2026, *arXiv:2605.19593*.

[8] Y. Song, Z. Mi, H. Xie, and H. Chen, "PowerInfer: Fast large language model serving with a consumer-grade GPU," in *Proc. ACM SIGOPS 30th Symp. Operating Syst. Princ. (SOSP)*, Austin, TX, USA, 2024, pp. 590–606, doi: 10.1145/3694715.3695964.

[9] Y. Sheng *et al.*, "FlexGen: High-throughput generative inference of large language models with a single GPU," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, ser. PMLR, vol. 202, 2023, pp. 31094–31116.

[10] "Eval bug: Decreased performance because of input layers on CPU for AMD Strix Halo," issue #25700, *ggml-org/llama.cpp*, GitHub, Jul. 15, 2026. [Online]. Available: https://github.com/ggml-org/llama.cpp/issues/25700 (accessed Nov. 9, 2026).

[11] J. Gäßler, comments on issue #4667, "Make MoE offloading offload real layers rather than groups of layers," *ggml-org/llama.cpp*, GitHub, Dec. 28–29, 2023. [Online]. Available: https://github.com/ggml-org/llama.cpp/issues/4667 (accessed Nov. 9, 2026).

[12] J. D. McCalpin, "Memory bandwidth and machine balance in current high performance computers," *IEEE Comput. Soc. Tech. Committee Comput. Archit. (TCCA) Newsl.*, pp. 19–25, Dec. 1995.

[13] J. D. McCalpin, "STREAM: Sustainable memory bandwidth in high performance computers," Univ. Virginia, Charlottesville, VA, USA, continually updated tech. rep., 1991–2007. [Online]. Available: http://www.cs.virginia.edu/stream/

[14] ggml-org, "GGUF," *ggml* documentation, docs/gguf.md, commit cd6d2b7, Nov. 8, 2026. [Online]. Available: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

[15] Qwen Team, A. Yang *et al.*, "Qwen2.5 technical report," 2024, *arXiv:2412.15115*.

[16] NVIDIA Corporation, "Release 545 driver for Windows, version 546.01: Release notes," RN-08399-546.01_v01, Oct. 31, 2023. [Online]. Available: https://us.download.nvidia.com/Windows/546.01/546.01-win11-win10-release-notes.pdf

[17] B. A. Nosek, C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, "The preregistration revolution," *Proc. Natl. Acad. Sci. USA*, vol. 115, no. 11, pp. 2600–2606, 2018, doi: 10.1073/pnas.1708274114.

[18] N. A. Ernst and M. T. Baldassarre, "Registered reports in software engineering," *Empirical Softw. Eng.*, vol. 28, no. 2, Art. no. 55, 2023, doi: 10.1007/s10664-022-10277-5.

[19] T. Hoefler and R. Belli, "Scientific benchmarking of parallel computing systems: Twelve ways to tell the masses when reporting performance results," in *Proc. Int. Conf. High Perform. Comput., Netw., Storage Anal. (SC)*, Austin, TX, USA, 2015, pp. 1–12, doi: 10.1145/2807591.2807644.

[20] Y. Liu, H. Ye, M. Li, and W.-J. Li, "Automated tensor scheduling for hybrid CPU-GPU LLM inference on consumer devices," 2026, *arXiv:2607.10183*.

[21] Qwen, "Qwen2.5-7B-Instruct-GGUF," Hugging Face model card, Apache License 2.0. [Online]. Available: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF (accessed Nov. 9, 2026).

[22] Alibaba Cloud, "Qwen RESEARCH LICENSE AGREEMENT," Sep. 19, 2024. [Online]. Available: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE (accessed Nov. 9, 2026).
