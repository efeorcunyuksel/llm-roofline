# Does a two-bandwidth memory model predict llama.cpp decoding speed under partial GPU offload?

**Efe Orçun Yüksel**, student ID 81051
Vistula University, Architecture of Computers, Student Research Challenge 2026
[DATE: submission date]

> DRAFT. Text in `[RESULT: …]` and `[PLACEHOLDER: …]` brackets depends on the confirmatory runs and is filled in after `predict.py evaluate`. Every other sentence is meant to stay as written unless the data contradict it.

## Abstract

This preregistered study tests a memory-bandwidth model of large language model (LLM) token generation when the layers are split between a graphics processing unit (GPU) and system RAM. At batch size 1, generating a token reads every weight once, so memory bandwidth sets the speed. When a model does not fit in an 8 GB GPU, llama.cpp offloads only some layers, and speed is commonly expected to grow linearly with the share offloaded. I test an additive alternative: time per token is the bytes read from each memory over its bandwidth, plus a fixed cost per layer. Bandwidths come from independent micro-benchmarks, per-layer costs are calibrated only on fully resident configurations, and predictions for partial-offload sweeps of three Qwen2.5 models were committed before the sweeps ran. On a laptop with an RTX 4060 Laptop GPU and DDR4-3200 memory, [RESULT: mean absolute percentage error (MAPE) of M1 per test model against the linear baseline; H1 verdict]. [RESULT: measured shortfall of tokens/s below the linear baseline at the half point; H2 verdict]. [RESULT: where residuals above 10 % occur; H3 verdict]. [RESULT: share of the largest residuals explained by GPU power-state selection, and the effect of the maximum-performance driver setting at ngl 1].

## 1 Introduction

At batch size 1, an LLM produces each token by multiplying one activation vector with every weight matrix. Each weight is used once per token, so loading the weights dominates the time [1], [2]. In roofline terms, decoding sits far to the left of the ridge point: attainable speed is memory bandwidth times arithmetic intensity, not peak compute [3]. It is a direct case of the memory wall [4], [5, ch. 2].

On consumer laptops this meets a hard limit. An 8 GB GPU, of which about 7.1 GB is usable, holds a 7-billion-parameter model at 8-bit precision only at the edge of its memory and cannot hold a 14-billion-parameter model at 4-bit precision. llama.cpp [6] handles this with partial offload: the option `-ngl n` places n layer units in video memory (VRAM) and keeps the rest in system RAM, which the central processing unit (CPU) reads at a fraction of the GPU's bandwidth.

The naive expectation is that tokens per second (t/s) grows linearly with the fraction of layers on the GPU. Amdahl's argument predicts otherwise [7]: the part that stays on the slow device bounds the total time, so speed stays low until most of the model has moved. An additive model expresses this directly, but a split model also pays costs that bandwidth terms do not contain: device synchronisation, data transfers, different kernels on the two devices, and the VRAM limit itself.

My research question is: on one laptop, does an additive two-bandwidth model, calibrated only on configurations that sit fully on one device, predict llama.cpp token-generation speed under partial GPU offload, and where does it fail?

The contribution is narrow: (1) a preregistered out-of-sample test of the additive model against a linear-speedup baseline and an overlap model, with independently measured bandwidths; (2) a separation of configurations that exceed GPU memory from configurations the model predicts badly; (3) a test of residual mechanisms named before the confirmatory runs, mainly GPU power-state selection by the driver.

## 2 Background and related work

**Layer offload in llama.cpp b12224.** A model with n_layer transformer blocks has N = n_layer + 1 offloadable units: the blocks and an output unit (output norm and matrix). Unit i goes to the GPU when i ≥ N − n, so the output unit moves first [6]: `-ngl 1` offloads only the output matrix, the largest single tensor (579 MB for Qwen2.5-7B at 8 bits), and full offload needs n ≥ N. The input embedding stays in host memory and one row of it is read per token [8]. Each layer's key-value (KV) cache sits on that layer's device. I checked these rules against verbose logs on my machine (`docs/DESIGN_NOTES.md`). At batch size 1 the CPU and GPU parts run one after the other; a CUDA maintainer reported that running them in parallel was slower because of synchronisation [9].

**Evidence for a non-linear curve.** The llama-bench documentation shows a 2023 sweep of LLaMA 7B: 13.45 t/s at ngl 10, 54.78 t/s at ngl 32 and 131.66 t/s at full offload [10]. In that code version the last steps also moved the KV cache, so the numbers do not transfer to b12224. Yildiz et al. swept 0 to 100 % of layers on the GPU in Ollama, which builds on llama.cpp, and found that decode throughput does not scale linearly with that share; they describe the curves without testing a model [11]. The llama.cpp documentation and issue reports cited here are not peer-reviewed.

**Cost models.** If the two parts run in sequence, their times add, as in Wulf and McKee's access-time model [4]; if they overlap, only the slower part counts. PowerInfer places neurons with a cost of weight bytes over device bandwidth plus a profiled per-layer synchronisation cost [12]. FlexGen overlaps transfers and compute and takes their maximum [13]. ATSInfer schedules tensors on laptops from measured operator latencies and reports that time per token varies with thermal state and background load [14].

**Gap.** That batch-1 decoding is bandwidth-bound and that the slow part bounds the total are established [3], [1], [7]. Hybrid systems use bytes-over-bandwidth costs to make placement decisions but do not report how well these costs predict speed. I found no study that tests an additive two-bandwidth model, calibrated only on fully resident configurations, as an out-of-sample predictor for partial `-ngl` points of plain llama.cpp, with predictions committed in advance, a linear baseline, and the errors located. The study is small (one laptop, one engine build, one model family); it turns an established idea into a falsifiable prediction.

## 3 Method

### 3.1 Models

For `-ngl n`, n_g = min(n, N) units run on the GPU and n_c = N − n_g on the CPU; B_gpu(n) and B_cpu(n) are the weight bytes read per token from each memory. The primary model is

$$t_{M1}(n) = \frac{B_{gpu}(n)}{BW_{gpu}} + \frac{B_{cpu}(n)}{BW_{cpu}} + n_c\,c_{cpu} + n_g\,c_{gpu}, \tag{1}$$

with per-unit costs c_cpu and c_gpu for kernel launches and synchronisation. The form was fixed from pilot data (Section 4.1). M2 adds one hand-off of activations at the CPU/GPU boundary:

$$t_{M2}(n) = t_{M1}(n) + d\,\mathbb{1}[0 < n_g < N], \tag{2}$$

where d, half the measured mean round trip of an activation vector to the GPU and back, is never fitted. One crossing suffices because the generation graph has two backend changes at full offload as well as in a split. The overlap alternative keeps all parameters:

$$t_{M3}(n) = \max\!\left(\frac{B_{gpu}(n)}{BW_{gpu}}, \frac{B_{cpu}(n)}{BW_{cpu}}\right) + n_c\,c_{cpu} + n_g\,c_{gpu}. \tag{3}$$

M3 equals M1 on one device, so only splits separate them. The baseline interpolates tokens/s linearly between the M1-predicted endpoints, so it is also out of sample (a measured-endpoint version is secondary):

$$r_{LIN}(n) = r(0) + \frac{n_g}{N}\big(r(N) - r(0)\big), \qquad r = 1/t_{M1}. \tag{4}$$

### 3.2 Independent inputs

BW_gpu and BW_cpu are medians of 10 runs of read-only kernels over 1 GiB: a PyTorch reduction on the GPU, and a STREAM-style kernel [15], [16] in Numba with 6 threads pinned to one logical CPU per performance core (P-core). Bytes per token come from the GGUF tensor table [17]: every block tensor once, the output matrix once on its device, and one embedding row on the CPU; for the tied-embedding 0.5B to 3B models [18], llama.cpp keeps a VRAM copy of the embedding matrix. The KV cache (under 1 % of the bytes) is left out. The counts match the buffer sizes in 50 verbose llama.cpp logs within 0.017 %. d is the mean of 1000 round trips per hidden size.

### 3.3 Platform and software

Table 1 lists hardware, software and measured inputs (Intel Core i7-13700H laptop, Windows 11, mains power, about 7100 of 8187 MiB VRAM free at load). All runs use the official llama.cpp b12224 CUDA 12.4 build, also at ngl 0; the CPU-only build repacks 4-bit weights for different CPU kernels.

### 3.4 Experimental design

*Calibration:* Qwen2.5-Instruct 0.5B, 1.5B, 3B and 7B in the 4-bit Q4_K_M format, each CPU-only (ngl 0) and fully offloaded, in two sessions on different days. Only c_cpu and c_gpu are fitted (least squared relative error); a free-bandwidth fit is a diagnostic.

*Test:* `-ngl` sweeps of 7B in the 8-bit Q8_0 format (7.0 GiB read per token, at the VRAM limit), 14B Q4_K_M (8.0 GiB, beyond it) and 7B Q4_K_M (4.1 GiB, control), 55 configurations with fine steps at ngl 0 to 2 and near the VRAM limit. The control's endpoints are calibration configurations; only its splits are out of sample. Each test sweep is run in two sessions on different days (day1, day2); the preregistered evaluation uses the per-configuration mean of the two sessions, and the between-session difference is reported.

*Runs:* `llama-bench -t 6 -C 0x555 --cpu-strict 1 -p 0 -n 128 -r 5 -fa off -nopo 1`: 6 threads, one per P-core, 128 tokens without prompt, 5 repetitions after a warm-up, flash attention and operation offload off; order shuffled with a logged seed, runs 20 s apart.

*Intervention and diagnostics:* Test sweeps use the default driver power management, which users get. The intervention repeats nine configurations of each 7B model and the four GPU-only calibration points (re-fitting c_gpu) under the setting "Prefer maximum performance", verified by a memory clock of at least 8000 MHz at ngl 1. On 7B Q8_0, diagnostic D1 runs ngl 0 while another process keeps the GPU busy, and D2 runs ngl 1 and 14 with locked GPU clocks; each has a control in the same batch.

### 3.5 Controls

In the pilot, with the driver's system-memory fallback still enabled, 14B at full offload ran at 0.20 times the M1 prediction while VRAM use stayed at 7766 MiB; NVIDIA's 546.01 release notes record a related slowdown and link a workaround [19]. The fallback is now disabled for the llama.cpp executables (`env/NVIDIA_SETTINGS.md`), so a configuration that does not fit fails with an out-of-memory (OOM) error. [PLACEHOLDER: verification, e.g. "14B at full offload now fails with OOM".] Before each run, a configuration is labelled fits, borderline (within 256 MiB) or exceeds from its GPU weights, GPU KV cache and a 96 MiB compute allowance against the free VRAM at load. OOM runs mark a physical limit, not a prediction error: they are excluded from the error metrics and compared with the label. Runs that use over 200 MiB less VRAM than predicted are flagged and reported apart.

Further run controls (VRAM-use gate, clock and load loggers, thread pinning, the repeat rule for unstable runs) are listed in Appendix A.

### 3.6 Preregistration and hypotheses

Hypotheses, thresholds, overhead form and analysis are fixed in `PREREGISTRATION.md` [20], [21] (freeze commit [PLACEHOLDER: hash, date]); the predictions were committed before the first test run ([PLACEHOLDER: commit hash, date]). Pilot data never enter calibration or evaluation.

- **H1.** For each test model, M1's mean absolute percentage error (MAPE) over the out-of-sample configurations that fit in GPU memory is at least 5 percentage points below the linear baseline's.
- **H2.** At the configuration closest to half of the blocks on the GPU (ngl 15 for the 7B models, ngl 25 for 14B), measured t/s lies at least 25 % below the linear baseline.
- **H3.** M1 residuals above 10 % of the measured token time occur only in four pre-named regions: (a) ngl 1, only the output unit on the GPU; (b) a VRAM estimate within 256 MiB of the free memory at load; (c) the final step to full offload; (d) low GPU duty cycle, 0 < s ≤ 0.25, where s = (B_gpu/BW_gpu) / (B_gpu/BW_gpu + B_cpu/BW_cpu). Elsewhere residuals stay within ±10 %.

The main pre-named mechanisms are (i) GPU performance-state (P-state) selection at low duty cycle and (ii) a shared CPU/GPU power budget; (iii) to (v) (per-unit overhead differences, CPU kernel efficiency, transfer cost bounded by d) are in `PREREGISTRATION.md`, section 4. Region (d) and mechanisms (i) and (ii) were added after the pilot and before any confirmatory run.

### 3.7 Analysis

A configuration's measured value is the median over runs of llama-bench's mean time per token (with two sessions, their mean). The error e = (t_pred − t_meas)/t_meas is computed on time, not rate [22]; MAPE averages |e| over runs without OOM or fallback flag. The residual is t_meas − t_M1. For mechanism (i), the predicted extra time at a split configuration is

$$\Delta t_i = B_{gpu}\left(\frac{1}{BW_{gpu}(f_{mem})} - \frac{1}{BW_{gpu}}\right) + n_g\,c_{gpu}\left(\frac{f_{sm,peak}}{f_{sm}} - 1\right), \tag{5}$$

with BW_gpu(f_mem) = BW_gpu · f_mem / 8501 MHz, f_mem and f_sm the median memory and streaming-multiprocessor (SM) clocks during generation, and f_sm,peak from full offload. Mechanism (i) is supported where Δt_i explains at least half of the residual. The measured memory break point (largest ngl without OOM) is compared with the largest ngl labelled fits or borderline. Sensitivity analyses are reported in the repository.

## 4 Results

### 4.1 Pilot (excluded from confirmatory analysis)

A pilot on 2026-11-09 set the protocol. It measured BW_gpu = 260.1 GB/s (coefficient of variation (CV) 0.01 %) and BW_cpu = 39.0 GB/s on 6 P-cores (CV 4.8 %, the noisiest input). Per-unit costs were 65 µs (CPU) and 51 µs (GPU); this form had a leave-one-model-out MAPE of 5.6 %, against 6.8 % for one constant and 8.1 % for one constant per device. d was 21 µs (7B) and 24 µs (14B), under 0.1 % of a token. On 7B Q8_0, M1 was within 6.6 % at 7 of 9 sweep points. The exceptions were ngl 1, where t/s fell from 5.22 (ngl 0) to 4.16 (−20 %) and M1's token time was 24 % too short, and ngl 14, where it was 19 % too short. The linear baseline had a MAPE of 32 %, against 6.7 % for M1. In both places the GPU stayed in a low P-state: P8 with a 405 MHz memory clock at ngl 1, P4 with 6001 MHz at ngl 7 to 15, and full clocks (8501 MHz) only from about ngl 21. A second pilot session reproduced the pattern.

### 4.2 Inputs and calibration

[RESULT: Table 1, BW_gpu and BW_cpu (median, CV, n = 10), d for hidden sizes 3584 and 5120, fitted c_cpu and c_gpu, free-fit bandwidth efficiency, calibration MAPE and the largest calibration residual.]

### 4.3 Out-of-sample accuracy (H1)

[RESULT: Figure 1, measured t/s (median and interquartile range (IQR) over runs) against ngl for the three test models with M1, M2, M3 and the linear baseline. Table 2, MAPE per model and method, and the H1 verdict per model with the margin in percentage points.] [RESULT: one sentence on M2 versus M1 (expected difference < 0.1 %).] [RESULT: M3 error at mid-sweep. A large under-prediction of token time by M3 indicates sequential execution, as M1 assumes.]

### 4.4 The linear intuition at the half point (H2)

[RESULT: measured and baseline t/s at ngl 15 (7B Q8_0, 7B Q4_K_M) and ngl 25 (14B), shortfall in %, H2 verdict; same with measured endpoints.]

### 4.5 Where the model breaks (H3)

[RESULT: Figure 2, M1 residual (%) against ngl with regions (a) to (d) shaded. Count of residuals above 10 % inside and outside the regions; H3 verdict.] [RESULT: step to full offload: predicted jump M1(N−1) → M1(N) against the measured jump.] [RESULT: memory break point per model, predicted against measured; OOM runs and fallback flags against the pre-run labels.]

### 4.6 Mechanism checks

[RESULT: Figure 3, median memory clock, SM clock and P-state against ngl for 7B Q8_0. Δt_i from Eq. (5) and the fraction of each residual it explains.] [RESULT: Figure 4, maxperf against default at ngl 0, 1, 2 and 15. Preregistered predictions: the ngl 0 → 1 drop disappears; ngl 1 becomes faster than ngl 0 by about B_out(1/BW_cpu − 1/BW_gpu) ≈ 12.6 ms per token (7B Q8_0); M1 residuals at ngl 1 and 15 fall within ±10 %. State which held.] [RESULT: D1, change of ngl 0 throughput with a busy GPU against 2 × CV; D2, ngl 1 and 14 with locked clocks.]

### 4.7 Deviations from the preregistration

[PLACEHOLDER: list every deviation, or "None".]

## 5 Discussion

### 5.1 Where the model holds and where it does not

[RESULT: two or three sentences: regions where M1 is within ±10 %, regions where it fails, and how much of the failure the named mechanisms explain.]

### 5.2 GPU power management: confound and finding

The pilot suggests that the largest errors do not come from the CPU/GPU hand-off. At ngl 1 the GPU holds only the output matrix and is idle for most of each token, so the driver keeps its memory clock at 405 MHz, 4.8 % of the clock under load. Reading the 579 MB matrix then takes about 47 ms instead of 2 ms, close to the 58 ms by which M1 was too fast, while d is about 2800 times smaller than that residual. [RESULT: confirm or reject with Section 4.6.] If the confirmatory data agree, M1 is right about memory traffic but wrong about the bandwidth the driver makes available, and a model calibrated at full clocks needs a power-state input. In the pilot, a busy GPU lowered the P-core clock by 17 % but CPU-only throughput by only 2.2 %, as expected for memory-bound decoding. [RESULT: D1 confirmatory.]

### 5.3 Why the linear intuition fails

Under M1, time falls roughly linearly as layers move, so t/s rises slowly at first and steeply near full offload. With the pilot bandwidth ratio of about 6.7 and overhead ignored, half of the bytes on the GPU gives less than twice the CPU-only speed, while the linear baseline expects almost four times. The H2 shortfall is therefore mostly predicted by M1 itself; [RESULT: how much of the measured shortfall M1 accounts for].

### 5.4 Implications for users of 8 GB GPUs

[RESULT: practical rule, e.g. whether low ngl values are slower than CPU-only under default power management, and from which GPU share offload pays.] Partial offload helps little until most of the model is on the GPU, and the driver's power setting can matter as much as the layer count.

### 5.5 Limitations

The study covers one laptop, one engine build (b12224), one dense model family (Qwen2.5) and two quantisation formats. It measures token generation only, with no prompt and a 256-cell context; longer contexts add KV-cache reads that the model leaves out. The Windows Display Driver Model (WDDM) reserves part of VRAM and may manage memory and power differently from Linux drivers. Driver power management is both a confound and a result; the sweeps keep the default and the intervention isolates it. CPU bandwidth has a CV of about 5 % and enters CPU-dominated configurations almost fully. Clock samples every 200 ms are coarse compared with a GPU phase of a few milliseconds.

## 6 Conclusion

[RESULT: answer to the research question in two sentences, with the M1 and baseline MAPE.] [RESULT: where the model fails and the supported mechanism.] An additive two-bandwidth model is a useful first estimate only if the bandwidths it assumes are the ones the hardware runs at; on this laptop the driver's power management decides that. [RESULT: adjust this sentence if the mechanism is not supported.]

## Declaration of generative AI use

I used Claude Fable 5.1 and Claude Opus 5.5 (Anthropic), through Claude Code, under my direction, to discuss the experimental design, to write and debug the measurement and analysis scripts, to assist the literature search and to edit the language of this paper. The assistant launched the scripts on my laptop under my direction; all measurements come from my laptop. I opened and checked every cited source before submission, tested the code, checked the reported calculations and take responsibility for the content. Details are in `paper/AI_DECLARATION.md` in the repository.

## Data and code availability

Code, raw logs, byte tables, committed predictions and figures: [PLACEHOLDER: public repository URL], commit [PLACEHOLDER: hash]. The preregistration is `PREREGISTRATION.md` (freeze commit [PLACEHOLDER: hash]). Model files are identified by SHA-256 in `models.json` and are not redistributed; the Qwen2.5 models are under the Apache License 2.0 [23], except 3B, which is under the Qwen Research License [24]. Code is MIT-licensed.

## Appendix A: Run controls

A confirmatory batch stops if over 1500 MiB of VRAM are in use before a run. Loggers on the efficiency cores record GPU clocks, P-state, power, utilisation and per-core CPU clock every 200 ms. Threads are pinned because the thread count can change partial-offload speed threefold (user report) [25]. A run with a CV above 3 % over its repetitions is repeated once, then flagged.

## References

[1] R. Pope *et al.*, "Efficiently scaling Transformer inference," in *Proc. Mach. Learn. Syst. (MLSys)*, vol. 5, 2023. [Online]. Available: https://arxiv.org/abs/2211.05102

[2] Z. Yuan *et al.*, "LLM inference unveiled: Survey and roofline model insights," 2024, *arXiv:2402.16363*.

[3] S. Williams, A. Waterman, and D. Patterson, "Roofline: An insightful visual performance model for multicore architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65–76, Apr. 2009, doi: 10.1145/1498765.1498785.

[4] W. A. Wulf and S. A. McKee, "Hitting the memory wall: Implications of the obvious," *ACM SIGARCH Comput. Archit. News*, vol. 23, no. 1, pp. 20–24, Mar. 1995, doi: 10.1145/216585.216588.

[5] J. L. Hennessy and D. A. Patterson, *Computer Architecture: A Quantitative Approach*, 6th ed. Cambridge, MA, USA: Morgan Kaufmann, 2019.

[6] G. Gerganov *et al.*, "llama.cpp," release b12224 (commit 806b3c2), Nov. 9, 2026. [Online]. Available: https://github.com/ggml-org/llama.cpp/releases/tag/b12224

[7] G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," in *Proc. AFIPS Spring Joint Comput. Conf.*, Atlantic City, NJ, USA, Apr. 1967, vol. 30, pp. 483–485, doi: 10.1145/1465482.1465560.

[8] "Eval bug: Decreased performance because of input layers on CPU for AMD Strix Halo," issue #25700, *ggml-org/llama.cpp*, GitHub, Jul. 15, 2026. [Online]. Available: https://github.com/ggml-org/llama.cpp/issues/25700 (accessed Nov. 9, 2026).

[9] J. Gäßler, comments on issue #4667, "Make MoE offloading offload real layers rather than groups of layers," *ggml-org/llama.cpp*, GitHub, Dec. 28–29, 2023. [Online]. Available: https://github.com/ggml-org/llama.cpp/issues/4667 (accessed Nov. 9, 2026).

[10] llama.cpp contributors, "llama-bench," README, in *llama.cpp* release b12224, section "Different numbers of layers offloaded to the GPU." [Online]. Available: https://github.com/ggml-org/llama.cpp/blob/b12224/tools/llama-bench/README.md (accessed Nov. 9, 2026).

[11] M. Yildiz, P. Spadaccino, A. Rolich, F. Cuomo, and A. Baiocchi, "Towards multi-model LLM schedulers: Empirical insights into offloading and preemption," 2026, *arXiv:2605.19593*.

[12] Y. Song, Z. Mi, H. Xie, and H. Chen, "PowerInfer: Fast large language model serving with a consumer-grade GPU," in *Proc. ACM SIGOPS 30th Symp. Operating Syst. Princ. (SOSP)*, Austin, TX, USA, 2024, pp. 590–606, doi: 10.1145/3694715.3695964.

[13] Y. Sheng *et al.*, "FlexGen: High-throughput generative inference of large language models with a single GPU," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, ser. PMLR, vol. 202, 2023, pp. 31094–31116.

[14] Y. Liu, H. Ye, M. Li, and W.-J. Li, "Automated tensor scheduling for hybrid CPU-GPU LLM inference on consumer devices," 2026, *arXiv:2607.10183*.

[15] J. D. McCalpin, "Memory bandwidth and machine balance in current high performance computers," *IEEE Comput. Soc. Tech. Committee Comput. Archit. (TCCA) Newsl.*, pp. 19–25, Dec. 1995.

[16] J. D. McCalpin, "STREAM: Sustainable memory bandwidth in high performance computers," Univ. Virginia, Charlottesville, VA, USA, continually updated tech. rep., 1991–2007. [Online]. Available: http://www.cs.virginia.edu/stream/

[17] ggml-org, "GGUF," *ggml* documentation, docs/gguf.md, commit cd6d2b7, Nov. 8, 2026. [Online]. Available: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

[18] Qwen Team, A. Yang *et al.*, "Qwen2.5 technical report," 2024, *arXiv:2412.15115*.

[19] NVIDIA Corporation, "Release 545 driver for Windows, version 546.01: Release notes," RN-08399-546.01_v01, Oct. 31, 2023. [Online]. Available: https://us.download.nvidia.com/Windows/546.01/546.01-win11-win10-release-notes.pdf

[20] B. A. Nosek, C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, "The preregistration revolution," *Proc. Natl. Acad. Sci. USA*, vol. 115, no. 11, pp. 2600–2606, 2018, doi: 10.1073/pnas.1708274114.

[21] N. A. Ernst and M. T. Baldassarre, "Registered reports in software engineering," *Empirical Softw. Eng.*, vol. 28, no. 2, Art. no. 55, 2023, doi: 10.1007/s10664-022-10277-5.

[22] T. Hoefler and R. Belli, "Scientific benchmarking of parallel computing systems: Twelve ways to tell the masses when reporting performance results," in *Proc. Int. Conf. High Perform. Comput., Netw., Storage Anal. (SC)*, Austin, TX, USA, 2015, pp. 1–12, doi: 10.1145/2807591.2807644.

[23] Qwen, "Qwen2.5-7B-Instruct-GGUF," Hugging Face model card, Apache License 2.0. [Online]. Available: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF (accessed Nov. 9, 2026).

[24] Alibaba Cloud, "Qwen RESEARCH LICENSE AGREEMENT," Sep. 19, 2024. [Online]. Available: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE (accessed Nov. 9, 2026).

[25] "How many tokens per second?," discussion #9, *TheBloke/Mixtral-8x7B-v0.1-GGUF*, Hugging Face, Dec. 2023. [Online]. Available: https://huggingface.co/TheBloke/Mixtral-8x7B-v0.1-GGUF/discussions/9 (accessed Nov. 9, 2026).
