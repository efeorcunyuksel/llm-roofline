# Declaration of generative AI and AI-assisted technologies

Author: Efe Orçun Yüksel (student ID 81051). Paper: "Does a two-bandwidth memory
model predict llama.cpp decoding speed under partial GPU offload?"

The manuscript (`paper/paper.md`, section "Declaration of Generative AI Use")
contains a short version of this statement. This file gives the details.

## Tool

- **Claude** (Anthropic), mainly the models Claude Fable 5.1 and Claude Opus 5.5,
  used through **Claude Code**, a command-line agent that reads and writes files
  and runs commands on the author's computer. Its web search and page-fetch
  functions were used for the literature search.
- No other generative AI tool was used.

## What the assistant did

The use was extensive. The assistant:

1. **Planned the study** with the author: the additive model and its
   alternatives, the calibration/test split, the pilot, the preregistered
   hypotheses, thresholds and controls, and the deviation notes in
   `PREREGISTRATION.md`.
2. **Wrote the code**: all measurement scripts (micro-benchmarks, benchmark
   runner, loggers), the byte-counting script, and the fitting, evaluation,
   analysis and plotting scripts, with their tests.
3. **Ran the measurements**: it launched and monitored the measurement sessions
   on the author's laptop, including sessions that ran while the author was
   away from the machine. The failed import of the maximum-performance driver
   profile (paper, Section 3.6) happened in such a session.
4. **Analysed the data**: evaluation, statistics, figures and
   `data/processed/RESULTS_SUMMARY.md`.
5. **Searched the literature**: found candidate sources and checked their
   bibliographic data against Crossref, arXiv, GitHub and publisher pages.
6. **Wrote the text**: drafted and edited the manuscript and the repository
   documentation.

## What the author did

- Chose the topic, which the course coordinator approved.
- Owns the laptop on which all measurements were taken; raw logs are in
  `data/raw/`.
- Reviewed the manuscript and takes full responsibility for the content of the
  paper, the code and the data.
