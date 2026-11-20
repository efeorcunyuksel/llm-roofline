# This batch did NOT run under the maxperf driver profile

The import of `env/llama-bench_maxperf.nip` before this batch failed: Profile
Inspector asked for elevation and nobody was at the machine ("operation
cancelled by the user"). The driver profile therefore stayed at the default
(power management mode 5). `condition_check.json` says "verified: true" only
because, in the machine state of 17-20 November, the GPU idles in P0 with a
memory clock of 8001 MHz under the default profile as well, which meets the
8000 MHz threshold. The check cannot tell the two profiles apart in this state.

These 22 runs are default-profile runs. They are not used as the maxperf
condition and not used for H1-H3.
