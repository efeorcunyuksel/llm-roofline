# CPU topology: i7-13700H (source: Coreinfo v4.02, raw output in `coreinfo.txt`)

1 socket, 1 NUMA node, 1 processor group, 20 logical CPUs.
L3: 24 MB shared by all cores. ISA: AVX2 + FMA + AVX-VNNI, no AVX-512.
llama.cpp CPU backend picks `ggml-cpu-alderlake.dll`.

| Physical core | Type | Logical CPUs | L1d / L1i | L2 |
|---|---|---|---|---|
| 0 | P (HT) | 0, 1 | 48 KB / 32 KB | 1 MB private |
| 1 | P (HT) | 2, 3 | 48 / 32 | 1 MB |
| 2 | P (HT) | 4, 5 | 48 / 32 | 1 MB |
| 3 | P (HT) | 6, 7 | 48 / 32 | 1 MB |
| 4 | P (HT) | 8, 9 | 48 / 32 | 1 MB |
| 5 | P (HT) | 10, 11 | 48 / 32 | 1 MB |
| 6-9 | E | 12, 13, 14, 15 | 32 KB / 64 KB each | 2 MB shared by the 4-core cluster |
| 10-13 | E | 16, 17, 18, 19 | 32 / 64 each | 2 MB shared by the 4-core cluster |

## Affinity masks (bit i = logical CPU i)

| Configuration | Logical CPUs | Hex mask |
|---|---|---|
| 6 P-cores, 1 thread per physical core | 0,2,4,6,8,10 | `0x555` |
| 3 P-cores, 1 thread per core | 0,2,4 | `0x15` |
| 3 P-cores, skipping CPU 0 (which often handles interrupts) | 2,4,6 | `0x54` |
| 1 P-core | 2 | `0x4` |
| All 12 P-core logical CPUs (HT on) | 0-11 | `0xFFF` |
| All 8 E-cores | 12-19 | `0xFF000` |
| E-cluster A (12-15) | 12-15 | `0xF000` |
| All 20 | 0-19 | `0xFFFFF` |

## How to use the masks
- llama-bench: `-t 6 -C 0x555 --cpu-strict 1`. Several masks can be passed comma-separated (`-C 0x15,0x555`).
  Without `--cpu-strict 1` the mask is only a hint. Default `-t` is 14 (the physical core count).
- Generic Windows: `cmd /c start /b /wait /affinity 555 llama-bench.exe ...` (hex without 0x).
- Windows' Thread Director can still move work between cores; for P-only runs, set the mask
  AND keep the High Performance / Best Performance power mode (see README).
