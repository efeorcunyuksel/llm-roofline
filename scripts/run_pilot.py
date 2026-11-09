"""Run the pilot end-to-end: micro-benchmark repeats, then the pilot llama-bench set.

Everything goes to data/raw/pilot_<timestamp>/:
  micro/<name>_<i>.json     bw_gpu x10, bw_cpu 6 P-cores x10, 3 P-cores x10, split_overhead
  <batch_id>/               run_bench.py batch (phase "pilot", with load logs)
Pilot data are excluded from calibration and evaluation; they serve only to fix
the TBD thresholds and the overhead form (see PREREGISTRATION.md).

Usage: python scripts/run_pilot.py [--skip-micro] [--skip-bench] [--seed N] [--dry-run]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import run_bench  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, default=common.CONFIG_DIR / "pilot_plan.json")
    ap.add_argument("--skip-micro", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cooldown", type=float, default=20.0)
    ap.add_argument("--out-dir", type=Path, default=None, help="default data/raw/pilot_<timestamp>")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    plan = common.read_json(a.plan)
    out = a.out_dir or common.DATA_RAW / f"pilot_{common.stamp()}"
    print(f"pilot -> {out}  (estimated {plan.get('estimated_hours')})")
    if not a.skip_micro:
        for mb in plan["microbench"]:
            for i in range(mb["repeats"]):
                dest = out / "micro" / f"{mb['name']}_{i:02d}.json"
                cmd = [sys.executable, str(common.REPO_ROOT / mb["args"][0]), *mb["args"][1:],
                       "--out", str(dest)]
                print(" ".join(cmd))
                if a.dry_run:
                    continue
                rc = subprocess.run(cmd, cwd=common.REPO_ROOT).returncode
                if rc != 0:
                    print(f"{mb['name']} repeat {i} failed (rc {rc})", file=sys.stderr)
                time.sleep(3)
    if not a.skip_bench:
        args = ["--plan", str(a.plan), "--phase", "pilot", "--capture-load-log",
                "--cooldown", str(a.cooldown), "--out-dir", str(out)]
        if a.seed is not None:
            args += ["--seed", str(a.seed)]
        if a.dry_run:
            args.append("--dry-run")
        return run_bench.main(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
