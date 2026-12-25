#!/usr/bin/env python3
"""Follow-up to compare.py: FIFO, the old aging rule with its default of 5 s, and the background share.

  FUGUE_OLD=PATH python3 bench/compare_share.py run --models DIR     about 50 minutes
  python3 bench/compare_share.py report results/compare-...

Load, passes and checks are those of compare.py, and so are the arguments. FUGUE_OLD is a CUDA build
of commit b8d7e84, the last one with --aging-ms (default ~/build/fugue/aging-b8d7e84/fugue).

Criteria fixed before the first run: with 16 and 32 background workers, the new rule has a median
TTFT p95 of at most 100 ms and a median background throughput at most 5 % below FIFO.
"""

import os
import sys
from pathlib import Path

import compare

OLD = Path(os.environ.get("FUGUE_OLD", Path.home() / "build/fugue/aging-b8d7e84/fugue"))
CAP = str(compare.CAP)

compare.__doc__ = __doc__
compare.CONFIGS.clear()  # changed in place, because main() and report() read this dict
compare.CONFIGS.update({
    "fugue-fifo": ("fugue", ["--slots", CAP, "--fifo"], ["--no-priority"]),
    "fugue-aging-5s": ("fugue", ["--slots", CAP, "--preempt", "--aging-ms", "5000"], []),
    "fugue-preempt": ("fugue", ["--slots", CAP, "--preempt"], []),
})
new_command = compare.command


def command(args, engine, extra):
    cmd, env = new_command(args, engine, extra)
    if "--aging-ms" in extra:
        cmd[0] = str(OLD)
    return cmd, env


compare.command = command

if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and not OLD.exists():
        sys.exit(f"missing: {OLD}; build commit b8d7e84 with the cuda preset and set FUGUE_OLD")
    sys.exit(compare.main())
