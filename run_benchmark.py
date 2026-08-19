#!/usr/bin/env python
"""Run systems A, B and C over the benchmark and write results/.

Sequential by design: two 14B contexts at once thrash an 18GB machine that is
already swapping. Each system is independently resumable — only successfully
completed tasks are skipped — so an interrupted pass costs the remainder, not
the whole run.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import llm            # noqa: E402
import system_a       # noqa: E402
import system_b       # noqa: E402
import system_c       # noqa: E402

SYSTEMS = {"a": system_a, "b": system_b, "c": system_c}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="abc",
                    help="which systems to run, e.g. 'bc'")
    ap.add_argument("--model", default=llm.DEFAULT_LOCAL_MODEL)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "gemini"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--think", action="store_true",
                    help="enable reasoning (much slower; see Limitations)")
    args = ap.parse_args()

    kw = ({} if args.backend == "gemini"
          else {"think": None if args.think else False, "num_predict": 2048})
    started = time.monotonic()
    summary = []

    for key in args.systems:
        mod = SYSTEMS.get(key)
        if mod is None:
            print(f"unknown system {key!r}", file=sys.stderr)
            return 2
        provider = llm.default_provider(model=args.model, cache=True,
                                        backend=args.backend, **kw)
        print(f"\n=== system {key.upper()} "
              f"{time.strftime('%H:%M:%S')} ===", flush=True)
        stats = mod.run(provider, limit=args.limit)
        summary.append((key.upper(), stats))
        print(f"=== system {key.upper()} done in {stats['wall_s']}s ===",
              flush=True)

    print(f"\n{'system':<8}{'tasks':>7}{'errors':>8}{'llm_calls':>11}"
          f"{'tool_calls':>12}{'retries':>9}{'tokens':>10}{'wall_s':>9}")
    for name, s in summary:
        print(f"{name:<8}{s.get('run', 0):>7}{s.get('errors', 0):>8}"
              f"{s.get('llm_calls', s.get('api_calls', 0)):>11}"
              f"{s.get('tool_calls', 0):>12}{s.get('retries', 0):>9}"
              f"{s.get('tokens', 0):>10,}{s.get('wall_s', 0):>9}")
    print(f"\nALL COMPLETE in {(time.monotonic() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
