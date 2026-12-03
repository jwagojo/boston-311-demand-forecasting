# Run the study in order, using the existing scripts.
#
# prepare_data -> build_features -> baselines -> train -> citywide -> evaluate
#
# This does not reimplement those steps, and it does not look at the 2025 test
# scores to choose a model. src.evaluate runs last and only loads the saved models.
# The 2026 check and the next-week forecast are separate commands.
#
# Run from the repository root:  python -m src.pipeline

from __future__ import annotations

import sys

from . import baselines as BL
from . import build_features as B
from . import citywide as W
from . import evaluate as E
from . import prepare_data as P
from . import train as T

STEPS = (
    ("prepare_data", P.main),
    ("build_features", B.main),
    ("baselines", BL.main),
    ("train", T.main),
    ("citywide", W.main),
    ("evaluate", E.main),
)


def main() -> int:
    for name, step in STEPS:
        print(f"\n=== python -m src.{name} ===", flush=True)
        result = step()
        if result not in (None, 0):
            print(f"ERROR: src.{name} failed with status {result}.", file=sys.stderr)
            return int(result)
        print(f"=== src.{name} finished ===", flush=True)
    print("\nPipeline finished. Test scores were not used to select a model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())