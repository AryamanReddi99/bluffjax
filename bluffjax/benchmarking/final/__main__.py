"""Command line of the final evaluation (bluffjax/benchmarking/final/__init__.py)."""

import sys

from bluffjax.benchmarking.final import aggregate, checkpoints, jobs

USAGE = "usage: python -m bluffjax.benchmarking.final {plan,evaluate,aggregate,bundle} ..."


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("plan", "evaluate", "aggregate", "bundle"):
        sys.exit(USAGE)
    command, rest = argv[0], argv[1:]
    if command == "plan":
        jobs.main(rest)
    elif command == "evaluate":
        checkpoints.main(rest)
    elif command == "aggregate":
        if len(rest) != 2:
            sys.exit("usage: python -m bluffjax.benchmarking.final aggregate MANIFEST OUT_DIR")
        summary = aggregate.aggregate(*rest)
        print(f"wrote {rest[1]}/summary/; missing: "
              + ", ".join(f"{k} {len(v)}" for k, v in summary["missing"].items()))
    else:
        if len(rest) != 3:
            sys.exit("usage: python -m bluffjax.benchmarking.final bundle MANIFEST OUT_DIR DEST")
        aggregate.bundle(*rest)


if __name__ == "__main__":
    main(sys.argv[1:])
