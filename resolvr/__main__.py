"""Command line: python -m resolvr {generate,train,resolve,demo}."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from . import pipeline, synth
from .matcher import Matcher
from .records import read_records, write_records


def _generate(args: argparse.Namespace) -> None:
    records = synth.generate(args.entities, seed=args.seed)
    write_records(args.out, records)
    print(f"wrote {len(records)} records for {args.entities} entities to {args.out}")


def _train(args: argparse.Namespace) -> None:
    matcher = pipeline.fit(read_records(args.input))
    matcher.save(args.model)
    print(f"saved model to {args.model} (threshold {matcher.threshold:.2f})")
    for name, weight in matcher.explain().items():
        print(f"  {name:<20} {weight:+.2f}")


def _resolve(args: argparse.Namespace) -> None:
    records = read_records(args.input)
    result = pipeline.resolve(records, Matcher.load(args.model))
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["record_id", "cluster_id"])
        for i, group in enumerate(result.groups):
            writer.writerows([record_id, f"C{i:06d}"] for record_id in group)
    _report(records, result)


def _demo(args: argparse.Namespace) -> None:
    """Train on one synthetic dataset, resolve a different one, print the scores."""
    matcher = pipeline.fit(synth.generate(args.entities, seed=1))
    test = synth.generate(args.entities, seed=2)
    _report(test, pipeline.resolve(test, matcher))


def _report(records: list, result: pipeline.Resolution) -> None:
    b = result.blocking
    print(f"records            {len(records)}")
    print(f"entities found     {len(result.groups)}")
    print(
        f"pairs scored       {b.candidates:,} of {b.total_pairs:,} "
        f"(reduction ratio {b.reduction_ratio:.4f})"
    )
    print(f"time               {result.seconds:.2f}s")
    if any(r.entity_id for r in records):
        s = pipeline.evaluate(records, result.groups)
        print(f"pair completeness  {b.pair_completeness:.3f}")
        print(f"precision          {s.precision:.3f}")
        print(f"recall             {s.recall:.3f}")
        print(f"F1                 {s.f1:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="resolvr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a synthetic labelled dataset")
    gen.add_argument("--entities", type=int, default=2000)
    gen.add_argument("--seed", type=int, default=7)
    gen.add_argument("--out", type=Path, required=True)
    gen.set_defaults(run=_generate)

    tr = sub.add_parser("train", help="train a matcher on a labelled CSV")
    tr.add_argument("--input", type=Path, required=True)
    tr.add_argument("--model", type=Path, default=Path("model.json"))
    tr.set_defaults(run=_train)

    res = sub.add_parser("resolve", help="cluster a CSV into entities")
    res.add_argument("--input", type=Path, required=True)
    res.add_argument("--model", type=Path, default=Path("model.json"))
    res.add_argument("--out", type=Path, default=Path("clusters.csv"))
    res.set_defaults(run=_resolve)

    demo = sub.add_parser("demo", help="train and evaluate on synthetic data")
    demo.add_argument("--entities", type=int, default=3000)
    demo.set_defaults(run=_demo)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
