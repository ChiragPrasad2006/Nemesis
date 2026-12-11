"""Command line entry point: ``python -m boxing_sim generate``."""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="boxing_sim", description="2D boxing simulator + dataset generator")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="simulate bouts and export training windows")
    gen.add_argument("--bouts", type=int, default=30000)
    gen.add_argument("--out", default="data")
    gen.add_argument("--seed", type=int, default=1234)
    gen.add_argument("--workers", type=int, default=0, help="0 = cpu_count - 1")
    gen.add_argument("--debug-bouts", type=int, default=20)
    gen.add_argument("--max-windows-per-bout", type=int, default=0)
    gen.add_argument("--chunk-size", type=int, default=100)
    gen.add_argument("--quiet", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        from .dataset import generate

        generate(
            out_dir=args.out,
            bouts=args.bouts,
            seed=args.seed,
            workers=args.workers,
            debug_bouts=args.debug_bouts,
            max_windows_per_bout=args.max_windows_per_bout,
            chunk_size=args.chunk_size,
            progress=not args.quiet,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
