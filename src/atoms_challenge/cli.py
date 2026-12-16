"""See atoms-challenge --help for the full reproducible workflow."""

import argparse
import json

from .download import fetch
from .prepare import demo, particlelocseg, wei
from .run import evaluate, run_baselines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Can we trust the atoms? Challenge starter"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="Generate a tiny non-scientific offline fixture")
    p.add_argument("--out", default="data/prepared/demo")
    p = sub.add_parser("download", help="Fetch a checksum-pinned public source")
    p.add_argument(
        "--kind", choices=["experimental", "ladder", "training"], default="experimental"
    )
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--local-file", help="Validate and copy an existing source file")
    p.add_argument("--allow-large", action="store_true")
    p = sub.add_parser("prepare", help="Prepare a verified ParticleLocSeg pickle")
    p.add_argument("--source", required=True)
    p.add_argument(
        "--kind", choices=["experimental", "ladder", "training"], default="experimental"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--max-scenes", type=int)
    p.add_argument("--allow-large", action="store_true")
    p = sub.add_parser(
        "prepare-wei",
        help="Import an optional Wei download, experimental /raw images only",
    )
    p.add_argument("--source", required=True)
    p.add_argument(
        "--sha256",
        required=True,
        help="Expected checksum recorded at trusted download time",
    )
    p.add_argument("--out", required=True)
    for command in ["baseline", "evaluate"]:
        p = sub.add_parser(command)
        p.add_argument("--data", required=True)
        p.add_argument("--out", default="outputs/" + command)
        p.add_argument(
            "--split", choices=["train", "validation", "test"], default="test"
        )
        p.add_argument(
            "--tolerance",
            type=float,
            default=2.0,
            help="Matching radius in pixels, fixed before evaluation",
        )
        if command == "baseline":
            p.add_argument("--sigma", type=float, default=1.0)
            p.add_argument("--min-distance", type=int, default=4)
            p.add_argument("--threshold", type=float, default=0.25)
        else:
            p.add_argument("--predictions", required=True)
            p.add_argument("--method")
    args = parser.parse_args(argv)
    if args.command == "download":
        result = fetch(args.kind, args.raw_dir, args.local_file, args.allow_large)
    elif args.command == "prepare":
        result = particlelocseg(
            args.source, args.out, args.kind, args.max_scenes, args.allow_large
        )
    elif args.command == "prepare-wei":
        result = wei(args.source, args.out, args.sha256)
    elif args.command == "demo":
        result = demo(args.out)
    elif args.command == "baseline":
        result = run_baselines(
            args.data,
            args.out,
            args.split,
            args.tolerance,
            args.sigma,
            args.min_distance,
            args.threshold,
        )
    else:
        result = evaluate(
            args.data,
            args.predictions,
            args.out,
            args.split,
            args.tolerance,
            args.method,
        )
    print(json.dumps(result, indent=2) if isinstance(result, dict) else result)


if __name__ == "__main__":
    main()
