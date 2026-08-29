#!/usr/bin/env python
"""Run one Qwen3.5 backend policy on the vendored model in a fresh process."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from trkernels.bench.qwen35 import (
    ALLOWED_BACKENDS,
    DEFAULT_BACKENDS,
    run_benchmark,
    run_parity,
    run_smoke,
    write_result,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select Qwen3.5 convolution and delta-rule backends per phase."
    )
    parser.add_argument("--mode", choices=("smoke", "parity", "benchmark"), required=True)
    parser.add_argument(
        "--prefill-conv",
        choices=ALLOWED_BACKENDS["prefill_conv"],
        default=DEFAULT_BACKENDS["prefill_conv"],
    )
    parser.add_argument(
        "--prefill-delta",
        choices=ALLOWED_BACKENDS["prefill_delta"],
        default=DEFAULT_BACKENDS["prefill_delta"],
    )
    parser.add_argument(
        "--decode-conv",
        choices=ALLOWED_BACKENDS["decode_conv"],
        default=DEFAULT_BACKENDS["decode_conv"],
    )
    parser.add_argument(
        "--decode-delta",
        choices=ALLOWED_BACKENDS["decode_delta"],
        default=DEFAULT_BACKENDS["decode_delta"],
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--decode-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        backends = {
            "prefill_conv": args.prefill_conv,
            "prefill_delta": args.prefill_delta,
            "decode_conv": args.decode_conv,
            "decode_delta": args.decode_delta,
        }

        if args.mode == "smoke":
            result = run_smoke(backends, model_path=args.model_path)
        elif args.mode == "parity":
            result = run_parity(
                backends,
                model_path=args.model_path,
                decode_steps=args.decode_steps if args.decode_steps is not None else 2,
            )
        else:
            result = run_benchmark(
                backends,
                model_path=args.model_path,
                decode_steps=args.decode_steps if args.decode_steps is not None else 64,
                warmup_steps=args.warmup_steps,
                rounds=args.rounds,
            )

        output = args.output
        if output is None:
            output = REPO_ROOT / "results" / (
                f"qwen35_decode_{args.mode}_{args.prefill_conv}_{args.prefill_delta}"
                f"_{args.decode_conv}_{args.decode_delta}.json"
            )
        path = write_result(result, output)
        print(f"wrote {path}")
        if args.mode == "parity":
            print(f"parity passed: {result['correctness']['passed']}")
            return 0 if result["correctness"]["passed"] else 2
        if args.mode == "smoke":
            print(f"smoke finite logits: {result['smoke']['finite_logits']}")
        else:
            timing = result["timing"]
            print(f"prefill: {timing['prefill_hip_ms_median']:.3f} ms (HIP median)")
            print(
                "decode: "
                f"{timing['decode_per_token_hip_ms_median']:.3f} ms/token (HIP median)"
            )
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI must turn optional-backend errors into one line
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
