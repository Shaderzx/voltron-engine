#!/usr/bin/env python3
"""Compare voltron dump-logits output with the PyTorch golden reference."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / ".cache/voltron-models"


class Results:
    def __init__(self):
        self.failures = 0

    def check(self, label, passed, details):
        if not passed:
            self.failures += 1
        print(f"  {'PASS' if passed else 'FAIL'} {label}: {details}", flush=True)

    def equal_ids(self, label, actual, expected):
        common_prefix = next(
            (i for i, (got, want) in enumerate(zip(actual, expected)) if got != want),
            min(len(actual), len(expected)),
        )
        match = actual == expected
        if match:
            details = f"{len(expected)} tokens"
        else:
            got = actual[common_prefix:common_prefix + 1]
            want = expected[common_prefix:common_prefix + 1]
            details = f"token {common_prefix}: got {got or 'EOF'}, expected {want or 'EOF'}"
        self.check(label, match, details)


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def dump_logits(args, ids, n_gen, path, mode, chunk=None):
    command = [
        str(args.engine.resolve()), "dump-logits",
        "--model", str(args.model),
        "--prompt-ids", ",".join(map(str, ids)),
        "--out", str(path),
        "--gen", str(n_gen),
        "--max-ctx", str(max(128, len(ids) + n_gen)),
        "--max-batch", "1",
        "--no-prefix-cache",
    ]
    if mode == "no_ngram":
        command.append("--no-ngram")
    if chunk is not None:
        command.extend(("--prefill-chunk", str(chunk)))
    for flag, value in (("--metallib", args.metallib), ("--tokenizer", args.tokenizer)):
        if value is not None:
            command.extend((flag, str(value)))
    subprocess.run(command, check=True)


def read_logits(path, dump, field="step0_logits_file"):
    filename = dump[field]
    file = path.parent / filename
    if file.suffix == ".npy":
        values = np.load(file, allow_pickle=False)
    else:
        if file.stat().st_size != 4 * dump["vocab_size"]:
            raise ValueError(f"{file}: binary size does not match the vocabulary size")
        values = np.fromfile(file, dtype="<f4")
    if values.ndim != 1 or values.size != dump["vocab_size"] or not np.isfinite(values).all():
        raise ValueError(f"{file}: expected {dump['vocab_size']} finite float logits, got shape {values.shape}")
    return values.astype(np.float64, copy=False)


def compare_full(label, actual, expected, args, results):
    if actual.shape != expected.shape or not np.isfinite(expected).all():
        raise ValueError(f"{label}: invalid golden logits shape {expected.shape} or non-finite values")
    expected = expected.astype(np.float64, copy=False)
    diff = np.abs(actual - expected)
    max_error = np.max(diff)
    rmse = np.sqrt(np.mean(np.square(diff)))
    denom = np.linalg.norm(actual) * np.linalg.norm(expected)
    cosine = np.clip(np.dot(actual, expected) / denom, -1.0, 1.0) if denom else float(np.array_equal(actual, expected))
    passes = max_error <= args.max_logit_error and rmse <= args.max_rmse and cosine >= args.min_cosine
    results.check(label, passes, f"max_abs={max_error:.6g}, rmse={rmse:.6g}, cosine={cosine:.8f}")


def compare_top(label, actual, ids, values, args, results):
    ids = np.asarray(ids, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if (ids.ndim != 1 or not 0 < ids.size <= actual.size or values.shape != ids.shape
            or np.any((ids < 0) | (ids >= actual.size)) or not np.isfinite(values).all()):
        raise ValueError(f"{label}: invalid golden top-k data")
    kth = np.partition(actual, actual.size - len(ids))[actual.size - len(ids)]
    tied_or_above = actual[ids] >= kth
    tolerated = actual[ids] >= kth - args.max_logit_error
    max_error = np.max(np.abs(actual[ids] - values))
    # Scores that differ only within the tolerance can change order at the top-k boundary.
    results.check(
        label, max_error <= args.max_logit_error and np.all(tolerated),
        f"top-{len(ids)} overlap={np.count_nonzero(tied_or_above)}/{len(ids)}, max_abs={max_error:.6g}",
    )


def compare_layers(dump, reference, mode, args, results):
    # The reference installs its capture hooks after the N-gram injection hooks.
    field = "post_ngram_layers" if mode == "with_ngram" else "pre_ngram_layers"
    actual = np.asarray(dump[field], dtype=np.float64)
    snapshots = reference["layer_snaps"]
    expected = np.asarray([
        [*snapshots[str(layer)][-1]["head16"], snapshots[str(layer)][-1]["norm"]]
        for layer in range(len(snapshots))
    ])
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"{field}: expected shape {expected.shape} and finite values, got {actual.shape}")
    diff = np.abs(actual - expected)
    head_errors = np.max(diff[:, :16], axis=1)
    worst = np.argmax(head_errors)
    norm_error = np.max(diff[:, 16] / np.maximum(np.abs(expected[:, 16]), 1.0))
    results.check(
        "layer snapshots",
        head_errors[worst] <= args.max_layer_error and norm_error <= args.max_layer_norm_relative_error,
        f"{len(expected)} layers, max_head_abs={head_errors[worst]:.6g} at layer {worst}, "
        f"max_norm_rel={norm_error:.6g}",
    )


def compare_run(args, golden_dir, work, mode, name, reference, results):
    print(f"{mode}/{name}", flush=True)
    ids = reference["prompt_ids"]
    generated = reference["greedy_ids"]
    directory = work / mode / name
    output = directory / "dump.json"
    if not args.compare_only:
        directory.mkdir(parents=True, exist_ok=True)
        dump_logits(args, ids, len(generated), output, mode)
    dump = read_json(output)
    results.equal_ids("prompt IDs", dump["prompt_ids"], ids)

    # Check exact greedy IDs; only an exact 0.0-margin PyTorch BF16 tie recorded in greedy_ties
    # is accepted at the first divergence step, and we still verify full teacher-forced logits
    # at both the tie step and the late step.
    actual_gen = dump["greedy_ids"]
    ties = reference.get("greedy_ties") or {}
    tie_step_verified = None
    if actual_gen == generated:
        results.equal_ids("greedy IDs", actual_gen, generated)
    else:
        first_diff = next(
            (i for i, (got, want) in enumerate(zip(actual_gen, generated)) if got != want),
            min(len(actual_gen), len(generated)),
        )
        tied_ids = ties.get(str(first_diff))
        if (first_diff < len(actual_gen) and first_diff < len(generated)
                and tied_ids and actual_gen[first_diff] in tied_ids and generated[first_diff] in tied_ids):
            tie_step_verified = first_diff
            results.check(
                "greedy IDs", True,
                f"exact prefix {first_diff}/{len(generated)}; token {first_diff} is an exact 0.0-margin "
                f"PyTorch BF16 tie {tied_ids} (got {actual_gen[first_diff]}, PyTorch picked {generated[first_diff]})",
            )
        else:
            results.equal_ids("greedy IDs", actual_gen, generated)

    compare_layers(dump, reference, mode, args, results)

    def compare_step(step, logits, top_ids, top_values, require_full=False):
        if top_ids is not None and top_values is not None:
            compare_top(f"step {step} top logits", logits, top_ids, top_values, args, results)
        full = golden_dir / f"logits{step}_{mode}_{name}.npy"
        if full.is_file():
            compare_full(f"step {step} full logits", logits, np.load(full, allow_pickle=False), args, results)
        elif require_full:
            raise FileNotFoundError(f"missing expected full-logit reference: {full}")

    compare_step(
        0, read_logits(output, dump),
        reference["step0_top16_ids"], reference["step0_top16_vals"],
        require_full=(name in ("math_nothink", "math_think")),
    )
    if reference.get("step1_top16"):
        top = reference["step1_top16"]
        first = generated[0]
        if "step1_logits_file" in dump and dump["greedy_ids"][:1] == [first]:
            step1 = read_logits(output, dump, "step1_logits_file")
        else:
            # Run the first golden token as a one-token chunk to measure the decode step
            # even if the engine took a different greedy branch or only dumps step zero.
            step1_output = directory / "step1" / "dump.json"
            if not args.compare_only:
                step1_output.parent.mkdir(parents=True, exist_ok=True)
                dump_logits(args, [*ids, first], 0, step1_output, mode, chunk=len(ids))
            step1_dump = read_json(step1_output)
            results.equal_ids("step 1 input IDs", step1_dump["prompt_ids"], [*ids, first])
            step1 = read_logits(step1_output, step1_dump)
        compare_step(1, step1, top["ids"], top["vals"], require_full=(name in ("math_nothink", "math_think")))

    if tie_step_verified is not None:
        tie_prefix = [*ids, *generated[:tie_step_verified]]
        tie_output = directory / f"step{tie_step_verified}" / "dump.json"
        if not args.compare_only:
            tie_output.parent.mkdir(parents=True, exist_ok=True)
            dump_logits(args, tie_prefix, 0, tie_output, mode)
        tie_dump = read_json(tie_output)
        results.equal_ids(f"step {tie_step_verified} tie input IDs", tie_dump["prompt_ids"], tie_prefix)
        compare_step(tie_step_verified, read_logits(tie_output, tie_dump), None, None, require_full=True)

    # Require late teacher-forced logit verification for every multi-step run (len(generated) > 2) and math_think!
    late = reference.get("late_top16")
    if late is None:
        if len(generated) > 2 or name == "math_think":
            raise ValueError(f"{mode}/{name}: missing required late_top16 golden reference")
    else:
        late_step = int(late["step"])
        late_prefix = [*ids, *generated[:late_step]]
        late_output = directory / f"step{late_step}" / "dump.json"
        if not args.compare_only:
            late_output.parent.mkdir(parents=True, exist_ok=True)
            dump_logits(args, late_prefix, 0, late_output, mode)
        late_dump = read_json(late_output)
        results.equal_ids(f"step {late_step} input IDs", late_dump["prompt_ids"], late_prefix)
        compare_step(late_step, read_logits(late_output, late_dump), late["ids"], late["vals"],
                     require_full=(name == "math_think"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "build/voltron")
    parser.add_argument("--model", type=Path, default=CACHE / "voltron-1.2-mini-bf16.vbin")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--metallib", type=Path)
    parser.add_argument("--golden", type=Path, default=ROOT / "benchmarks/golden_ref/golden_ref.json")
    parser.add_argument("--mode", choices=("both", "no_ngram", "with_ngram"), default="both")
    parser.add_argument("--case", action="append", help="golden case name, repeat to select multiple cases")
    parser.add_argument("--dumps", type=Path, help="directory for saved dumps")
    parser.add_argument("--compare-only", action="store_true", help="reuse dumps already saved in --dumps")
    parser.add_argument("--max-logit-error", type=float, default=0.5)
    parser.add_argument("--max-rmse", type=float, default=0.1)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-layer-error", type=float, default=0.15)
    parser.add_argument("--max-layer-norm-relative-error", type=float, default=0.05)
    args = parser.parse_args()
    if args.compare_only and args.dumps is None:
        parser.error("--compare-only requires --dumps")
    if not args.compare_only:
        if not args.engine.is_file():
            parser.error(f"engine executable not found: {args.engine}")
        if not args.model.exists():
            parser.error(f"model path not found: {args.model}")
    if args.golden.is_dir():
        args.golden /= "golden_ref.json"

    try:
        runs = read_json(args.golden)["runs"]
        modes = ("no_ngram", "with_ngram") if args.mode == "both" else (args.mode,)
        results = Results()
        with tempfile.TemporaryDirectory(prefix="voltron-parity-") as work:
            for mode in modes:
                for name in args.case or runs[mode]:
                    if name not in runs[mode]:
                        parser.error(f"unknown golden case {name!r} in {mode}")
                    compare_run(args, args.golden.parent, args.dumps or Path(work), mode, name, runs[mode][name], results)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Parity verification failed: {error}", file=sys.stderr)
        return 2
    print(f"{results.failures} failed comparisons" if results.failures else "All parity comparisons passed")
    return int(results.failures != 0)


if __name__ == "__main__":
    sys.exit(main())
