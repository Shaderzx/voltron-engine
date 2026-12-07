#!/usr/bin/env python3
"""Measure a running Voltron API and emit one JSONL record on stdout.

Use --max-ctx 262144 against a server started with the same context capacity
to include the 32K, 128K, and 256K retrieval tests. Token counts come from the
server. Counting requests use max_tokens=0 and do not populate the prefix cache.
"""
import argparse
import concurrent.futures
import datetime
import json
import random
import re
import secrets
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request


class Client:
    def __init__(self, base, model, timeout):
        self.base = base.rstrip("/")
        self.model = model
        self.timeout = timeout

    def request(self, prompt, limit, *, spec=False, cache=False, chat=False):
        body = dict(model=self.model, max_tokens=limit, temperature=0, seed=0,
                    speculative=spec, prefix_cache=cache, stream=False)
        if chat:
            body["messages"] = [{"role": "user", "content": prompt}]
            body["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            body["prompt"] = prompt
        endpoint = "/chat/completions" if chat else "/completions"
        request = urllib.request.Request(self.base + endpoint, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
            end = time.perf_counter()
            choice = data["choices"][0]
            text = choice["message"]["content"] if chat else choice["text"]
            usage = data["usage"]
            timings = data["timings"]
            count = usage["completion_tokens"]
            decode_ms = timings["predicted_ms"]
            flags = sanity(text) if limit else []
            return dict(text=text, flags=flags, start=start, end=end,
                        wall_s=end-start, prompt_tokens=usage["prompt_tokens"],
                        completion_tokens=count, finish_reason=choice["finish_reason"],
                        cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
                        prefill_ms=timings["prompt_ms"], ttft_ms=timings.get("ttft_ms"),
                        decode_ms=decode_ms, spec_drafted=timings.get("spec_drafted"),
                        spec_accepted=timings.get("spec_accepted"),
                        decode_tps=(count-1)*1000/decode_ms if count > 1 and decode_ms > 0 else None)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            detail = str(exc)
            if isinstance(exc, urllib.error.HTTPError):
                detail += " " + exc.read(1024).decode("utf-8", "replace")
            return dict(error=detail, flags=["request_failed"], start=start,
                        end=time.perf_counter())

    def count(self, text, chat=False):
        result = self.request(text, 0, chat=chat)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["prompt_tokens"]


def sanity(text):
    flags = []
    if not text or not text.strip():
        flags.append("empty_reply")
    words = re.findall(r"\w+|[^\w\s]", text or "")
    for width in range(6, min(32, len(words)//3) + 1):
        if any(words[i:i+width] == words[i+width:i+2*width] == words[i+2*width:i+3*width]
               for i in range(len(words)-3*width+1)):
            flags.append("repeated_shingle_loop")
            break
    return flags


def record(sample):
    return {k: v for k, v in sample.items() if k not in ("text", "start", "end")}


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def nonce(rng):
    return "%016x" % rng.getrandbits(64)


def decode_prompt(rng):
    name = nonce(rng)
    return (f"# Request {name}\n# Complete this Python module with six unit tests "
            "covering corner cases, each with a short explanatory comment.\n"
            "def clamp(value, lower, upper):\n"
            "    return max(lower, min(upper, value))\n\n"
            "def test_clamp_in_range():\n    assert clamp(5, 0, 10) == 5\n\n")


def serial(client, rng, reps, gen):
    samples = {"plain": [], "speculative": []}
    parity = []
    for rep in range(reps):
        prompt = decode_prompt(rng)
        results = {}
        # Alternate order to distribute thermal drift between the two variants.
        for spec in (bool(rep % 2), not bool(rep % 2)):
            sample = client.request(prompt, gen, spec=spec)
            key = "speculative" if spec else "plain"
            samples[key].append(record(sample))
            results[key] = sample
        parity.append(None if any("error" in s for s in results.values()) else
                      results["plain"]["text"] == results["speculative"]["text"]
                      and results["plain"]["completion_tokens"] == results["speculative"]["completion_tokens"]
                      and results["plain"]["finish_reason"] == results["speculative"]["finish_reason"])
    return {**{k: {"median_decode_tps": median(s.get("decode_tps") for s in rows), "samples": rows}
               for k, rows in samples.items()}, "paired_text_parity": parity}


def overlapping(client, rng, count, reps, gen):
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        for _ in range(reps):
            prompts = [decode_prompt(rng) for _ in range(count)]
            gate = threading.Barrier(count)
            def run(prompt):
                gate.wait(timeout=30)
                return client.request(prompt, gen)
            results = list(pool.map(run, prompts))
            wall = max(s["end"] for s in results) - min(s["start"] for s in results)
            overlap = max(0, min(s["end"] for s in results) - max(s["start"] for s in results))
            total = sum(s.get("completion_tokens", 0) for s in results)
            valid = all("error" not in s for s in results) and overlap > 0 and wall > 0
            flags = sorted({f for s in results for f in s["flags"]})
            if not overlap:
                flags.append("requests_did_not_overlap")
            rows.append(dict(wall_s=wall, common_overlap_s=overlap, completion_tokens=total,
                             aggregate_tps=total/wall if valid else None, flags=flags,
                             requests=[record(s) for s in results]))
    return {"median_aggregate_tps": median(row["aggregate_tps"] for row in rows), "samples": rows}


WORDS = "maple cedar pine gravel garden pond river stone meadow shade trail rain oak birch hill".split()


def filler(rng, n):
    return " ".join(rng.choices(WORDS, k=n))


def cache_probe(client, rng, length, reps):
    rows = []
    for _ in range(reps):
        prompt = f"Document {nonce(rng)}\n" + filler(rng, length) + "\nList its three main subjects."
        cold = client.request(prompt, 8, cache=True)
        warm = client.request(prompt, 8, cache=True)
        flags = sorted(set(cold["flags"] + warm["flags"]))
        if cold.get("cached_tokens") != 0:
            flags.append("cold_cache_miss_unverified")
        if warm.get("cached_tokens", 0) <= 0:
            flags.append("warm_cache_hit_unverified")
        if "text" in cold and "text" in warm and cold["text"] != warm["text"]:
            flags.append("cache_text_parity_failed")
        cold_tps = None
        if cold.get("cached_tokens") == 0 and cold["prefill_ms"] > 0:
            cold_tps = cold["prompt_tokens"] * 1000 / cold["prefill_ms"]
        rows.append(dict(cold=record(cold), warm=record(warm), cold_prefill_tps=cold_tps, flags=flags))
    return {"median_cold_prefill_tps": median(r["cold_prefill_tps"] for r in rows), "samples": rows}


def needle(client, rng, capacity):
    # Tokenize representative filler with the live model. Keep headroom for
    # decoding and measure the final prompt and marker offsets independently.
    gen = 96
    target = capacity - gen - 32
    keys = ["orchid", "harbor", "copper"]
    codes = rng.sample(range(10000000, 100000000), 3)
    records = [f"\nThe {key} access passcode is {code}.\n" for key, code in zip(keys, codes)]
    head = "Archive " + nonce(rng) + ". Read the complete archived log.\n"
    query = "\nGive the orchid, harbor, and copper access passcodes in that order. Return only the three numbers."
    positions = [0.20, 0.50, 0.85]
    try:
        # Use a fixed piece of varied prose to keep extrapolation precise even at 256K.
        block = filler(rng, 256) + " "
        block_tokens = client.count(block * 2) - client.count(block)
        if block_tokens < 1:
            raise RuntimeError("could not calibrate filler token count")
        text = head
        offsets = []
        def grow(prefix, desired):
            used = client.count(prefix)
            blocks = max(0, (desired-used)//block_tokens)
            return prefix + block*blocks
        for pos, entry in zip(positions, records):
            text = grow(text, int(target*pos))
            offsets.append(client.count(text))
            text += entry
        overhead = client.count(query, chat=True) + 8
        text = grow(text, target-overhead) + query
        sample = client.request(text, gen, chat=True)
        measured = sample.get("prompt_tokens")
        answer = sample.get("text", "")
        found = [bool(re.search(rf"(?<!\d){code}(?!\d)", answer)) for code in codes]
        in_order = re.findall(r"(?<!\d)\d{8}(?!\d)", answer) == list(map(str, codes))
        flags = list(sample["flags"])
        if not all(found) or not in_order:
            flags.append("needle_retrieval_failed")
        if measured is None or measured < 0.97*target or measured > capacity-gen:
            flags.append("context_length_unverified")
        return dict(context_capacity=capacity, expected_codes=codes, retrieved=found, in_order=in_order,
                    response=answer, marker_token_offsets=offsets,
                    marker_depths=[n/measured for n in offsets] if measured else None,
                    request=record(sample), flags=flags)
    except RuntimeError as exc:
        return dict(context_capacity=capacity, error=str(exc), flags=["request_failed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="voltron-1.2-mini")
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--prefill-len", type=int, default=2048, help="filler words; the server measures actual tokens")
    parser.add_argument("--max-ctx", type=int, default=32768)
    parser.add_argument("--seed", type=int, help="reproduce prompts and passcodes")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--ledger", help="append the same JSON record to this JSONL file")
    args = parser.parse_args()
    if args.reps < 6 or args.gen_len < 2 or args.prefill_len < 256 or args.max_ctx < 32768 or args.timeout <= 0:
        parser.error("require reps >= 6, gen-len >= 2, prefill-len >= 256, max-ctx >= 32768 and positive timeout")
    seed = args.seed if args.seed is not None else secrets.randbits(64)
    rng = random.Random(seed)
    client = Client(args.base_url, args.model, args.timeout)
    result = dict(schema_version=1, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  seed=seed, settings=vars(args), cases={})
    cases = result["cases"]
    # Warm pipeline creation and allocations; exclude both requests from the timed samples.
    warmup = [client.request(decode_prompt(rng), 8, spec=mode) for mode in (False, True)]
    result["warmup"] = [record(s) for s in warmup]
    if not all("error" in s for s in warmup):
        cases["c1"] = serial(client, rng, args.reps, args.gen_len)
        for n in (4, 8, 16, 32):
            cases[f"c{n}"] = overlapping(client, rng, n, args.reps, args.gen_len)
        cases["prefill_prefix_cache"] = cache_probe(client, rng, args.prefill_len, args.reps)
        cases["needle"] = [needle(client, rng, n) for n in (32768, 131072, 262144) if n <= args.max_ctx]
    def collect_flags(value):
        if isinstance(value, dict):
            yield from value.get("flags", [])
            for k, child in value.items():
                if k != "flags":
                    yield from collect_flags(child)
        elif isinstance(value, list):
            for child in value:
                yield from collect_flags(child)
    flags = set(collect_flags(result))
    if False in cases.get("c1", {}).get("paired_text_parity", []):
        flags.add("speculative_text_parity_failed")
    result["flags"] = sorted(flags)
    line = json.dumps(result, allow_nan=False, separators=(",", ":"))
    print(line)
    if args.ledger:
        with open(args.ledger, "a", encoding="utf-8") as ledger:
            ledger.write(line + "\n")
    return int(bool(flags))


if __name__ == "__main__":
    sys.exit(main())

