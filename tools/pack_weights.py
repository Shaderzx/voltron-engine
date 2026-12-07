#!/usr/bin/env python3
"""Pack a local Hugging Face checkpoint and optional N-gram memory into VBIN."""

import argparse
import json
import os
from pathlib import Path
import struct
import tempfile

import torch
from safetensors import safe_open


PAGE_ALIGN = 16_384
SLAB_ALIGN = 256
CHUNK_BYTES = 16 * 1024 * 1024
MAGIC = b"VTRN0001"
GROUPS = {"q8_g64": 64, "q6_g64": 64, "q4_g64": 64, "q4_g32": 32}
PROFILES = ("bf16", *GROUPS, "q4_g64_lm8")
DENSE_NGRAM = (
    "key_proj.weight", "value_proj.weight", "norm_key.weight", "norm_query.weight",
    "conv.weight", "domain_norm.weight", "domain_gate.weight", "domain_gate.bias",
)
TABLE_NGRAM = ("head_vocab_sizes", "head_offsets", "layer_multipliers", "table.weight")


def aligned(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ngram_weights(model):
    directory = model / "ngram_mmap"
    if not directory.exists():
        return [], {}
    configs = read_json(directory / "manifest.json")["configs"]
    dense = torch.load(directory / "dense_meta.pt", map_location="cpu", mmap=True, weights_only=True)
    states = dense["dense_state_dicts"]
    if len(configs) != len(states) or configs != dense["configs"]:
        raise ValueError("N-gram manifest and dense metadata disagree")

    tensors = {}
    for i, (config, state) in enumerate(zip(configs, states, strict=True)):
        if config["layer_index"] != i:
            raise ValueError(f"N-gram layer index {config['layer_index']} at position {i}")
        for key in DENSE_NGRAM:
            if key.startswith("domain_gate.") and not config["use_domain_gate"]:
                continue
            tensors[f"ngram.{i}.{key}"] = state[key]
        table = torch.load(
            directory / f"layer_{i}_embed.pt", map_location="cpu", mmap=True, weights_only=True
        )
        for key in TABLE_NGRAM:
            tensor = table[key]
            if key != "table.weight" and tensor.dtype != torch.int64:
                raise ValueError(f"N-gram layer {i} {key} must have dtype I64")
            tensors[f"ngram.{i}.{key}"] = tensor
    return configs, tensors


def choose_dtype(name, tensor, quant, ngram_int8):
    if tensor.dtype == torch.int64:
        return "i64"
    if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"{name}: unsupported source dtype {tensor.dtype}")
    if name.startswith("ngram.") and name.endswith(".table.weight"):
        if tensor.ndim != 2 or not tensor.shape[1]:
            raise ValueError(f"{name}: expected an N-gram matrix with a positive row width")
        return "int8_row" if ngram_int8 else "bf16"
    if (
        tensor.ndim != 2 or not tensor.shape[1] or name == "model.embed_tokens.weight"
        or name.endswith(("conv.conv.weight", "self_attn.gate_proj.weight"))
        or (name.startswith("ngram.") and (name.endswith(".conv.weight") or ".domain_gate." in name))
    ):
        return "bf16"
    if quant == "q4_g64_lm8":
        quant = "q8_g64" if name == "lm_head.weight" else "q4_g64"
    if quant in GROUPS and tensor.shape[-1] % GROUPS[quant]:
        return "bf16"
    return quant


def entry_for(tensor, dtype):
    size = tensor.numel()
    entry = {"dtype": dtype, "shape": list(tensor.shape)}
    if dtype in ("bf16", "i64"):
        entry["data_bytes"] = size * (2 if dtype == "bf16" else 8)
    elif dtype == "int8_row":
        entry.update(data_bytes=size, scales_bytes=2 * tensor.shape[0])
    else:
        group = GROUPS[dtype]
        entry.update(group_size=group, scales_bytes=2 * (size // group))
        if dtype == "q8_g64":
            entry["data_bytes"] = size
        else:
            entry.update(data_bytes=size // 2, biases_bytes=entry["scales_bytes"])
            if dtype == "q6_g64":
                entry["extra_bytes"] = size // 4
    return entry


PLANES = ("data", "scales", "biases", "extra")


def layout(entries, begin):
    offset = begin
    for entry in entries.values():
        for plane in PLANES:
            size = entry.get(f"{plane}_bytes")
            if size is not None:
                entry[f"{plane}_offset"] = offset
                offset += aligned(size, SLAB_ALIGN)
    return aligned(offset, PAGE_ALIGN)


def pack_nibbles(q):
    return q[..., ::2] | (q[..., 1::2] << 4)


def quantize(block, dtype):
    group = GROUPS.get(dtype, block.shape[1])
    values = block.float().reshape(-1, group)
    if dtype in ("int8_row", "q8_g64"):
        scales = values.abs().amax(dim=1, keepdim=True) / 127
        divisor = torch.where(scales == 0, 1, scales)
        q = (values / divisor).round().clamp_(-127, 127).to(torch.int8)
        return {"data": q, "scales": scales.half()}

    minimum, maximum = torch.aminmax(values, dim=1, keepdim=True)
    levels = 63 if dtype == "q6_g64" else 15
    scales = (maximum - minimum) / levels
    divisor = torch.where(scales == 0, 1, scales)
    q = ((values - minimum) / divisor).round().clamp_(0, levels).to(torch.uint8)
    planes = {"data": pack_nibbles(q & 15), "scales": scales.half(), "biases": minimum.half()}
    if dtype == "q6_g64":
        high = q >> 4
        planes["extra"] = high[:, ::4] | (high[:, 1::4] << 2) | (high[:, 2::4] << 4) | (high[:, 3::4] << 6)
    return planes


def write_tensor(output, tensor, entry):
    dtype = entry["dtype"]
    offsets = {plane: entry[f"{plane}_offset"] for plane in PLANES if f"{plane}_offset" in entry}

    def write(plane, value):
        raw = memoryview(value.contiguous().reshape(-1).view(torch.uint8).numpy())
        output.seek(offsets[plane])
        offsets[plane] += output.write(raw)

    if dtype in ("bf16", "i64"):
        flat = tensor.contiguous().reshape(-1)
        output_dtype = torch.bfloat16 if dtype == "bf16" else torch.int64
        chunk_size = CHUNK_BYTES // (2 if dtype == "bf16" else 8)
        for block in flat.split(chunk_size):
            write("data", block.to(output_dtype))
    else:
        rows = max(1, CHUNK_BYTES // max(1, 4 * tensor.shape[1]))
        for block in tensor.split(rows):
            for plane, value in quantize(block, dtype).items():
                write(plane, value)

    for plane, offset in offsets.items():
        if offset != entry[f"{plane}_offset"] + entry[f"{plane}_bytes"]:
            raise ValueError(f"Incorrect number of bytes written for {plane}")


def pack(model, destination, quant, ngram_int8):
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    configs, tensors = ngram_weights(model)
    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as source:
        backbone = {name: source.get_tensor(name) for name in source.keys()}
        tensors = {**backbone, **tensors}
        entries = {
            name: entry_for(tensor, choose_dtype(name, tensor, quant, ngram_int8))
            for name, tensor in tensors.items()
        }
        header = {
            "quant_profile": quant,
            "model_config": read_json(model / "config.json"),
            "ngram_configs": configs,
            "tensors": entries,
        }

        # Absolute offsets affect the header length, so reserve pages until it fits.
        begin = PAGE_ALIGN
        while True:
            end = layout(entries, begin)
            encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
            required = aligned(16 + len(encoded), PAGE_ALIGN)
            if required <= begin:
                break
            begin = required

        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
        try:
            with os.fdopen(fd, "wb") as output:
                output.truncate(end)
                output.write(struct.pack("<8sQ", MAGIC, len(encoded)))
                output.write(encoded)
                for name, tensor in tensors.items():
                    write_tensor(output, tensor, entries[name])
                output.flush()
                os.fsync(output.fileno())
            os.replace(tmp, destination)
        finally:
            Path(tmp).unlink(missing_ok=True)
    print(f"{destination} ({quant}, {len(entries)} tensors, {end:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, help="directory with config.json and model.safetensors")
    parser.add_argument("output_path", nargs="?", type=Path, help="output .vbin path")
    parser.add_argument("--model-dir", "--model", type=Path)
    parser.add_argument("--output", "-o", type=Path)
    parser.add_argument("--quant", choices=PROFILES, default="bf16")
    parser.add_argument("--ngram-int8", action="store_true", help="quantize N-gram tables per row")
    args = parser.parse_args()
    model = args.model_dir or args.model
    output = args.output or args.output_path
    if model is None or output is None:
        parser.error("provide a model directory and an output path")
    pack(model.expanduser().resolve(), output.expanduser(), args.quant, args.ngram_int8)


if __name__ == "__main__":
    main()
