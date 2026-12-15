"""Check the split Qwen4 layout without loading weights or starting inference."""
import argparse
import json
from pathlib import Path


def check(model, mtp=None):
    errors = []

    def exists(path):
        if not path.is_file() or not path.stat().st_size:
            errors.append(str(path))
            return False
        return True

    def meta(path):
        if not exists(path):
            return {}
        try:
            return json.loads(path.read_text(encoding="utf8"))
        except (ValueError, OSError) as exc:
            errors.append(f"{path} ({exc})")
            return {}

    for name in ("vocab.json", "merges.txt", "tokenizer_config.json",
                 "luts.safetensors", "steering.safetensors", "embed_packed.safetensors",
                 "head_meta.json", "head_packed.safetensors", "ple_ngram_meta.json",
                 "ple_ngram_meta.safetensors", "ple_ngram_index.bin", "ple_ngram.bin"):
        exists(model / name)
    cfg = meta(model / "config.json")
    text = cfg.get("text_config", cfg)
    for key, expected in (("hidden_size", 2048), ("num_hidden_layers", 40)):
        if key in text and text[key] != expected:
            errors.append(f"{key} must be {expected}")
    cold_bytes, experts = 0, 0
    for i in range(40):
        stem = f"layer_{i:02d}"
        exists(model / (stem + "_packed.safetensors"))
        exp = meta(model / (stem + "_meta.json")).get("experts", {})
        index, filename = exp.get("cold_index"), exp.get("cold_file")
        if not filename or not isinstance(index, dict) or not index:
            errors.append(f"{stem} missing split expert index")
            continue
        cold = model / filename
        if not exists(cold):
            continue
        size = cold.stat().st_size
        cold_bytes += size
        experts += len(index)
        for key, record in index.items():
            offset, length = record.get("offset", -1), record.get("nbytes", -1)
            if offset < 0 or offset % 4096 or length <= 0 or offset + length > size:
                errors.append(f"{stem} bad cold range for expert {key}")
                break
    if mtp is not None:
        if meta(mtp / "manifest.json").get("format") != "qwen4-mtp-1":
            errors.append("MTP requires qwen4-mtp-1")
        for name in ("luts.safetensors", "steering.safetensors", "layer_00_meta.json",
                     "layer_00_packed.safetensors"):
            exists(mtp / name)
    if errors:
        raise SystemExit(f"{len(errors)} missing or incompatible entries\n" + "\n".join(errors[:12]))
    print(f"Layout OK: 40 layers, {experts} indexed cold experts, {cold_bytes/1e9:.2f} GB cold files")
    print("File layout only. Checksums, I/O support and runtime output are not tested.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--mtp", type=Path)
    a = p.parse_args()
    check(a.model, a.mtp)
