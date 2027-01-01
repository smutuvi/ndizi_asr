#!/usr/bin/env python3
"""Write ndizi-1-sw train/validation as 16 kHz WAV + JSONL for TinyASR fine-tuning.

Run in the ndizi environment:
    PYTHONPATH=src python scripts/tinyasr_prepare.py            # all rows
    PYTHONPATH=src python scripts/tinyasr_prepare.py --limit 40 --out data/tinyasr_smoke

The test split is never read. Case and punctuation are kept (the model's alphabet has both).
Row QC matches the Whisper LoRA run; clips over 28 s are split with the same MMS_FA aligner.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from ndizi_asr.data_qc import inspect_row_quality
from ndizi_asr.datasets.base import _load_hf_split, extract_audio

SR = 16000
MIN_S, CHUNK_S, MAX_S = 1.0, 28.0, 29.9
OWN = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,?!:;-'() /%&+")
TRANSLATE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u00a0": " "})


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(TRANSLATE)).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="smutuvi/ndizi-1-sw")
    ap.add_argument("--out", type=Path, default=Path("data/tinyasr_ndizi"))
    ap.add_argument("--limit", type=int, default=0, help="rows per split (0 = all); for a quick trial")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("ndizi_asr.audio").setLevel(logging.ERROR)

    for split, name in (("train", "train"), ("validation", "dev")):
        ds = _load_hf_split(args.dataset, config_name=None, split=split, streaming=True,
                            revision=None, trust_remote_code=False, load_kwargs={})
        wav_dir = args.out / "wav" / name
        wav_dir.mkdir(parents=True, exist_ok=True)
        rows, long_audio, long_text = [], [], []
        dropped: Counter = Counter()
        outside: Counter = Counter()

        def add(arr: np.ndarray, text: str) -> None:
            dur = len(arr) / SR
            if not MIN_S <= dur <= MAX_S:
                dropped["duration_outside_1_30s"] += 1
                return
            outside.update(c for c in text if c not in OWN)
            cid = f"ndizi-{name}-{len(rows):06d}"
            sf.write(wav_dir / f"{cid}.wav", arr, SR, subtype="PCM_16")
            rows.append({"id": cid, "audio": f"wav/{name}/{cid}.wav", "text": text, "seconds": dur})

        for i, row in enumerate(ds):
            if args.limit and i >= args.limit:
                break
            arr, sr = extract_audio(row["audio"])
            if sr != SR:
                raise SystemExit(f"expected {SR} Hz, got {sr}")
            keep, text, _, info = inspect_row_quality(
                text=row.get("transcript") or "", duration_sec=len(arr) / SR, chunk_long_audio=True)
            if not keep:
                dropped.update(info["drop_reasons"])
                continue
            text = clean(text)
            if len(arr) / SR > CHUNK_S:
                long_audio.append({"array": arr, "sampling_rate": SR})
                long_text.append(text)
            else:
                add(arr, text)

        if long_audio:
            from datasets import Dataset

            from ndizi_asr.train.long_audio_chunker import expand_long_audio_dataset

            chunks = expand_long_audio_dataset(
                Dataset.from_dict({"audio": long_audio, "text": long_text}),
                audio_col="audio", text_col="text", max_chunk_seconds=CHUNK_S, split_label=name)
            for item in chunks:
                add(np.asarray(item["audio"]["array"], dtype=np.float32), item["text"])

        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in ("id", "audio", "text")}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} segments, {sum(r['seconds'] for r in rows) / 3600:.2f} h, "
              f"{len(long_audio)} long clips split, dropped {dict(dropped)}")
        if outside:
            print(f"{name}: characters outside the model's alphabet (segments using unknown ones are skipped "
                  f"by the trainer): {outside.most_common(15)}")


if __name__ == "__main__":
    main()
