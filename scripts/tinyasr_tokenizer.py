#!/usr/bin/env python3
"""Rebuild the SentencePiece tokenizer of a dequantized TinyASR pack from its token list.

    python scripts/tinyasr_tokenizer.py third_party/tinyasr-sw/float32/runtime_config.json third_party/tinyasr-sw/tok

The pack stores 32 shared ids followed by 1,024 language pieces in SentencePiece order.
A piece that is also a shared symbol is stored as <dup:sw:PIECE>. The pack has no merge
scores, so BPE merge order is taken to be piece order.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb

SHARED, SIZE = 32, 1024
USER_DEFINED = {",", ".", "?", "!", ":", "…", "—", "-", '"'}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--lang", default="sw")
    args = ap.parse_args()

    tokens = json.loads(args.config.read_text(encoding="utf-8"))["tokens"]
    if len(tokens) != SHARED + SIZE:
        raise SystemExit(f"expected {SHARED + SIZE} tokens, found {len(tokens)}")
    prefix = f"<dup:{args.lang}:"
    pieces = [t[len(prefix):-1] if t.startswith(prefix) else t for t in tokens[SHARED:]]

    model = pb.ModelProto()
    spec = model.trainer_spec
    spec.model_type = pb.TrainerSpec.BPE
    spec.vocab_size = SIZE
    spec.unk_id, spec.bos_id, spec.eos_id, spec.pad_id = 0, -1, -1, -1
    rank = 0
    for i, piece in enumerate(pieces):
        entry = model.pieces.add()
        entry.piece = piece
        entry.score = 0.0
        if piece == "<unk>":
            spec.unk_id = i
            entry.type = pb.ModelProto.SentencePiece.UNKNOWN
        elif piece in ("<s>", "</s>"):
            entry.type = pb.ModelProto.SentencePiece.CONTROL
        elif piece in USER_DEFINED:
            entry.type = pb.ModelProto.SentencePiece.USER_DEFINED
        else:
            entry.score = -float(rank)
            rank += 1

    out = args.out_dir / args.lang / "tokenizer.model"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(model.SerializeToString())

    sp = spm.SentencePieceProcessor(model_file=str(out))
    assert [sp.id_to_piece(i) for i in range(sp.get_piece_size())] == pieces
    print(f"wrote {out} ({sp.get_piece_size()} pieces)")
    for text in ("Habari za asubuhi, mkulima.", "Ninapanda migomba aina ya Mchare na Kisukari kwa 25%."):
        print(text, "->", " ".join(sp.encode(text, out_type=str)), "| unknown:", sp.encode(text).count(sp.unk_id()))


if __name__ == "__main__":
    main()
