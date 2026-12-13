#!/usr/bin/env python3
"""Do older farmers' voices differ in ways that could raise WER?

Samples clips from each split, measures simple voice properties on the last part of each clip
(mostly the farmer, after the enumerator's question), averages them per farmer, and reports
the change per decade of age (adjusted for gender) with a farmer-level bootstrap interval.

Needs only numpy and ffmpeg. If praat-parselmouth is installed (pip install praat-parselmouth),
it also reports Praat's jitter, shimmer and harmonics-to-noise ratio.

Example:
    python age_voice_check.py \
        --split train data_splits_NDIZI-1/final/train.csv data_splits_NDIZI-1/final/audio_files_SPLITS/train \
        --split test  data_splits_NDIZI-1/final/test.csv  data_splits_NDIZI-1/final/audio_files_SPLITS/test \
        --per-split 600 --out age_voice_check

Or, with the released Hugging Face dataset (no gender/age in it) plus the PRIVATE speaker file:
    python age_voice_check.py --hf smutuvi/ndizi-1-sw --speakers speaker_attributes_all.csv --per-split 0

Prints aggregates only (no farmer IDs); the per-clip file it writes holds farmer IDs and ages, so keep it private.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
from collections import defaultdict

import numpy as np

SR = 16000
W, H = int(0.04 * SR), int(0.01 * SR)
LO, HI = int(SR / 400), int(SR / 75)

try:
    import parselmouth
    from parselmouth.praat import call
except ImportError:
    parselmouth = None


def load(src):
    """src: a file path or the raw bytes of an audio file."""
    if isinstance(src, (bytes, bytearray)):
        raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                             input=bytes(src), capture_output=True).stdout
    else:
        raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", src, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                             capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def basic(x):
    n = (len(x) - W) // H
    if n < 50:
        return None
    idx = np.arange(W)[None, :] + H * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(W)
    edb = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    snr = np.percentile(edb, 95) - np.percentile(edb, 10)
    fr = fr[edb > np.percentile(edb, 95) - 25]
    fr = fr - fr.mean(1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, 2 * W)) ** 2)[:, :W]
    ac = ac / (ac[:, :1] + 1e-12)
    wa = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(W), 2 * W)) ** 2)[:W]
    acn = ac[:, LO:HI] / np.maximum((wa / wa[0])[LO:HI], 1e-3)
    k = acn.argmax(1)
    i = np.arange(len(k))
    r = np.clip(acn[i, k], 0, 0.9999)
    kk = np.clip(k, 1, acn.shape[1] - 2)
    a, b, c = acn[i, kk - 1], acn[i, kk], acn[i, kk + 1]
    den = a - 2 * b + c
    d = np.clip(np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / np.where(den == 0, 1, den), 0), -0.5, 0.5)
    v = r > 0.5
    if v.sum() < 20:
        return None
    f0 = SR / (kk + d + LO)[v]
    per = 1 / f0
    dp = np.abs(np.diff(per)) / per[:-1]
    dp = dp[dp < 0.2]
    return {
        "f0_median_hz": float(np.median(f0)),
        "pitch_sd_semitones": float((12 * np.log2(f0 / np.median(f0))).std()),
        "hnr_db_simple": float(np.mean(10 * np.log10(r[v] / (1 - r[v])))),
        "voiced_share": float(v.mean()),
        "snr_db": float(snr),
        "period_irregularity_pct": float(100 * np.median(dp)) if len(dp) else np.nan,
    }


def praat(x, female):
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=SR)
    fmin, fmax = (100, 500) if female else (60, 300)
    pp = call(snd, "To PointProcess (periodic, cc)", fmin, fmax)
    jit = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shim = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    harm = call(snd, "To Harmonicity (cc)", 0.01, fmin, 0.1, 1.0)
    hnr = call(harm, "Get mean", 0, 0)
    return {"praat_jitter_pct": 100 * jit, "praat_shimmer_pct": 100 * shim, "praat_hnr_db": hnr}


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs=3, action="append", metavar=("NAME", "CSV", "AUDIO_DIR"),
                    help="survey split file with Respondent_age/Respondent_gender/farmer_id/audio_ID and its audio folder")
    ap.add_argument("--hf", help="Hugging Face dataset id (e.g. smutuvi/ndizi-1-sw) or a local save_to_disk folder")
    ap.add_argument("--hf-splits", nargs="+", default=["train", "test"])
    ap.add_argument("--speakers", help="PRIVATE speaker_id,gender,age file (needed with --hf)")
    ap.add_argument("--per-split", type=int, default=600, help="clips sampled per split (0 = all)")
    ap.add_argument("--keep-from", type=float, default=0.4, help="analyze audio from this fraction of the clip onward")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="age_voice_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    allrows = []
    split_names = []

    def analyze(name, items):
        """items: list of (farmer, age, female, sentence, duration_or_None, audio_source)."""
        if a.per_split and len(items) > a.per_split:
            items = [items[i] for i in rng.choice(len(items), a.per_split, replace=False)]
        done = 0
        for farmer, age, female, sentence, dur, src in items:
            x = load(src() if callable(src) else src)
            if len(x) < SR:
                continue
            full = len(x) / SR
            x = x[int(a.keep_from * len(x)):]
            f = basic(x)
            if not f:
                continue
            f["speaking_rate_wps"] = len((sentence or "").split()) / (dur or full)
            if parselmouth is not None:
                try:
                    f.update(praat(x, female == 1.0))
                except Exception:
                    pass
            f.update(split=name, farmer=farmer, age=age, female=female)
            allrows.append(f)
            done += 1
        split_names.append(name)
        print(f"{name}: {done} clips analyzed")

    for name, csv_path, audio_dir in (a.split or []):
        items = []
        for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")):
            age = num(r.get("Respondent_age"))
            if age is None or r.get("Respondent_gender") not in ("M", "F"):
                continue
            p = os.path.join(audio_dir, os.path.basename(r["audio_ID"]))
            if os.path.exists(p):
                items.append((r["farmer_id"], age, 1.0 if r["Respondent_gender"] == "F" else 0.0,
                              r.get("sentence", ""), num(r.get("duration")), p))
        analyze(name, items)

    if a.hf:
        if not a.speakers:
            ap.error("--hf needs --speakers (the released data has no gender or age)")
        from datasets import Audio, load_dataset, load_from_disk
        spk = {}
        for r in csv.DictReader(open(a.speakers, encoding="utf-8-sig")):
            age, g = num(r.get("age")), (r.get("gender") or "").strip().upper()[:1]
            if age is not None and g in ("M", "F"):
                spk[r["speaker_id"]] = (age, 1.0 if g == "F" else 0.0)
        dd = load_from_disk(a.hf) if os.path.isdir(a.hf) else load_dataset(a.hf)
        for name in a.hf_splits:
            ds = dd[name].cast_column("audio", Audio(decode=False))
            items = []
            for i, (sid, tr, du) in enumerate(zip(ds["speaker_id"], ds["transcript"],
                                                 ds["duration_sec"] if "duration_sec" in ds.column_names else [None] * len(ds))):
                if sid in spk:
                    age, female = spk[sid]

                    def src(i=i, ds=ds):
                        au = ds[i]["audio"]
                        return au["bytes"] if au.get("bytes") else au["path"]
                    items.append((sid, age, female, tr, num(du), src))
            print(f"{name}: {len(items)} of {len(ds)} clips have a speaker with gender and age")
            analyze(name, items)

    if not allrows:
        ap.error("no clips analyzed: give --split ... or --hf ... --speakers ...")
    feats = [k for k in allrows[0] if k not in ("split", "farmer", "age", "female")]
    with open(os.path.join(a.out, "clips_PRIVATE.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "farmer", "age", "female"] + feats)
        w.writeheader()
        w.writerows(allrows)

    band = lambda x: "<40" if x < 40 else "40-49" if x < 50 else "50+"
    summary = []
    for name in split_names:
        by = defaultdict(list)
        for r in allrows:
            if r["split"] == name:
                by[r["farmer"]].append(r)
        far = []
        for L in by.values():
            d = {k: np.nanmean([x.get(k, np.nan) for x in L]) for k in feats}
            d.update(age=L[0]["age"], female=L[0]["female"])
            far.append(d)
        n_b = {b: sum(1 for f in far if band(f["age"]) == b) for b in ["<40", "40-49", "50+"]}
        print(f"\n=== {name}: {len(far)} farmers  (by age: {n_b})")
        print(f"{'property':26s}{'<40':>9s}{'40-49':>9s}{'50+':>9s}   per decade, gender-adjusted (95% interval)")
        X = np.array([[1, f["age"] / 10, f["female"]] for f in far])
        for k in feats:
            y = np.array([f[k] for f in far])
            ok = ~np.isnan(y)
            means = [np.nanmean([f[k] for f in far if band(f["age"]) == b]) if n_b[b] else np.nan
                     for b in ["<40", "40-49", "50+"]]
            Xo, yo = X[ok], y[ok]
            if len(yo) < 8:
                continue
            est = np.linalg.lstsq(Xo, yo, rcond=None)[0][1]
            bs = []
            for _ in range(a.boot):
                i = rng.integers(0, len(yo), len(yo))
                bs.append(np.linalg.lstsq(Xo[i], yo[i], rcond=None)[0][1])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            flag = "  *" if lo > 0 or hi < 0 else ""
            print(f"{k:26s}" + "".join(f"{m:9.2f}" for m in means) + f"   {est:+.3f} ({lo:+.3f} to {hi:+.3f}){flag}")
            summary.append(dict(split=name, property=k, mean_lt40=means[0], mean_40_49=means[1], mean_50plus=means[2],
                                per_decade=est, low=lo, high=hi, farmers=int(ok.sum())))
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\n* = interval excludes zero. Summary written to {a.out}/summary.csv"
          + ("" if parselmouth else "\n(praat-parselmouth not installed: Praat jitter/shimmer/HNR skipped)"))


if __name__ == "__main__":
    main()
