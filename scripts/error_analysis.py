#!/usr/bin/env python3
"""Aggregate error analysis of prediction files. Prints counts and frequent words, never whole transcripts.

    PYTHONPATH=src python scripts/error_analysis.py test          (fine-tuned TinyASR next to the original and LoRA-QC-v2)
    PYTHONPATH=src python scripts/error_analysis.py validation    (fine-tuned TinyASR; use this to decide what to change)
    PYTHONPATH=src python scripts/error_analysis.py test "Name=predictions.jsonl" [...]

The first system is the one analysed in detail.
"""
import collections, csv, glob, json, sys
import jiwer
from ndizi_asr.config import NormalizationConfig
from ndizi_asr.metrics import normalize_text

cfg = NormalizationConfig(mode="swahili_fair", lowercase=True, strip_punctuation=True, collapse_whitespace=True)
norm = lambda t: normalize_text(t or "", cfg)

split = sys.argv[1] if len(sys.argv) > 1 else "validation"
if split not in ("test", "validation"):
    sys.exit("the first argument is 'test' or 'validation'")
specs = sys.argv[2:] or [f"TinyASR-ft=results/tinyasr_tdt_freeze300_{split}/*/predictions.jsonl"]
if split == "test" and not sys.argv[2:]:
    specs += ["TinyASR-orig=results/tinyasr_sw_ndizi1sw_test/*/predictions.jsonl",
              "LoRA-QC-v2=results/sunflower51_ndizi1sw_lora_qc_v2_test/*/predictions.jsonl"]

systems = {}
for spec in specs:
    name, pattern = spec.split("=", 1)
    hits = sorted(glob.glob(pattern))
    if not hits:
        print(f"(skipping {name}: no file at {pattern})"); continue
    rows = {}
    for line in open(hits[0], encoding="utf-8"):
        r = json.loads(line)
        ref = norm(r["reference"])
        if ref:
            hyp = norm(r.get("prediction"))
            rows[r["sample_id"]] = (r["reference"], ref, hyp)
    systems[name] = rows
names = list(systems)
main = systems[names[0]]
ids = [i for i in main if all(i in s for s in systems.values())]

def errors(ref, hyp):
    o = jiwer.process_words(ref, hyp)
    return o.substitutions, o.deletions, o.insertions, o.hits + o.substitutions + o.deletions

per = {n: {i: errors(systems[n][i][1], systems[n][i][2]) for i in ids} for n in names}
def wer(n, group):
    e = sum(sum(per[n][i][:3]) for i in group); w = sum(per[n][i][3] for i in group)
    return 100 * e / max(w, 1)

print(f"\n== 1. Overall ({len(ids)} clips)")
for n in names:
    s, d, i_, w = (sum(per[n][i][k] for i in ids) for k in range(4))
    print(f"{n:12s} WER {wer(n, ids):6.2f}  substitutions {100*s/w:5.2f}  deletions {100*d/w:5.2f}  insertions {100*i_/w:5.2f}")

def table(title, groups):
    print(f"\n== {title}\n{'group':28s} {'clips':>5s} " + " ".join(f"{n:>12s}" for n in names))
    for label, g in groups:
        if g:
            print(f"{str(label)[:28]:28s} {len(g):5d} " + " ".join(f"{wer(n, g):12.2f}" for n in names))

bands = ((0, 30, "short: under 30 words"), (30, 60, "medium: 30-59 words"), (60, 10**6, "long: 60+ words"))
table("2. By clip length", [(l, [i for i in ids if lo <= per[names[0]][i][3] < hi]) for lo, hi, l in bands])

# speaker and place columns from the dataset's own metadata, matched on the transcript
try:
    from huggingface_hub import hf_hub_download
    meta = list(csv.DictReader(open(hf_hub_download("smutuvi/ndizi-1-sw", f"data/{split}/metadata.csv", repo_type="dataset"), encoding="utf-8")))
    cols = list(meta[0])
    text_col = next(c for c in ("transcript", "transcription", "text", "sentence") if c in cols)
    by_text = {m[text_col].strip(): m for m in meta}
    matched = {i: by_text[main[i][0].strip()] for i in ids if main[i][0].strip() in by_text}
    print(f"\nmetadata columns: {cols}\nclips matched to metadata: {len(matched)} of {len(ids)}")
    for c in cols:
        values = collections.Counter(m[c] for m in matched.values())
        if c != text_col and 2 <= len(values) <= 25:
            table(f"3. By {c} (groups under 10 clips left out)",
                  [(v, [i for i in matched if matched[i][c] == v]) for v, k in values.most_common() if k >= 10])
except Exception as exc:
    print(f"\n(no metadata breakdown: {type(exc).__name__}: {exc})")

print("\n== 4. Where the errors are")
worst = sorted(ids, key=lambda i: sum(per[names[0]][i][:3]), reverse=True)
total = sum(sum(per[names[0]][i][:3]) for i in ids)
for share in (0.05, 0.10, 0.20):
    k = int(len(ids) * share)
    print(f"the worst {int(share*100):2d}% of clips hold {100*sum(sum(per[names[0]][i][:3]) for i in worst[:k])/total:.0f}% of all errors")

subs, dels, ins, ref_n, missed = (collections.Counter() for _ in range(5))
spacing = letter = other = 0
for i in ids:
    o = jiwer.process_words(main[i][1], main[i][2])
    r, h = main[i][1].split(), main[i][2].split()
    ref_n.update(r)
    for c in o.alignments[0]:
        rw, hw = r[c.ref_start_idx:c.ref_end_idx], h[c.hyp_start_idx:c.hyp_end_idx]
        if c.type == "substitute":
            for a, b in zip(rw, hw):
                subs[(a, b)] += 1; missed[a] += 1
                d = jiwer.process_characters(a, b)
                if d.substitutions + d.deletions + d.insertions == 1: letter += 1
                elif a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a): spacing += 1
                else: other += 1
        elif c.type == "delete":
            dels.update(rw); missed.update(rw)
        elif c.type == "insert":
            ins.update(hw)
n_sub = max(letter + spacing + other, 1)
print(f"\n== 5. Kinds of substitution\none letter different     {100*letter/n_sub:5.1f}%\nword split or part-word  {100*spacing/n_sub:5.1f}%\nother                    {100*other/n_sub:5.1f}%")
print("\n== 6. Most frequent substitutions (reference -> predicted)")
for (a, b), k in subs.most_common(30): print(f"{k:4d}  {a} -> {b}")
print("\n== 7. Most deleted:", ", ".join(f"{w} ({k})" for w, k in dels.most_common(20)))
print("== 8. Most inserted:", ", ".join(f"{w} ({k})" for w, k in ins.most_common(20)))
rate = sorted(((missed[w] / c, c, w) for w, c in ref_n.items() if c >= 8), reverse=True)[:25]
print("\n== 9. Words missed most often (said at least 8 times)")
print(", ".join(f"{w} ({100*m:.0f}% of {c})" for m, c, w in rate))
