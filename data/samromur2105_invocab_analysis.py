#!/usr/bin/env python3
"""
Vocabulary-coverage analysis of samromur-21.05: for each test-split
prompt, check whether every word in it also appears somewhere in the
train-split vocabulary. Text-only (no audio decode needed).

Same normalization used for the whisper-tiny/whisper-large benchmarks in
this project: lowercase, strip to \\w + Icelandic letters, collapse
whitespace, split on whitespace for word tokens.
"""
import os, re, csv
from datasets import load_dataset

HF_TOKEN = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()

def normalize(t):
    return re.sub(r"[^\w\sáéíóúýðþæö]", "", (t or "").lower()).strip()

print("Loading train split...", flush=True)
train_ds = load_dataset("palli23/samromur-21.05", split="train", token=HF_TOKEN)
print(f"Train: {len(train_ds)} examples", flush=True)

vocab = set()
for ex in train_ds:
    vocab.update(normalize(ex.get("sentence")).split())
print(f"Train vocabulary size: {len(vocab)} unique word types", flush=True)

print("Loading test split...", flush=True)
test_ds = load_dataset("palli23/samromur-21.05", split="test", token=HF_TOKEN)
print(f"Test: {len(test_ds)} examples", flush=True)

clean_examples = []
oov_examples = []
for ex in test_ds:
    text = normalize(ex.get("sentence"))
    words = text.split()
    if not words:
        continue
    oov_words = [w for w in words if w not in vocab]
    if oov_words:
        oov_examples.append((ex, oov_words))
    else:
        clean_examples.append(ex)

n_total = len(clean_examples) + len(oov_examples)
print(f"\n{'='*60}", flush=True)
print(f"Test examples with ALL words in train vocabulary: "
      f"{len(clean_examples)} / {n_total} ({100*len(clean_examples)/n_total:.1f}%)", flush=True)
print(f"Test examples with >=1 OOV word: "
      f"{len(oov_examples)} / {n_total} ({100*len(oov_examples)/n_total:.1f}%)", flush=True)
print(f"{'='*60}", flush=True)

# distribution of OOV word counts, for context
from collections import Counter
oov_count_dist = Counter(len(w) for _, w in oov_examples)
print("\nOOV-word-count distribution among the OOV examples:", flush=True)
for k in sorted(oov_count_dist):
    print(f"  {k} OOV word(s): {oov_count_dist[k]} examples", flush=True)

print("\nSample in-vocab (clean) test prompts:", flush=True)
for ex in clean_examples[:15]:
    print(" -", ex["sentence"], flush=True)

print("\nSample OOV test prompts (with the offending word(s)):", flush=True)
for ex, oov in oov_examples[:15]:
    print(f" - {ex['sentence']}   [OOV: {oov}]", flush=True)

out_path = os.path.expanduser("~/samromur2105_test_invocab_only.csv")
with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["audio_id" if "audio_id" in test_ds.column_names else "idx", "sentence"])
    for i, ex in enumerate(clean_examples):
        key = ex.get("audio_id", i)
        writer.writerow([key, ex["sentence"]])
print(f"\nSaved {len(clean_examples)} in-vocab-only test prompts to {out_path}", flush=True)
