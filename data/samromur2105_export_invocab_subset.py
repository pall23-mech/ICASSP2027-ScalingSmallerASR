#!/usr/bin/env python3
"""
Rebuilds the samromur-21.05 test-set in-vocab-only filter (same logic as
samromur2105_invocab_analysis.py) and this time actually exports the
matching AUDIO + text as a standalone local dataset, mirroring the format
of the samromur-milljon held-out-prompts folder (audio/ dir + manifest.csv)
so it can be benchmarked the same way.

"In-vocab-only" = every word in the test prompt's normalized text also
appears somewhere in the train split's vocabulary (i.e. no out-of-training
vocabulary words) -- the complement of the OOV analysis.
"""
import os, re, csv
import soundfile as sf
from datasets import load_dataset, Audio

HF_TOKEN = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
OUT_DIR = os.path.expanduser("~/samromur2105-invocab-test")
AUDIO_DIR = os.path.join(OUT_DIR, "audio")
TARGET_SR = 16000
os.makedirs(AUDIO_DIR, exist_ok=True)

def normalize(t):
    return re.sub(r"[^\w\sáéíóúýðþæö]", "", (t or "").lower()).strip()

print("Loading train split (text only)...", flush=True)
train_ds = load_dataset("palli23/samromur-21.05", split="train", token=HF_TOKEN)
vocab = set()
for ex in train_ds:
    vocab.update(normalize(ex.get("sentence")).split())
print(f"Train: {len(train_ds)} examples, vocab size {len(vocab)}", flush=True)

print("Loading test split...", flush=True)
test_ds = load_dataset("palli23/samromur-21.05", split="test", token=HF_TOKEN)
test_ds = test_ds.cast_column("audio", Audio(decode=False))
print(f"Test: {len(test_ds)} examples", flush=True)

clean_indices = []
for i, ex in enumerate(test_ds):
    text = normalize(ex.get("sentence"))
    words = text.split()
    if not words:
        continue
    if all(w in vocab for w in words):
        clean_indices.append(i)

print(f"In-vocab-only test examples: {len(clean_indices)} / {len(test_ds)} "
      f"({100*len(clean_indices)/len(test_ds):.1f}%)", flush=True)

subset = test_ds.select(clean_indices)

print("Exporting audio + manifest...", flush=True)
manifest_rows = []
for i, ex in enumerate(subset):
    raw = ex["audio"]["bytes"]
    orig_path = ex["audio"].get("path") or ""
    ext = os.path.splitext(orig_path)[1] or ".wav"
    audio_id = f"row{clean_indices[i]:05d}"
    path = os.path.join(AUDIO_DIR, audio_id + ext)
    with open(path, "wb") as f:
        f.write(raw)
    manifest_rows.append({
        "audio_id": audio_id,
        "speaker_id": ex.get("speaker_id", ""),
        "gender": ex.get("gender", ""),
        "age": ex.get("age", ""),
        "duration": ex.get("duration", ""),
        "text": ex["sentence"],
        "file_path": f"audio/{audio_id}{ext}",
    })
    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(subset)} exported...", flush=True)

with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["audio_id", "speaker_id", "gender", "age", "duration", "text", "file_path"])
    writer.writeheader()
    writer.writerows(manifest_rows)

print(f"\nDone. {len(manifest_rows)} clips exported to {OUT_DIR}", flush=True)
print(f"  audio/: {len(os.listdir(AUDIO_DIR))} files")
print(f"  manifest.csv: {os.path.join(OUT_DIR, 'manifest.csv')}")
