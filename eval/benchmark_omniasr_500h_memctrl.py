#!/usr/bin/env python3
"""
Zero-shot omniASR_CTC_300M on the samromur-500h memorisation-control
subset (2,083 clips whose prompt never appears in samromur-500h's own
499,167-row training set) -- replaces the 371-clip Miljon-corpus
held-out-prompt run for the primary (samromur-500h-trained) scaling set.
"""
import re
import numpy as np
import soundfile as sf
import os
import csv
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
import evaluate

BASE_DIR   = os.path.expanduser("~/samromur500h-memctrl")
MANIFEST   = os.path.join(BASE_DIR, "manifest.csv")
AUDIO_DIR  = os.path.join(BASE_DIR, "audio")
TARGET_SR  = 16_000
BATCH_SIZE = 16
BOOTSTRAP_N = 1000
SEED        = 42

KEEP_CHARS = re.compile(r"[^a-záéíóúýðþæö\s]")
def normalize(t):
    if not t: return ""
    t = t.lower()
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\[[^\]]+\]", " ", t)
    t = KEEP_CHARS.sub(" ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")
rng = np.random.default_rng(SEED)

def bootstrap_std(preds, refs, metric_fn, n=BOOTSTRAP_N):
    scores = []
    idx = np.arange(len(preds))
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        try: scores.append(100 * metric_fn(predictions=[preds[i] for i in s], references=[refs[i] for i in s]))
        except: pass
    return float(np.std(scores)) if scores else -1.0

print("Loading manifest...", flush=True)
examples = []
with open(MANIFEST, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        path = os.path.join(AUDIO_DIR, row["audio_id"] + ".flac")
        examples.append({"path": path, "text": row["text"]})
print(f"Loaded {len(examples)} memorisation-control examples", flush=True)

print("Loading omniASR_CTC_300M...", flush=True)
pipeline = ASRInferencePipeline(model_card="omniASR_CTC_300M")

all_preds, all_refs = [], []
for i in range(0, len(examples), BATCH_SIZE):
    batch = examples[i:i+BATCH_SIZE]
    audio_files = [ex["path"] for ex in batch]
    for ex in batch:
        arr, sr = sf.read(ex["path"])
        assert sr == TARGET_SR, f"unexpected sample rate {sr} for {ex['path']}"

    transcriptions = pipeline.transcribe(
        audio_files,
        lang=["isl_Latn"] * len(audio_files),
        batch_size=BATCH_SIZE,
    )
    all_preds.extend([normalize(t) for t in transcriptions])
    all_refs.extend([normalize(ex["text"]) for ex in batch])
    print(f"  {min(i+BATCH_SIZE, len(examples))}/{len(examples)} processed...", flush=True)

wer     = 100 * wer_metric.compute(predictions=all_preds, references=all_refs)
cer     = 100 * cer_metric.compute(predictions=all_preds, references=all_refs)
wer_std = bootstrap_std(all_preds, all_refs, wer_metric.compute)
cer_std = bootstrap_std(all_preds, all_refs, cer_metric.compute)
print(f"\nomniASR CTC-300M (500h mem-ctrl subset)  n={len(all_preds)} WER: {wer:.2f}% +/- {wer_std:.2f}%  CER: {cer:.2f}% +/- {cer_std:.2f}%", flush=True)

import json
results = {"n": len(all_preds), "wer_pct": wer, "wer_std": wer_std, "cer_pct": cer, "cer_std": cer_std}
with open(os.path.expanduser("~/benchmark_omniasr_500h_memctrl_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved to ~/benchmark_omniasr_500h_memctrl_results.json")
