#!/usr/bin/env python3
"""
Adds CER + bootstrap standard error (WER and CER) to the existing
whisper-tiny scaling benchmark, for the LaTeX table in the scaling
article. Identical model-loading, generation, and normalization logic to
benchmark_tiny_scaling.py (same repetition-controlled generation, same
4h-per-model audio cap, same iteration order over the test split) so the
WER numbers reproduce exactly what's already reported; this run just adds
CER and the +/- bootstrap column that were missing.

Bootstrap methodology matches benchmark_omniasr.py: 1000 resamples,
seed=42, standard deviation of the resampled metric as the std error.
"""
import os, re, json, time
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from datasets import load_dataset, Audio
import evaluate

HF_TOKEN = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
TARGET_SR = 16000
MAX_HOURS = 4.0
SUBSET_HOURS = [5, 10, 20, 50, 100]
BOOTSTRAP_N = 1000
SEED = 42

def normalize(t):
    return re.sub(r"[^\w\sáéíóúýðþæö]", "", t.lower()).strip()

device = "cuda" if torch.cuda.is_available() else "cpu"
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

print("Loading test split...", flush=True)
test_ds = load_dataset("palli23/samromur-21.05", split="test", token=HF_TOKEN)
test_ds = test_ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
print(f"Test split: {len(test_ds)} examples", flush=True)

results = {}

for h in SUBSET_HOURS:
    model_path = os.path.expanduser(f"~/whisper-tiny-samromur2105-{h}h")
    print(f"\n{'='*60}\n{h}h model ({model_path})\n{'='*60}", flush=True)
    if not os.path.isdir(model_path):
        print(f"  SKIPPED: checkpoint not found", flush=True)
        results[h] = {"error": "checkpoint not found"}
        continue

    model = WhisperForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model.eval()
    processor = WhisperProcessor.from_pretrained(model_path)

    preds, refs = [], []
    total_seconds = 0.0
    count = 0
    t0 = time.time()
    for ex in test_ds:
        text = (ex.get("sentence") or "").strip()
        if not text:
            continue
        arr = ex["audio"]["array"].astype(np.float32)
        dur = len(arr) / TARGET_SR
        if total_seconds + dur > MAX_HOURS * 3600 and count > 0:
            break

        input_features = processor(arr, sampling_rate=TARGET_SR, return_tensors="pt").input_features
        input_features = input_features.to(device, dtype=model.dtype)
        with torch.no_grad():
            generated = model.generate(
                input_features, max_new_tokens=225,
                repetition_penalty=1.2, no_repeat_ngram_size=3,
            )
        pred = processor.batch_decode(generated, skip_special_tokens=True)[0]
        preds.append(normalize(pred))
        refs.append(normalize(text))
        total_seconds += dur
        count += 1
        if count % 500 == 0:
            print(f"    {count} examples, {total_seconds/3600:.2f}h audio, {(time.time()-t0)/60:.1f}min elapsed...", flush=True)

    wer = wer_metric.compute(predictions=preds, references=refs) if preds else -1
    cer = cer_metric.compute(predictions=preds, references=refs) if preds else -1
    wer_std = bootstrap_std(preds, refs, wer_metric.compute) if preds else -1
    cer_std = bootstrap_std(preds, refs, cer_metric.compute) if preds else -1
    elapsed = time.time() - t0
    print(f"  {h}h model: n={count} audio_hours={total_seconds/3600:.2f} "
          f"WER={100*wer:.2f}% +/- {wer_std:.2f}%  CER={100*cer:.2f}% +/- {cer_std:.2f}% "
          f"({elapsed/60:.1f}min)", flush=True)
    results[h] = {
        "n": count, "audio_hours": total_seconds/3600,
        "wer_pct": 100*wer, "wer_std": wer_std,
        "cer_pct": 100*cer, "cer_std": cer_std,
    }

    del model
    torch.cuda.empty_cache()

print(f"\n{'='*60}\nSCALING CURVE (whisper-tiny, samromur-21.05 test split, WER+CER+bootstrap)\n{'='*60}")
for h in SUBSET_HOURS:
    r = results.get(h, {})
    if "error" in r:
        print(f"  {h}h: ERROR/SKIPPED ({r['error']})")
    else:
        print(f"  {h}h: WER={r['wer_pct']:.2f}% +/- {r['wer_std']:.2f}%  "
              f"CER={r['cer_pct']:.2f}% +/- {r['cer_std']:.2f}%  (n={r['n']}, {r['audio_hours']:.2f}h)")

with open(os.path.expanduser("~/benchmark_tiny_scaling_cer_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to ~/benchmark_tiny_scaling_cer_results.json")
