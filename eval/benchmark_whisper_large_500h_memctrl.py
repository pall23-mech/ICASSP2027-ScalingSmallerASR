#!/usr/bin/env python3
"""
Zero-shot openai/whisper-large-v3 on the samromur-500h memorisation-control
subset (2,083 clips whose prompt never appears in samromur-500h's own
499,167-row training set) -- replaces the 371-clip Miljon-corpus
held-out-prompt run for the primary (samromur-500h-trained) scaling set.
Same methodology as benchmark_whisper_large_zeroshot.py.
"""
import os, re, csv, json, time
import numpy as np
import torch
import soundfile as sf
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import evaluate

MODEL_ID = "openai/whisper-large-v3"
TARGET_SR = 16000
BOOTSTRAP_N = 1000
SEED = 42

BASE_DIR = os.path.expanduser("~/samromur500h-memctrl")
MANIFEST = os.path.join(BASE_DIR, "manifest.csv")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")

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

print(f"Loading {MODEL_ID}...", flush=True)
model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)
model.eval()
processor = WhisperProcessor.from_pretrained(MODEL_ID)

def transcribe(arr):
    input_features = processor(arr, sampling_rate=TARGET_SR, return_tensors="pt").input_features
    input_features = input_features.to(device, dtype=model.dtype)
    with torch.no_grad():
        generated = model.generate(
            input_features, max_new_tokens=225,
            repetition_penalty=1.2, no_repeat_ngram_size=3,
            language="icelandic", task="transcribe",
        )
    return processor.batch_decode(generated, skip_special_tokens=True)[0]

print("Loading manifest...", flush=True)
manifest_examples = []
with open(MANIFEST, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        path = os.path.join(AUDIO_DIR, row["audio_id"] + ".flac")
        manifest_examples.append((path, row["text"]))
print(f"Loaded {len(manifest_examples)} memorisation-control examples", flush=True)

preds, refs = [], []
t0 = time.time()
count = 0
for path, text in manifest_examples:
    if not text:
        continue
    arr, sr = sf.read(path)
    assert sr == TARGET_SR, f"unexpected sample rate {sr} for {path}"
    pred = transcribe(arr.astype(np.float32))
    preds.append(normalize(pred))
    refs.append(normalize(text))
    count += 1
    if count % 250 == 0:
        print(f"  {count}/{len(manifest_examples)} processed, {(time.time()-t0)/60:.1f}min elapsed...", flush=True)

wer = wer_metric.compute(predictions=preds, references=refs) if preds else -1
cer = cer_metric.compute(predictions=preds, references=refs) if preds else -1
wer_std = bootstrap_std(preds, refs, wer_metric.compute) if preds else -1
cer_std = bootstrap_std(preds, refs, cer_metric.compute) if preds else -1
elapsed = time.time() - t0
print(f"\nwhisper-large-v3 zero-shot (500h mem-ctrl subset)  "
      f"n={count} WER={100*wer:.2f}% +/- {wer_std:.2f}%  CER={100*cer:.2f}% +/- {cer_std:.2f}%  "
      f"({elapsed/60:.1f}min)", flush=True)

results = {"n": count, "wer_pct": 100*wer, "wer_std": wer_std, "cer_pct": 100*cer, "cer_std": cer_std}
with open(os.path.expanduser("~/benchmark_whisper_large_500h_memctrl_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to ~/benchmark_whisper_large_500h_memctrl_results.json")
