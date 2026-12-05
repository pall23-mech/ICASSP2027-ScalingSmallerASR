#!/usr/bin/env python3
"""
Zero-shot openai/whisper-large-v3 on the official samromur-milljon-splits
test split (5,017 utt., full, no cap) -- fills the missing "Milj\'on, raw"
row for openai-whisper-large-v3 in tab:zeroshot_corpora, matching the
Omni CTC-300M row already in that table (also n=5,017, uncapped).

Same methodology as benchmark_whisper_large_zeroshot.py (Milj\'on
mem.-ctrl.) and benchmark_whisper_large_invocab.py (21.05 vocab-ctrl.):
repetition-controlled generation (repetition_penalty=1.2,
no_repeat_ngram_size=3, max_new_tokens=225), forced to Icelandic
transcription (language="icelandic", task="transcribe"). WER + CER +
bootstrap std (1000 resamples, seed 42).
"""
import os, re, json, time
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from datasets import load_dataset, Audio
import evaluate

HF_TOKEN = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
MODEL_ID = "openai/whisper-large-v3"
TARGET_SR = 16000
BOOTSTRAP_N = 1000
SEED = 42

REPO = "palli23/samromur-milljon-splits"
SPLIT = "test"
TEXT_FIELD = "text"

def normalize(t):
    return re.sub(r"[^\w\sáéíóúýðþæö]", "", t.lower()).strip()

def extract_audio(example):
    audio_data = example.get("audio", {})
    if hasattr(audio_data, "get_all_samples"):
        samples = audio_data.get_all_samples()
        if hasattr(samples, "data"):
            tensor = samples.data
            arr = tensor.numpy().astype(np.float32) if hasattr(tensor, "numpy") else np.array(tensor, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            return arr
    if isinstance(audio_data, dict) and "array" in audio_data:
        arr = np.array(audio_data["array"], dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        return arr
    return None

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

print(f"Loading {REPO} split={SPLIT}...", flush=True)
ds = load_dataset(REPO, split=SPLIT, token=HF_TOKEN)
ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
print(f"Loaded {len(ds)} examples", flush=True)

preds, refs = [], []
t0 = time.time()
count = 0
total_seconds = 0.0
for ex in ds:
    text = (ex.get(TEXT_FIELD) or "").strip()
    if not text:
        continue
    audio = extract_audio(ex)
    if audio is None:
        continue
    pred = transcribe(audio)
    preds.append(normalize(pred))
    refs.append(normalize(text))
    total_seconds += len(audio) / TARGET_SR
    count += 1
    if count % 250 == 0:
        print(f"  {count}/{len(ds)} processed, {total_seconds/3600:.2f}h audio, "
              f"{(time.time()-t0)/60:.1f}min elapsed...", flush=True)

wer = wer_metric.compute(predictions=preds, references=refs) if preds else -1
cer = cer_metric.compute(predictions=preds, references=refs) if preds else -1
wer_std = bootstrap_std(preds, refs, wer_metric.compute) if preds else -1
cer_std = bootstrap_std(preds, refs, cer_metric.compute) if preds else -1
elapsed = time.time() - t0
print(f"\nwhisper-large-v3 zero-shot (Miljón raw test split)  "
      f"n={count} audio_hours={total_seconds/3600:.2f} "
      f"WER={100*wer:.2f}% +/- {wer_std:.2f}%  CER={100*cer:.2f}% +/- {cer_std:.2f}%  "
      f"({elapsed/60:.1f}min)", flush=True)

results = {"n": count, "audio_hours": total_seconds/3600,
           "wer_pct": 100*wer, "wer_std": wer_std,
           "cer_pct": 100*cer, "cer_std": cer_std}
with open(os.path.expanduser("~/benchmark_whisper_large_milljon_raw_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to ~/benchmark_whisper_large_milljon_raw_results.json")
