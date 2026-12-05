#!/usr/bin/env python3
"""
Evaluate the new wav2vec2-base-samromur-500h checkpoint on:
  (1) samromur-500h test_4h split (4,428 utt, 4h-capped) -- fills the
      missing 500h row in Table 1 (tab:indist).
  (2) the samromur-500h mem-ctrl set (2,083 utt, local manifest) -- fills
      the missing 500h row in Table 5's Miljon mem-ctrl column.

CTC greedy decoding, no packing/concatenation -- each test utterance
evaluated individually, matching every other checkpoint's methodology
(benchmark_wav2vec2_scaling.py / benchmark_scaling_heldout_prompts_500h_memctrl.py).
"""
import os, re, csv, json, time
import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from datasets import load_dataset, Audio
import soundfile as sf
import evaluate

HF_TOKEN = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
TARGET_SR = 16000
BOOTSTRAP_N = 1000
SEED = 42
MODEL_REPO = "palli23/wav2vec2-base-samromur-500h"

KEEP_CHARS = re.compile(r"[^a-záéíóúýðþæö\s]")
def normalize_text(t):
    if not t:
        return ""
    t = t.lower()
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\[[^\]]+\]", " ", t)
    t = KEEP_CHARS.sub(" ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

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

print(f"Loading {MODEL_REPO}...", flush=True)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_REPO, token=HF_TOKEN).to(device)
model.eval()
processor = Wav2Vec2Processor.from_pretrained(MODEL_REPO, token=HF_TOKEN)

def run_eval(audio_arrays, texts, label):
    preds, refs = [], []
    t0 = time.time()
    for i, (arr, text) in enumerate(zip(audio_arrays, texts)):
        inputs = processor(arr, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)
        with torch.no_grad():
            logits = model(input_values).logits
        pred_ids = torch.argmax(logits, dim=-1)
        pred = processor.batch_decode(pred_ids)[0]
        preds.append(normalize_text(pred))
        refs.append(normalize_text(text))
        if (i + 1) % 500 == 0:
            print(f"    {i+1}/{len(texts)}, {(time.time()-t0)/60:.1f}min elapsed...", flush=True)

    wer = wer_metric.compute(predictions=preds, references=refs)
    cer = cer_metric.compute(predictions=preds, references=refs)
    wer_std = bootstrap_std(preds, refs, wer_metric.compute)
    cer_std = bootstrap_std(preds, refs, cer_metric.compute)
    elapsed = time.time() - t0
    print(f"\n{label}: n={len(preds)} WER={100*wer:.2f}% +/- {wer_std:.2f}%  "
          f"CER={100*cer:.2f}% +/- {cer_std:.2f}%  ({elapsed/60:.1f}min)", flush=True)
    return {"n": len(preds), "wer_pct": 100*wer, "wer_std": wer_std,
            "cer_pct": 100*cer, "cer_std": cer_std}

results = {}

print("\n=== samromur-500h test_4h (Table 1) ===", flush=True)
ds = load_dataset("palli23/samromur-500h", split="test_4h", token=HF_TOKEN)
ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
print(f"Loaded {len(ds)} examples", flush=True)
audio_arrays = [np.array(ex["array"], dtype=np.float32) for ex in ds["audio"]]
texts = ds["text"]
results["test_4h"] = run_eval(audio_arrays, texts, "samromur-500h test_4h")

print("\n=== Miljon mem-ctrl (Table 5) ===", flush=True)
BASE_DIR = os.path.expanduser("~/samromur500h-memctrl")
MANIFEST = os.path.join(BASE_DIR, "manifest.csv")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
memctrl_examples = []
with open(MANIFEST, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        path = os.path.join(AUDIO_DIR, row["audio_id"] + ".flac")
        memctrl_examples.append((path, row["text"]))
memctrl_audio = []
memctrl_texts = []
for path, text in memctrl_examples:
    arr, sr = sf.read(path)
    assert sr == TARGET_SR
    memctrl_audio.append(arr.astype(np.float32))
    memctrl_texts.append(text)
print(f"Loaded {len(memctrl_audio)} mem-ctrl examples", flush=True)
results["memctrl"] = run_eval(memctrl_audio, memctrl_texts, "Miljon mem-ctrl")

with open(os.path.expanduser("~/benchmark_wav2vec2_500h_final_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved to ~/benchmark_wav2vec2_500h_final_results.json")
