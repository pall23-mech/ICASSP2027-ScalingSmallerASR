# Exported unchanged from the Google Colab notebook used for the wav2vec2-base runs (cell 2).

"""
Benchmark wav2vec2-Base Scaling Models
======================================
Loads each palli23/wav2vec2-base-samromur-{N}h model from HuggingFace
and evaluates WER + CER on the palli23/samromur-500h test split.

Also evaluates facebook/wav2vec2-base (zero-shot) as baseline.
Results printed as a table and saved to results_wav2vec2.csv.

Models expected: 10h (collapsed), 20h, 50h, 100h, 300h
STD computed via bootstrap (n=1000).
"""

import re
import csv
import numpy as np
import torch
from datasets import load_dataset, Audio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import evaluate
from huggingface_hub import login
login()
# ---------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------
HF_REPO_PREFIX = "palli23/wav2vec2-base-samromur"
DATASET_ID     = "palli23/samromur-500h"
SUBSET_HOURS   = [5, 10, 20, 50, 100, 300]
TARGET_SR      = 16_000
BATCH_SIZE     = 32
RESULTS_FILE   = "results_wav2vec2.csv"
BOOTSTRAP_N    = 1000
SEED           = 42

MODELS = (
    [("zero-shot", "facebook/wav2vec2-base")] +
    [(f"{h}h", f"{HF_REPO_PREFIX}-{h}h") for h in SUBSET_HOURS]
)

# ---------------------------------------------------------------
# LOGIN
# ---------------------------------------------------------------
login()

# ---------------------------------------------------------------
# LOAD TEST SET ONCE
# ---------------------------------------------------------------
print("Loading test split...")
test_ds = load_dataset(DATASET_ID, split="test")
test_ds = test_ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
print(f"Test set: {len(test_ds)} utterances")

# ---------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------
wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

KEEP_CHARS = re.compile(r"[^a-záéíóúýðþæö\s]")

def normalize(t: str) -> str:
    if not t:
        return ""
    t = t.lower()
    t = re.sub(r"<[^>]+>",    " ", t)
    t = re.sub(r"\[[^\]]+\]", " ", t)
    t = KEEP_CHARS.sub(" ", t)
    t = re.sub(r"\s+",        " ", t)
    return t.strip()

# ---------------------------------------------------------------
# BOOTSTRAP STD
# ---------------------------------------------------------------
rng = np.random.default_rng(SEED)

def bootstrap_std(preds, refs, metric_fn, n=BOOTSTRAP_N):
    """Bootstrap standard deviation for a WER/CER metric."""
    scores = []
    idx = np.arange(len(preds))
    for _ in range(n):
        sample = rng.choice(idx, size=len(idx), replace=True)
        p = [preds[i] for i in sample]
        r = [refs[i]  for i in sample]
        try:
            scores.append(100 * metric_fn(predictions=p, references=r))
        except Exception:
            pass
    return float(np.std(scores)) if scores else -1.0

# ---------------------------------------------------------------
# BENCHMARK LOOP
# ---------------------------------------------------------------
results = []

for label, model_id in MODELS:
    print(f"\n{'='*60}")
    print(f"  Evaluating: {label}  ({model_id})")
    print(f"{'='*60}")

    try:
        processor = Wav2Vec2Processor.from_pretrained(model_id)
        model = Wav2Vec2ForCTC.from_pretrained(model_id)
        model.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)

        all_preds = []
        all_refs  = []

        for i in range(0, len(test_ds), BATCH_SIZE):
            batch = test_ds[i : i + BATCH_SIZE]

            arrays = [a["array"].astype(np.float32) for a in batch["audio"]]
            inputs = processor(
                arrays,
                sampling_rate=TARGET_SR,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs.input_values.to(device)

            with torch.no_grad():
                logits = model(input_values).logits

            pred_ids = torch.argmax(logits, dim=-1)
            preds    = processor.batch_decode(pred_ids)
            refs     = batch["text"]

            all_preds.extend([normalize(p) for p in preds])
            all_refs.extend([normalize(r) for r in refs])

            if i % (BATCH_SIZE * 10) == 0:
                print(f"  {i}/{len(test_ds)} utterances processed...")

        wer     = 100 * wer_metric.compute(predictions=all_preds, references=all_refs)
        cer     = 100 * cer_metric.compute(predictions=all_preds, references=all_refs)
        wer_std = bootstrap_std(all_preds, all_refs, wer_metric.compute)
        cer_std = bootstrap_std(all_preds, all_refs, cer_metric.compute)

        print(f"  WER: {wer:.2f}% ± {wer_std:.2f}%  CER: {cer:.2f}% ± {cer_std:.2f}%")
        results.append({
            "model": label, "model_id": model_id,
            "wer": wer, "wer_std": wer_std,
            "cer": cer, "cer_std": cer_std,
        })

    except Exception as e:
        print(f"  ERROR: {e}")
        results.append({
            "model": label, "model_id": model_id,
            "wer": -1, "wer_std": -1,
            "cer": -1, "cer_std": -1,
        })

    finally:
        try:
            del model
            torch.cuda.empty_cache()
        except:
            pass

# ---------------------------------------------------------------
# PRINT TABLE
# ---------------------------------------------------------------
print(f"\n{'='*60}")
print(f"{'Model':<12} {'WER (%)':>10} {'±':>6} {'CER (%)':>10} {'±':>6}")
print(f"{'-'*60}")
for r in results:
    if r["wer"] >= 0:
        print(f"{r['model']:<12} {r['wer']:>10.2f} {r['wer_std']:>6.2f} {r['cer']:>10.2f} {r['cer_std']:>6.2f}")
    else:
        print(f"{r['model']:<12} {'ERROR':>10} {'':>6} {'ERROR':>10} {'':>6}")
print(f"{'='*60}")

# ---------------------------------------------------------------
# SAVE CSV
# ---------------------------------------------------------------
with open(RESULTS_FILE, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["model", "model_id", "wer", "wer_std", "cer", "cer_std"]
    )
    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to {RESULTS_FILE}")
