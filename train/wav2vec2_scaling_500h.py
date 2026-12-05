"""
wav2vec2-Base Data Scaling Experiment -- 500h subset only
=================================================================
Trains facebook/wav2vec2-base on the 500h nested subset of
palli23/samromur-500h (primary Miljon-derived training pool). Same
seed (42), same nested subset construction as the existing 5/10/20/50/
100/300h wav2vec2-base checkpoints and the Whisper-Tiny scaling
experiment, so the 500h checkpoint slots into the same Table 1 row
structure as Whisper-Tiny's 500h row.

Only 500h is trained here -- 50/100/300h already exist as
palli23/wav2vec2-base-samromur-{50,100,300}h.
"""

import os
import re
import random
import numpy as np
import torch
from dataclasses import dataclass
from typing import Any, List, Dict

from datasets import load_dataset, Audio
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
    Wav2Vec2ForCTC,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
import evaluate
from huggingface_hub import HfApi

# ---------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------
HF_REPO_PREFIX  = "palli23/wav2vec2-base-samromur"
DATASET_ID      = "palli23/samromur-500h"
BASE_MODEL_ID   = "facebook/wav2vec2-base"
SEED            = 42

SUBSET_HOURS    = [50, 100, 300, 500]   # kept identical to the original list so the
TARGET_HOURS    = 500                    # 500h prefix-cut lands on the exact same indices
TARGET_SR       = 16_000

LEARNING_RATE   = 5e-5
NUM_EPOCHS      = 8
BATCH_SIZE      = 16
EVAL_BATCH_SIZE = 16
WARMUP_STEPS    = 200
GRAD_ACCUM      = 2

OUTPUT_DIR = os.path.expanduser(f"~/wav2vec2-base-samromur-{TARGET_HOURS}h")

# ---------------------------------------------------------------
# AUTH -- non-interactive
# ---------------------------------------------------------------
HF_TOKEN = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()

# ---------------------------------------------------------------
# LOAD FULL DATASET ONCE
# ---------------------------------------------------------------
print("Loading dataset...", flush=True)
full_ds = load_dataset(DATASET_ID, split="train", token=HF_TOKEN)
full_ds = full_ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
durations = np.array(full_ds["duration"], dtype=np.float32)

# ---------------------------------------------------------------
# SAME NESTED SUBSET + DEV SPLIT AS THE OTHER SIZES
# ---------------------------------------------------------------
rng = random.Random(SEED)
all_indices = list(range(len(full_ds)))
rng.shuffle(all_indices)

shuffled_durations = durations[all_indices]
cumulative = np.cumsum(shuffled_durations)

DEV_HOURS    = 20/60
total_seconds = float(cumulative[-1])
dev_start    = int(np.searchsorted(cumulative, total_seconds - DEV_HOURS * 3600, side="right"))
dev_indices  = all_indices[dev_start:]
train_pool   = all_indices[:dev_start]
train_cumulative = np.cumsum(shuffled_durations[:dev_start])
actual_dev_hours = sum(durations[i] for i in dev_indices) / 3600
print(f"Dev set: {len(dev_indices)} utterances ({actual_dev_hours:.2f}h)", flush=True)

def get_subset_indices(target_hours: float) -> List[int]:
    target_seconds = target_hours * 3600
    n = int(np.searchsorted(train_cumulative, target_seconds, side="right"))
    n = max(1, min(n, len(train_pool)))
    return train_pool[:n]

train_indices = get_subset_indices(TARGET_HOURS)
actual_hours = train_cumulative[len(train_indices) - 1] / 3600
print(f"  {TARGET_HOURS}h target -> {len(train_indices)} utterances ({actual_hours:.2f}h actual)", flush=True)

# ---------------------------------------------------------------
# VOCABULARY -- build from full training pool text (same pool used
# for every subset size, so vocab is identical across checkpoints)
# ---------------------------------------------------------------
KEEP_CHARS = re.compile(r"[^a-záéíóúýðþæö\s]")

def normalize_text(t: str) -> str:
    if not t:
        return ""
    t = t.lower()
    t = re.sub(r"<[^>]+>",    " ", t)
    t = re.sub(r"\[[^\]]+\]", " ", t)
    t = KEEP_CHARS.sub(" ", t)
    t = re.sub(r"\s+",        " ", t)
    return t.strip()

print("Building vocabulary from training pool...", flush=True)
vocab_chars = set()
texts = full_ds.select(train_pool)["text"]
for t in texts:
    vocab_chars.update(normalize_text(t))
vocab_chars.discard(" ")

vocab = {c: i for i, c in enumerate(sorted(vocab_chars))}
vocab["[UNK]"] = len(vocab)
vocab["[PAD]"] = len(vocab)
vocab["|"]     = vocab.pop(" ") if " " in vocab else len(vocab)

import json, tempfile
vocab_dir = tempfile.mkdtemp()
vocab_path = os.path.join(vocab_dir, "vocab.json")
with open(vocab_path, "w") as f:
    json.dump(vocab, f, ensure_ascii=False)

print(f"Vocab size: {len(vocab)} characters", flush=True)

def make_processor():
    tokenizer = Wav2Vec2CTCTokenizer(
        vocab_path,
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=TARGET_SR,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=False,
    )
    return Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

def make_map_fn(processor):
    def map_fn(example):
        text = normalize_text(example.get("text") or example.get("sentence") or "")
        inputs = processor(
            example["audio"]["array"],
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=True,
        )
        labels = processor.tokenizer(text=text).input_ids
        return {
            "input_values": inputs.input_values[0],
            "labels": torch.tensor(labels),
        }
    return map_fn

@dataclass
class DataCollatorCTCWithPadding:
    processor: Any

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids":    f["labels"]}       for f in features]
        batch        = self.processor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels
        return batch

# Raw-audio collator: processes audio per-batch instead of eagerly mapping
# the whole 500h subset up front -- avoids the OOM crash seen at 50h/100h
# on the 21.05 variant of this script when the full set was pre-mapped.
@dataclass
class RawAudioCTCCollator:
    processor: Any

    def __call__(self, examples: List[Dict]) -> Dict[str, torch.Tensor]:
        input_features, label_features = [], []
        for ex in examples:
            text = normalize_text(ex.get("text") or ex.get("sentence") or "")
            inputs = self.processor(
                ex["audio"]["array"], sampling_rate=TARGET_SR, return_tensors="pt", padding=True,
            )
            labels = self.processor.tokenizer(text=text).input_ids
            input_features.append({"input_values": inputs.input_values[0]})
            label_features.append({"input_ids": torch.tensor(labels)})

        batch = self.processor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

class UnfreezeCallback(TrainerCallback):
    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        if state.epoch is not None and state.epoch >= 1:
            if hasattr(model, "unfreeze_feature_encoder"):
                model.unfreeze_feature_encoder()

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

def make_compute_metrics(processor):
    def compute_metrics(pred):
        try:
            pred_ids  = np.argmax(pred.predictions, axis=-1)
            pred_str  = processor.batch_decode(pred_ids)
            label_ids = pred.label_ids.copy()
            label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
            label_str = processor.batch_decode(label_ids, group_tokens=False)
            pred_str  = [normalize_text(s) for s in pred_str]
            label_str = [normalize_text(s) for s in label_str]
            return {
                "wer": 100 * wer_metric.compute(predictions=pred_str, references=label_str),
                "cer": 100 * cer_metric.compute(predictions=pred_str, references=label_str),
            }
        except Exception as e:
            print(f"compute_metrics error: {e}", flush=True)
            return {"wer": -1.0, "cer": -1.0}
    return compute_metrics

processor_global = make_processor()
eval_ds = full_ds.select(dev_indices)
eval_ds_mapped = eval_ds.map(
    make_map_fn(processor_global),
    remove_columns=eval_ds.column_names,
    desc="Mapping dev set",
)

print(f"\n{'='*60}\n  Training on {TARGET_HOURS}h subset\n{'='*60}", flush=True)

processor = make_processor()
model = Wav2Vec2ForCTC.from_pretrained(
    BASE_MODEL_ID,
    ctc_loss_reduction="mean",
    pad_token_id=processor.tokenizer.pad_token_id,
    vocab_size=len(processor.tokenizer),
    ignore_mismatched_sizes=True,
)
model.freeze_feature_encoder()

n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params/1e6:.1f}M", flush=True)

train_ds = full_ds.select(train_indices)
print(f"  Training examples: {len(train_ds)}", flush=True)

os.makedirs(OUTPUT_DIR, exist_ok=True)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    num_train_epochs=NUM_EPOCHS,
    warmup_steps=WARMUP_STEPS,
    fp16=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    remove_unused_columns=False,
    report_to="none",
    dataloader_num_workers=0,
    save_total_limit=2,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds_mapped,
    data_collator=RawAudioCTCCollator(processor),
    compute_metrics=make_compute_metrics(processor),
    processing_class=processor,
    callbacks=[UnfreezeCallback()],
)
eval_collator = DataCollatorCTCWithPadding(processor)
from torch.utils.data import DataLoader, SequentialSampler
trainer.get_eval_dataloader = lambda dataset=None: DataLoader(
    eval_ds_mapped,
    batch_size=EVAL_BATCH_SIZE,
    sampler=SequentialSampler(eval_ds_mapped),
    collate_fn=eval_collator,
)

import glob
resume_ckpt = None
existing = sorted(glob.glob(os.path.join(OUTPUT_DIR, "checkpoint-*")), key=os.path.getmtime)
if existing:
    resume_ckpt = existing[-1]
    print(f"  Resuming from {resume_ckpt}", flush=True)

trainer.train(resume_from_checkpoint=resume_ckpt)

trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print(f"  Saved to {OUTPUT_DIR}", flush=True)

api = HfApi()
repo_id = f"{HF_REPO_PREFIX}-{TARGET_HOURS}h"
api.create_repo(repo_id=repo_id, private=True, exist_ok=True, token=HF_TOKEN)
api.upload_folder(folder_path=OUTPUT_DIR, repo_id=repo_id, repo_type="model", token=HF_TOKEN)
print(f"  Uploaded to {repo_id}", flush=True)

print("\nwav2vec2-base 500h scaling run complete.", flush=True)
