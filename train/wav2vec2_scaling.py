"""
wav2vec2-Base Data Scaling Experiment -- samromur-21.05 variant
=================================================================
Trains facebook/wav2vec2-base on nested random subsets of palli23/samromur-21.05.
Same seed (42), same nested subset construction, same subset sizes as the
whisper_tiny_scaling.py experiment -- guarantees identical train/dev splits
across architectures for a genuine apples-to-apples comparison.

Subset sizes: 5h, 10h, 20h, 50h, 100h
Local-only, no HF upload.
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

# ---------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------
DATASET_ID      = "palli23/samromur-21.05" #or change for "palli23/samromur-500h" for the milljón experiment
BASE_MODEL_ID   = "facebook/wav2vec2-base"
SEED            = 42

SUBSET_HOURS    = [5, 10, 20, 50, 100]  #[5, 10, 20, 50, 100, 300, 500] for milljón variant
TARGET_SR       = 16_000

LEARNING_RATE   = 5e-5
NUM_EPOCHS      = 8
BATCH_SIZE      = 16
EVAL_BATCH_SIZE = 16
WARMUP_STEPS    = 200
GRAD_ACCUM      = 2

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
# SAME NESTED SUBSET + DEV SPLIT AS WHISPER-TINY EXPERIMENT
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

subset_index_map: Dict[int, List[int]] = {}
for h in SUBSET_HOURS:
    idxs = get_subset_indices(h)
    actual_hours = train_cumulative[len(idxs) - 1] / 3600
    subset_index_map[h] = idxs
    print(f"  {h}h target -> {len(idxs)} utterances ({actual_hours:.2f}h actual)", flush=True)

# ---------------------------------------------------------------
# VOCABULARY -- build from full training pool text
# samromur-21.05 uses "sentence", not "text" -- the original script's
# vocab-building step read ["text"], which doesn't exist on this dataset
# and would crash immediately. Fixed below.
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
texts = full_ds.select(train_pool)["sentence"]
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

# ---------------------------------------------------------------
# PROCESSOR -- rebuilt each run from same vocab
# ---------------------------------------------------------------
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

# ---------------------------------------------------------------
# MAP FUNCTIONS
# ---------------------------------------------------------------
def make_map_fn(processor):
    def map_fn(example):
        text = normalize_text(example.get("sentence") or example.get("text") or "")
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

# ---------------------------------------------------------------
# COLLATOR (eval -- consumes already-mapped examples)
# ---------------------------------------------------------------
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

# ---------------------------------------------------------------
# COLLATOR (train -- processes raw audio on the fly per batch, not
# eagerly for the whole dataset up front. The original script's
# train_ds.map(...) materialized every example's processed waveform
# in memory before training started -- fine at 20h, crashed (no
# traceback, consistent with an OOM kill) at 50h/100h. This trades a
# small amount of per-step CPU work for a flat, small memory footprint
# regardless of subset size.
# ---------------------------------------------------------------
@dataclass
class RawAudioCTCCollator:
    processor: Any

    def __call__(self, examples: List[Dict]) -> Dict[str, torch.Tensor]:
        input_features, label_features = [], []
        for ex in examples:
            text = normalize_text(ex.get("sentence") or ex.get("text") or "")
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

# ---------------------------------------------------------------
# UNFREEZE CALLBACK -- freeze feature encoder epoch 0, unfreeze after
# ---------------------------------------------------------------
class UnfreezeCallback(TrainerCallback):
    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        if state.epoch is not None and state.epoch >= 1:
            if hasattr(model, "unfreeze_feature_encoder"):
                model.unfreeze_feature_encoder()

# ---------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------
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

# ---------------------------------------------------------------
# MAP EVAL DATASET ONCE -- same dev set across all runs
# ---------------------------------------------------------------
processor_global = make_processor()

eval_ds = full_ds.select(dev_indices)
eval_ds_mapped = eval_ds.map(
    make_map_fn(processor_global),
    remove_columns=eval_ds.column_names,
    desc="Mapping dev set",
)

# ---------------------------------------------------------------
# TRAINING LOOP -- local only, resume-safe (skips already-trained sizes)
# ---------------------------------------------------------------
for target_hours in SUBSET_HOURS:
    output_dir = os.path.expanduser(f"~/wav2vec2-base-samromur2105-{target_hours}h")
    if os.path.exists(os.path.join(output_dir, "model.safetensors")):
        print(f"\n{target_hours}h: already trained locally, skipping", flush=True)
        continue

    print(f"\n{'='*60}", flush=True)
    print(f"  Training on {target_hours}h subset", flush=True)
    print(f"{'='*60}", flush=True)

    processor = make_processor()

    # Fresh model -- English pretrained wav2vec2-base, new CTC head for Icelandic vocab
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

    # Subset dataset -- NOT eagerly mapped (see RawAudioCTCCollator above);
    # kept as raw audio+text, processed per-batch during training instead.
    train_indices = subset_index_map[target_hours]
    train_ds = full_ds.select(train_indices)
    print(f"  Training examples: {len(train_ds)}", flush=True)

    os.makedirs(output_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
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
        dataloader_num_workers=0,  # avoid CUDA+fork deadlock (confirmed issue on this project's Thor run)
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
    # eval_ds_mapped is already-mapped (input_values/labels keys), but the
    # Trainer's single data_collator is RawAudioCTCCollator (expects raw
    # audio/sentence keys) -- fine for train, KeyError on eval. Override
    # the eval dataloader to use the matching collator for mapped data.
    eval_collator = DataCollatorCTCWithPadding(processor)
    from torch.utils.data import DataLoader, SequentialSampler
    trainer.get_eval_dataloader = lambda dataset=None: DataLoader(
        eval_ds_mapped,
        batch_size=EVAL_BATCH_SIZE,
        sampler=SequentialSampler(eval_ds_mapped),
        collate_fn=eval_collator,
    )

    trainer.train()

    # Save locally (no HF upload needed)
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    print(f"  Saved to {output_dir}", flush=True)

    del model, trainer
    torch.cuda.empty_cache()

print("\nAll wav2vec2-base scaling runs complete.", flush=True)
