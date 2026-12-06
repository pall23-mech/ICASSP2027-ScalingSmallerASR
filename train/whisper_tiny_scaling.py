"""
Whisper-Tiny Data Scaling Experiment -- samromur-21.05 variant
=================================================================
Trains openai/whisper-tiny on nested random subsets of palli23/samromur-21.05
to find the crossover point where <100M model beats zero-shot multilingual baselines.

Subset sizes: 5h, 10h, 20h, 50h, 100h
Each uploaded to HuggingFace as: palli23/whisper-tiny-samromur2105-{SIZE}h

Adapted from the original samromur-500h version for Elja (SLURM, non-interactive
batch execution) -- swapped the interactive login() for explicit HF_TOKEN handling,
everything else (packing strategy, subset construction, training loop) unchanged.

Packing strategy (on-the-fly in collator):
  - Consecutive utterances concatenated with 0.3s silence buffer
  - Greedy: keep adding until next utterance would exceed 30s total
  - Text joined with spaces
  - Subset selection: random sample with seed 42, nested (each smaller
    set is a strict subset of the larger)
"""

import os
import re
import sys
import random
import numpy as np
import torch
from dataclasses import dataclass
from typing import Any, List, Dict

from datasets import load_dataset, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    GenerationConfig,
)
import evaluate

# ---------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------
DATASET_ID       = "palli23/samromur-21.05"  ##or change for "palli23/samromur-500h" for the milljón training
BASE_MODEL_ID    = "openai/whisper-tiny"
SEED             = 42

SUBSET_HOURS     = [5, 10, 20, 50, 100]   # training sizes to run, [5, 10, 20, 50, 100, 300, 500] for the milljón training
TARGET_SR        = 16_000
BUFFER_SAMPLES   = int(0.3 * TARGET_SR)              # 0.3s silence between utterances
MAX_PACK_SAMPLES = 30 * TARGET_SR                    # 30s hard cap

# Training hyperparams (same for all subset sizes)
LEARNING_RATE    = 3e-4
NUM_EPOCHS       = 5
BATCH_SIZE       = 256
EVAL_BATCH_SIZE  = 64
WARMUP_STEPS     = 200
MAX_LABEL_TOKENS = 444

SILENCE = np.zeros(BUFFER_SAMPLES, dtype=np.float32)

# ---------------------------------------------------------------
# AUTH -- non-interactive, matching this project's Elja pattern
# ---------------------------------------------------------------
HF_TOKEN = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()

# ---------------------------------------------------------------
# LOAD FULL DATASET ONCE
# ---------------------------------------------------------------
print("Loading dataset...", flush=True)
full_ds = load_dataset(DATASET_ID, split="train", token=HF_TOKEN)
full_ds = full_ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))

# Pre-compute duration for every example from metadata column
# (avoids loading audio just for duration)
durations = np.array(full_ds["duration"], dtype=np.float32)  # seconds

# ---------------------------------------------------------------
# NESTED SUBSET BUILDER
# All smaller sets are strict subsets of larger ones.
# Strategy: shuffle indices with seed 42, take cumulative duration
# prefix up to target hours.
# ---------------------------------------------------------------
rng = random.Random(SEED)
all_indices = list(range(len(full_ds)))
rng.shuffle(all_indices)

shuffled_durations = durations[all_indices]
cumulative = np.cumsum(shuffled_durations)

# Carve 20-min dev set from the tail of the shuffled pool (no overlap with training)
DEV_HOURS = 20/60  # 20 minutes
total_seconds = float(cumulative[-1])
dev_start = int(np.searchsorted(cumulative, total_seconds - DEV_HOURS * 3600, side="right"))
dev_indices = all_indices[dev_start:]
train_indices_pool = all_indices[:dev_start]
train_cumulative = np.cumsum(shuffled_durations[:dev_start])
actual_dev_hours = sum(durations[i] for i in dev_indices) / 3600
print(f"Dev set: {len(dev_indices)} utterances ({actual_dev_hours:.2f}h)", flush=True)

def get_subset_indices(target_hours: float) -> List[int]:
    """Return the first N train-pool indices whose cumulative duration <= target_hours."""
    target_seconds = target_hours * 3600
    n = int(np.searchsorted(train_cumulative, target_seconds, side="right"))
    n = max(1, min(n, len(train_indices_pool)))
    return train_indices_pool[:n]

# Pre-compute all index sets (nested by construction)
subset_index_map: Dict[int, List[int]] = {}
for h in SUBSET_HOURS:
    idxs = get_subset_indices(h)
    actual_hours = train_cumulative[len(idxs) - 1] / 3600
    subset_index_map[h] = idxs
    print(f"  {h}h target -> {len(idxs)} utterances ({actual_hours:.2f}h actual)", flush=True)

# ---------------------------------------------------------------
# ON-THE-FLY PACKING COLLATOR
# ---------------------------------------------------------------
@dataclass
class PackingCollator:
    """
    Receives a batch of raw examples (audio + text).
    Greedily packs consecutive examples into segments <= 30s,
    with 0.3s silence between utterances.
    Returns padded input_features + label_ids for Whisper.
    """
    processor: Any

    def pack_examples(self, examples: List[Dict]) -> List[Dict]:
        """Pack a flat list of examples into longer segments."""
        packed = []
        current_audio = None
        current_text_parts = []
        current_duration = 0.0

        for ex in examples:
            arr = ex["audio"]["array"].astype(np.float32)
            dur = len(arr) / TARGET_SR
            text = (ex.get("text") or ex.get("sentence") or "").strip()

            if not text:
                continue

            # Would adding this utterance (+ buffer) exceed 30s?
            extra = dur + (BUFFER_SAMPLES / TARGET_SR if current_audio is not None else 0)
            if current_audio is not None and current_duration + extra > 30.0:
                # Flush current segment
                packed.append({
                    "audio": current_audio,
                    "text": " ".join(current_text_parts),
                })
                current_audio = None
                current_text_parts = []
                current_duration = 0.0

            # Start or extend current segment
            if current_audio is None:
                current_audio = arr
                current_duration = dur
            else:
                current_audio = np.concatenate([current_audio, SILENCE, arr])
                current_duration += BUFFER_SAMPLES / TARGET_SR + dur

            current_text_parts.append(text)

        # Flush remainder
        if current_audio is not None and current_text_parts:
            packed.append({
                "audio": current_audio,
                "text": " ".join(current_text_parts),
            })

        return packed

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        packed = self.pack_examples(features)

        if not packed:
            # Fallback: shouldn't happen, but avoid crash
            packed = [{"audio": np.zeros(TARGET_SR, dtype=np.float32), "text": "."}]

        input_features = []
        label_ids = []

        for seg in packed:
            feat = self.processor(
                audio=seg["audio"],
                sampling_rate=TARGET_SR,
                return_tensors="pt",
            ).input_features[0]
            input_features.append(feat)

            ids = self.processor.tokenizer(
                seg["text"],
                max_length=MAX_LABEL_TOKENS,
                truncation=True,
            ).input_ids
            label_ids.append(ids)

        # Pad input features (all same shape for Whisper mel, but pad anyway)
        batch_feats = self.processor.feature_extractor.pad(
            [{"input_features": f} for f in input_features],
            return_tensors="pt",
        )

        # Pad labels
        padded_labels = self.processor.tokenizer.pad(
            [{"input_ids": ids} for ids in label_ids],
            return_tensors="pt",
        )
        labels = padded_labels["input_ids"].masked_fill(
            padded_labels["attention_mask"].ne(1), -100
        )

        batch_feats["labels"] = labels
        return batch_feats


# ---------------------------------------------------------------
# SIMPLE COLLATOR FOR EVAL (already-mapped examples, no audio key)
# ---------------------------------------------------------------
@dataclass
class EvalCollator:
    processor: Any

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        batch_feats = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features],
            return_tensors="pt",
        )
        padded_labels = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features],
            return_tensors="pt",
        )
        batch_feats["labels"] = padded_labels["input_ids"].masked_fill(
            padded_labels["attention_mask"].ne(1), -100
        )
        return batch_feats

# ---------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------
wer_metric = evaluate.load("wer")

def normalize(t: str) -> str:
    return re.sub(r"[^\w\sáéíóúýðþæö]", "", t.lower()).strip()

def make_compute_metrics(processor):
    def compute_metrics(pred):
        try:
            predictions = pred.predictions
            # If predictions are logits, take argmax
            if predictions.ndim == 3:
                predictions = np.argmax(predictions, axis=-1)
            label_ids = pred.label_ids.copy()
            label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
            preds = [normalize(p) for p in processor.batch_decode(
                predictions, skip_special_tokens=True)]
            refs  = [normalize(r) for r in processor.batch_decode(
                label_ids, skip_special_tokens=True)]
            wer = 100 * wer_metric.compute(predictions=preds, references=refs)
            return {"wer": wer}
        except Exception as e:
            print(f"compute_metrics error: {e}", flush=True)
            return {"wer": -1.0}
    return compute_metrics

# ---------------------------------------------------------------
# EVAL DATASET -- carved dev split (~20min), fixed across all runs,
# no overlap with train by construction.
# ---------------------------------------------------------------
processor_global = WhisperProcessor.from_pretrained(
    BASE_MODEL_ID, language="is", task="transcribe"
)
processor_global.tokenizer.set_prefix_tokens(language="is", task="transcribe")

eval_ds = full_ds.select(dev_indices)
print(f"Dev set selected: {len(eval_ds)} utterances", flush=True)

# Map eval set (individual utterances, no packing -- clean WER)
def eval_map_fn(ex):
    text = (ex.get("text") or ex.get("sentence") or ".").strip() or "."
    inputs = processor_global(
        audio=ex["audio"]["array"],
        sampling_rate=TARGET_SR,
        return_tensors="pt",
    )
    return {
        "input_features": inputs.input_features[0],
        "labels": processor_global.tokenizer(
            text, max_length=MAX_LABEL_TOKENS, truncation=True
        ).input_ids,
    }

eval_ds_mapped = eval_ds.map(
    eval_map_fn,
    remove_columns=eval_ds.column_names,
    desc="Mapping eval set",
)

# ---------------------------------------------------------------
# TRAINING LOOP -- one run per subset size
# Local-only: no HF upload needed. Skips any subset size whose output
# dir already has a saved model (resume-safe after the earlier crash).
# ---------------------------------------------------------------
for target_hours in SUBSET_HOURS:
    output_dir = os.path.expanduser(f"~/whisper-tiny-samromur2105-{target_hours}h")
    if os.path.exists(os.path.join(output_dir, "model.safetensors")):
        print(f"\n{target_hours}h: already trained locally, skipping", flush=True)
        continue

    print(f"\n{'='*60}", flush=True)
    print(f"  Training on {target_hours}h subset", flush=True)
    print(f"{'='*60}", flush=True)

    # --- Fresh model from raw openai/whisper-tiny ---
    processor = WhisperProcessor.from_pretrained(
        BASE_MODEL_ID, language="is", task="transcribe"
    )
    processor.tokenizer.set_prefix_tokens(language="is", task="transcribe")

    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_ID)
    model.config.use_cache = False

    gen_cfg = GenerationConfig.from_model_config(model.config)
    gen_cfg.max_length = 448
    gen_cfg.forced_decoder_ids = None
    model.generation_config = gen_cfg

    # --- Subset dataset ---
    train_indices = subset_index_map[target_hours]
    train_ds = full_ds.select(train_indices)
    print(f"  Training examples: {len(train_ds)}", flush=True)

    # --- Collator (packs on the fly) ---
    collator = PackingCollator(processor=processor)

    os.makedirs(output_dir, exist_ok=True)

    # --- Training args ---
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,

        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,

        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_steps=WARMUP_STEPS,
        lr_scheduler_type="cosine",

        fp16=True,
        predict_with_generate=True,

        save_strategy="no",
        eval_strategy="epoch",
        logging_strategy="epoch",

        load_best_model_at_end=False,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,  # avoid CUDA+fork deadlock (confirmed issue on this project's Thor run)
    )

    eval_collator = EvalCollator(processor=processor)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds_mapped,
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor,
    )
    # Override eval dataloader collator
    trainer.eval_collator = eval_collator
    trainer._get_eval_sampler = trainer._get_train_sampler  # reuse sampler logic
    from torch.utils.data import DataLoader, SequentialSampler
    trainer.get_eval_dataloader = lambda dataset=None: DataLoader(
        eval_ds_mapped,
        batch_size=EVAL_BATCH_SIZE,
        sampler=SequentialSampler(eval_ds_mapped),
        collate_fn=eval_collator,
    )

    trainer.train()

    # --- Save locally (no HF upload needed) ---
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    print(f"  Saved to {output_dir}", flush=True)

    # Free memory before next run
    del model, trainer
    torch.cuda.empty_cache()

print("\nAll scaling runs complete.", flush=True)
