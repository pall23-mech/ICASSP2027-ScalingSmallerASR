#!/usr/bin/env python3
"""
Benchmark the PRIMARY samromur-500h-trained wav2vec2-base and whisper-tiny
scaling checkpoints (palli23/wav2vec2-base-samromur-{h}h,
palli23/whisper-tiny-samromur-{h}h, pulled from HF hub) against the
samromur-500h memorisation-control subset: 2,083 test-split recordings
(2,045 unique sentences) whose prompt sentence never appears anywhere in
samromur-500h's own 499,167-row training set -- the exact pool these
checkpoints were actually trained on. Replaces the smaller 371-utt
Miljon-corpus held-out-prompt subset (built from a different, larger
881,753-row training pool the checkpoints were NOT directly trained on)
with a larger, more precisely-matched memorisation control.

Same repetition-controlled generation (whisper) / CTC greedy decode
(wav2vec2), text normalization, and WER+CER+bootstrap methodology as
benchmark_scaling_heldout_prompts_milljon.py.
"""
import os, re, csv, json, time
import numpy as np
import torch
import soundfile as sf
from transformers import (
    WhisperForConditionalGeneration, WhisperProcessor,
    Wav2Vec2ForCTC, Wav2Vec2Processor,
)
import evaluate

HF_TOKEN = open(os.path.expanduser('~/.cache/huggingface/token')).read().strip()
BASE_DIR = os.path.expanduser('~/samromur500h-memctrl')
MANIFEST = os.path.join(BASE_DIR, 'manifest.csv')
AUDIO_DIR = os.path.join(BASE_DIR, 'audio')
TARGET_SR = 16000
WAV2VEC2_HOURS = [5, 10, 20, 50, 100, 300]
WHISPER_HOURS = [5, 10, 20, 50, 100, 300, 500]
BOOTSTRAP_N = 1000
SEED = 42

device = 'cuda' if torch.cuda.is_available() else 'cpu'
wer_metric = evaluate.load('wer')
cer_metric = evaluate.load('cer')
rng = np.random.default_rng(SEED)

def bootstrap_std(preds, refs, metric_fn, n=BOOTSTRAP_N):
    scores = []
    idx = np.arange(len(preds))
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        try: scores.append(100 * metric_fn(predictions=[preds[i] for i in s], references=[refs[i] for i in s]))
        except: pass
    return float(np.std(scores)) if scores else -1.0

def normalize_whisper(t):
    return re.sub(r'[^\w\sáéíóúýðþæö]', '', t.lower()).strip()

KEEP_CHARS = re.compile(r'[^a-záéíóúýðþæö\s]')
def normalize_w2v2(t):
    if not t:
        return ''
    t = t.lower()
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'\[[^\]]+\]', ' ', t)
    t = KEEP_CHARS.sub(' ', t)
    t = re.sub(r'\s+', ' ', t)
    return t.strip()

print('Loading manifest + audio...', flush=True)
examples = []
with open(MANIFEST, newline='', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        path = os.path.join(AUDIO_DIR, row['audio_id'] + '.flac')
        examples.append({'path': path, 'text': row['text']})
print(f'Loaded {len(examples)} memorisation-control examples', flush=True)

audio_arrays = []
for ex in examples:
    arr, sr = sf.read(ex['path'])
    assert sr == TARGET_SR, f'unexpected sample rate {sr} for {ex["path"]}'
    audio_arrays.append(arr.astype(np.float32))

def eval_whisper(repo_id, results, key):
    try:
        model = WhisperForConditionalGeneration.from_pretrained(
            repo_id, token=HF_TOKEN,
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32
        ).to(device)
        processor = WhisperProcessor.from_pretrained(repo_id, token=HF_TOKEN)
    except Exception as e:
        print(f'  SKIPPED: {repo_id} ({e})', flush=True)
        results[key] = {'error': str(e)}
        return
    model.eval()

    preds, refs = [], []
    t0 = time.time()
    for i, (arr, ex) in enumerate(zip(audio_arrays, examples)):
        input_features = processor(arr, sampling_rate=TARGET_SR, return_tensors='pt').input_features
        input_features = input_features.to(device, dtype=model.dtype)
        with torch.no_grad():
            generated = model.generate(
                input_features, max_new_tokens=225,
                repetition_penalty=1.2, no_repeat_ngram_size=3,
            )
        pred = processor.batch_decode(generated, skip_special_tokens=True)[0]
        preds.append(normalize_whisper(pred))
        refs.append(normalize_whisper(ex['text']))
        if (i + 1) % 500 == 0:
            print(f'    {i+1}/{len(examples)}, {(time.time()-t0)/60:.1f}min elapsed...', flush=True)

    _finish(key, preds, refs, results, t0)
    del model
    torch.cuda.empty_cache()

def eval_wav2vec2(repo_id, results, key):
    try:
        model = Wav2Vec2ForCTC.from_pretrained(repo_id, token=HF_TOKEN).to(device)
        processor = Wav2Vec2Processor.from_pretrained(repo_id, token=HF_TOKEN)
    except Exception as e:
        print(f'  SKIPPED: {repo_id} ({e})', flush=True)
        results[key] = {'error': str(e)}
        return
    model.eval()

    preds, refs = [], []
    t0 = time.time()
    for i, (arr, ex) in enumerate(zip(audio_arrays, examples)):
        inputs = processor(arr, sampling_rate=TARGET_SR, return_tensors='pt', padding=True)
        input_values = inputs.input_values.to(device)
        with torch.no_grad():
            logits = model(input_values).logits
        pred_ids = torch.argmax(logits, dim=-1)
        pred = processor.batch_decode(pred_ids)[0]
        preds.append(normalize_w2v2(pred))
        refs.append(normalize_w2v2(ex['text']))
        if (i + 1) % 500 == 0:
            print(f'    {i+1}/{len(examples)}, {(time.time()-t0)/60:.1f}min elapsed...', flush=True)

    _finish(key, preds, refs, results, t0)
    del model
    torch.cuda.empty_cache()

def _finish(key, preds, refs, results, t0):
    wer = wer_metric.compute(predictions=preds, references=refs) if preds else -1
    cer = cer_metric.compute(predictions=preds, references=refs) if preds else -1
    wer_std = bootstrap_std(preds, refs, wer_metric.compute) if preds else -1
    cer_std = bootstrap_std(preds, refs, cer_metric.compute) if preds else -1
    elapsed = time.time() - t0
    print(f'  {key}: n={len(preds)} WER={100*wer:.2f}% +/- {wer_std:.2f}%  '
          f'CER={100*cer:.2f}% +/- {cer_std:.2f}%  ({elapsed/60:.1f}min)', flush=True)
    results[key] = {'n': len(preds), 'wer_pct': 100*wer, 'wer_std': wer_std,
                     'cer_pct': 100*cer, 'cer_std': cer_std}

results = {}

print(f'\n{"="*60}\nwhisper-tiny (samromur-500h-trained) scaling checkpoints\n{"="*60}', flush=True)
for h in WHISPER_HOURS:
    key = f'whisper-tiny-{h}h'
    print(f'\n--- {key} ---', flush=True)
    eval_whisper(f'palli23/whisper-tiny-samromur-{h}h', results, key)

print(f'\n{"="*60}\nwav2vec2-base (samromur-500h-trained) scaling checkpoints\n{"="*60}', flush=True)
for h in WAV2VEC2_HOURS:
    key = f'wav2vec2-base-{h}h'
    print(f'\n--- {key} ---', flush=True)
    eval_wav2vec2(f'palli23/wav2vec2-base-samromur-{h}h', results, key)

print(f'\n{"="*60}\nMEM-CTRL BENCHMARK, SAMROMUR-500H-TRAINED (2,083 novel-sentence clips)\n{"="*60}')
for key, r in results.items():
    if 'error' in r:
        print(f'  {key}: ERROR/SKIPPED ({r["error"]})')
    else:
        print(f'  {key}: WER={r["wer_pct"]:.2f}% +/- {r["wer_std"]:.2f}%  '
              f'CER={r["cer_pct"]:.2f}% +/- {r["cer_std"]:.2f}%  (n={r["n"]})')

with open(os.path.expanduser('~/benchmark_scaling_500h_memctrl_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print('\nSaved to ~/benchmark_scaling_500h_memctrl_results.json')
