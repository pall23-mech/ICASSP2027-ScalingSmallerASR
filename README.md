# Scaling smaller ASR models against multilingual ASR giants for low-resource languages: a comprehensive evaluation for Icelandic

Páll Rúnarsson, Jón Guðnason, Stefán Ólafsson, Giovanni Apruzzese
Language and Voice Laboratory & HUMI Laboratory, Reykjavík University

Training and evaluation code for the paper (submitted to ICASSP 2027). We fine-tune
wav2vec2-base (94M) and Whisper-Tiny (39M) on nested 5–500 h subsets of Samrómur
Milljón and 5–100 h subsets of Samrómur 21.05, and compare them against zero-shot
Whisper-Large-v3 and Omnilingual CTC-300M.

Models and evaluation data:
<https://huggingface.co/collections/palli23/scaling-smaller-asr-models-vs-multilingual-giants>

## Layout

```
train/   fine-tuning scripts (+ SLURM launchers)
eval/    benchmark scripts (+ SLURM launchers)
data/    construction of the vocabulary-controlled 21.05 subset
```

All jobs ran on the Elja HPC cluster (University of Iceland) on 2x A100 nodes. Scripts
read a Hugging Face token from the `HF_TOKEN` environment variable and write a
results JSON (WER/CER with bootstrap std) to the home directory.

## Training

| Script | Model | Training data | Hours |
|---|---|---|---|
| `train/wav2vec2_scaling_500h.py` | wav2vec2-base | `palli23/samromur-500h` (Samrómur Milljón, ~496 h pool) | 5, 10, 20, 50, 100, 300 (+ full pool) |
| `train/wav2vec2_scaling.py` | wav2vec2-base | `palli23/samromur-21.05` | 5, 10, 20, 50, 100 |
| `train/whisper_tiny_scaling.py` | Whisper-Tiny | `palli23/samromur-21.05` | 5, 10, 20, 50, 100 |

Subsets are nested (seed 42): each smaller subset is a strict subset of the larger ones.
A 20-minute development set is held out from the end of each training pool for checkpoint
selection. `whisper_tiny_scaling.py` is the 21.05 adaptation of the original
`samromur-500h` Whisper-Tiny script (see its header); the Milljón Whisper-Tiny runs
(5–500 h) used the same pipeline on `palli23/samromur-500h`. The Milljón wav2vec2-base
runs were trained in Google Colab; the training code is `train/colab_wav2vec2_milljon.py`
(lr 5e-5, 8 epochs, effective batch 32, as in the paper). Of the released Milljón
checkpoints, only the ~496 h one was trained with exactly these settings; the others used
the settings in the table below and will be retrained with this script. The matching benchmarks (Tables 1 and 2) as `eval/colab_benchmark_wav2vec2_milljon_test.py`
and `eval/colab_benchmark_wav2vec2_2105clean_test.py`.

### Hyperparameters actually used

Read from the `training_args.bin` stored with each released checkpoint. All runs use
AdamW, fp16 and seed 42.

| Scaling set | Hours | Learning rate | Epochs | Effective batch | Warmup steps |
|---|---|---|---|---|---|
| Whisper-Tiny, Milljón | 5–500 | 3e-4 | 5 | 256 | 200 |
| Whisper-Tiny, 21.05 | 5–100 | 3e-4 | 5 | 256 | 200 |
| wav2vec2-base, 21.05 | 5–100 | 5e-5 | 8 | 32 (16 × 2 accumulation) | 200 |
| wav2vec2-base, Milljón | 5, 10, 100 | 1e-4 | 8 | 32 | 500 |
| wav2vec2-base, Milljón | 50 | 1e-4 | 8 | 32 | 200 |
| wav2vec2-base, Milljón | 20, 300 | 2e-4 | 8 | 64 | 200 |
| wav2vec2-base, Milljón | ~496 (full pool) | 5e-5 | 8 | 32 (16 × 2 accumulation) | 200 |

Whisper-Tiny and the 21.05 wav2vec2-base set use one fixed configuration across all data
budgets. The Milljón wav2vec2-base set does not: learning rate, batch size and warmup vary
between budgets. The full-pool checkpoint, which scores worse than the 300 h one (paper
§5.1), was trained with a 4× lower learning rate and half the batch size of the 300 h run.

wav2vec2-base adds a CTC head with an Icelandic character vocabulary and freezes the
feature encoder for the first epoch. Whisper-Tiny training uses segment packing:
consecutive utterances are concatenated with 0.3 s of silence, up to 30 s per segment.

## Evaluation

| Script | Systems | Test set | Paper |
|---|---|---|---|
| `eval/benchmark_wav2vec2_scaling_cer.py` | wav2vec2-base, 21.05-trained | `samromur-21.05` test, first 4 h (2,420 utt.) | Table 4, "21.05, raw" |
| `eval/benchmark_tiny_scaling_cer.py` | Whisper-Tiny, 21.05-trained | `samromur-21.05` test, first 4 h (2,420 utt.) | Table 4, "21.05, raw" |
| `eval/benchmark_scaling_heldout_prompts_500h_memctrl.py` | both, Milljón-trained | `samromur-500h` `test_memctrl` (2,083 utt.) | Tables 3–4, "Milljón, mem.-ctrl." |
| `eval/benchmark_scaling_invocab.py` | both, 21.05-trained | 21.05 vocab-ctrl. (4,192 utt.) | Tables 3–4, "21.05, vocab-ctrl." |
| `eval/benchmark_whisper_large_500h_memctrl.py` | Whisper-Large-v3, zero-shot | `test_memctrl` | Table 5 |
| `eval/benchmark_omniasr_500h_memctrl.py` | Omni CTC-300M, zero-shot | `test_memctrl` | Table 5 |
| `eval/benchmark_whisper_large_invocab.py` | Whisper-Large-v3, zero-shot | 21.05 vocab-ctrl. | Table 5 |
| `eval/benchmark_omniasr_invocab.py` | Omni CTC-300M, zero-shot | 21.05 vocab-ctrl. | Table 5 |
| `eval/benchmark_whisper_large_milljon_raw.py` | Whisper-Large-v3, zero-shot | `samromur-milljon-splits` test (5,017 utt.) | Table 5 |
| `eval/benchmark_wav2vec2_500h_final.py` | wav2vec2-base, full ~496 h pool | `test_4h`, `test_memctrl` | §5.1 (Limitations) |

"First 4 h" means the first utterances of the test split, in dataset order, up to 4 h of
audio. Bootstrap standard deviations use 1,000 resamples (seed 42).

Whisper inference uses `repetition_penalty=1.2`, `no_repeat_ngram_size=3`,
`max_new_tokens=225`. wav2vec2 and Omni CTC use greedy CTC decoding.

## Text normalisation

References and hypotheses are normalised with the same function before scoring. The
function depends on the model family, matched to what each family can output.

**CTC models (wav2vec2-base, Omni CTC-300M):** Icelandic-alphabet normalisation.

```python
KEEP_CHARS = re.compile(r"[^a-záéíóúýðþæö\s]")

def normalize_text(t):
    t = t.lower()
    t = re.sub(r"<[^>]+>", " ", t)      # markup tags
    t = re.sub(r"\[[^\]]+\]", " ", t)   # bracketed annotations
    t = KEEP_CHARS.sub(" ", t)          # anything outside a-z + Icelandic letters -> space
    t = re.sub(r"\s+", " ", t)
    return t.strip()
```

The fine-tuned wav2vec2 CTC head has an Icelandic character vocabulary, so it cannot emit
digits or non-Icelandic letters. Removing them from the references keeps the reference
alphabet equal to the output alphabet. Consequences: digits are deleted; a foreign
letter such as `ü` becomes a space, so a word like "Zürich" is scored as two tokens
(`z rich`) in both reference and hypothesis.

**Whisper models (Whisper-Tiny, Whisper-Large-v3):** punctuation-only normalisation.

```python
def normalize(t):
    return re.sub(r"[^\w\sáéíóúýðþæö]", "", t.lower()).strip()
```

`\w` is Unicode-aware, so digits and all letters, including non-Icelandic ones, are kept.
Only punctuation is removed.

Within a model family, every corpus and every checkpoint is scored with the same
function, so scaling curves and cross-corpus comparisons are internally consistent.
Comparisons across families (e.g. wav2vec2-base vs Whisper-Large-v3 in Table 3) use
different normalisers. Samrómur read prompts contain few digits or foreign words, so the
effect on WER is expected to be small, but it is not zero.

## Data

`data/samromur2105_export_invocab_subset.py` builds the vocabulary-controlled subset of
the Samrómur 21.05 test set: utterances whose every word (lowercased, punctuation
removed) occurs in the 21.05 training transcripts. `data/samromur2105_invocab_analysis.py`
computes the OOV statistics.

The memorisation-controlled subset (`test_memctrl`, 2,083 utterances) contains the
`samromur-500h` test utterances whose prompt text never occurs in its training split.

## Requirements

Python 3.12 with:

```
torch==2.8.0
transformers==5.16.1
datasets==3.6.0
evaluate==0.4.6
jiwer==4.0.0
accelerate==1.14.0
huggingface_hub==1.29.0
numpy==2.5.2
soundfile==0.14.0
librosa==1.0.0
```

The Omni CTC-300M scripts additionally need Meta's
[`omnilingual-asr`](https://github.com/facebookresearch/omnilingual-asr) package,
installed in a separate environment.

## Credit

Páll Rúnarsson, HUMI lab, Reykjavík University.
