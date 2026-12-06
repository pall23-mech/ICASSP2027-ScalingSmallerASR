# Evaluation scripts

One script per (systems, test set) pair. Find the paper table you want below, run that
script, and read the result file it writes.

## Which script gives which table

| Paper | Systems | Test set | Script |
|---|---|---|---|
| Table 1 | wav2vec2-base, Milljón-trained (5–300 h) + zero-shot wav2vec2-base | Milljón test | `colab_benchmark_wav2vec2_milljon_test.py` |
| Table 2 | wav2vec2-base, Milljón-trained (10–300 h) + LVL 967h + Omni-300M | 21.05 clean test | `colab_benchmark_wav2vec2_2105clean_test.py` |
| Tables 3–4, "Milljón, mem.-ctrl." | wav2vec2-base (5–300 h) and Whisper-Tiny (5–500 h), Milljón-trained | Milljón mem.-ctrl. | `benchmark_scaling_heldout_prompts_500h_memctrl.py` |
| Tables 3–4, "21.05, vocab-ctrl." | wav2vec2-base and Whisper-Tiny (5–100 h), 21.05-trained | 21.05 vocab-ctrl. | `benchmark_scaling_invocab.py` |
| Table 4, "21.05, raw" | wav2vec2-base (5–100 h), 21.05-trained | 21.05 test, first 4 h | `benchmark_wav2vec2_scaling_cer.py` |
| Table 4, "21.05, raw" | Whisper-Tiny (5–100 h), 21.05-trained | 21.05 test, first 4 h | `benchmark_tiny_scaling_cer.py` |
| Table 5 | Whisper-Large-v3, zero-shot | Milljón mem.-ctrl. | `benchmark_whisper_large_500h_memctrl.py` |
| Table 5 | Whisper-Large-v3, zero-shot | 21.05 vocab-ctrl. | `benchmark_whisper_large_invocab.py` |
| Table 5 | Whisper-Large-v3, zero-shot | Milljón raw | `benchmark_whisper_large_milljon_raw.py` |
| Table 5 | Omni CTC-300M, zero-shot | Milljón mem.-ctrl. | `benchmark_omniasr_500h_memctrl.py` |
| Table 5 | Omni CTC-300M, zero-shot | 21.05 vocab-ctrl. | `benchmark_omniasr_invocab.py` |

Fine-tuned checkpoints are pulled from the Hugging Face collection:
`palli23/wav2vec2-base-samromur-{h}h`, `palli23/whisper-tiny-samromur-{h}h` (Milljón-trained)
and `palli23/wav2vec2-base-samromur2105-{h}h`, `palli23/whisper-tiny-samromur2105-{h}h`
(21.05-trained).

## The test sets

| Name in paper | Source | Utterances | How it is loaded |
|---|---|---|---|
| Milljón test | `palli23/samromur-500h`, split `test` | 4,428 | Hugging Face |
| 21.05 clean | `palli23/samromur-21.05-clean`, split `test` | 7,867 | Hugging Face |
| 21.05 raw | `palli23/samromur-21.05`, split `test`, first 4 h in dataset order | 2,420 | Hugging Face, capped in the script |
| Milljón raw | `palli23/samromur-milljon-splits`, split `test` | 5,017 | Hugging Face |
| Milljón mem.-ctrl. | `samromur-500h` test utterances whose prompt never occurs in its training split | 2,083 | local folder `~/samromur500h-memctrl/` |
| 21.05 vocab-ctrl. | 21.05 test utterances whose every word occurs in the 21.05 training transcripts | 4,192 | local folder `~/samromur2105-invocab-test/` |

The two controlled sets are read from local folders, each with a `manifest.csv` and audio:

- `~/samromur500h-memctrl/manifest.csv`: columns `audio_id`, `text`; audio in
  `~/samromur500h-memctrl/audio/{audio_id}.flac`.
- `~/samromur2105-invocab-test/manifest.csv`: columns `file_path` (relative to the folder),
  `text`. Built by `../data/samromur2105_export_invocab_subset.py`.

## How everything is scored

Same for every script:

- **Metrics:** WER and CER (`evaluate`), with a bootstrap standard deviation from 1,000
  resamples, seed 42.
- **CTC models** (wav2vec2-base, Omni CTC-300M): greedy CTC decoding (argmax), no LM.
- **Whisper models** (Whisper-Tiny, Whisper-Large-v3): `repetition_penalty=1.2`,
  `no_repeat_ngram_size=3`, `max_new_tokens=225`; Whisper-Large-v3 is forced to
  `language="icelandic", task="transcribe"`.
- **Text normalisation** is applied to both reference and hypothesis, and depends on the
  model family:
  - CTC models: lowercase, drop `<tags>` and `[annotations]`, replace everything outside
    `a-z` + `áéíóúýðþæö` with a space, collapse spaces.
  - Whisper models: lowercase, remove punctuation only (`[^\w\sáéíóúýðþæö]`).

  Full code and the reasoning are in the top-level README, section
  [Text normalisation](../README.md#text-normalisation).

## Running

The `benchmark_*.py` scripts were run on the Elja cluster (1x A100). They read a Hugging
Face token from `HF_TOKEN` and write a JSON file to the home directory, named after the
script, e.g. `~/benchmark_scaling_invocab_results.json`.

```bash
export HF_TOKEN=...
python eval/benchmark_scaling_invocab.py
```

The two `benchmark_omniasr_*.py` scripts need the `omnilingual_asr` package and ran in a
separate environment from the others.

The two `colab_*.py` scripts are exported unchanged from the Google Colab notebook
(see the header of each). They write a CSV to the current directory:
`results_wav2vec2.csv` (Table 1) and `results_wav2vec2_clean.csv` (Table 2).
