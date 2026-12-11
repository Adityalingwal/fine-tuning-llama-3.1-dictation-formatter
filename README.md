# Voice Dictation Formatter: Fine-Tuning Llama 3.1 8B with LoRA

Supervised fine-tuning of Llama 3.1 8B Instruct with LoRA so that it turns raw voice-dictation transcripts (English and Hinglish) into clean, formatted text.

Built as the formatter model for MRMUR, a voice-dictation app I was building (not launched). That is why the prompts and scripts say "mrmur".

Example from the training data (the output is the target the model is trained to produce):

| Raw transcript (input) | Target output |
|---|---|
| `the meeting is at three no wait four pm` | `The meeting is at 4 PM.` |

## Results

Iteration 4, checkpoint at step 40, evaluated on 451 held-out test rows:

| Metric | Score |
|---|---|
| Exact match | **64.1%** (289/451) |
| Fuzzy match | **66.5%** (300/451) |

**The project's own gate was 95% fuzzy match. It was not met.** This model is not ready for production use.

How the two metrics are defined (see `evaluate.py`):

- **Exact match:** the generated text and the target are equal after stripping leading and trailing whitespace.
- **Fuzzy match:** also counts as a match when the two are equal after lowercasing and collapsing all runs of whitespace into single spaces.

Generation is greedy (temperature 0) with a 512-token limit. There were no generation errors and no parse failures.

Per-bucket results:

| Bucket | Test rows | Exact | Fuzzy |
|---|---:|---:|---:|
| asr_errors | 48 | 93.8% | 95.8% |
| edge_cases | 48 | 85.4% | 87.5% |
| numbers_formatting | 50 | 82.0% | 84.0% |
| basic_formatting | 49 | 79.6% | 79.6% |
| email | 56 | 76.8% | 87.5% |
| voice_commands | 48 | 64.6% | 68.8% |
| self_correction | 44 | 45.5% | 45.5% |
| hinglish | 108 | 26.9% | 26.9% |

The full text report is in [`results/iteration-4/eval_step_000040.txt`](results/iteration-4/eval_step_000040.txt).

Training and validation loss (negative log-likelihood, log scale):

![Train vs validation NLL](results/iteration-4/loss_curve.svg)

Validation NLL was lowest at step 36 (0.059) and did not go lower afterwards (0.080 at step 138), while training NLL kept falling. Step 40 is the saved sampler checkpoint closest to that minimum.

## Data and training

### Why this setup

- **A small 8B model:** the formatter runs after every dictation, so latency and cost per request matter more than broad capability.
- **LoRA:** a low-rank adapter is cheap to train and swap, and leaves the base model untouched.
- **Speech recognition and formatting are separate steps:** the formatter never "fixes" misheard words. It only formats what the speech recognizer produced (punctuation, capitalization, numbers, filler removal, spoken commands, self-corrections). Guessing what the speaker "meant" is out of scope.
- **Tinker:** [Tinker](https://thinkingmachines.ai/tinker) (Thinking Machines) is a managed cloud service for LoRA training. The training loop runs locally in Python, while the forward and backward passes run on Tinker's GPUs, so no local GPU is needed.

### Dataset

All data was written and hand-reviewed for this project. It is synthetic, with no real user data. See [`data/seeds/README.md`](data/seeds/README.md).

| Training bucket | Rows |
|---|---:|
| asr_errors | 267 |
| basic_formatting | 302 |
| edge_cases | 178 |
| email_context | 322 |
| hinglish | 687 |
| numbers_formatting | 177 |
| self_correction | 213 |
| voice_commands | 150 |
| **Total** | **2,296** |

Splits are built by `prepare_data.py` with a fixed shuffle seed (42):

- **train (2,296 rows):** all eight bucket files.
- **val (369 rows):** `data/seeds/validation.jsonl`, used for validation NLL during training.
- **test (451 rows):** `data/seeds/evaluation.jsonl`, used only for the final evaluation.

Each row becomes a three-message chat: system prompt, raw transcript, formatted output. There are two system prompts, chosen by the row's `app_category`:

- `email` rows use [`prompts/email_prompt.txt`](prompts/email_prompt.txt) (greetings, paragraphs, sign-offs).
- All other rows (`Work`, `Personal`, `Other`) use [`prompts/general_prompt.txt`](prompts/general_prompt.txt).

### Training configuration

| Setting | Value |
|---|---|
| Base model | `meta-llama/Llama-3.1-8B-Instruct` (renderer `llama3`) |
| Method | LoRA, rank 32 |
| Loss | Assistant output only (`last_assistant_message`); the system prompt and input get zero weight |
| Learning rate | 2.86e-4, linear decay |
| Batch size | 64 |
| Epochs | 4 (35 steps per epoch, 140 steps total) |
| Max sequence length | 3,584 tokens |
| Shuffle seed | 42 |
| Validation NLL | every 6 steps |

The full run configuration is in [`results/iteration-4/config.json`](results/iteration-4/config.json), and per-step metrics are in [`results/iteration-4/metrics.jsonl`](results/iteration-4/metrics.jsonl).

## Reproduce

1. Prepare and check the data. This runs offline and needs only Python 3:

   ```bash
   python3 prepare_data.py    # writes data/splits/{train,val,test}.jsonl
   python3 verify_setup.py    # checks seeds, split schema and counts
   ```

2. Install the training dependencies (Python 3.11+). This creates `.venv`, installs `requirements.txt` and creates a `.env` template:

   ```bash
   bash setup.sh
   source .venv/bin/activate
   ```

3. Set `TINKER_API_KEY` in `.env` (see `.env.example`).

4. Train. Checkpoints and logs go to `private/runs/<run-name>/`; the run name is set in `train.py`:

   ```bash
   python train.py
   ```

5. Evaluate a checkpoint, or the base model for comparison. Reports go to `private/evaluation-results/`:

   ```bash
   python evaluate.py --checkpoint private/runs/<run-name>/000040
   python evaluate.py --base
   ```

   `--checkpoint` also accepts a Tinker sampler path, a run directory, or its `checkpoints.jsonl`. `--test-file` overrides the default `data/splits/test.jsonl`.

The versions in `requirements.txt` are matched to the training period (April 2026); they have not been re-run end to end since.

## Limitations and next steps

- **Hinglish (26.9% exact)** and **self-correction (45.5% exact)** are the weakest buckets, and they pull the overall score down the most.
- Exact match is a strict, all-or-nothing metric. Next steps:
  - **Per-dimension metrics:** filler removal, language preservation (no translation), and entity accuracy (names, numbers, emails).
  - **A base-model comparison** on the same test set (`python evaluate.py --base`).
  - **Long-dictation tests:** the current test inputs are short (median 11 words, longest 27).

## Project structure

```
.
├── prepare_data.py          # build train/val/test splits from data/seeds
├── verify_setup.py          # offline data checks + optional environment checks
├── train.py                 # LoRA SFT on Tinker
├── evaluate.py              # exact / fuzzy evaluation on the test split
├── prompt_utils.py          # system-prompt routing and chat message building
├── prompts/                 # general and email system prompts
├── data/seeds/              # hand-written dataset (JSONL) + dataset card
├── docs/                    # formatting rule guide and email audit notes
├── results/iteration-4/     # config, metrics, eval report, loss curve
├── scripts/plot_loss.py     # draws the loss curve (standard library only)
├── setup.sh
└── requirements.txt
```

## License

The code and data in this repository are released under the [MIT License](LICENSE).

The base model is subject to the [Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct). Training uses the [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook).
