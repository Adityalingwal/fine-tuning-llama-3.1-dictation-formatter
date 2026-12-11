# Dataset card: voice dictation formatter seeds

Hand-written examples for training and evaluating a formatter that turns raw voice-dictation transcripts (English and Hinglish) into clean text. `prepare_data.py` reads these files and writes the train / val / test splits to `data/splits/`.

## Origin

- All examples were written and hand-reviewed for this project. They are synthetic: there is no real user data.
- Names, email addresses and phone numbers are fictional placeholders (for example US `555` phone numbers and Indian mobile numbers of the form `987650000X`).

## Files

| File | Rows | Used for | What it covers |
|---|---:|---|---|
| `asr_errors.jsonl` | 267 | train | speech-recognition artefacts: hallucination markers (`♪`, `[BLANK_AUDIO]`), empty input, misheard words that must be kept as-is |
| `basic_formatting.jsonl` | 302 | train | punctuation, capitalization, filler removal |
| `edge_cases.jsonl` | 178 | train | short replies, unfinished sentences, spoken lists, quoted error messages, technical terms |
| `email_context.jsonl` | 322 | train | email structure: greeting, paragraphs, sign-off |
| `hinglish.jsonl` | 687 | train | Hindi-English code-mixed dictation in Roman script; never translated |
| `numbers_formatting.jsonl` | 177 | train | times, dates, amounts and currency, phone numbers |
| `self_correction.jsonl` | 213 | train | speaker corrections such as "three no wait four" → "4" |
| `voice_commands.jsonl` | 150 | train | spoken punctuation and symbols ("period", "question mark", "at sign") |
| `validation.jsonl` | 369 | val | validation NLL during training, 8 buckets |
| `evaluation.jsonl` | 451 | test | held-out final evaluation, 8 buckets |

Supporting notes, kept for reference:

- `hinglish_review_spec.md`: the review rules used for `hinglish.jsonl`.
- `VALIDATION_AGENT_GUIDE.md`: the guide used while building `validation.jsonl`. Its status table is a snapshot from that time.

## Record schema

Every record is one JSON object. All files are pretty-printed, one object across several lines with blank lines between records. `prepare_data.load_jsonl` reads both that style and one-object-per-line.

| Field | Type | Present in | Meaning |
|---|---|---|---|
| `input` | string | all files | raw speech-to-text transcript (can be empty) |
| `output` | string | all files | target formatted text (empty string when nothing should be output) |
| `app_category` | string | all except `validation.jsonl` | `Work`, `Personal`, `Other` or `email`; `email` selects the email system prompt |
| `bucket` | string | `validation.jsonl`, `evaluation.jsonl` | `asr_errors`, `basic_formatting`, `edge_cases`, `email`, `hinglish`, `numbers_formatting`, `self_correction`, `voice_commands` |

For the eight training files, the bucket is the file name. Validation rows have no `app_category`: `prepare_data.py` sets it to `email` for the `email` bucket and to `work` for every other bucket.

Bucket counts in the held-out files:

| Bucket | validation.jsonl | evaluation.jsonl |
|---|---:|---:|
| asr_errors | 50 | 48 |
| basic_formatting | 50 | 49 |
| edge_cases | 49 | 48 |
| email | 29 | 56 |
| hinglish | 51 | 108 |
| numbers_formatting | 50 | 50 |
| self_correction | 49 | 44 |
| voice_commands | 41 | 48 |
| **Total** | **369** | **451** |

## License

Released with the rest of this repository under the MIT License (see `LICENSE` in the repository root).
