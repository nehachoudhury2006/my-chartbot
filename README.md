# GPT-2 Fine-Tuning

This workspace already contains a local GPT-2 checkpoint. Use `train_gpt2.py` to fine-tune it on your own data, then use `chat.py` to generate replies from the resulting model.

## Supported dataset formats

`train_gpt2.py` accepts:

- `.txt`: one training example per non-empty line
- `.jsonl` / `.json`: records with either `text`, `prompt` + `response`, or `input` + `output`
- `.csv`: columns with either `text`, `prompt` + `response`, or `input` + `output`

Example `dataset.jsonl`:

```json
{"prompt":"How do I reset my password?","response":"Open settings, choose security, and use the reset link."}
{"prompt":"Summarize this meeting.","response":"The team agreed to ship the bug fix before Friday."}
```

## Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Fine-tune the model

```bash
python3 train_gpt2.py \
  --model-path . \
  --data-path dataset.jsonl \
  --output-dir fine_tuned_model \
  --epochs 3 \
  --block-size 256
```

For cleaner answers, add topic labels first and then train on the merged labeled dataset:

```bash
python3 build_topic_dataset.py \
  /Users/nehachoudhury/Documents/DATAS/01_Student_Mindset_5000.csv \
  /Users/nehachoudhury/Documents/DATAS/02_Beauty_Products_3000.csv \
  /Users/nehachoudhury/Documents/DATAS/04_Entrepreneurs_2000.csv \
  /Users/nehachoudhury/Documents/DATAS/05_Bhagavad_Gita_Motivation_2000.csv

python3 train_gpt2.py \
  --model-path . \
  --data-path topic_dataset.jsonl \
  --output-dir fine_tuned_topic_model \
  --epochs 1 \
  --block-size 256
```

## Generate text

```bash
python3 chat.py \
  --model-path fine_tuned_topic_model \
  --topic Student \
  --prompt "What motivates students in their academic journey?"
```

## Important note

Fine-tuning helps the model learn your style and task patterns, but it does not guarantee perfect semantic understanding or eliminate memorization risk. If you want clearer answers, keep each model focused on one topic, remove duplicates, and avoid mixing unrelated domains in a single checkpoint.
