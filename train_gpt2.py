import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Iterable

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a local GPT-2 model on a custom dataset."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("."),
        help="Path to the base GPT-2 model directory.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        nargs="+",
        required=True,
        help="One or more training dataset paths (.txt, .jsonl, .json, or .csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fine_tuned_model"),
        help="Directory to save the fine-tuned model.",
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.1,
        help="Fraction of examples to reserve for validation.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=256,
        help="Token sequence length used during training.",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prepend-instruction",
        type=str,
        default=(
            "Answer clearly, directly, and respectfully. "
            "Give one focused answer to the user's question."
        ),
        help="Instruction prepended to each training example.",
    )
    return parser.parse_args()


def clean_user_text(text: str) -> str:
    text = re.sub(r"^Q[\w-]*\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    return " ".join(text.split())


def clean_assistant_text(text: str) -> str:
    text = re.sub(r"^A\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    return " ".join(text.split())


def clean_topic_text(text: str) -> str:
    return " ".join(text.strip().split())


def format_example(
    user_text: str,
    assistant_text: str,
    instruction: str | None = None,
    topic: str | None = None,
) -> str:
    parts = []
    if instruction:
        parts.append(f"Instruction: {instruction}")
    if topic:
        parts.append(f"Topic: {topic}")
    parts.append(f"User: {user_text}")
    parts.append(f"Assistant: {assistant_text}")
    return "\n".join(parts)


def load_text_rows(data_path: Path) -> list[str]:
    suffix = data_path.suffix.lower()
    if suffix == ".txt":
        rows = [line.strip() for line in data_path.read_text(encoding="utf-8").splitlines()]
        return [row for row in rows if row]

    if suffix == ".jsonl":
        records = []
        for line in data_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            records.append(json.loads(line))
        return normalize_records(records)

    if suffix == ".json":
        payload = json.loads(data_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("data", [])
        if not isinstance(payload, list):
            raise ValueError("JSON dataset must be a list or a dict with a 'data' list.")
        return normalize_records(payload)

    if suffix == ".csv":
        with data_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            return normalize_records(list(reader))

    raise ValueError("Unsupported dataset format. Use .txt, .jsonl, .json, or .csv.")


def normalize_records(records: Iterable[dict]) -> list[str]:
    texts: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Structured datasets must contain objects.")

        if "text" in record and record["text"]:
            texts.append(" ".join(str(record["text"]).strip().split()))
            continue

        prompt = clean_user_text(str(record.get("prompt", "")))
        response = clean_assistant_text(str(record.get("response", "")))
        input_text = clean_user_text(str(record.get("input", "")))
        output_text = clean_assistant_text(str(record.get("output", "")))
        question = clean_user_text(str(record.get("Question", "")))
        answer = clean_assistant_text(str(record.get("Answer", "")))
        topic = clean_topic_text(
            str(
                record.get("topic")
                or record.get("Topic")
                or record.get("Category")
                or record.get("category")
                or record.get("Theme")
                or ""
            )
        )

        if prompt or response:
            texts.append(format_example(prompt, response, topic=topic or None))
            continue

        if input_text or output_text:
            texts.append(format_example(input_text, output_text, topic=topic or None))
            continue

        if question or answer:
            texts.append(format_example(question, answer, topic=topic or None))
            continue

        raise ValueError(
            "Each JSON/CSV record must include either 'text', "
            "'prompt'+'response', 'input'+'output', or 'Question'+'Answer'."
        )

    cleaned = [text for text in texts if text]
    if not cleaned:
        raise ValueError("Dataset did not contain any usable text.")
    return cleaned


class TokenChunkDataset:
    def __init__(self, token_chunks: list[list[int]]):
        self.token_chunks = token_chunks

    def __len__(self) -> int:
        return len(self.token_chunks)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        item = self.token_chunks[idx]
        return {"input_ids": item, "labels": item.copy()}


def build_token_chunks(texts: list[str], tokenizer, block_size: int) -> list[list[int]]:
    token_ids: list[int] = []
    eos_token_id = tokenizer.eos_token_id
    for text in texts:
        example_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        token_ids.extend(example_ids)
        if eos_token_id is not None:
            token_ids.append(eos_token_id)
    if len(token_ids) < block_size:
        raise ValueError(
            f"Dataset is too small for block size {block_size}. "
            f"Tokenized length: {len(token_ids)}."
        )
    return [
        token_ids[i : i + block_size]
        for i in range(0, len(token_ids) - block_size + 1, block_size)
    ]


def main() -> None:
    args = parse_args()

    texts: list[str] = []
    for data_path in args.data_path:
        rows = load_text_rows(data_path)
        for row in rows:
            if "\nAssistant: " in row:
                user_part, assistant_part = row.split("\nAssistant: ", 1)
                topic = None
                user_text = user_part.strip()
                if "\nUser: " in user_part:
                    prefix, actual_user = user_part.split("\nUser: ", 1)
                    user_text = actual_user.strip()
                    if prefix.startswith("Topic: "):
                        topic = prefix.removeprefix("Topic: ").strip()
                else:
                    user_text = user_text.removeprefix("User: ").strip()
                texts.append(
                    format_example(
                        user_text,
                        assistant_part.strip(),
                        args.prepend_instruction,
                        topic,
                    )
                )
            else:
                texts.append(row)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_path)
    model.config.pad_token_id = tokenizer.pad_token_id

    chunks = build_token_chunks(texts, tokenizer, args.block_size)
    split_index = max(1, math.floor(len(chunks) * (1 - args.validation_split)))
    if split_index >= len(chunks):
        split_index = len(chunks) - 1
    if split_index <= 0:
        raise ValueError("Not enough token chunks to create train/validation splits.")

    train_dataset = TokenChunkDataset(chunks[:split_index])
    eval_dataset = TokenChunkDataset(chunks[split_index:])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        do_train=True,
        do_eval=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        report_to="none",
        seed=args.seed,
        fp16=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved fine-tuned model to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
