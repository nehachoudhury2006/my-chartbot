import argparse
import csv
import json
import re
from pathlib import Path


TOPIC_BY_FILE = {
    "01_Student_Mindset_5000.csv": "Student",
    "02_Beauty_Products_3000.csv": "Beauty",
    "04_Entrepreneurs_2000.csv": "Entrepreneurship",
    "05_Bhagavad_Gita_Motivation_2000.csv": "Bhagavad Gita",
}

GREETINGS = [
    {"topic": "General", "prompt": "Hi", "response": "Hello. How can I help you today?"},
    {"topic": "General", "prompt": "Hello", "response": "Hello. How can I help you today?"},
    {"topic": "General", "prompt": "Good morning", "response": "Good morning. How can I help you today?"},
    {"topic": "General", "prompt": "Good evening", "response": "Good evening. How can I help you today?"},
    {
        "topic": "General",
        "prompt": "How are you?",
        "response": "I am doing well and ready to help. What would you like to ask?",
    },
    {"topic": "General", "prompt": "Thank you", "response": "You're welcome. Let me know if you need anything else."},
    {"topic": "General", "prompt": "Bye", "response": "Goodbye. Take care."},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a topic-labeled dataset from the source CSVs.")
    parser.add_argument("--output-path", type=Path, default=Path("topic_dataset.jsonl"))
    parser.add_argument("data_paths", nargs="+", type=Path)
    return parser.parse_args()


def clean_question(text: str) -> str:
    text = re.sub(r"^Q[\w-]*\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    return " ".join(text.split())


def clean_answer(text: str) -> str:
    text = re.sub(r"^A\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    return " ".join(text.split())


def infer_topic(path: Path) -> str:
    if path.name in TOPIC_BY_FILE:
        return TOPIC_BY_FILE[path.name]
    return "General"


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, str]] = []
    for data_path in args.data_paths:
        topic = infer_topic(data_path)
        with data_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                question = clean_question(str(row.get("Question", "")))
                answer = clean_answer(str(row.get("Answer", "")))
                if question and answer:
                    records.append({"topic": topic, "prompt": question, "response": answer})

    records.extend(GREETINGS)

    with args.output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    print(f"Wrote {len(records)} rows to {args.output_path.resolve()}")


if __name__ == "__main__":
    main()
