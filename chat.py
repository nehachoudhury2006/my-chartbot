import argparse
import csv
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


TOPIC_SUMMARIES = {
    "general": "Hello. Ask me a question and include the right topic so I can answer more accurately.",
    "student": (
        "Student mindset in this dataset focuses on motivation, future goals, growth mindset, "
        "parental support, career planning, and balancing personal ambition with family and social expectations."
    ),
    "entrepreneurship": (
        "Entrepreneurship in this dataset focuses on leading entrepreneurs across industries, their rankings, "
        "influence, innovation, and business impact."
    ),
    "beauty": (
        "Beauty in this dataset focuses on products, skin concerns, effectiveness, user reviews, ingredients, "
        "and expected improvement timelines."
    ),
    "bhagavad gita": (
        "Bhagavad Gita in this dataset focuses on life situations, relevant verses, emotional struggles, "
        "and practical guidance drawn from Krishna's teachings."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate replies from a fine-tuned GPT-2 checkpoint."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("fine_tuned_model"),
        help="Path to the fine-tuned model directory.",
    )
    parser.add_argument("--prompt", type=str, required=True, help="Prompt to send.")
    parser.add_argument(
        "--topic",
        type=str,
        default="General",
        help="Topic label to condition the model, for example Student or Entrepreneurship.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument(
        "--instruction",
        type=str,
        default=(
            "Answer clearly, directly, and respectfully. "
            "Do not switch topics. Do not ask a new question."
        ),
        help="Instruction prepended before the user prompt.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        nargs="*",
        default=[],
        help="Optional dataset CSV/JSONL/JSON files for direct answer retrieval.",
    )
    parser.add_argument(
        "--allow-generation",
        action="store_true",
        help="Allow GPT-2 generation when no reliable dataset match is found.",
    )
    return parser.parse_args()


def extract_answer(text: str) -> str:
    if "Assistant:" in text:
        text = text.split("Assistant:", 1)[1]
    text = re.split(r"\n(?:User|Instruction):", text, maxsplit=1)[0]
    text = text.strip()
    return text


def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^User:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^Topic:\s*[^\n]+\n", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^Q[\w-]*\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def greeting_reply(prompt: str) -> str | None:
    normalized = normalize_text(prompt)
    greetings = {
        "hi": "Hello. How can I help you today?",
        "hello": "Hello. How can I help you today?",
        "hey": "Hello. How can I help you today?",
        "good morning": "Good morning. How can I help you today?",
        "good afternoon": "Good afternoon. How can I help you today?",
        "good evening": "Good evening. How can I help you today?",
        "how are you": "I am doing well and ready to help. What would you like to ask?",
        "how are you?": "I am doing well and ready to help. What would you like to ask?",
        "thanks": "You're welcome. Let me know if you need anything else.",
        "thank you": "You're welcome. Let me know if you need anything else.",
        "bye": "Goodbye. Take care.",
    }
    return greetings.get(normalized)


def topic_summary_reply(prompt: str, topic: str) -> str | None:
    normalized_prompt = normalize_text(prompt)
    normalized_topic = normalize_text(topic)
    summary = TOPIC_SUMMARIES.get(normalized_topic)
    if not summary:
        return None

    broad_patterns = [
        "tell me",
        "about",
        "something about",
        "student mind set",
        "student mindset",
        "explain",
        "overview",
        "summary",
    ]
    if any(pattern in normalized_prompt for pattern in broad_patterns):
        return summary
    if normalized_prompt in {normalized_topic, f"{normalized_topic} topic"}:
        return summary
    return None


def load_rows(data_path: Path) -> list[tuple[str, str]]:
    suffix = data_path.suffix.lower()
    rows: list[tuple[str, str, str]] = []

    if suffix == ".csv":
        with data_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                question = row.get("Question") or row.get("prompt") or row.get("input") or ""
                answer = row.get("Answer") or row.get("response") or row.get("output") or ""
                topic = row.get("topic") or row.get("Topic") or row.get("Category") or row.get("Theme") or "General"
                if question and answer:
                    rows.append((question.strip(), answer.strip(), topic.strip()))
        return rows

    if suffix == ".jsonl":
        with data_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                question = row.get("Question") or row.get("prompt") or row.get("input") or ""
                answer = row.get("Answer") or row.get("response") or row.get("output") or ""
                topic = row.get("topic") or row.get("Topic") or row.get("Category") or row.get("Theme") or "General"
                if question and answer:
                    rows.append((str(question).strip(), str(answer).strip(), str(topic).strip()))
        return rows

    return rows


def retrieve_answer(prompt: str, data_paths: list[Path], topic: str) -> str | None:
    normalized_prompt = normalize_text(prompt)
    normalized_topic = normalize_text(topic)
    best_score = 0.0
    best_answer: str | None = None

    for data_path in data_paths:
        for question, answer, row_topic in load_rows(data_path):
            topic_score = SequenceMatcher(None, normalized_topic, normalize_text(row_topic)).ratio()
            if normalized_topic != "general" and topic_score < 0.6:
                continue
            score = SequenceMatcher(None, normalized_prompt, normalize_text(question)).ratio()
            if score > best_score:
                best_score = score
                best_answer = answer

    if best_score >= 0.72:
        cleaned = re.sub(r"^A\s*:\s*", "", best_answer or "", flags=re.IGNORECASE).strip()
        return cleaned
    return None


def main() -> None:
    args = parse_args()
    data_paths = list(args.data_path)
    default_dataset = Path("topic_dataset.jsonl")
    if not data_paths and default_dataset.exists():
        data_paths = [default_dataset]

    direct_greeting = greeting_reply(args.prompt)
    if direct_greeting:
        print(direct_greeting)
        return

    broad_topic_reply = topic_summary_reply(args.prompt, args.topic)
    if broad_topic_reply:
        print(broad_topic_reply)
        return

    direct_answer = retrieve_answer(args.prompt, data_paths, args.topic)
    if direct_answer:
        print(direct_answer)
        return

    if data_paths and not args.allow_generation:
        print(
            "I do not have a reliable answer for that question from the attached dataset. "
            "Ask a question that matches the dataset topics more closely, or retrain the model on examples for this question type."
        )
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_path)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    prompt_body = args.prompt.strip()
    if not prompt_body.startswith("User:"):
        prompt_body = f"User: {prompt_body}"

    formatted_prompt = (
        f"Instruction: {args.instruction}\n"
        f"Topic: {args.topic.strip()}\n"
        f"{prompt_body}\n"
        "Assistant:"
        if "Assistant:" not in prompt_body
        else f"Instruction: {args.instruction}\nTopic: {args.topic.strip()}\n{prompt_body}"
    )

    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(output[0], skip_special_tokens=True)
    print(extract_answer(generated))


if __name__ == "__main__":
    main()
