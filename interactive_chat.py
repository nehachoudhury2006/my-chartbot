from pathlib import Path
import subprocess


MODEL_PATH = Path("fine_tuned_topic_model")
DEFAULT_TOPIC = "General"


def main() -> None:
    print("Interactive chat started.")
    print("Type 'exit' to stop.")
    print("Available topics: General, Student, Entrepreneurship, Beauty, Bhagavad Gita")

    while True:
        try:
            topic = input(f"\nTopic [{DEFAULT_TOPIC}]: ").strip() or DEFAULT_TOPIC
            prompt = input("Question: ").strip()
        except EOFError:
            print("\nGoodbye.")
            break

        if prompt.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not prompt:
            print("\nPlease enter a question.")
            continue

        cmd = [
            str(Path(".venv/bin/python")),
            "chat.py",
            "--model-path",
            str(MODEL_PATH),
            "--topic",
            topic,
            "--prompt",
            prompt,
        ]

        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"\nAnswer: {result.stdout.strip()}")
        else:
            print("\nError:")
            print(result.stderr.strip() or result.stdout.strip())


if __name__ == "__main__":
    main()
