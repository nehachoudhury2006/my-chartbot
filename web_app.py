import json
import mimetypes
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
TEMPLATES_DIR = ROOT / "templates"
STATIC_DIR = ROOT / "static"
PYTHON_BIN = ROOT / ".venv" / "bin" / "python"
MODEL_PATH = ROOT / "fine_tuned_topic_model"
CHAT_SCRIPT = ROOT / "chat.py"
HOST = "127.0.0.1"
PORT = 8000


class AppHandler(BaseHTTPRequestHandler):
    def _send_bytes(self, payload: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _serve_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        content_type, _ = mimetypes.guess_type(str(path))
        self._send_bytes(path.read_bytes(), content_type or "application/octet-stream")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._serve_file(TEMPLATES_DIR / "index.html")
            return

        if parsed.path.startswith("/static/"):
            requested = parsed.path.removeprefix("/static/")
            file_path = (STATIC_DIR / requested).resolve()
            if STATIC_DIR.resolve() not in file_path.parents and file_path != STATIC_DIR.resolve():
                self.send_error(403, "Forbidden")
                return
            self._serve_file(file_path)
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/chat":
            self.send_error(404, "Not found")
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body."}, status=400)
            return

        topic = str(payload.get("topic", "General")).strip() or "General"
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            self._send_json({"answer": "Please enter a question."})
            return

        cmd = [
            str(PYTHON_BIN),
            str(CHAT_SCRIPT),
            "--model-path",
            str(MODEL_PATH),
            "--topic",
            topic,
            "--prompt",
            prompt,
        ]

        result = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        answer = (result.stdout or result.stderr).strip() or "No answer returned."
        self._send_json({"answer": answer}, status=200 if result.returncode == 0 else 500)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"Open http://{HOST}:{PORT} in your browser")
    server.serve_forever()


if __name__ == "__main__":
    main()
