"""HTTP API that bridges the React UI to the local DLP scan pipeline."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import subprocess
import sys
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List


LOGGER = logging.getLogger("scan_api_server")

CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = CURRENT_FILE.parents[1]
RUN_SCAN_SCRIPT = REPO_ROOT / "scripts" / "run_scan.py"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_POLICY_PATH = REPO_ROOT / "configs" / "policy.yml"

MAX_REQUEST_BYTES = 25 * 1024 * 1024


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve local DLP scan API for pii-prompt-inspector UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--models_dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def _sanitize_filename(raw_name: str, fallback_index: int) -> str:
    cleaned = Path(raw_name).name.strip()
    if cleaned:
        return cleaned
    return f"attachment_{fallback_index}.bin"


def _decode_attachment_blob(content_base64: str) -> bytes:
    if not content_base64:
        return b""
    try:
        return base64.b64decode(content_base64, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid attachment base64 payload.") from exc


def _run_scan(
    *,
    prompt: str,
    attachments: List[Dict[str, Any]],
    models_dir: Path,
    policy_path: Path,
    debug_scan: bool,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="pii_prompt_scan_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        input_dir = tmp_root / "input"
        output_dir = tmp_root / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        (input_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        for idx, item in enumerate(attachments, start=1):
            name = _sanitize_filename(str(item.get("name", "")), fallback_index=idx)
            blob = _decode_attachment_blob(str(item.get("content_base64", "")))
            (input_dir / name).write_bytes(blob)

        cmd = [
            sys.executable,
            str(RUN_SCAN_SCRIPT),
            "--input_dir",
            str(input_dir),
            "--output_dir",
            str(output_dir),
            "--models_dir",
            str(models_dir),
            "--policy",
            str(policy_path),
        ]
        if debug_scan:
            cmd.append("--debug")

        result = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Scan failed. "
                f"exit_code={result.returncode} stdout={result.stdout.strip()} stderr={result.stderr.strip()}"
            )

        scan_result = json.loads((output_dir / "scan_result.json").read_text(encoding="utf-8"))
        masked_prompt = (output_dir / "masked_prompt.txt").read_text(encoding="utf-8")
        masked_attachments = json.loads(
            (output_dir / "extracted_attachments_masked.json").read_text(encoding="utf-8")
        )

        return {
            "scan_result": scan_result,
            "masked_prompt": masked_prompt,
            "extracted_attachments_masked": masked_attachments,
            "scanner_stdout": result.stdout.strip(),
        }


class ScanApiHandler(BaseHTTPRequestHandler):
    models_dir = DEFAULT_MODELS_DIR
    policy_path = DEFAULT_POLICY_PATH
    debug_scan = False

    server_version = "PiiPromptInspectorAPI/1.0"

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            raise ValueError("Request body is required.")
        if content_length > MAX_REQUEST_BYTES:
            raise ValueError(
                f"Request body too large. Max allowed is {MAX_REQUEST_BYTES} bytes."
            )
        raw = self.rfile.read(content_length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("Request body must be valid JSON.") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object.")
        return payload

    def do_OPTIONS(self) -> None:
        self._send_json(HTTPStatus.NO_CONTENT, {})

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "models_dir": str(self.models_dir),
                    "policy_path": str(self.policy_path),
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/api/scan":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            return

        try:
            payload = self._read_json_body()
            prompt = str(payload.get("prompt", ""))
            attachments = payload.get("attachments", [])
            if not isinstance(attachments, list):
                raise ValueError("attachments must be an array.")
            response = _run_scan(
                prompt=prompt,
                attachments=attachments,
                models_dir=self.models_dir,
                policy_path=self.policy_path,
                debug_scan=self.debug_scan or bool(payload.get("debug_scan", False)),
            )
            self._send_json(HTTPStatus.OK, response)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.exception("Failed to run scan")
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    handler_cls = ScanApiHandler
    handler_cls.models_dir = Path(args.models_dir).resolve()
    handler_cls.policy_path = Path(args.policy).resolve()
    handler_cls.debug_scan = args.debug

    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    LOGGER.info(
        "Serving scan API on http://%s:%s (models_dir=%s, policy=%s)",
        args.host,
        args.port,
        handler_cls.models_dir,
        handler_cls.policy_path,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Shutting down scan API server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
