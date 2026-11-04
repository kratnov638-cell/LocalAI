"""Adapter for the mandatory persistent Go inference process.

The adapter preserves the small API consumed by the existing Qt worker. Both
tokenization and model inference execute in Go; Python only transports requests
and streams responses to the unchanged UI.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import uuid
from collections import deque
from pathlib import Path


class GoModelProxy:
    def __init__(self, model_path: str | Path, executable: str | Path, *, max_seq: int = 2048):
        self._weights = {}
        self.progress_callback = None
        self.decode_profiler = None
        self.last_generated_tokens = 0
        self.last_prefill_seconds = 0.0
        self.last_cancelled = False
        self._write_lock = threading.Lock()
        self._messages: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: deque[str] = deque(maxlen=80)
        command = [str(executable), "serve", str(model_path), str(max_seq)]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self._closed = False
        self._reader = threading.Thread(target=self._read_stdout, name="LocalAI-GoBridge", daemon=True)
        self._reader.start()
        self._stderr_reader = threading.Thread(target=self._read_stderr, name="LocalAI-GoBridge-stderr", daemon=True)
        self._stderr_reader.start()
        try:
            ready = self._messages.get(timeout=1800)
            if ready is None:
                try:
                    return_code = self._process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    return_code = self._process.poll()
                self._stderr_reader.join(timeout=1)
                details = "\\n".join(self._stderr_lines).strip()
                reason = f"; stderr: {details}" if details else ""
                raise RuntimeError(
                    f"Go inference process closed stdout during model load "
                    f"(exit code {return_code}){reason}"
                )
            message = json.loads(ready)
            if message.get("event") != "ready":
                raise RuntimeError(message.get("error", f"unexpected Go startup response: {message}"))
            self.architecture = message.get("text", "")
            self.max_seq = int(message.get("count", max_seq))
        except Exception:
            self._closed = True
            if self._process.poll() is None:
                self._process.terminate()
                self._process.wait(timeout=10)
            for stream in (self._process.stdin, self._process.stdout, getattr(self._process, "stderr", None)):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
            if self._reader.is_alive():
                self._reader.join(timeout=2)
            if self._stderr_reader.is_alive():
                self._stderr_reader.join(timeout=2)
            raise

    def encode(self, text, add_bos=None):
        """Tokenize prompt text in Go and return the Go tokenizer's token IDs."""
        if self._closed:
            raise RuntimeError("Go inference session is closed")
        request_id = uuid.uuid4().hex
        payload = {"id": request_id, "op": "tokenize", "text": str(text)}
        if add_bos is not None:
            payload["add_bos"] = bool(add_bos)
        self._send(payload)
        while True:
            try:
                line = self._messages.get(timeout=0.05)
            except queue.Empty:
                if self._process.poll() is not None:
                    raise RuntimeError(f"Go inference process exited with code {self._process.returncode}")
                continue
            if line is None:
                raise RuntimeError("Go inference process closed its output unexpectedly")
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid Go bridge response: {line[:200]!r}") from exc
            if message.get("id") != request_id:
                continue
            if message.get("event") == "error":
                raise RuntimeError(message.get("error", "Go tokenization failed"))
            if message.get("event") == "tokenized":
                return [int(token) for token in message.get("token_ids", ())]

    def _read_stderr(self):
        stream = getattr(self._process, "stderr", None)
        if stream is None:
            return
        for line in stream:
            self._stderr_lines.append(line.rstrip())

    def _read_stdout(self):
        try:
            assert self._process.stdout is not None
            for line in self._process.stdout:
                self._messages.put(line)
        finally:
            self._messages.put(None)

    def _send(self, payload):
        if self._closed or self._process.poll() is not None:
            raise RuntimeError("Go inference process is not running")
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._write_lock:
            assert self._process.stdin is not None
            self._process.stdin.write(raw)
            self._process.stdin.flush()

    def generate(
        self, prompt_ids, tokenizer, stop_event, emit,
        temperature=0.8, top_p=0.95, repetition_penalty=1.1,
        max_new=256, top_k=0,
    ):
        if self._closed:
            raise RuntimeError("Go inference session is closed")
        self.last_generated_tokens = 0
        self.last_prefill_seconds = 0.0
        self.last_cancelled = False
        request_id = uuid.uuid4().hex
        self._send({
            "id": request_id,
            "op": "generate",
            "prompt_ids": [int(token) for token in prompt_ids],
            "max_new": int(max_new),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "top_k": int(top_k),
        })
        cancel_sent = False
        while True:
            if stop_event is not None and stop_event.is_set() and not cancel_sent:
                self._send({"id": request_id, "op": "cancel"})
                cancel_sent = True
            try:
                line = self._messages.get(timeout=0.05)
            except queue.Empty:
                if self._process.poll() is not None:
                    raise RuntimeError(f"Go inference process exited with code {self._process.returncode}")
                continue
            if line is None:
                raise RuntimeError("Go inference process closed its output unexpectedly")
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid Go bridge response: {line[:200]!r}") from exc
            if message.get("id") != request_id:
                continue
            event = message.get("event")
            if event == "text":
                piece = message.get("text", "")
                if piece:
                    emit(piece)
            elif event == "progress":
                self.last_generated_tokens = int(message.get("generated_tokens", self.last_generated_tokens))
                self.last_prefill_seconds = float(message.get("prefill_ms", 0)) / 1000.0
            elif event == "error":
                raise RuntimeError(message.get("error", "Go inference failed"))
            elif event == "done":
                self.last_generated_tokens = int(message.get("generated_tokens", 0))
                self.last_prefill_seconds = float(message.get("prefill_ms", 0)) / 1000.0
                self.last_cancelled = bool(message.get("cancelled", False))
                return

    def close(self):
        if self._closed:
            return
        if self._process.poll() is None:
            try:
                self._send({"id": "close", "op": "close"})
                # Drain the close acknowledgement without relying on a timeout
                # that could kill a slow but still-clean shutdown.
                while True:
                    line = self._messages.get()
                    if line is None or json.loads(line).get("event") == "closed":
                        break
            except (BrokenPipeError, RuntimeError, json.JSONDecodeError):
                pass
            finally:
                if self._process.stdin:
                    self._process.stdin.close()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.terminate()
                    self._process.wait(timeout=5)
        else:
            if self._process.stdin:
                self._process.stdin.close()
        if self._process.stdout:
            self._process.stdout.close()
        if getattr(self._process, "stderr", None):
            self._process.stderr.close()
        if self._reader.is_alive():
            self._reader.join(timeout=5)
        if self._stderr_reader.is_alive():
            self._stderr_reader.join(timeout=5)
        self._closed = True

