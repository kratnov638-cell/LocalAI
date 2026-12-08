"""Adapter for the mandatory persistent Go inference process.

The adapter preserves the small API consumed by the existing Qt worker. Both
tokenization and model inference execute in Go; Python only transports requests
and streams responses to the unchanged UI.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import queue
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path


CLOSE_ACK_TIMEOUT = 2.0
PROCESS_EXIT_TIMEOUT = 3.0
PROCESS_TERMINATE_TIMEOUT = 2.0


def _bind_kill_on_close_job(process) -> int | None:
    """Attach a real Windows child process to a KILL_ON_JOB_CLOSE Job Object.

    If Python crashes or is terminated abruptly, Windows closes the job handle
    and immediately reaps localai-engine.exe so multi-GiB resident models cannot
    remain orphaned in RAM. Mock test processes without an integer _handle are
    skipped cleanly.
    """
    if os.name != "nt":
        return None
    proc_handle = getattr(process, "_handle", None)
    if not isinstance(proc_handle, int) or proc_handle <= 0:
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
        ]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info),
        )
        if not ok or not kernel32.AssignProcessToJobObject(job, ctypes.c_void_p(proc_handle)):
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _close_win32_handle(handle: int | None) -> None:
    if os.name == "nt" and isinstance(handle, int) and handle > 0:
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle(ctypes.c_void_p(handle))
        except Exception:
            pass


class GoModelProxy:
    def __init__(self, model_path: str | Path, executable: str | Path, *, max_seq: int = 2048):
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
        self._job_handle = _bind_kill_on_close_job(self._process)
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
            _close_win32_handle(self._job_handle)
            self._job_handle = None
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
            message = line.rstrip()
            self._stderr_lines.append(message)
            if message:
                logging.getLogger(__name__).info("Go engine: %s", message)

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
        max_new=512, top_k=0,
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

    def reset(self):
        """Clear cached KV/recurrent turn state in the Go engine."""
        if self._closed or self._process.poll() is not None:
            return
        request_id = uuid.uuid4().hex
        self._send({"id": request_id, "op": "reset"})
        deadline = time.monotonic() + CLOSE_ACK_TIMEOUT
        while time.monotonic() < deadline:
            try:
                line = self._messages.get(timeout=0.05)
            except queue.Empty:
                if self._process.poll() is not None:
                    return
                continue
            if line is None:
                return
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if message.get("id") != request_id:
                continue
            if message.get("event") in ("reset", "error"):
                return

    def close(self):
        if self._closed:
            return
        try:
            if self._process.poll() is None:
                try:
                    self._send({"id": "close", "op": "close"})
                except (BrokenPipeError, RuntimeError):
                    pass
                else:
                    deadline = time.monotonic() + CLOSE_ACK_TIMEOUT
                    while self._process.poll() is None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            logging.getLogger(__name__).warning(
                                "Timed out waiting for Go engine close acknowledgement; terminating process"
                            )
                            break
                        try:
                            line = self._messages.get(timeout=min(0.1, remaining))
                        except queue.Empty:
                            continue
                        if line is None:
                            break
                        try:
                            message = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if message.get("event") == "closed":
                            break
            if self._process.stdin:
                self._process.stdin.close()
            try:
                self._process.wait(timeout=PROCESS_EXIT_TIMEOUT)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=PROCESS_TERMINATE_TIMEOUT)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    try:
                        self._process.wait(timeout=PROCESS_TERMINATE_TIMEOUT)
                    except subprocess.TimeoutExpired:
                        logging.getLogger(__name__).error("Go inference process did not exit after kill")
        finally:
            for stream in (self._process.stdout, getattr(self._process, "stderr", None)):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
            if self._reader.is_alive():
                self._reader.join(timeout=1)
            if self._stderr_reader.is_alive():
                self._stderr_reader.join(timeout=1)
            _close_win32_handle(self._job_handle)
            self._job_handle = None
            self._closed = True

