import json
import io
import inspect
import os
import queue
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from engine.go_bridge import GoModelProxy
from engine.session import InferenceSession
from tests.test_session import write_tiny_gguf


class FakeStdout:
    def __init__(self, messages):
        self.messages = messages

    def __iter__(self):
        while True:
            line = self.messages.get()
            if line is None:
                return
            yield line

    def close(self):
        self.messages.put(None)


class FakeStdin:
    def __init__(self, messages):
        self.messages = messages
        self.closed = False
        self.operations = []

    def write(self, raw):
        req = json.loads(raw)
        self.operations.append(req["op"])
        if req["op"] == "tokenize":
            self.messages.put(json.dumps({"id": req["id"], "event": "tokenized", "token_ids": [1, 2], "count": 2}) + "\n")
        elif req["op"] == "generate":
            self.messages.put(json.dumps({"id": req["id"], "event": "progress", "generated_tokens": 1, "prefill_ms": 125}) + "\n")
            self.messages.put(json.dumps({"id": req["id"], "event": "text", "text": "hello"}) + "\n")
            self.messages.put(json.dumps({"id": req["id"], "event": "done", "generated_tokens": 2, "prefill_ms": 125}) + "\n")
        elif req["op"] == "reset":
            self.messages.put(json.dumps({"id": req["id"], "event": "reset"}) + "\n")
        elif req["op"] == "close":
            self.messages.put(json.dumps({"id": req["id"], "event": "closed"}) + "\n")
        return len(raw)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class FakeProcess:
    def __init__(self):
        self.messages = queue.Queue()
        self.messages.put(json.dumps({"event": "ready", "text": "llama", "count": 2048}) + "\n")
        self.stdin = FakeStdin(self.messages)
        self.stdout = FakeStdout(self.messages)
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def terminate(self):
        self.returncode = -1


class NoCloseAckStdin(FakeStdin):
    def write(self, raw):
        req = json.loads(raw)
        if req["op"] == "close":
            self.operations.append("close")
            return len(raw)
        return super().write(raw)


class NoCloseAckProcess(FakeProcess):
    def __init__(self):
        super().__init__()
        self.stdin = NoCloseAckStdin(self.messages)


class HangingNoCloseAckProcess(NoCloseAckProcess):
    def __init__(self):
        super().__init__()
        self.terminate_called = False

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("localai-engine", timeout)
        return self.returncode

    def terminate(self):
        self.terminate_called = True
        self.returncode = -1


class StartupFailureProcess:
    def __init__(self):
        self.messages = queue.Queue()
        self.messages.put(None)
        self.stdin = FakeStdin(self.messages)
        self.stdout = FakeStdout(self.messages)
        self.stderr = io.StringIO('load qwen35 model: invalid metadata\\n')
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 1
        return 1

    def terminate(self):
        self.returncode = -1


class GoBridgeTests(unittest.TestCase):
    def test_default_max_new_tokens_is_512(self):
        self.assertEqual(inspect.signature(GoModelProxy.generate).parameters["max_new"].default, 512)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / 'build' / ('localai-engine.exe' if os.name == 'nt' else 'localai-engine')).is_file(),
                         'build the Go engine to run the Qt worker integration test')
    def test_existing_generation_worker_runs_through_mandatory_go_session(self):
        import gc
        from PySide6.QtWidgets import QApplication
        from app.window import GenerationWorker

        _app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / 'tiny.gguf'
            write_tiny_gguf(model_path)
            with patch.dict(os.environ, {'LOCALAI_GO_CONTEXT': '16'}):
                session = InferenceSession(model_path)
            text, errors, done = [], [], []
            worker = GenerationWorker(
                str(model_path), 'Hi',
                {'language': 'en', 'temperature': 0, 'top_p': 1.0,
                 'repetition_penalty': 1.0, 'max_new': 3, 'top_k': 0},
                threading.Event(), session,
            )
            worker.text.connect(text.append)
            worker.error.connect(errors.append)
            worker.done.connect(lambda: done.append(True))
            try:
                worker.run()
            finally:
                worker.text.disconnect()
                worker.error.disconnect()
                worker.done.disconnect()
                del worker
                gc.collect()
                session.close()
            self.assertEqual(''.join(text), 'AAA')
            self.assertEqual(errors, [])
            self.assertTrue(done)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / 'build' / ('localai-engine.exe' if os.name == 'nt' else 'localai-engine')).is_file(),
                         'build the Go engine to run the JSONL integration test')
    def test_real_go_server_streams_tiny_gguf_generation(self):
        executable = Path(__file__).resolve().parents[1] / 'build' / ('localai-engine.exe' if os.name == 'nt' else 'localai-engine')
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / 'tiny.gguf'
            write_tiny_gguf(model_path)
            model = GoModelProxy(model_path, executable, max_seq=16)
            try:
                if os.name == 'nt':
                    self.assertIsInstance(model._job_handle, int)
                    self.assertGreater(model._job_handle, 0)
                self.assertEqual(model.encode('Hi'), [72, 105])
                self.assertEqual(model.encode('Hi', add_bos=True), [1, 72, 105])
                pieces = []
                model.generate(model.encode('Hi'), None, threading.Event(), pieces.append,
                               temperature=0, top_p=1, repetition_penalty=1,
                               max_new=3, top_k=0)
                self.assertEqual(''.join(pieces), 'AAA')
                self.assertEqual(model.last_generated_tokens, 3)
                self.assertFalse(model.last_cancelled)
                model.reset()
                pieces2 = []
                model.generate(model.encode('Hi'), None, threading.Event(), pieces2.append,
                               temperature=0, top_p=1, repetition_penalty=1,
                               max_new=3, top_k=0)
                self.assertEqual(''.join(pieces2), 'AAA')
            finally:
                model.close()
                self.assertIsNone(model._job_handle)

    def test_streams_text_and_captures_generation_metrics(self):
        process = FakeProcess()
        with patch("engine.go_bridge.subprocess.Popen", return_value=process) as popen:
            model = GoModelProxy("model.gguf", "localai-engine.exe")
            self.assertIsNone(model._job_handle)
            self.assertEqual(
                popen.call_args.kwargs["creationflags"],
                subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.assertIs(popen.call_args.kwargs["stderr"], subprocess.PIPE)
            self.assertEqual(model.encode("hello"), [1, 2])
            pieces = []
            model.generate([1, 2], None, threading.Event(), pieces.append,
                           temperature=0, top_p=1, repetition_penalty=1,
                           max_new=4, top_k=0)
            self.assertEqual(pieces, ["hello"])
            self.assertEqual(model.last_generated_tokens, 2)
            self.assertAlmostEqual(model.last_prefill_seconds, .125)
            model.reset()
            model.close()
            model.reset()  # safe no-op after close
            self.assertEqual(process.returncode, 0)
            self.assertEqual(process.stdin.operations, ["tokenize", "generate", "reset", "close"])

    def test_close_does_not_wait_forever_for_missing_ack(self):
        process = HangingNoCloseAckProcess()
        with patch("engine.go_bridge.subprocess.Popen", return_value=process):
            with patch("engine.go_bridge.CLOSE_ACK_TIMEOUT", 0.02):
                with patch("engine.go_bridge.PROCESS_EXIT_TIMEOUT", 0.02):
                    model = GoModelProxy("model.gguf", "localai-engine.exe")
                    started = time.monotonic()
                    model.close()
                    elapsed = time.monotonic() - started
        self.assertTrue(model._closed)
        self.assertLess(elapsed, 1.0)
        self.assertEqual(process.stdin.operations, ["close"])
        self.assertTrue(process.terminate_called)
        model.close()  # idempotent after the process has been reaped

    def test_startup_failure_includes_stderr_and_reaps_process(self):
        process = StartupFailureProcess()
        with patch("engine.go_bridge.subprocess.Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, "invalid metadata"):
                GoModelProxy("model.gguf", "localai-engine.exe")
        self.assertEqual(process.returncode, 1)

    def test_stop_event_sends_cancel_to_running_bridge(self):
        process = FakeProcess()
        stop = threading.Event()
        stop.set()
        with patch("engine.go_bridge.subprocess.Popen", return_value=process):
            model = GoModelProxy("model.gguf", "localai-engine.exe")
            model.generate([1], None, stop, lambda _: None, temperature=0,
                           top_p=1, repetition_penalty=1, max_new=2)
            self.assertIn("cancel", process.stdin.operations)
            model.close()

    def test_main_window_streams_tokens_live_before_generation_finishes(self):
        import gc
        from PySide6.QtCore import QObject, QThread, Qt, Signal
        from PySide6.QtWidgets import QApplication
        from app.window import MainWindow

        app = QApplication.instance() or QApplication([])
        allow_finish = threading.Event()

        class SlowStreamWorker(QObject):
            text = Signal(str)
            done = Signal()

            def run(self):
                self.text.emit("Hello ")
                allow_finish.wait(timeout=2.0)
                self.text.emit("world!")
                self.done.emit()

        with patch.object(MainWindow, "_probe_vulkan_async", lambda self: None):
            window = MainWindow()
        thread = QThread()
        worker = SlowStreamWorker()
        worker.moveToThread(thread)
        window._generation_epoch = 1
        window._active_epoch = 1
        window.worker = worker
        window.thread = thread
        thread.started.connect(worker.run)
        worker.text.connect(window.append_token, Qt.ConnectionType.QueuedConnection)
        worker.done.connect(thread.quit)
        thread.finished.connect(window.generation_finished, Qt.ConnectionType.QueuedConnection)
        try:
            thread.start()
            deadline = time.monotonic() + 1.5
            saw_live_chunk = False
            while time.monotonic() < deadline:
                app.processEvents()
                if "Hello " in window.chat.toPlainText():
                    saw_live_chunk = True
                    break
                time.sleep(0.01)
            self.assertTrue(
                saw_live_chunk,
                f"First token did not stream into chat before generation finished: {window.chat.toPlainText()!r}",
            )
            self.assertTrue(thread.isRunning())
            allow_finish.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and (thread.isRunning() or window.chat.toPlainText() != "Hello world!"):
                app.processEvents()
                time.sleep(0.01)
            self.assertFalse(thread.isRunning())
            self.assertEqual(window.chat.toPlainText(), "Hello world!")
        finally:
            allow_finish.set()
            if thread.isRunning():
                thread.quit()
                thread.wait(2000)
            window.close()
            window.deleteLater()
            worker.deleteLater()
            thread.deleteLater()
            app.processEvents()
            del worker, thread, window
            gc.collect()


if __name__ == "__main__":
    unittest.main()
