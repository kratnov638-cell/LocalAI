"""Persistent model session shared by successive chat turns."""
from pathlib import Path
import os

from .gguf_parser import GGUFFile
from .go_bridge import GoModelProxy


class InferenceSession:
    """Own UI-facing GGUF metadata and the mandatory Go inference process."""

    def __init__(self, path):
        self.path = str(Path(path).resolve())
        self.gguf = GGUFFile(self.path)
        try:
            executable = Path(__file__).resolve().parents[1] / 'build' / ('localai-engine.exe' if os.name == 'nt' else 'localai-engine')
            if not executable.is_file():
                raise FileNotFoundError(
                    f"Go inference engine not found: {executable}. Run run.bat to build it."
                )
            context = int(os.environ.get('LOCALAI_GO_CONTEXT', '2048'))
            self.model = GoModelProxy(self.path, executable, max_seq=context)
            # The existing Qt worker keeps its tokenizer.encode() interface,
            # but tokenization is performed by the Go process, never Python.
            self.tokenizer = self.model
        except Exception:
            self.gguf.close()
            raise
        self.closed = False

    def close(self):
        if self.closed:
            return
        if hasattr(self.model, 'close'):
            self.model.close()
        weights = getattr(self.model, '_weights', None)
        if weights is not None:
            weights.clear()
        self.gguf.close()
        self.closed = True
