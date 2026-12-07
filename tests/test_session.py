import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engine.session import InferenceSession


def gguf_string(value):
    raw = value.encode('utf-8')
    return struct.pack('<Q', len(raw)) + raw


def metadata_entry(key, kind, value):
    out = bytearray(gguf_string(key) + struct.pack('<I', kind))
    if kind == 8:
        out += gguf_string(value)
    elif kind == 4:
        out += struct.pack('<I', value)
    elif kind == 6:
        out += struct.pack('<f', value)
    elif kind == 7:
        out += struct.pack('<?', value)
    elif kind == 9:
        out += struct.pack('<IQ', 8, len(value))
        for item in value:
            out += gguf_string(item)
    else:
        raise AssertionError(kind)
    return out


def write_tiny_gguf(path, architecture="llama"):
    tokens = [chr(i) for i in range(512)] + ['<|im_start|>', '<|im_end|>']
    metadata = [
        ('general.alignment', 4, 32), ('general.architecture', 8, architecture),
        ('llama.block_count', 4, 1), ('llama.attention.head_count', 4, 2),
        ('llama.attention.head_count_kv', 4, 1), ('llama.embedding_length', 4, 4),
        ('llama.feed_forward_length', 4, 8), ('llama.attention.layer_norm_rms_epsilon', 6, 1e-5),
        ('llama.rope.dimension_count', 4, 2), ('llama.rope.freq_base', 6, 10000.0),
        ('tokenizer.ggml.pre', 8, 'qwen2'), ('tokenizer.ggml.tokens', 9, tokens),
        ('tokenizer.ggml.merges', 9, []), ('tokenizer.ggml.bos_token_id', 4, 1),
        ('tokenizer.ggml.eos_token_id', 4, 2), ('tokenizer.ggml.add_bos_token', 7, False),
    ]
    def floats(count, seed=0):
        return [((index * 7 + seed * 3) % 17 - 8) * 0.01 for index in range(count)]

    def f32(values):
        return struct.pack(f"<{len(values)}f", *values)

    def ones(count):
        return [1.0] * count

    bias = [0.0] * 514
    bias[65] = 20.0
    tensors = [
        ('token_embd.weight', (514, 4), f32(floats(514 * 4, 1))),
        ('blk.0.attn_norm.weight', (4,), f32(ones(4))),
        ('blk.0.attn_q.weight', (4, 4), f32(floats(4 * 4, 2))),
        ('blk.0.attn_k.weight', (2, 4), f32(floats(2 * 4, 3))),
        ('blk.0.attn_v.weight', (2, 4), f32(floats(2 * 4, 4))),
        ('blk.0.attn_output.weight', (4, 4), f32(floats(4 * 4, 5))),
        ('blk.0.ffn_norm.weight', (4,), f32(ones(4))),
        ('blk.0.ffn_gate.weight', (8, 4), f32(floats(8 * 4, 6))),
        ('blk.0.ffn_up.weight', (8, 4), f32(floats(8 * 4, 7))),
        ('blk.0.ffn_down.weight', (4, 8), f32(floats(4 * 8, 8))),
        ('output_norm.weight', (4,), f32(ones(4))),
        ('output.weight', (514, 4), f32([0.0] * (514 * 4))),
        ('output.bias', (514,), f32(bias)),
    ]
    info = bytearray()
    data = bytearray()
    offsets = []
    for name, shape, raw in tensors:
        data.extend(bytes((-len(data)) % 32))
        offsets.append(len(data))
        data.extend(raw)
    for (name, shape, raw), offset in zip(tensors, offsets):
        dims = tuple(reversed(shape))
        info += gguf_string(name) + struct.pack('<I', len(dims))
        for dim in dims:
            info += struct.pack('<Q', dim)
        info += struct.pack('<IQ', 0, offset)  # F32, offset relative to data section
    header = bytearray(b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(metadata)))
    for key, kind, value in metadata:
        header += metadata_entry(key, kind, value)
    header += info
    header.extend(bytes((-len(header)) % 32))
    path.write_bytes(header + data)


class SessionIntegrationTests(unittest.TestCase):
    def test_session_closes_gguf_even_when_go_process_close_fails(self):
        session = InferenceSession.__new__(InferenceSession)
        session.closed = False

        class BrokenModel:
            def close(self):
                raise RuntimeError("shutdown failed")

        class TrackedGGUF:
            closed = False

            def close(self):
                self.closed = True

        session.model = BrokenModel()
        session.gguf = TrackedGGUF()
        with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
            session.close()
        self.assertTrue(session.gguf.closed)
        self.assertTrue(session.closed)

    def test_go_bridge_is_mandatory_and_owned_by_session(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.gguf'
            write_tiny_gguf(path)
            fake = type('FakeGoModel', (), {
                'encode': lambda self, text, add_bos=None: [1, 2],
                'close': lambda self: setattr(self, 'closed', True),
            })()
            with patch.dict('os.environ', {'LOCALAI_GO_CONTEXT': '64'}):
                with patch('engine.session.GoModelProxy', return_value=fake) as proxy:
                    session = InferenceSession(path)
                    self.assertIs(session.model, fake)
                    executable = Path(__file__).resolve().parents[1] / 'build' / 'localai-engine.exe'
                    proxy.assert_called_once_with(str(path.resolve()), executable, max_seq=64)
                    self.assertIs(session.tokenizer, fake)
                    self.assertEqual(session.tokenizer.encode('Hi'), [1, 2])
                    session.close()
                    self.assertTrue(fake.closed)

    def test_rejects_malformed_qwen35_metadata_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'qwen35.gguf'
            write_tiny_gguf(path, architecture='qwen35')
            with patch('engine.session.GoModelProxy', side_effect=RuntimeError('Missing required Qwen3.5 metadata')) as proxy:
                with self.assertRaisesRegex(RuntimeError, 'Missing required Qwen3.5 metadata'):
                    InferenceSession(path)
                proxy.assert_called_once()

    def test_missing_go_executable_fails_without_python_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.gguf'
            write_tiny_gguf(path)
            with patch('engine.session.Path.is_file', return_value=False):
                with self.assertRaisesRegex(FileNotFoundError, 'Go inference engine not found'):
                    InferenceSession(path)


if __name__ == '__main__':
    unittest.main()
