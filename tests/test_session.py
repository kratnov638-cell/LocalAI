import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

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
    rng = np.random.default_rng(4)
    tensors = [
        ('token_embd.weight', rng.normal(0, .1, (514, 4)).astype('<f4')),
        ('blk.0.attn_norm.weight', np.ones(4, dtype='<f4')),
        ('blk.0.attn_q.weight', rng.normal(0, .1, (4, 4)).astype('<f4')),
        ('blk.0.attn_k.weight', rng.normal(0, .1, (2, 4)).astype('<f4')),
        ('blk.0.attn_v.weight', rng.normal(0, .1, (2, 4)).astype('<f4')),
        ('blk.0.attn_output.weight', rng.normal(0, .1, (4, 4)).astype('<f4')),
        ('blk.0.ffn_norm.weight', np.ones(4, dtype='<f4')),
        ('blk.0.ffn_gate.weight', rng.normal(0, .1, (8, 4)).astype('<f4')),
        ('blk.0.ffn_up.weight', rng.normal(0, .1, (8, 4)).astype('<f4')),
        ('blk.0.ffn_down.weight', rng.normal(0, .1, (4, 8)).astype('<f4')),
        ('output_norm.weight', np.ones(4, dtype='<f4')),
        ('output.weight', np.zeros((514, 4), dtype='<f4')),
        ('output.bias', np.eye(1, 514, 65, dtype='<f4').reshape(514) * 20),
    ]
    info = bytearray()
    data = bytearray()
    offsets = []
    for name, array in tensors:
        data.extend(bytes((-len(data)) % 32))
        offsets.append(len(data))
        data.extend(array.tobytes(order='C'))
    for (name, array), offset in zip(tensors, offsets):
        dims = tuple(reversed(array.shape))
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
    def test_go_bridge_is_mandatory_and_owned_by_session(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.gguf'
            write_tiny_gguf(path)
            fake = type('FakeGoModel', (), {
                '_weights': {}, 'encode': lambda self, text, add_bos=None: [1, 2],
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

    def test_bounded_matvec_and_row_match_full_tensor_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.gguf'
            write_tiny_gguf(path)
            from engine.gguf_parser import GGUFFile
            with GGUFFile(path) as gguf:
                name = 'blk.0.ffn_gate.weight'
                full = gguf.tensor(name)
                x = np.arange(4, dtype=np.float32) / 4
                np.testing.assert_allclose(gguf.matvec(name, x, row_chunk=3), full @ x, rtol=1e-6, atol=1e-6)
                x2 = np.arange(4, dtype=np.float32)[::-1]
                np.testing.assert_allclose(gguf.matvec(name, x2, row_chunk=3), full @ x2, rtol=1e-6, atol=1e-6)
                batched = gguf.matmul(name, np.stack((x, x2)), row_chunk=3)
                np.testing.assert_allclose(batched, np.stack((full @ x, full @ x2)), rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(gguf.tensor_row(name, 2), full[2], rtol=1e-6, atol=1e-6)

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
