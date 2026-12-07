import struct
import tempfile
import unittest
from pathlib import Path

from engine.gguf_parser import GGUFFile


def gguf_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


class GGUFParserTests(unittest.TestCase):
    def test_v3_metadata_and_tensor_descriptor_are_read_without_decoding_weights(self):
        header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, 1))
        header += gguf_string("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
        header += gguf_string("test.weight") + struct.pack("<I", 1)
        header += struct.pack("<QIQ", 32, 8, 0)  # 32 values, Q8_0, relative offset 0
        header += bytes((-len(header)) % 32)
        tensor_data = struct.pack("<e", 0.25) + bytes(range(32))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.gguf"
            path.write_bytes(header + tensor_data)
            with GGUFFile(path) as gguf:
                info = gguf.tensors["test.weight"]
                self.assertEqual(gguf.version, 3)
                self.assertEqual(gguf.metadata["general.alignment"], 32)
                self.assertEqual(info.shape, (32,))
                self.assertEqual(info.ggml_type, 8)
                self.assertEqual(info.nbytes, 34)
                self.assertEqual(info.offset + info.nbytes, path.stat().st_size)

    def test_suffix_lookup_does_not_confuse_attention_output_with_output_head(self):
        gguf = GGUFFile.__new__(GGUFFile)
        gguf.tensors = {"blk.0.attn_output.weight": object()}
        self.assertIsNone(gguf.find("output.weight"))

    def test_exact_name_is_preferred_over_suffix_match(self):
        gguf = GGUFFile.__new__(GGUFFile)
        gguf.tensors = {"blk.0.output.weight": object(), "output.weight": object()}
        self.assertEqual(gguf.find("output.weight"), "output.weight")

    def test_rejects_tensor_data_that_extends_past_file(self):
        header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, 0))
        header += gguf_string("test.weight") + struct.pack("<I", 1)
        header += struct.pack("<QIQ", 32, 8, 0)
        header += bytes((-len(header)) % 32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truncated.gguf"
            path.write_bytes(header + b"short")
            with self.assertRaisesRegex(ValueError, "extends past end of GGUF"):
                GGUFFile(path)

    def test_unknown_tensor_type_remains_visible_to_metadata_tools(self):
        header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, 0))
        header += gguf_string("future.weight") + struct.pack("<I", 1)
        header += struct.pack("<QIQ", 32, 999, 0)
        header += bytes((-len(header)) % 32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unknown-type.gguf"
            path.write_bytes(header)
            with GGUFFile(path) as gguf:
                self.assertEqual(gguf.tensors["future.weight"].ggml_type, 999)
                self.assertEqual(gguf.tensors["future.weight"].nbytes, 0)


if __name__ == "__main__":
    unittest.main()
