import struct
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import os

from engine.generative import GenerativeEngine, GenerativeModelError


def _gguf_string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_minimal_gguf(path, architecture="sdxl"):
    # GGUF v3, one metadata entry, zero tensors: sufficient for architecture
    # inspection tests without allocating a real multi-gigabyte checkpoint.
    data = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
    data += _gguf_string("general.architecture") + struct.pack("<I", 8)
    data += _gguf_string(architecture)
    path.write_bytes(data)


def _write_flux3_gguf(path):
    # The published FLUX.3 Klein GGUF has no metadata entries; stable-diffusion.cpp
    # identifies it by these two tensor names.
    def tensor(name, offset):
        return (_gguf_string(name) + struct.pack("<I", 1) + struct.pack("<Q", 32)
                + struct.pack("<I", 0) + struct.pack("<Q", offset))
    data = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, 0))
    data += tensor("emb_in.image.weight", 0)
    data += tensor("txt_mode_blocks.0.q_proj.weight", 128)
    data += bytes(512)
    path.write_bytes(data)


class GenerativeEngineTests(unittest.TestCase):
    def test_cpu_backend_remains_default(self):
        self.assertEqual(GenerativeEngine._backend_args(False), ["--backend", "cpu"])

    def test_vulkan_backend_splits_sdxl_modules_between_gpu_and_cpu(self):
        self.assertEqual(
            GenerativeEngine._backend_args(True),
            [
                "--backend", "diffusion=vulkan0,te=cpu,vae=vulkan0",
                "--max-vram", "vulkan0=3.2", "--auto-fit", "on",
            ],
        )

    def test_flux3_uses_lower_vulkan_budget_for_4gb_cards(self):
        self.assertEqual(
            GenerativeEngine._backend_args(True, flux3=True),
            [
                "--backend", "diffusion=vulkan0,te=cpu,vae=vulkan0",
                "--max-vram", "vulkan0=2.7", "--auto-fit", "on",
            ],
        )

    def test_vulkan_device_is_detected_from_runtime_device_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / "engine" / "generative" / "bin" / "sd-cli.exe"
            runtime.parent.mkdir(parents=True)
            runtime.write_bytes(b"test executable placeholder")
            engine = GenerativeEngine(root, root)
            completed = __import__("subprocess").CompletedProcess(
                args=[], returncode=0,
                stdout="CPU\tIntel CPU\nVulkan0\tAMD Radeon RX 6400\n",
            )
            with patch("engine.generative.engine.subprocess.run", return_value=completed):
                self.assertEqual(engine.vulkan_device(), "Vulkan0 — AMD Radeon RX 6400")

    def test_finds_bundled_sd_cli_in_bin_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / "engine" / "generative" / "bin" / "sd-cli.exe"
            runtime.parent.mkdir(parents=True)
            runtime.write_bytes(b"test executable placeholder")
            self.assertEqual(GenerativeEngine(root, root).runtime_path(), runtime.resolve())

    def test_discovers_sdxl_model_by_filename_without_scanning_other_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "LLM"
            models.mkdir()
            model = models / "sdxl_base.gguf"
            _write_minimal_gguf(model)
            (models / "qwen.gguf").write_bytes(b"not read by discovery")
            engine = GenerativeEngine(root, models)
            self.assertEqual(engine.find_sdxl_model(), model.resolve())

    def test_inspects_sdxl_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "sdxl.gguf"
            _write_minimal_gguf(model)
            info = GenerativeEngine(root, root).inspect_model(model)
            self.assertEqual(info.architecture, "sdxl")
            self.assertEqual(info.tensor_count, 0)

    def test_inspects_flux3_from_tensor_names_when_metadata_is_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "flux3-image-klein-Q3_K.gguf"
            _write_flux3_gguf(model)
            info = GenerativeEngine(tmp, tmp).inspect_model(model)
            self.assertEqual(info.architecture, "flux3")
            self.assertEqual(info.tensor_count, 2)

    def test_finds_flux3_companion_encoder_and_vae(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm = root / "Qwen3-VL-4B-Instruct-Q4_K_M.gguf"
            vae = root / "ae.safetensors"
            llm.write_bytes(b"encoder")
            vae.write_bytes(b"vae")
            self.assertEqual(GenerativeEngine(root, root)._find_flux3_components(root), (llm, vae))

    def test_image_model_discovery_prefers_flux3_in_immediate_model_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flux_dir = root / "flux3-image-klein-Q3_K_gguf"
            flux_dir.mkdir()
            model = flux_dir / "flux3-image-klein-Q3_K.gguf"
            _write_flux3_gguf(model)
            engine = GenerativeEngine(root, root)
            self.assertEqual(engine.find_image_model(), model.resolve())

    def test_image_model_discovery_falls_back_to_existing_sdxl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "sdxl_base.gguf"
            _write_minimal_gguf(model)
            engine = GenerativeEngine(root, root)
            self.assertEqual(engine.find_image_model(), model.resolve())

    def test_accepts_full_safetensors_checkpoint_without_companion_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "sd_xl_base_1.0.safetensors"
            model.write_bytes(b"0" * (1024 * 1024))
            info = GenerativeEngine(root, root).inspect_model(model)
            self.assertEqual(info.architecture, "sdxl-checkpoint")
            self.assertEqual(info.size_bytes, model.stat().st_size)

    def test_discovers_full_safetensors_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "sd_xl_base_1.0.safetensors"
            model.write_bytes(b"0" * (1024 * 1024))
            self.assertEqual(GenerativeEngine(root, root).find_sdxl_model(), model.resolve())

    def test_installed_sd_xl_base_checkpoint_remains_discoverable(self):
        model = Path(r"C:\LLM\sd_xl_base_1.0.safetensors")
        if not model.is_file():
            self.skipTest("Local sd_xl_base_1.0.safetensors is not available")
        engine = GenerativeEngine(Path(__file__).resolve().parents[1])
        self.assertEqual(engine.find_sdxl_model(), model.resolve())
        self.assertEqual(engine.inspect_model(model).architecture, "sdxl-checkpoint")

    def test_rejects_language_model_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "llama.gguf"
            _write_minimal_gguf(model, "llama")
            with self.assertRaisesRegex(GenerativeModelError, "не поддерживается"):
                GenerativeEngine(root, root).inspect_model(model)

    def test_missing_model_has_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = GenerativeEngine(tmp, tmp)
            with self.assertRaisesRegex(GenerativeModelError, "не найден"):
                engine.inspect_model(Path(tmp) / "missing.gguf")

    def test_model_is_detected_in_real_llm_directory_when_present(self):
        model = Path(r"C:\LLM\sdxl_base_1.0_Q4_K_S.gguf")
        if not model.is_file():
            self.skipTest("Local SDXL checkpoint is not available on this machine")
        engine = GenerativeEngine(Path(__file__).resolve().parents[1])
        info = engine.inspect_model(model)
        self.assertEqual(info.architecture, "sdxl")
        self.assertGreater(info.tensor_count, 100)

    def test_generation_explains_missing_sdxl_components_without_running_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "sdxl_base.gguf"
            _write_minimal_gguf(model)
            runtime = root / "engine" / "generative" / "bin" / "sd-cli.exe"
            runtime.parent.mkdir(parents=True)
            runtime.write_bytes(b"test executable placeholder")
            engine = GenerativeEngine(root, root)
            with patch.dict("os.environ", {
                "LOCALAI_SDXL_CLIP_L": "", "LOCALAI_SDXL_CLIP_G": "", "LOCALAI_SDXL_VAE": "",
            }, clear=False):
                with self.assertRaisesRegex(GenerativeModelError, "CLIP-L.*CLIP-G.*VAE"):
                    engine.generate(model, "a test image", root / "out.png")

    def test_inspects_anima_safetensors_and_rejects_companion_components(self):
        import json

        def write_safetensors(path: Path, keys: list[str]):
            header = {k: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for k in keys}
            encoded = json.dumps(header).encode("utf-8")
            with path.open("wb") as handle:
                handle.write(struct.pack("<Q", len(encoded)))
                handle.write(encoded)
                handle.write(b"\x00" * (1024 * 1024))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anima_dir = root / "anima-turbo-v1.2"
            anima_dir.mkdir()
            diffusion = anima_dir / "anima-turbo-v1.2.safetensors"
            llm = anima_dir / "qwen_3_06b_base.safetensors"
            vae = anima_dir / "qwen_image_vae.safetensors"
            write_safetensors(diffusion, [
                "model.diffusion_model.llm_adapter.embed.weight",
                "model.diffusion_model.x_embedder.proj.1.weight",
                "model.diffusion_model.blocks.0.cross_attn.q_proj.weight",
            ])
            write_safetensors(llm, [
                "model.embed_tokens.weight",
                "model.layers.0.self_attn.q_proj.weight",
            ])
            write_safetensors(vae, [
                "conv1.weight",
                "decoder.conv1.weight",
            ])
            engine = GenerativeEngine(root, root)
            info = engine.inspect_model(diffusion)
            self.assertEqual(info.architecture, "anima")
            self.assertEqual(info.tensor_count, 3)
            self.assertEqual(engine.find_image_model(), diffusion.resolve())
            self.assertEqual(engine._find_anima_components(anima_dir), (llm.resolve(), vae.resolve()))
            with self.assertRaisesRegex(GenerativeModelError, "текстовый энкодер"):
                engine.inspect_model(llm)
            with self.assertRaisesRegex(GenerativeModelError, "VAE"):
                engine.inspect_model(vae)

    def test_anima_uses_lower_vulkan_budget_for_4gb_cards(self):
        self.assertEqual(
            GenerativeEngine._backend_args(True, anima=True),
            ["--backend", "diffusion=vulkan0,te=cpu,vae=vulkan0", "--max-vram", "vulkan0=2.7", "--auto-fit", "on"],
        )

    def test_installed_anima_turbo_model_is_detected_when_present(self):
        model = Path(r"C:\LLM\anima-turbo-v1.2\anima-turbo-v1.2.safetensors")
        if not model.is_file():
            self.skipTest("Local anima-turbo-v1.2.safetensors is not available")
        engine = GenerativeEngine(Path(__file__).resolve().parents[1])
        info = engine.inspect_model(model)
        self.assertEqual(info.architecture, "anima")
        self.assertGreater(info.tensor_count, 500)
        llm, vae = engine._find_anima_components(model.parent)
        self.assertIsNotNone(llm)
        self.assertIsNotNone(vae)
        self.assertEqual(llm.name, "qwen_3_06b_base.safetensors")
        self.assertEqual(vae.name, "qwen_image_vae.safetensors")


class ImageGenerationLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The Windows offscreen plugin can crash at process shutdown when Qt
        # was imported by an earlier test module. Use the native Windows
        # platform here; Linux CI still needs the offscreen plugin.
        if os.name == "nt":
            os.environ["QT_QPA_PLATFORM"] = "windows"
        else:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.application = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        # Destroy QApplication while the test modules and Qt wrappers are
        # still alive. Leaving it for interpreter shutdown can trigger a
        # native Qt teardown crash after an otherwise successful test run.
        application = cls.application
        application.closeAllWindows()
        application.processEvents()
        application.quit()
        cls.application = None
        del application
        super().tearDownClass()

    def test_image_page_switches_all_primary_controls_between_languages(self):
        from app.image_generation import ImageGenerationPage

        class Settings:
            def value(self, key, default=None, type=None):
                return default

            def setValue(self, key, value):
                pass

        class Engine:
            models_dir = Path("models")

            def __init__(self, _root):
                pass

            def find_image_model(self):
                return None

        with tempfile.TemporaryDirectory() as tmp, patch("app.image_generation.GenerativeEngine", Engine):
            page = ImageGenerationPage(Settings(), tmp)
            page.set_language("en")
            self.assertEqual(page.model_form_label.text(), "Model:")
            self.assertEqual(page.prompt_form_label.text(), "Prompt:")
            self.assertEqual(page.option_labels[0].text(), "Width")
            self.assertEqual(page.generate_button.text(), "Generate image")
            self.assertEqual(page.preview.text(), "The generated image will appear here")

            page.set_language("ru")
            self.assertEqual(page.model_form_label.text(), "Модель:")
            self.assertEqual(page.prompt_form_label.text(), "Промпт:")
            self.assertEqual(page.option_labels[0].text(), "Ширина")
            self.assertEqual(page.generate_button.text(), "Сгенерировать изображение")
            self.assertEqual(page.preview.text(), "Здесь появится готовое изображение")
            self.assertEqual(page.seed.value(), -1)
            out_path = page._build_output_path(Path(tmp), Path(r"C:\LLM\anima-turbo-v1.2\anima-turbo-v1.2.safetensors"))
            self.assertRegex(out_path.name, r"^anima-turbo-v1\.2_\d{8}_\d{6}_\d{4}\.png$")
            page.close()
            page.deleteLater()
            self.application.processEvents()

    def test_worker_does_not_forward_ui_language_to_generation_engine(self):
        from app.image_generation import ImageGenerationWorker

        class Engine:
            received_options = None

            def generate(self, model_path, prompt, output_path, **options):
                self.received_options = options
                output_path.write_bytes(b"image")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = Engine()
            worker = ImageGenerationWorker(
                engine, root / "model.gguf", "test prompt", root / "out.png",
                {"language": "en", "use_vulkan": False},
            )
            worker.run()
            self.assertNotIn("language", engine.received_options)
            self.assertTrue((root / "out.png").is_file())


if __name__ == "__main__":
    unittest.main()
