import os
import tempfile
import unittest
from pathlib import Path

import run_nexus_route


class LauncherTests(unittest.TestCase):
    def test_banner_names_the_project(self):
        self.assertIn("Nexus_route", run_nexus_route.BANNER)

    def test_prompt_uses_masked_input_without_persisting_the_key(self):
        environment = {}

        key = run_nexus_route.get_groq_api_key(
            environment=environment,
            prompt=lambda _: "  gsk_test-secret  ",
        )

        self.assertEqual(key, "gsk_test-secret")
        self.assertNotIn("GROQ_API_KEY", environment)

    def test_prompt_can_reuse_an_existing_environment_key(self):
        environment = {"GROQ_API_KEY": "gsk_existing"}

        key = run_nexus_route.get_groq_api_key(
            environment=environment,
            prompt=lambda _: "",
        )

        self.assertEqual(key, "gsk_existing")

    def test_prompt_rejects_an_empty_key(self):
        with self.assertRaisesRegex(ValueError, "Groq API key is required"):
            run_nexus_route.get_groq_api_key(
                environment={},
                prompt=lambda _: "  ",
            )

    def test_missing_project_files_returns_relative_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "workflow").mkdir()
            (root / "workflow" / "workflow.py").touch()

            missing = run_nexus_route.missing_project_files(
                root,
                (Path("workflow/workflow.py"), Path("data/index.faiss")),
            )

        self.assertEqual(missing, [Path("data/index.faiss")])

    def test_virtualenv_python_path_is_platform_aware(self):
        root = Path("/project")

        self.assertEqual(
            run_nexus_route.virtualenv_python(root, platform_name="posix"),
            root / ".venv" / "bin" / "python",
        )
        self.assertEqual(
            run_nexus_route.virtualenv_python(root, platform_name="nt"),
            root / ".venv" / "Scripts" / "python.exe",
        )

    def test_child_environment_contains_key_without_mutating_parent(self):
        parent = {"PATH": "/usr/bin"}

        child = run_nexus_route.child_environment("gsk_test-secret", parent)

        self.assertEqual(child["GROQ_API_KEY"], "gsk_test-secret")
        self.assertEqual(child["PYTHONUNBUFFERED"], "1")
        self.assertNotIn("GROQ_API_KEY", parent)

    def test_requirements_cover_every_workflow_runtime_import(self):
        requirements = (Path(__file__).parent.parent / "requirements.txt").read_text()

        for package in (
            "langgraph",
            "langchain-huggingface",
            "openai-whisper",
            "sounddevice",
            "pygame",
            "gTTS",
            "requests",
        ):
            with self.subTest(package=package):
                self.assertIn(package, requirements)


if __name__ == "__main__":
    unittest.main()
