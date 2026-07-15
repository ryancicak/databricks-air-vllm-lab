from __future__ import annotations

import importlib
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

from runtime import qwen3vl_32b_databricks_test as runtime_test


class VllmOfflineImportShimTests(unittest.TestCase):
    def setUp(self) -> None:
        self.saved_modules = {
            name: module
            for name, module in sys.modules.items()
            if name in {"vllm", "fastapi"}
            or name.startswith("vllm.")
            or name.startswith("fastapi.")
        }
        for name in list(self.saved_modules):
            sys.modules.pop(name, None)

        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temporary_directory.name)
        self.fastapi_root = self.root / "fastapi"
        self.vllm_root = self.root / "vllm"
        self.fastapi_root.mkdir()
        self.vllm_root.mkdir()

        (self.fastapi_root / "__init__.py").write_text(
            "from .applications import FastAPI as FastAPI\n"
            "from .requests import Request as Request\n",
            encoding="utf-8",
        )
        (self.fastapi_root / "applications.py").write_text(
            "raise AssertionError('real fastapi.applications must not be imported')\n",
            encoding="utf-8",
        )
        (self.fastapi_root / "requests.py").write_text(
            "class Request:\n    loaded_from_real_module = True\n",
            encoding="utf-8",
        )
        self._write_vllm_init(
            "from fastapi import FastAPI, Request\n"
            "class LLM:\n"
            "    imported_fastapi = FastAPI\n"
            "    imported_request = Request\n"
            "class SamplingParams:\n"
            "    pass\n"
        )

    def tearDown(self) -> None:
        for name in list(sys.modules):
            if (
                name in {"vllm", "fastapi"}
                or name.startswith("vllm.")
                or name.startswith("fastapi.")
            ):
                sys.modules.pop(name, None)
        sys.modules.update(self.saved_modules)
        self.temporary_directory.cleanup()

    def _write_vllm_init(self, source: str) -> None:
        (self.vllm_root / "__init__.py").write_text(source, encoding="utf-8")
        importlib.invalidate_caches()

    def _version_patch(self, version: str | None = None):
        return mock.patch.object(
            runtime_test.importlib.metadata,
            "version",
            return_value=version or runtime_test.VLLM_VERSION,
        )

    def test_context_installs_only_one_non_instantiable_leaf_and_cleans_up(
        self,
    ) -> None:
        before = set(sys.modules)
        with self._version_patch():
            with runtime_test._fastapi_applications_placeholder() as applications:
                self.assertEqual(
                    set(sys.modules) - before,
                    {runtime_test._FASTAPI_APPLICATIONS_MODULE},
                )
                self.assertIs(
                    sys.modules[runtime_test._FASTAPI_APPLICATIONS_MODULE],
                    applications,
                )
                self.assertEqual(applications.__all__, ["FastAPI"])
                self.assertTrue(
                    getattr(applications, runtime_test._FASTAPI_SHIM_MARKER)
                )
                with self.assertRaisesRegex(
                    RuntimeError, "server construction is disabled"
                ):
                    applications.FastAPI()

        self.assertNotIn(runtime_test._FASTAPI_APPLICATIONS_MODULE, sys.modules)

    def test_offline_import_loads_real_fastapi_types_around_the_placeholder(
        self,
    ) -> None:
        with (
            self._version_patch(),
            mock.patch.object(sys, "path", [str(self.root), *sys.path]),
        ):
            llm, sampling_params = runtime_test._import_vllm_offline()

        self.assertEqual(llm.__name__, "LLM")
        self.assertEqual(sampling_params.__name__, "SamplingParams")
        self.assertEqual(
            llm.imported_fastapi.__module__,
            runtime_test._FASTAPI_APPLICATIONS_MODULE,
        )
        self.assertTrue(llm.imported_request.loaded_from_real_module)
        self.assertEqual(llm.imported_request.__module__, "fastapi.requests")
        self.assertIn("fastapi", sys.modules)
        self.assertIn("fastapi.requests", sys.modules)
        self.assertNotIn(runtime_test._FASTAPI_APPLICATIONS_MODULE, sys.modules)
        with self.assertRaisesRegex(RuntimeError, "server construction is disabled"):
            llm.imported_fastapi()

    def test_cleanup_happens_when_vllm_import_fails(self) -> None:
        self._write_vllm_init(
            "from fastapi import FastAPI\n"
            "raise ValueError('synthetic vLLM import failure')\n"
        )
        with (
            self._version_patch(),
            mock.patch.object(sys, "path", [str(self.root), *sys.path]),
            self.assertRaisesRegex(ValueError, "synthetic vLLM import failure"),
        ):
            runtime_test._import_vllm_offline()

        self.assertNotIn(runtime_test._FASTAPI_APPLICATIONS_MODULE, sys.modules)

    def test_rejects_every_other_vllm_version_before_installing(self) -> None:
        with (
            self._version_patch("0.25.1"),
            self.assertRaisesRegex(RuntimeError, "valid only for vLLM 0.25.0"),
        ):
            with runtime_test._fastapi_applications_placeholder():
                self.fail("the version guard unexpectedly yielded")

        self.assertNotIn(runtime_test._FASTAPI_APPLICATIONS_MODULE, sys.modules)

    def test_refuses_to_overwrite_an_existing_applications_module(self) -> None:
        existing = types.ModuleType(runtime_test._FASTAPI_APPLICATIONS_MODULE)
        sys.modules[runtime_test._FASTAPI_APPLICATIONS_MODULE] = existing
        with (
            self._version_patch(),
            self.assertRaisesRegex(RuntimeError, "loaded before the offline vLLM"),
        ):
            with runtime_test._fastapi_applications_placeholder():
                self.fail("the conflict guard unexpectedly yielded")

        self.assertIs(sys.modules[runtime_test._FASTAPI_APPLICATIONS_MODULE], existing)


if __name__ == "__main__":
    unittest.main()
