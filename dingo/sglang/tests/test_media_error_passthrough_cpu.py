"""CPU regression tests using production function bodies without GPU imports."""
from __future__ import annotations

import ast
import asyncio
from pathlib import Path
import re
import unittest
from typing import Any


class InvalidArgument(Exception):
    pass


class MediaInputError(ValueError):
    __module__ = "sglang.srt.multimodal.media_error"

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def production_functions() -> dict[str, Any]:
    root = Path(__file__).parents[1] / "request_handlers" / "llm"
    nodes: list[ast.stmt] = []
    for filename, names in (
        ("mm_disagg_utils.py", {"_VIDEO_INPUT_ERROR", "raise_client_media_error"}),
        ("decode_handler.py", {"_map_client_media_errors"}),
    ):
        for node in ast.parse((root / filename).read_text()).body:
            name = getattr(node, "name", None)
            if isinstance(node, ast.Assign):
                name = getattr(node.targets[0], "id", None)
            if name in names:
                nodes.append(node)
    namespace: dict[str, Any] = {"re": re, "InvalidArgument": InvalidArgument}
    module = ast.parse("from __future__ import annotations")
    module.body.extend(nodes)
    exec(compile(ast.fix_missing_locations(module), "production_media_functions", "exec"), namespace)
    return namespace


class MediaErrorTests(unittest.TestCase):
    def test_shared_prefill_decode_adapter_preserves_typed_errors(self) -> None:
        adapt = production_functions()["raise_client_media_error"]
        for code in (400, 404, 408, 422, 429):
            with self.subTest(code=code):
                error = MediaInputError(code, "Media download timed out (timeout 6.0s)")
                with self.assertRaises(MediaInputError) as caught:
                    adapt(error)
                self.assertIs(caught.exception, error)
                self.assertEqual(caught.exception.status_code, code)
                self.assertEqual(caught.exception.message, error.message)

    def test_legacy_video_validation_remains_400(self) -> None:
        adapt = production_functions()["raise_client_media_error"]
        for message in ("Invalid media input", "Could not decode video: corrupt",
                        "An exception occurred while loading VIDEO data at index 0: Could not decode video: corrupt"):
            with self.subTest(message=message):
                with self.assertRaisesRegex(InvalidArgument, "^Invalid media input$"):
                    adapt(ValueError(message))

    def test_decode_stream_preserves_errors_and_success(self) -> None:
        wrapper = production_functions()["_map_client_media_errors"]

        async def check() -> None:
            for error in (MediaInputError(422, "Media upstream HTTP status 429"),
                          MediaInputError(503, "internal"), RuntimeError("defect"),
                          InvalidArgument("public")):
                async def stream() -> Any:
                    yield "first"
                    raise error
                iterator = wrapper(stream())
                self.assertEqual(await anext(iterator), "first")
                with self.assertRaises(type(error)) as caught:
                    await anext(iterator)
                self.assertIs(caught.exception, error)
            async def success() -> Any:
                yield "ok"
            self.assertEqual([item async for item in wrapper(success())], ["ok"])
        asyncio.run(check())

    def test_unknown_errors_not_reclassified(self) -> None:
        adapt = production_functions()["raise_client_media_error"]
        for error in (ValueError("URL secret: code=422"), RuntimeError("defect"),
                      MediaInputError(503, "internal")):
            self.assertIsNone(adapt(error))  # caller re-raises original error


if __name__ == "__main__":
    unittest.main()
