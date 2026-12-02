"""Run the production streaming method without importing GPU/tokenizer packages.

Only dependency globals are substituted; the entire method body is compiled
unchanged from its AST. Native carrier serialization is tested in Rust.
Run directly with Python's unittest runner on CPU-only development machines.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
import time
import unittest


class RoutedError(ValueError):
    pass


class InvalidArgument(Exception):
    pass


class HttpError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class Unknown(Exception):
    pass


def production_method() -> Callable[..., Any]:
    source = Path(__file__).parents[1] / "sglang_processor.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SglangProcessor")
    method = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_generate_and_stream")
    media_check = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_check_media_timeout")
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), media_check, method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "time": time,
        "re": re,
        "logger": logging.getLogger(__name__),
        "RoutedError": RoutedError,
        "InvalidArgument": InvalidArgument,
        "Unknown": Unknown,
        "HttpError": HttpError,
        "_continuous_usage_requested": lambda request: False,
        "extract_mm_urls": lambda messages: ({}, None),
        "_public_context_overflow": lambda error: None,
    }
    exec(compile(module, str(source), "exec"), namespace)
    return namespace[method.name]


class Stream:
    def __init__(self, failure: Exception | None) -> None:
        self.failure = failure
        self.closed = False

    def __aiter__(self) -> Stream:
        return self

    async def __anext__(self) -> Any:
        if self.failure is not None:
            raise self.failure
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.closed = True


class RoutedErrorPassthroughTests(unittest.TestCase):
    def test_errors_and_cleanup(self) -> None:
        method = production_method()
        for stage in ("dispatch", "iteration"):
            for failure in (RoutedError("private diagnostic"), HttpError(422, "safe message"), InvalidArgument("public"), Unknown("unknown"), ValueError("contains code=422"), RuntimeError("defect")):
                with self.subTest(stage=stage, failure=type(failure).__name__):
                    stream = Stream(failure)

                    async def generate(*args: Any, **kwargs: Any) -> Stream:
                        if stage == "dispatch":
                            raise failure
                        return stream

                    processor = SimpleNamespace(stream_interval=1, debug_perf=False, kimi_completion_limit=None, routed_engine=SimpleNamespace(generate=generate))

                    async def check() -> None:
                        iterator = method(processor, "test", {"model": "test"}, {}, [], object())
                        expected = type(failure) if isinstance(failure, (RoutedError, HttpError, InvalidArgument, Unknown)) else Unknown
                        with self.assertRaises(expected) as caught:
                            await anext(iterator)
                        if expected is type(failure):
                            self.assertIs(caught.exception, failure)
                        else:
                            self.assertIs(caught.exception.__cause__, failure)
                        if stage == "iteration":
                            self.assertTrue(stream.closed)
                        with self.assertRaises(StopAsyncIteration):
                            await anext(iterator)

                    asyncio.run(check())

    def test_normal_empty_stream_completes_and_closes(self) -> None:
        stream = Stream(None)

        async def generate(*args: Any, **kwargs: Any) -> Stream:
            return stream

        processor = SimpleNamespace(stream_interval=1, debug_perf=False, kimi_completion_limit=None, routed_engine=SimpleNamespace(generate=generate))

        async def check() -> None:
            result = [item async for item in production_method()(processor, "test", {"model": "test"}, {}, [], object())]
            self.assertEqual(result, [])
            self.assertTrue(stream.closed)

        asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
