# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks run in the final CPU router image before publication."""

from __future__ import annotations

import importlib.metadata as metadata
import inspect
import json
from pathlib import Path


def main() -> None:
    import torch
    import dingo.frontend.main
    from aisimulate_core.sdk import ForwardPassPerfModelConfig
    from dingo.frontend.sglang_processor import (
        SglangEngineFactory,
        get_tokenizer,
    )
    from dingo.frontend.sglang_prepost import preprocess_chat_request
    from sglang.srt.entrypoints.openai.protocol import Function, Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.parser.reasoning_parser import ReasoningParser
    from packaging.requirements import Requirement
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    from xgrammar import Grammar, GrammarCompiler, TokenizerInfo

    assert torch.version.cuda is None, "router must use CPU torch"
    assert callable(ForwardPassPerfModelConfig)
    ais_requirement = next(
        requirement
        for value in metadata.requires("ai-dingo") or ()
        if (requirement := Requirement(value)).name == "aisimulate"
    )
    assert metadata.version("aisimulate") in ais_requirement.specifier
    assert callable(SglangEngineFactory)
    assert "tokenizer_mode" in inspect.signature(get_tokenizer).parameters
    manifest = json.loads(Path("/opt/dynamo/sglang-router-manifest.json").read_text())
    assert metadata.version("sglang") == manifest["sglang"]
    for requirement in manifest["cpu_wheels"]:
        name, version = requirement.split("==", 1)
        assert metadata.version(name) == version, f"CPU package changed: {name}"
    for name, version in manifest["donor_versions"].items():
        if name not in {"torch", "torchvision", "torchaudio"}:
            assert metadata.version(name) == version, f"donor version changed: {name}"
    forbidden = [
        d.metadata["Name"]
        for d in metadata.distributions()
        if (
            (d.metadata.get("Name") or "").lower().startswith("nvidia-")
            and (d.metadata.get("Name") or "").lower() != "nvidia-ml-py"
        )
        or (d.metadata.get("Name") or "").lower()
        in {
            "flashinfer-python",
            "flashinfer-cubin",
            "sgl-kernel",
            "mooncake-transfer-engine",
            "mooncake-transfer-engine-cuda13",
        }
    ]
    assert not forbidden, f"inference dependencies leaked into router: {forbidden}"

    # Real tokenizer, template rendering and grammar compilation; no network or
    # model weights. Request processing uses the unchanged production functions.
    backend = Tokenizer(models.BPE(unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["hello world", '{"city":"Paris"}', "reason answer"],
        trainer=trainers.BpeTrainer(
            vocab_size=512,
            special_tokens=["[UNK]", "[EOS]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    request = {
        "model": "router-check",
        "messages": [{"role": "user", "content": "hello world"}],
    }
    result = preprocess_chat_request(
        request,
        tokenizer=tokenizer,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
    )
    assert result.prompt_token_ids
    assert tokenizer.decode(result.prompt_token_ids) == "hello world"
    tools = [
        Tool(
            type="function",
            function=Function(
                name="weather",
                parameters={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            ),
        )
    ]
    parser = FunctionCallParser(tools=tools, tool_call_parser="hermes")
    _, calls = parser.parse_non_stream(
        '<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>'
    )
    assert len(calls) == 1 and calls[0].name == "weather"
    assert json.loads(calls[0].parameters) == {"city": "Paris"}
    streaming = FunctionCallParser(tools=tools, tool_call_parser="hermes")
    streamed = []
    for chunk in (
        '<tool_call>{"name":"weather",',
        '"arguments":{"city":"Paris"}}</tool_call>',
    ):
        _, delta = streaming.parse_stream_chunk(chunk)
        streamed.extend(delta)
    assert any(c.name == "weather" for c in streamed)
    assert json.loads("".join(c.parameters or "" for c in streamed)) == {
        "city": "Paris"
    }
    reasoning = ReasoningParser(model_type="deepseek-r1", stream_reasoning=True)
    thought, answer = reasoning.parse_non_stream("<think>reason</think>answer")
    assert thought == "reason" and answer == "answer"
    compiler = GrammarCompiler(TokenizerInfo.from_huggingface(tokenizer), max_threads=1)
    compiler.compile_grammar(Grammar.from_json_schema('{"type":"object"}'))
    print(
        "SGLang CPU router: AISimulate, imports, tokenizer, tools, streaming, "
        "reasoning and grammar passed"
    )


if __name__ == "__main__":
    main()
