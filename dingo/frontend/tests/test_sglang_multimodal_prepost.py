# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multimodal content normalization on the sglang chat-processor path.

Regression coverage for the bug where ``apply_chat_template`` ran on raw
OpenAI messages: VLM templates branch on ``type == 'image'`` while OpenAI
sends ``image_url``, so placeholders never rendered.
"""

import copy
from typing import Any

import pytest

from dingo.frontend.sglang_prepost import (
    _normalize_messages_for_template,
    preprocess_chat_request,
)
from dingo.frontend.utils import extract_mm_urls

# Needs sglang packages (gpu_1 container) but allocates no GPU VRAM.
pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
]

# A list-iterating template; this is what makes sglang's detector report the
# "openai" content format that drives normalization.
_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message.content is iterable and message.content is not string %}"
    "{% for chunk in message.content %}"
    "{% if chunk.type == 'image' %}<IMG>"
    "{% elif chunk.type == 'video' %}<VID>"
    "{% elif chunk.type == 'audio' %}<AUD>"
    "{% elif chunk.type == 'text' %}{{ chunk.text }}"
    "{% endif %}{% endfor %}{% endif %}{% endfor %}"
)


def _url_chunk(kind: str) -> dict:
    return {"type": f"{kind}_url", f"{kind}_url": {"url": "x://m"}}


@pytest.fixture
def tokenizer():
    class Tokenizer:
        chat_template = _TEMPLATE

    return Tokenizer()


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_url_chunk_normalized_to_bare_type(tokenizer, kind):
    messages = [{"role": "user", "content": [_url_chunk(kind)]}]
    out = _normalize_messages_for_template(messages, tokenizer)
    assert [c["type"] for c in out[0]["content"]] == [kind]


def test_text_only_passes_through(tokenizer):
    messages = [{"role": "user", "content": "hello"}]
    assert _normalize_messages_for_template(messages, tokenizer) == messages


def test_preprocess_feeds_normalized_chunks_to_template():
    class Tokenizer:
        chat_template = _TEMPLATE

        def apply_chat_template(self, messages, **_):
            self.seen = messages[0]["content"]
            return [42 if c["type"] == "image" else 1 for c in self.seen]

        def encode(self, prompt):
            raise AssertionError("text path must not be taken")

    tok = Tokenizer()
    request = {
        "model": "fake-vlm",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    _url_chunk("image"),
                ],
            }
        ],
    }

    result = preprocess_chat_request(
        request,
        tokenizer=tok,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
    )

    assert 42 in result.prompt_token_ids
    assert [c["type"] for c in tok.seen] == ["text", "image"]


def test_kimi_k3_preserves_image_url_and_injects_media_pad_prompt():
    class KimiK3Tokenizer:
        chat_template = None
        name_or_path = "/models/Kimi-K3"

        def apply_chat_template(
            self, messages: list[dict[str, Any]], **kwargs: Any
        ) -> list[int]:
            self.seen = messages[0]["content"]
            self.kwargs = kwargs
            image_prompts = kwargs.get("image_prompts") or []
            image_parts = [
                c
                for c in self.seen
                if isinstance(c, dict) and c.get("type") == "image_url"
            ]
            if len(image_prompts) != len(image_parts):
                raise ValueError(
                    f"image prompt count {len(image_prompts)} != "
                    f"consumed placeholder count {len(image_parts)}"
                )
            return [1, *([163605] * len(image_prompts)), 2]

    tok = KimiK3Tokenizer()
    request = {
        "model": "kimi-k3",
        "chat_template_kwargs": {"image_prompts": ["bad", "extra"]},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    _url_chunk("image"),
                ],
            }
        ],
    }

    result = preprocess_chat_request(
        request,
        tokenizer=tok,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
    )

    assert result.prompt_token_ids.count(163605) == 1
    assert tok.kwargs["image_prompts"] == ["<|media_pad|>"]
    assert [c["type"] for c in tok.seen] == ["text", "image_url"]


def test_kimi_k3_mixed_media_ordered_slots_and_untouched_request():
    class KimiK3Tokenizer:
        chat_template = None
        name_or_path = "/models/Kimi-K3.1"

        def apply_chat_template(
            self, messages: list[dict[str, Any]], **kwargs: Any
        ) -> list[int]:
            self.seen = messages[0]["content"]
            self.kwargs = kwargs
            return [1]

    tok = KimiK3Tokenizer()
    video_a = {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64,QUJD"},
    }
    image_b = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,eHl6"},
    }
    video_c = {
        "type": "video_url",
        "video_url": {"url": "https://media.example.test/clip-c.mp4"},
    }
    request = {
        "model": "kimi-k3.1",
        "chat_template_kwargs": {"image_prompts": ["fake"]},
        "messages": [
            {
                "role": "user",
                "content": [
                    video_a,
                    image_b,
                    video_c,
                    {"type": "text", "text": "describe all three"},
                ],
            }
        ],
    }
    original_messages = copy.deepcopy(request["messages"])

    preprocess_chat_request(
        request,
        tokenizer=tok,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
    )

    assert tok.kwargs["image_prompts"] == [
        "<|media_content|>",
        "<|media_pad|>",
        "<|media_content|>",
    ]
    template_parts = tok.seen
    assert [p["type"] for p in template_parts] == [
        "image_url",
        "image_url",
        "image_url",
        "text",
    ]
    assert template_parts[0]["image_url"]["url"] == ""
    assert template_parts[1]["image_url"]["url"] == "data:image/png;base64,eHl6"
    assert template_parts[2]["image_url"]["url"] == ""
    # The worker's multi_modal_data channel reads the ORIGINAL messages:
    # the raw URLs must survive untouched.
    assert request["messages"] == original_messages
    mm_data, _ = extract_mm_urls(request["messages"])
    assert mm_data == {
        "video_url": [
            {"Url": "data:video/mp4;base64,QUJD"},
            {"Url": "https://media.example.test/clip-c.mp4"},
        ],
        "image_url": [{"Url": "data:image/png;base64,eHl6"}],
    }


def test_kimi_k3_media_slots_span_messages_in_order():
    class KimiK3Tokenizer:
        chat_template = None
        name_or_path = "/models/Kimi-K3.1"

        def apply_chat_template(
            self, messages: list[dict[str, Any]], **kwargs: Any
        ) -> list[int]:
            self.messages = messages
            self.kwargs = kwargs
            return [1]

    tok = KimiK3Tokenizer()
    request = {
        "model": "kimi-k3.1",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first video"},
                    {"type": "video_url", "video_url": {"url": "https://media.example.test/a.mp4"}},
                ],
            },
            {
                "role": "assistant",
                "content": "earlier answer about the first clip",
            },
            {
                "role": "user",
                "content": [
                    _url_chunk("image"),
                    {"type": "text", "text": "then this picture"},
                ],
            },
        ],
    }
    original_messages = copy.deepcopy(request["messages"])

    preprocess_chat_request(
        request,
        tokenizer=tok,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
    )

    assert tok.kwargs["image_prompts"] == [
        "<|media_content|>",
        "<|media_pad|>",
    ]
    first_parts = tok.messages[0]["content"]
    second_parts = tok.messages[2]["content"]
    assert [p["type"] for p in first_parts] == ["text", "image_url"]
    assert first_parts[1]["image_url"]["url"] == ""
    assert [p["type"] for p in second_parts] == ["image_url", "text"]
    assert second_parts[0]["image_url"] == {"url": "x://m"}
    # The assistant turn between them is reused as-is, and the raw
    # request messages keep their original video_url part.
    assert tok.messages[1] == request["messages"][1]
    assert request["messages"] == original_messages


def test_kimi_k3_rejects_literal_image_placeholder_in_user_text():
    class KimiK3Tokenizer:
        chat_template = None
        name_or_path = "/models/Kimi-K3"

        def apply_chat_template(
            self, messages: list[dict[str, Any]], **kwargs: Any
        ) -> list[int]:
            raise AssertionError("reserved placeholder should fail before rendering")

    request = {
        "model": "kimi-k3",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "literal <|kimi_image_placeholder|> should fail",
                    }
                ],
            }
        ],
    }

    with pytest.raises(ValueError, match="reserved for Kimi-K3 image input"):
        preprocess_chat_request(
            request,
            tokenizer=KimiK3Tokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )


def test_kimi_k31_partial_with_video_history_renders_slots(monkeypatch):
    from test_kimi_k3_provenance import _partial_tokenizer

    _, tok = _partial_tokenizer(monkeypatch)
    request = {
        "model": "kimi-k3.1",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {"url": "data:video/mp4;base64,QUJD"},
                    },
                    {"type": "text", "text": "what colors appear in order?"},
                ],
            },
            {
                "role": "assistant",
                "content": "The video shows ",
                "partial": True,
            },
        ],
    }
    original_messages = copy.deepcopy(request["messages"])

    result = preprocess_chat_request(
        request,
        tokenizer=tok,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
    )

    ids = result.prompt_token_ids
    # An ordinary chat fallback would add a fresh assistant generation stub.
    slot = tok._encode_text_piece("<|media_content|>", True)
    assert any(ids[i:i + len(slot)] == slot for i in range(len(ids)))
    prefix = tok._encode_text_piece("The video shows ", allow_special_tokens=False)
    assert ids[-len(prefix):] == prefix
    # Workers expand the video slot: no frontend template ranges.
    assert result.template_token_ranges is None
    # The raw request keeps its original video part for extract_mm_urls().
    assert request["messages"] == original_messages
    mm_data, _ = extract_mm_urls(request["messages"])
    assert mm_data == {"video_url": [{"Url": "data:video/mp4;base64,QUJD"}]}
