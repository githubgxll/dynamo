#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Unit tests for Kimi-K3 template-token provenance.

Pure Python: the segment grammar is exercised with hand-built segments that
mirror the checkpoint renderer's exact output shapes (see
encoding_k3.build_chat_segments), and the fused-body byte mapping runs
against a stub tokenizer backend whose token bytes reproduce the text.
No tiktoken, no sglang, no checkpoint files.
"""

import sys
from dataclasses import dataclass

import pytest

from dingo.frontend.kimi_k3_provenance import (
    ProvenanceUnavailable,
    _FusedTemplate,
    _fused_template_spans,
    classify_kimi_k3_segments,
    render_kimi_k3_prompt_with_provenance,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@dataclass(frozen=True)
class Seg:
    """Mirror of the checkpoint EncodeSegment for test construction."""

    text: str
    allow_special: bool = False


OPEN = Seg("<|open|>", True)
CLOSE = Seg("<|close|>", True)
SEP = Seg("<|sep|>", True)
EOM = Seg("<|end_of_msg|>", True)


def attrs(*pairs):
    """Attribute segments exactly as the renderer's _attr emits them."""
    out = []
    for key, value in pairs:
        out.append(Seg(f" {key}"))
        out.append(Seg('="'))
        if value != "":
            out.append(Seg(str(value)))
        out.append(Seg('"'))
    return out


def open_tag(tag, *pairs):
    return [OPEN, Seg(tag), *attrs(*pairs), SEP]


def close_tag(tag):
    return [CLOSE, Seg(tag), SEP]


def internal_message(type_, body):
    return (
        open_tag("message", ("role", "system"), ("type", type_))
        + [Seg(body)]
        + close_tag("message")
        + [EOM]
    )


def user_message(content, name=None):
    pairs = [("role", "user")]
    if name is not None:
        pairs.append(("name", name))
    return open_tag("message", *pairs) + [Seg(content)] + close_tag("message") + [EOM]


GENERATION = open_tag("message", ("role", "assistant")) + [OPEN, Seg("think"), SEP]

THINKING_EFFORT_BODY = (
    "`thinking_effort` guides on how much to think in your thinking "
    "channel (not including the response channel), supported values "
    "include `low`, `medium`, `high`, and `max`.\n"
    "Now the system is invoked with `thinking_effort=max`."
)

TOOL_DECLARE_PREFIX = (
    "# Tools\n"
    "Here are the available tools, described in JSONSchema.\n\n"
    "```json\n"
)
TOOL_DECLARE_SUFFIX = "\n```"


def template_text(segments, classifications=None):
    """Decode the template ranges of a synthetic single-char-per-token stream."""
    if classifications is None:
        classifications = classify_kimi_k3_segments(segments)
    out = []
    for seg, cls in zip(segments, classifications):
        if cls == "template":
            out.append(seg.text)
        elif isinstance(cls, _FusedTemplate):
            data = seg.text.encode("utf-8")
            out.append(data[: len(cls.prefix)].decode("utf-8", "ignore"))
            out.append(data[-len(cls.suffix) :].decode("utf-8", "ignore"))
    return "".join(out)


# --------------------------------------------------------------------------
# classify_kimi_k3_segments
# --------------------------------------------------------------------------


class TestClassification:
    def test_default_thinking_request_marks_only_template_prefix(self):
        segments = internal_message("thinking-effort", THINKING_EFFORT_BODY) + (
            user_message("Copper quartz cargo wheel") + GENERATION
        )
        cls = classify_kimi_k3_segments(segments)
        assert cls[: len(internal_message("thinking-effort", "x"))] == [
            "template"
        ] * len(internal_message("thinking-effort", "x"))
        text = template_text(segments, cls)
        # The whole internal message is template; customer content is not.
        assert "thinking_effort=max" in text
        assert "Copper quartz cargo wheel" not in text

    def test_customer_text_identical_to_internal_body_is_not_template(self):
        segments = (
            internal_message("thinking-effort", THINKING_EFFORT_BODY)
            + open_tag("message", ("role", "system"))
            + [Seg(THINKING_EFFORT_BODY)]
            + close_tag("message")
            + [EOM]
            + user_message("hi")
            + GENERATION
        )
        cls = classify_kimi_k3_segments(segments)
        # Exactly one body occurrence is template: the internal one.
        body_flags = [c for s, c in zip(segments, cls) if s.text == THINKING_EFFORT_BODY]
        assert body_flags == ["template", "customer"]

    def test_unknown_control_token_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments([Seg("<|media_pad|>", True)])

    def test_customer_role_and_name_attributes(self):
        segments = (
            open_tag("message", ("role", "user"), ("name", "alice"))
            + [Seg("hi")]
            + close_tag("message")
            + [EOM]
        )
        cls = classify_kimi_k3_segments(segments)
        flags = [(s.text, c) for s, c in zip(segments, cls)]
        # The role *value* segment is template; the name *value* is customer.
        role_value_index = segments.index(Seg("user"))
        assert flags[role_value_index] == ("user", "template")
        assert ("alice", "customer") in flags
        assert ("hi", "customer") in flags

    def test_unknown_attribute_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments(
                [OPEN, Seg("message"), Seg(" mystery"), Seg('="'), Seg("x"), Seg('"'), SEP]
            )

    def test_unknown_role_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments(
                open_tag("message", ("role", "wizard")) + [Seg("hi")] + close_tag("message")
            )

    def test_unknown_internal_type_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments(open_tag("message", ("role", "system"), ("type", "warp")))

    def test_mismatched_close_tag_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments(
                open_tag("message", ("role", "user")) + [CLOSE, Seg("tools"), SEP]
            )

    def test_body_outside_any_tag_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments([Seg("stray text")])

    def test_second_body_in_internal_message_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments(
                internal_message("thinking-effort", THINKING_EFFORT_BODY)
                + [Seg("extra body")]
                + close_tag("message")
            )

    def test_unknown_thinking_effort_body_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments(
                internal_message("thinking-effort", "modified checkpoint text")
            )


    def test_tool_message_grammar(self):
        segments = (
            open_tag("message", ("role", "tool"), ("tool", "get_weather"), ("index", 1))
            + [Seg("sunny 22C")]
            + close_tag("message")
            + [EOM]
        )
        cls = classify_kimi_k3_segments(segments)
        flags = [(s.text, c) for s, c in zip(segments, cls)]
        assert ("tool", "template") in flags  # role value
        assert ("get_weather", "customer") in flags
        assert ("1", "template") in flags  # index value
        assert ("sunny 22C", "customer") in flags

    def test_assistant_tool_call_grammar(self):
        segments = (
            open_tag("message", ("role", "assistant"))
            + open_tag("think")
            + close_tag("think")
            + open_tag("response")
            + close_tag("response")
            + open_tag("tools")
            + open_tag("call", ("tool", "get_weather"), ("index", 1))
            + open_tag("argument", ("key", "city"), ("type", "string"))
            + [Seg("Paris")]
            + close_tag("argument")
            + close_tag("call")
            + close_tag("tools")
            + close_tag("message")
            + [EOM]
        )
        cls = classify_kimi_k3_segments(segments)
        flags = [(s.text, c) for s, c in zip(segments, cls)]
        assert ("string", "customer") in flags  # argument type derived from value
        assert ("Paris", "customer") in flags
        assert ("city", "customer") in flags
        assert ("get_weather", "customer") in flags
        assert all(c == "template" for t, c in flags if t in ("<|open|>", "<|close|>", "<|sep|>"))

    def test_fused_tool_declare_body(self):
        body = TOOL_DECLARE_PREFIX + '{"x":1}' + TOOL_DECLARE_SUFFIX
        cls = classify_kimi_k3_segments(internal_message("tool-declare", body))
        fused = [c for c in cls if isinstance(c, _FusedTemplate)]
        assert len(fused) == 1
        assert fused[0].prefix == TOOL_DECLARE_PREFIX.encode("utf-8")
        assert fused[0].suffix == TOOL_DECLARE_SUFFIX.encode("utf-8")

    def test_fused_dynamic_tool_declare_body(self):
        body = (
            "## New Tools Available\n"
            "The system dynamically extends the toolset via lazy-loading.\n"
            "You have access to all existing and extended tools.\n"
            "Here are the specs for the extended tools.\n\n"
            "```json\n"
        ) + '{"y":2}' + "\n```"
        cls = classify_kimi_k3_segments(internal_message("tool-declare", body))
        assert any(isinstance(c, _FusedTemplate) for c in cls)

    def test_malformed_tool_declare_body_fails_closed(self):
        with pytest.raises(ProvenanceUnavailable):
            classify_kimi_k3_segments(
                internal_message("tool-declare", "# Tools\nbut wrong wrapper")
            )

    def test_json_object_announcement_fully_template(self):
        body = (
            "The system is invoked with `response_format=json_object`.\n"
            "Your response must be raw JSON data without markdown code "
            "blocks (```json) or any additional formatting."
        )
        cls = classify_kimi_k3_segments(internal_message("response-format", body))
        assert all(c == "template" for c in cls)


# --------------------------------------------------------------------------
# Fused-body byte mapping
# --------------------------------------------------------------------------


class StubBackend:
    """Token-byte backend: tokens are bytes of the text split at N bytes each."""

    def __init__(self, text, token_size):
        data = text.encode("utf-8")
        self.chunks = [
            data[i : i + token_size] for i in range(0, len(data), token_size)
        ]

    def decode_single_token_bytes(self, token_id):
        return self.chunks[token_id]


def test_fused_template_spans_clean_boundary():
    prefix, suffix = b"AAAA", b"ZZZZ"
    # Token bytes exactly tile the text: AA|AA|cust|ZZ|ZZ.
    chunks = [b"AA", b"AA", b"cust", b"ZZ", b"ZZ"]
    backend = type(
        "B",
        (),
        {"decode_single_token_bytes": staticmethod(lambda i: chunks[i])},
    )()
    text = (prefix + b"cust" + suffix).decode()
    fused = _FusedTemplate(prefix, suffix)
    spans = _fused_template_spans(
        fused, text, list(range(len(chunks))), backend.decode_single_token_bytes
    )
    assert spans == ((0, 2), (3, 5))


def test_fused_template_spanning_boundary_token_is_customer():
    prefix, suffix = b"AAAA", b"ZZZZ"
    # Chunks tile "AAAA"+"cust"+"ZZZZ" exactly; token b"Ac" spans the
    # server/customer byte boundary (last prefix byte + first payload byte).
    chunks = [b"AA", b"A", b"Ac", b"ust", b"ZZ", b"ZZ"]
    assert b"".join(chunks) == prefix + b"cust" + suffix
    backend = type(
        "B",
        (),
        {"decode_single_token_bytes": staticmethod(lambda i: chunks[i])},
    )()
    text = (prefix + b"cust" + suffix).decode()
    fused = _FusedTemplate(prefix, suffix)
    spans = _fused_template_spans(
        fused, text, list(range(len(chunks))), backend.decode_single_token_bytes
    )
    # Prefix tokens 0-1 template; the spanning token 2 is customer;
    # suffix tokens 4-5 template.
    assert spans == ((0, 2), (4, 6))


def test_fused_template_byte_roundtrip_mismatch_fails_closed():
    backend = type("B", (), {"decode_single_token_bytes": staticmethod(lambda i: [b"XX"][i])})()
    text = "AAAAcustZZZZ"
    fused = _FusedTemplate(b"AAAA", b"ZZZZ")
    with pytest.raises(ProvenanceUnavailable):
        _fused_template_spans(fused, text, [0], backend.decode_single_token_bytes)


def test_fused_template_missing_prefix_fails_closed():
    backend = type("B", (), {"decode_single_token_bytes": staticmethod(lambda i: [b"QQQQ", b"cust", b"ZZZZ"][i])})()
    text = "QQQQcustZZZZ"
    fused = _FusedTemplate(b"AAAA", b"ZZZZ")
    with pytest.raises(ProvenanceUnavailable):
        _fused_template_spans(fused, text, [0, 1, 2], backend.decode_single_token_bytes)


# --------------------------------------------------------------------------
# render_kimi_k3_prompt_with_provenance (fail-closed entry points)
# --------------------------------------------------------------------------


class _FakeModule:
    """Module-like holder exposing the checkpoint renderer entry points."""

    def __init__(self, segments):
        self._segments = segments
        self.build_chat_segments = lambda *a, **k: list(self._segments)
        self.is_batched_conversation = (
            lambda conversation: isinstance(conversation, list)
            and bool(conversation)
            and isinstance(conversation[0], list)
        )


def _fresh_cache(monkeypatch):
    import dingo.frontend.kimi_k3_provenance as prov

    monkeypatch.setattr(prov, "_HELPER_CACHE", {})
    monkeypatch.setattr(prov, "_COMPAT_CACHE", {})
    return prov


def _make_tokenizer_with_module(monkeypatch, segments):
    """Tokenizer + checkpoint-module stand-in: one token per prompt byte."""
    prov = _fresh_cache(monkeypatch)
    module = _FakeModule(segments)
    import types

    class Tok:
        def _encode_text_piece(self, text, allow_special_tokens=True):
            return list(range(len(text.encode("utf-8"))))

        def apply_chat_template(self, conversation, **kwargs):
            ids = []
            for s in module.build_chat_segments(conversation):
                ids.extend(range(len(s.text.encode("utf-8"))))
            return ids

    tokmod = types.ModuleType("fake_kimi_checkpoint")
    tokmod.build_chat_segments = module.build_chat_segments
    tokmod.is_batched_conversation = module.is_batched_conversation
    Tok.__module__ = tokmod.__name__
    sys.modules[tokmod.__name__] = tokmod

    class _BytesBackend:
        def __init__(self, segments):
            self.stream = b"".join(s.text.encode() for s in segments)

        def decode_single_token_bytes(self, token_id):
            return self.stream[token_id : token_id + 1]

    tok = Tok()
    tok.model = _BytesBackend(segments)
    return prov, tok


class TestRenderEntryPoint:
    def _default_segments(self):
        return internal_message("thinking-effort", THINKING_EFFORT_BODY) + (
            user_message("hi") + GENERATION
        )

    def test_render_returns_ids_and_ranges(self, monkeypatch):
        prov, tok = _make_tokenizer_with_module(
            monkeypatch, self._default_segments()
        )
        out = prov.render_kimi_k3_prompt_with_provenance(
            tok, [{"role": "user", "content": "hi"}],
            {"add_generation_prompt": True, "tokenize": True},
        )
        assert out is not None
        ids, ranges = out
        # ids are the per-segment concatenation (local 0..len-1 per segment).
        expected = []
        for s in self._default_segments():
            expected.extend(range(len(s.text.encode("utf-8"))))
        assert ids == expected
        assert ranges, "template ranges must be non-empty"
        # ranges are ordered, disjoint, within bounds
        last_end = 0
        for a, b in ranges:
            assert 0 <= a < b <= len(ids)
            assert a >= last_end
            last_end = b

    def test_multimodal_image_prompts_return_none(self, monkeypatch):
        prov, tok = _make_tokenizer_with_module(
            monkeypatch, self._default_segments()
        )
        out = prov.render_kimi_k3_prompt_with_provenance(
            tok, [{"role": "user", "content": "hi"}],
            {"add_generation_prompt": True, "tokenize": True, "image_prompts": ["<|media_pad|>"]},
        )
        assert out is None

    def test_truncation_kwargs_return_none(self, monkeypatch):
        prov, tok = _make_tokenizer_with_module(
            monkeypatch, self._default_segments()
        )
        out = prov.render_kimi_k3_prompt_with_provenance(
            tok, [{"role": "user", "content": "hi"}],
            {"add_generation_prompt": True, "tokenize": True, "truncation": True, "max_length": 5},
        )
        assert out is None

    def test_tokenize_false_returns_none(self, monkeypatch):
        prov, tok = _make_tokenizer_with_module(
            monkeypatch, self._default_segments()
        )
        out = prov.render_kimi_k3_prompt_with_provenance(
            tok, [{"role": "user", "content": "hi"}],
            {"add_generation_prompt": True, "tokenize": False},
        )
        assert out is None

    def test_batched_conversation_returns_none(self, monkeypatch):
        prov, tok = _make_tokenizer_with_module(
            monkeypatch, self._default_segments()
        )
        out = prov.render_kimi_k3_prompt_with_provenance(
            tok, [[{"role": "user", "content": "hi"}]],
            {"add_generation_prompt": True, "tokenize": True},
        )
        assert out is None

    def test_unknown_control_token_returns_none(self, monkeypatch):
        segments = [Seg("<|media_pad|>", True)]
        prov, tok = _make_tokenizer_with_module(monkeypatch, segments)
        out = prov.render_kimi_k3_prompt_with_provenance(
            tok, [{"role": "user", "content": "hi"}],
            {"add_generation_prompt": True, "tokenize": True},
        )
        assert out is None

    def test_non_checkpoint_tokenizer_returns_none(self, monkeypatch):
        prov = _fresh_cache(monkeypatch)

        class PlainTokenizer:
            pass

        out = prov.render_kimi_k3_prompt_with_provenance(
            PlainTokenizer(), [{"role": "user", "content": "hi"}],
            {"add_generation_prompt": True, "tokenize": True},
        )
        assert out is None


# --------------------------------------------------------------------------
# render_kimi_k31_partial_prompt (open response boundary)
# --------------------------------------------------------------------------


class _FakeCheckpointModule:
    """Checkpoint stand-in whose build_chat_segments emits real XTML.

    Unlike ``_FakeModule`` (fixed segments), this mirrors the actual
    ``encoding_k3.build_chat_segments`` contract for the message shapes
    the partial tests use, so the render path is exercised end to end
    against the genuine grammar.
    """

    def build_chat_segments(self, messages, tools=None, *, add_generation_prompt=True,
                            thinking=True, image_prompts=None, **kwargs):
        segments = []
        media = iter(image_prompts or ())
        thinking_effort = kwargs.get("thinking_effort")
        if thinking and thinking_effort in ("low", "medium", "high", "max"):
            segments += internal_message("thinking-effort", THINKING_EFFORT_BODY)
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, list):
                # Multimodal probe shape: the image part renders as a
                # special control segment, so provenance must refuse it
                # (matching the real checkpoint's media placeholder).
                for part in content:
                    if part.get("type") in ("image", "image_url"):
                        segments.append(Seg(next(media, "<|media_pad|>"), True))
                    else:
                        segments.append(Seg(part["text"]))
            else:
                segments += user_message(content)
        if add_generation_prompt:
            segments += GENERATION
        return segments

    def is_batched_conversation(self, conversation):
        return (isinstance(conversation, list) and bool(conversation)
                and isinstance(conversation[0], list))

    # Checkpoint-style segment constructors (encoding_k3's _open_tag /
    # _close_tag / _text), so the partial renderer calls the same surface
    # it uses on the real checkpoint.
    def open_tag(self, tag, pairs=()):
        return [Seg("<|open|>", True), Seg(tag)] + attrs(*pairs) + [Seg("<|sep|>", True)]

    def close_tag(self, tag):
        return [Seg("<|close|>", True), Seg(tag), Seg("<|sep|>", True)]

    def text(self, body):
        return [Seg(body)] if body else []


def _partial_tokenizer(monkeypatch):
    """Tokenizer wired to the real-grammar checkpoint stand-in.

    One token per byte keeps ids deterministic and lets every test assert
    exact positions: piece length == len(text.encode('utf-8')).
    """
    prov = _fresh_cache(monkeypatch)
    module = _FakeCheckpointModule()

    class Tok:
        def _encode_text_piece(self, text, allow_special_tokens=True):
            return [b + (256 if allow_special_tokens else 0) for b in text.encode()]

        def apply_chat_template(self, conversation, **kwargs):
            kwargs = dict(kwargs)
            assert kwargs.get("tokenize") is True
            kwargs.pop("tokenize", None)
            kwargs.setdefault("thinking_effort", "max")
            segments = module.build_chat_segments(
                conversation,
                tools=kwargs.pop("tools", None),
                add_generation_prompt=kwargs.pop("add_generation_prompt", True),
                thinking=kwargs.pop("thinking", True),
                **kwargs,
            )
            ids = []
            for s in segments:
                ids.extend(self._encode_text_piece(s.text, s.allow_special))
            return ids

    import types

    encoder = types.ModuleType("fake_kimi_partial_encoding")
    encoder._open_tag = module.open_tag
    encoder._close_tag = module.close_tag
    encoder._text = module.text

    def build(*args, **kwargs):
        return module.build_chat_segments(*args, **kwargs)

    build.__module__ = encoder.__name__
    encoder.build_chat_segments = build
    monkeypatch.setitem(sys.modules, encoder.__name__, encoder)
    tokmod = types.ModuleType("fake_kimi_partial_tokenization")
    tokmod.build_chat_segments = encoder.build_chat_segments
    tokmod.is_batched_conversation = module.is_batched_conversation
    Tok.__module__ = tokmod.__name__
    monkeypatch.setitem(sys.modules, tokmod.__name__, tokmod)
    tok = Tok()
    tok.model = type("B", (), {"decode_single_token_bytes": staticmethod(lambda i: b"x")})()
    return prov, tok


_PARTIAL_KWARGS = {"add_generation_prompt": True, "tokenize": True}


def _numeric_partial_messages():
    return [
        {"role": "user", "content": "计算3+4，请只输出：答案：7"},
        {"role": "assistant", "content": "答案：", "partial": True},
    ]


class TestPartialRender:
    @pytest.mark.parametrize("prefix,extra,thinking,history", [
        ("答案：", {}, True, True), ("BEGIN:", {}, True, True),
        (" 字<|open|>think<|sep|>\n ", {}, True, True),
        ("", {"name": "math_helper"}, True, True), (None, {}, True, True),
        ("答：", {"reasoning_content": "上轮推理"}, True, True),
        ("x", {"reasoning": "  "}, True, True),
        ("x", {"reasoning_content": "ignore"}, False, True), ("x", {}, True, False),
    ])
    def test_exact_prompt_and_accounting(self, monkeypatch, prefix, extra, thinking, history):
        prov, tok = _partial_tokenizer(monkeypatch)
        previous = [{"role": "user", "content": "hi"}] if history else []
        last = {"role": "assistant", "content": prefix, "partial": True, **extra}
        ids, ranges, uncounted = prov.render_kimi_k31_partial_prompt(
            tok, [*previous, last], dict(_PARTIAL_KWARGS, thinking=thinking)
        )
        expected = _FakeCheckpointModule().build_chat_segments(
            previous, add_generation_prompt=False, thinking=thinking, thinking_effort="max"
        )
        attrs = [("role", "assistant")]
        if "name" in extra:
            attrs.append(("name", extra["name"]))
        expected += open_tag("message", *attrs)
        prior = extra.get("reasoning_content") or extra.get("reasoning")
        if thinking and prior:
            expected += open_tag("think") + [Seg(prior)] + close_tag("think")
        expected += open_tag("response")
        if prefix:
            expected.append(Seg(prefix))
        assert ids == [i for seg in expected for i in tok._encode_text_piece(seg.text, seg.allow_special)]
        assert uncounted == 0  # no new assistant generation stub after the input
        assert ranges and all(0 <= a < b <= len(ids) - len((prefix or "").encode()) for a, b in ranges)
        assert all(b < c for (_, b), (c, _) in zip(ranges, ranges[1:]))

    def test_video_history_preserves_slot_order_and_open_response(self, monkeypatch):
        prov, tok = _partial_tokenizer(monkeypatch)
        slots = ["<|media_content|>", "<|media_pad|>", "<|media_content|>"]
        history = {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}
            for url in ("", "img", "")
        ]}
        tail = {"role": "assistant", "partial": True, "content": "First:"}
        result = prov.render_kimi_k31_partial_prompt(
            tok, [history, tail], {**_PARTIAL_KWARGS, "thinking": False, "image_prompts": slots}
        )
        expected = [Seg(slot, True) for slot in slots]
        expected += open_tag("message", ("role", "assistant")) + open_tag("response") + [Seg("First:")]
        ids = [i for seg in expected for i in tok._encode_text_piece(seg.text, seg.allow_special)]
        assert result == (ids, None, 0)

    @pytest.mark.parametrize("last", [
        {"partial": "true"}, {"partial": False}, {"partial": 1}, {},
        {"partial": True, "role": "user"}, {"partial": True, "content": [{"type": "text", "text": "x"}]},
        {"partial": True, "tool_calls": [{"id": "1"}]},
    ])
    def test_not_a_partial_text_turn(self, monkeypatch, last):
        prov, tok = _partial_tokenizer(monkeypatch)
        msg = {"role": "assistant", "content": "x", **last}
        assert prov.render_kimi_k31_partial_prompt(tok, [msg], _PARTIAL_KWARGS) is None

    @pytest.mark.parametrize("options", [
        {"image_prompts": ["<|media_pad|>"]}, {"truncation": True}, {"tokenize": False},
    ])
    def test_unsupported_shape(self, monkeypatch, options):
        prov, tok = _partial_tokenizer(monkeypatch)
        msgs = _numeric_partial_messages()
        assert prov.render_kimi_k31_partial_prompt(tok, msgs, {**_PARTIAL_KWARGS, **options}) is None

    def test_unsupported_checkpoint_or_conversation(self, monkeypatch):
        prov, tok = _partial_tokenizer(monkeypatch)
        msgs = _numeric_partial_messages()
        for tokenizer, messages in [(object(), msgs), (tok, []), (tok, [msgs])]:
            assert prov.render_kimi_k31_partial_prompt(tokenizer, messages, _PARTIAL_KWARGS) is None

    def test_unknown_attribution_preserves_worker_ids(self, monkeypatch):
        prov, tok = _partial_tokenizer(monkeypatch)
        args = tok, _numeric_partial_messages(), _PARTIAL_KWARGS
        ids, _, uncounted = prov.render_kimi_k31_partial_prompt(*args)

        def unavailable(*args):
            raise prov.ProvenanceUnavailable("unknown template segments")

        monkeypatch.setattr(prov, "classify_kimi_k3_segments", unavailable)
        assert prov.render_kimi_k31_partial_prompt(*args) == (ids, None, uncounted)

    def test_earlier_partial_is_plain_history(self, monkeypatch):
        prov, tok = _partial_tokenizer(monkeypatch)
        msgs = _numeric_partial_messages() + [{"role": "user", "content": "go"}]
        assert prov.render_kimi_k31_partial_prompt(tok, msgs, _PARTIAL_KWARGS) is None
        ids, _ = prov.render_kimi_k3_prompt_with_provenance(tok, msgs, _PARTIAL_KWARGS)
        assert ids == tok.apply_chat_template(msgs, **_PARTIAL_KWARGS)
