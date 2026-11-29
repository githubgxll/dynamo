# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import pytest

from dingo.frontend.kimi_k31_partial_guidance import partial_guidance


@pytest.fixture(scope="module")
def compile_suffix():
    import xgrammar as xgr

    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo([bytes([i]) for i in range(128)] + [b"<eos>"], stop_token_ids=[128]))

    def compile_(guidance, prefix):
        compiled = compiler.compile_grammar(xgr.Grammar.from_ebnf(partial_guidance(guidance, prefix)["grammar"]))

        def accepts(suffix):
            matcher = xgr.GrammarMatcher(compiled)
            return matcher.accept_string(suffix) and matcher.accept_token(128)

        return accepts

    return compile_


SCHEMA = {"json": {"type": "object", "properties": {"level": {"type": "string", "enum": ["low", "high"]}}, "required": ["level"], "additionalProperties": False}}


def test_schema_suffix_enforces_original_enum(compile_suffix):
    accepts = compile_suffix(SCHEMA, '{"level":')
    assert accepts('"low"}') and accepts(' \n"high" }')
    assert not accepts('"medium"}') and not accepts('{"level":"low"}')
    assert not accepts('"high"')


def test_prefix_inside_json_string(compile_suffix):
    accepts = compile_suffix(SCHEMA, '{"level":"h')
    assert accepts('igh"}') and not accepts('low"}')
    with pytest.raises(ValueError, match="partial prefix"):
        partial_guidance(SCHEMA, '{"level":"m')


def test_constraints_are_not_silently_dropped():
    arbitrary = {"json": {"type": "integer", "minimum": 100}}
    assert partial_guidance(arbitrary, "") is arbitrary
    with pytest.raises(ValueError, match="schema"):
        partial_guidance(arbitrary, "1")
