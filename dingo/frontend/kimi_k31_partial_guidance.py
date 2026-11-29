# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Derive a suffix constraint: workers only advance grammars on generated tokens."""

import json


def _regular_schema(schema):
    # Only use the regular JSON-schema compiler where all validation keywords
    # are understood. In particular, never drop a $ref, pattern, or bounds.
    if not isinstance(schema, dict) or schema.keys() - {
        "type", "enum", "const", "properties", "required", "additionalProperties",
        "title", "description",
    }:
        return False
    kind = schema.get("type")
    if kind == "object":
        props = schema.get("properties")
        required = schema.get("required", [])
        return (
            isinstance(props, dict)
            and schema.get("additionalProperties") is False
            and isinstance(required, list)
            and all(isinstance(key, str) for key in required)
            and set(required) == set(props)
            and all(_regular_schema(s) for s in props.values())
            and "enum" not in schema and "const" not in schema
        )
    # outlines renders enum/const literals directly. Do not let that loosen a
    # declared type if a caller combines it with heterogeneous enum values.
    types = {"string": (str,), "integer": (int,), "number": (int, float),
             "boolean": (bool,), "null": (type(None),)}
    values = schema.get("enum", [schema["const"]] if "const" in schema else [])
    return (
        isinstance(kind, str) and kind in types
        and not (schema.keys() & {"properties", "required", "additionalProperties"})
        and isinstance(values, list)
        and all(type(value) in types[kind] for value in values)
        and not ("enum" in schema and "const" in schema)
    )


def _class_atom(chars, alphabet, other):
    # Hex escapes keep punctuation, grammar metacharacters and non-BMP Unicode
    # out of the grammar syntax. Negate the complement for the catch-all class.
    negative = other in chars
    if negative:
        chars = set(alphabet) - set(chars)
    if not chars:
        return r"[\u0000-\U0010ffff]"
    escaped = "".join(
        (r"\u%04x" if n <= 0xffff else r"\U%08x") % n
        for n in sorted(map(ord, chars))
    )
    return "[" + ("^" if negative else "") + escaped + "]"


def partial_guidance(guidance, prefix):
    """Emit right-linear EBNF starting at the state reached by the client prefix."""
    if not guidance or not prefix:
        return guidance
    if "choice" in guidance:
        suffixes = [s[len(prefix):] for s in guidance["choice"] if s.startswith(prefix)]
        if not suffixes:
            raise ValueError("partial prefix does not match any guided choice")
        return {
            "grammar": "root ::= " + " | ".join(
                json.dumps(s, ensure_ascii=False) for s in suffixes
            )
        }
    if not _regular_schema(guidance.get("json")):
        raise ValueError("nonempty partial prefix requires a simple closed JSON schema or a choice constraint")
    # Both libraries are provided by the SGLang outlines backend. Do not load
    # them for ordinary Chat, unconstrained partial, or an empty prefix.
    try:
        import interegular
        from interegular.fsm import anything_else
        from outlines_core.fsm.json_schema import build_regex_from_schema
    except ImportError as exc:
        raise ValueError("partial JSON schema requires the SGLang outlines backend libraries") from exc
    try:
        pattern = build_regex_from_schema(json.dumps(guidance["json"]), r"[ \t\n\r]*")
        machine = interegular.parse_pattern(pattern).to_fsm()
    except (ValueError, interegular.InvalidSyntax, interegular.Unsupported) as exc:
        raise ValueError("partial JSON schema cannot be compiled to a suffix constraint") from exc
    state = machine.initial
    for char in prefix:
        state = machine.map[state].get(machine.alphabet[char])
        if state is None:
            raise ValueError("partial prefix cannot begin a value matching the JSON schema")
    # Each DFA state is a grammar rule; following one transition consumes one
    # character. Visiting only reachable states keeps a long prefix inexpensive.
    atoms = {k: _class_atom(cs, machine.alphabet, anything_else)
             for k, cs in machine.alphabet.by_transition.items()}
    lines = [f"root ::= s{state}"]
    pending, seen = [state], {state}
    while pending:
        state = pending.pop()
        alternatives = ['""'] if state in machine.finals else []
        for label, target in machine.map[state].items():
            alternatives.append(f"{atoms[label]} s{target}")
            if target not in seen:
                seen.add(target)
                pending.append(target)
        lines.append(f"s{state} ::= " + " | ".join(alternatives))
    return {"grammar": "\n".join(lines)}
