# SPDX-License-Identifier: Apache-2.0
"""Protect Kimi XTML argument boundaries in forced tool calls."""

import json


_MARKERS = ("<|open|>", "<|close|>", "<|sep|>")
_ARGUMENT_OPEN = '<|open|>argument key="'


def _require_arguments(call, parameters):
    # Native non-strict calls end in star(dynamic_argument). Strict calls
    # have a different body and already enforce their parameter schemas.
    elements = call.get("content", {}).get("elements", [])
    if not elements or elements[-1].get("type") != "star":
        return
    argument = elements[-1]["content"]
    if argument.get("begin") != _ARGUMENT_OPEN:
        return
    variants = argument["content"].get("elements", [])
    # Each native variant consumes the key, the type declaration, then the value.
    # Reuse those formats (including the worker version's JSON representation).
    typed_values = {}
    for variant in variants:
        parts = variant.get("elements", [])
        if len(parts) != 3 or parts[1].get("type") != "const_string":
            return
        suffix = parts[1]["value"]
        value = parts[2]
        if value.get("type") == "any_text":
            value["excludes"] = list(
                dict.fromkeys([*(value.get("excludes") or []), *_MARKERS])
            )
        typed_values[suffix] = value

    required_tags = []
    for key in parameters.get("required", []):
        schema = parameters.get("properties", {}).get(key)
        kind = schema.get("type") if isinstance(schema, dict) else None
        suffix = f'" type="{kind}"<|sep|>'
        if suffix in typed_values:
            escaped = key.replace("&", "&amp;").replace('"', "&quot;")
            required_tags.append({
                **argument,
                "begin": _ARGUMENT_OPEN + escaped + suffix,
                "content": typed_values[suffix],
            })
    # Keep the native star for optional, extra, and union-typed arguments.
    elements[-1:-1] = required_tags


def harden_forced_tool_tag(tag, tools):
    """Change only generated function tags, never a user-provided JSON schema."""
    by_call = {
        f'<|open|>call tool="{tool.function.name}" index="': tool.function.parameters or {}
        for tool in tools
        if not tool.function.strict
    }

    def visit(node):
        if not isinstance(node, dict):
            return
        begin = node.get("begin")
        schema = by_call.get(begin) if isinstance(begin, str) else None
        if isinstance(schema, dict):
            _require_arguments(node, schema)
            return
        for key in ("format", "content"):
            visit(node.get(key))
        for key in ("elements", "tags"):
            for child in node.get(key, []):
                visit(child)

    visit(tag)


def check_argument_fragment(previous_tail, fragment):
    # Parser deltas can split a marker across tokens. Retain only enough
    # lookbehind to detect it and abort before consuming the generation budget.
    tail = previous_tail + fragment
    if any(marker in tail for marker in _MARKERS):
        raise ValueError("Kimi generated a control marker inside tool arguments")
    return tail[-(len("<|close|>") - 1):]


def validate_tool_arguments(arguments, parameters):
    check_argument_fragment("", arguments)
    value = json.loads(arguments)
    if not isinstance(value, dict):
        raise ValueError("Kimi generated non-object tool arguments")
    if isinstance(parameters, dict) and any(
        key not in value for key in parameters.get("required", [])
    ):
        raise ValueError("Kimi generated a tool call missing a required argument")
