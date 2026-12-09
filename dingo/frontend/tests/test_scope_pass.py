# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA Corporation & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Targeted tests for the --scope-pass / DYN_SCOPE_PASS startup contract.

Consumer-driven checks: flag + --scope_pass alias + env precedence, fail-closed
validation (printable non-whitespace ASCII 0x21..0x7e, no comma, no empty/
whitespace), parsed-config repr/dump redaction, and the os.environ-only
delivery to the native HTTP gate. All values are synthetic.
"""

import argparse
import json
import logging
import os
import sys

import pytest

from dingo.common.config_dump.config_dumper import get_config_dump
from dingo.common.config_dump.environment import get_environment_vars
from dingo.frontend.frontend_args import (
    FrontendArgGroup,
    FrontendConfig,
    validate_scope_pass,
)
from dingo.frontend.main import SCOPE_PASS_ENV, _export_scope_pass_env

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

SECRET = "synthetic-ScopePass-7f3k9xQ1"


@pytest.fixture(autouse=True)
def clear_scope_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SCOPE_PASS_ENV, raising=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    return parser


def parse_frontend_config(args: list[str]) -> FrontendConfig:
    config = FrontendConfig.from_cli_args(build_parser().parse_args(args))
    config.validate()
    return config


def test_cli_flag_and_underscore_alias_accepted() -> None:
    assert parse_frontend_config(["--scope-pass", SECRET]).scope_pass == SECRET
    assert parse_frontend_config(["--scope_pass", SECRET]).scope_pass == SECRET


def test_env_delivery_and_cli_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SCOPE_PASS_ENV, SECRET)
    assert parse_frontend_config([]).scope_pass == SECRET
    assert (
        parse_frontend_config(["--scope-pass", "other-synthetic-1"]).scope_pass
        == "other-synthetic-1"
    )


def test_unset_leaves_scope_pass_none() -> None:
    assert parse_frontend_config([]).scope_pass is None


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "\t", "a b", "tab\there", "new\nline", "comm,as", ",", "\xa0", "中", "\x01", "\x7f"],
)
def test_malformed_value_fails_closed_without_echo(bad: str, capsys) -> None:
    # The CLI path: argparse converts the type error to usage text on stderr
    # plus SystemExit(2). The value itself must never be echoed.
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--scope-pass", bad])
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "--scope-pass" in stderr
    if bad and bad.strip() and len(bad) > 1:
        assert bad not in stderr


def test_validator_accepts_full_printable_ascii_range() -> None:
    value = "".join(chr(c) for c in range(0x21, 0x7F) if chr(c) != ",")
    assert validate_scope_pass(value) == value
    assert validate_scope_pass("x") == "x"  # no artificial strength limit
    assert validate_scope_pass("a" * 1_024) == "a" * 1_024


def test_validator_rejects_overlong_and_validates_env_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        validate_scope_pass("a" * 1_025)
    # An invalid DYN_SCOPE_PASS fails during argument construction, before
    # any server starts, and the message never contains the value.
    monkeypatch.setenv(SCOPE_PASS_ENV, "bad value")
    with pytest.raises(argparse.ArgumentTypeError) as excinfo:
        build_parser()
    assert "bad value" not in str(excinfo.value)


@pytest.mark.parametrize("flag", ["--scope-pass", "--scope_pass", "--scope-p"])
@pytest.mark.parametrize("joined", [False, True])
def test_startup_dump_redacts_real_argv(monkeypatch, flag, joined):
    args = [f"{flag}={SECRET}"] if joined else [flag, SECRET]
    monkeypatch.setattr(sys, "argv", ["router", *args, "--http-port", "8080"])
    config = parse_frontend_config(args)
    snapshot = get_config_dump(config)
    assert SECRET not in snapshot
    assert json.loads(snapshot)["runtime_info"]["command_line_args"][-2:] == ["--http-port", "8080"]
    assert sys.argv[1:] == [*args, "--http-port", "8080"]


def test_repr_and_config_dump_never_leak_secret() -> None:
    config = parse_frontend_config(["--scope-pass", SECRET])
    assert SECRET not in repr(config)
    dump = get_config_dump(config)
    assert SECRET not in dump
    assert "scope_pass" not in json.loads(dump)["config"]


def test_help_mentions_env_delivery() -> None:
    help_text = build_parser().format_help()
    assert "--scope-pass" in help_text
    assert SCOPE_PASS_ENV in help_text


def test_export_scope_pass_env_delivers_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = parse_frontend_config(["--scope-pass", SECRET])
    _export_scope_pass_env(config)
    assert os.environ[SCOPE_PASS_ENV] == SECRET

    monkeypatch.delenv(SCOPE_PASS_ENV, raising=False)
    _export_scope_pass_env(parse_frontend_config([]))
    assert SCOPE_PASS_ENV not in os.environ


def test_environment_dump_redacts_dyn_scope_pass_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SCOPE_PASS_ENV, SECRET)
    monkeypatch.setenv("DYN_HTTP_PASSTHROUGH", "value")  # not a secret
    env_vars = get_environment_vars()
    assert env_vars[SCOPE_PASS_ENV] == "<REDACTED>"
    assert env_vars["DYN_HTTP_PASSTHROUGH"] == "value"


def test_full_startup_dump_contains_no_secret(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    monkeypatch.setenv(SCOPE_PASS_ENV, SECRET)
    config = parse_frontend_config([])
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("dingo.frontend").debug(f"CONFIG_DUMP: {get_config_dump(config)}")
    for record in caplog.records:
        assert SECRET not in record.getMessage()
