# SPDX-License-Identifier: Apache-2.0
"""Backend-independent cache salt contract tests."""

import copy

import pytest

from dingo.frontend.cache_salt import (
    project_cache_logical_options,
    project_cache_salt,
    request_cache_logical_options,
    resolve_cache_salt,
)

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.mark.parametrize(
    "request_data, expected",
    [
        ({}, None),
        ({"nvext": None}, None),
        ({"nvext": {"cache_salt": "tenant-a"}}, "tenant-a"),
        ({"cache_salt": "legacy"}, "legacy"),
        ({"nvext": {"cache_salt": "canonical"}, "cache_salt": "legacy"}, "canonical"),
        ({"nvext": {"cache_salt": ""}, "cache_salt": "legacy"}, "legacy"),
        ({"nvext": {"cache_salt": None}, "cache_salt": "legacy"}, "legacy"),
        ({"nvext": {"cache_salt": " "}, "cache_salt": "legacy"}, " "),
        ({"cache_salt": ""}, None),
        ({"cache_salt": 123}, None),
        ({"cache_salt": False}, None),
        ({"cache_salt": []}, None),
    ],
)
def test_resolve_cache_salt(request_data, expected):
    assert resolve_cache_salt(request_data) == expected


@pytest.mark.parametrize("salt", [123, False, [], {}])
def test_invalid_canonical_salt_is_rejected(salt):
    with pytest.raises(ValueError, match="nvext.cache_salt"):
        resolve_cache_salt({"nvext": {"cache_salt": salt}, "cache_salt": "legacy"})


def test_projection_preserves_metadata_and_does_not_mutate_shared_input():
    original = {
        "routing": {"dp_rank": 0, "cache_salt": "old"},
        "extra_args": {"mm_hashes": [123], "nvext": {"metadata_upload": {"x": 1}}},
    }
    snapshot = copy.deepcopy(original)
    preproc = dict(original)
    project_cache_salt(preproc, "resolved")
    assert preproc["routing"] == {"dp_rank": 0, "cache_salt": "resolved"}
    assert preproc["extra_args"] == {
        "mm_hashes": [123],
        "nvext": {"metadata_upload": {"x": 1}, "cache_salt": "resolved"},
    }
    assert original == snapshot


def test_absent_salt_keeps_payload_unchanged():
    preproc = {"routing": None}
    project_cache_salt(preproc, None)
    assert preproc == {"routing": None}


VALID_POLICY = {
    "scope": "ba7816bf8f01cfea",
    "operation_id": "req-example-01",
    "logical": "shadow",
}


@pytest.mark.parametrize(
    "policy, expected",
    [
        (None, None),
        ({}, None),
        ("not-a-mapping", None),
        # scope must be exactly 16 lowercase hex chars.
        ({"scope": "ba7816bf8f01cfe", "operation_id": "op-1", "logical": "on"}, None),
        ({"scope": "ba7816bf8f01cfeaa", "operation_id": "op-1", "logical": "on"}, None),
        ({"scope": "BA7816BF8F01CFEA", "operation_id": "op-1", "logical": "on"}, None),
        ({"scope": "zz7816bf8f01cfea", "operation_id": "op-1", "logical": "on"}, None),
        ({"scope": 1234567890123456, "operation_id": "op-1", "logical": "on"}, None),
        # operation_id must be a non-empty bounded string.
        ({"scope": "ba7816bf8f01cfea", "operation_id": "", "logical": "on"}, None),
        ({"scope": "ba7816bf8f01cfea", "operation_id": None, "logical": "on"}, None),
        (
            {"scope": "ba7816bf8f01cfea", "operation_id": "x" * 129, "logical": "on"},
            None,
        ),
        # logical must be one of the three modes; bools are not strings.
        ({"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": "enforce"}, None),
        ({"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": True}, None),
        ({"scope": "ba7816bf8f01cfea", "operation_id": "op-1"}, None),
        # Unknown extensions are dropped, not authorization failures.
        (
            {
                "scope": "ba7816bf8f01cfea",
                "operation_id": "op-1",
                "logical": "off",
                "extra": "ignored",
            },
            {"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": "off"},
        ),
        # All three modes are valid; off still passes through as a policy.
        (
            {"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": "off"},
            {"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": "off"},
        ),
        (
            {"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": "shadow"},
            {"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": "shadow"},
        ),
        (
            {"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": "on"},
            {"scope": "ba7816bf8f01cfea", "operation_id": "op-1", "logical": "on"},
        ),
    ],
)
def test_request_cache_logical_options_validates_trusted_shape(policy, expected):
    assert request_cache_logical_options({"cache_logical_options": policy}) == expected


def test_request_cache_logical_options_absent_field_yields_none():
    assert request_cache_logical_options({}) is None


def test_projection_copies_validated_policy_onto_worker_payload():
    preproc = {"model": "m"}
    project_cache_logical_options(preproc, {"cache_logical_options": VALID_POLICY})
    assert preproc["cache_logical_options"] == {
        "scope": "ba7816bf8f01cfea",
        "operation_id": "req-example-01",
        "logical": "shadow",
    }


def test_projection_without_policy_leaves_payload_untouched():
    preproc = {"model": "m"}
    # Absent field and malformed values both leave the payload unchanged:
    # the worker forwards nothing and the engine stays on the physical path.
    project_cache_logical_options(preproc, {})
    assert preproc == {"model": "m"}
    project_cache_logical_options(
        preproc,
        {"cache_logical_options": {"scope": "short", "operation_id": "", "logical": "?"}},
    )
    assert preproc == {"model": "m"}


def test_projection_does_not_mutate_the_request():
    request = {"cache_logical_options": dict(VALID_POLICY)}
    snapshot = copy.deepcopy(request)
    preproc = {}
    project_cache_logical_options(preproc, request)
    assert request == snapshot
