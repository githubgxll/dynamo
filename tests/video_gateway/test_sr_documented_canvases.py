# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the published SR canvas tables against the Gateway presets."""
from pathlib import Path


from dingo.video_gateway.adapters.h3_output_policy import H3_SR_V3_PRESETS

ROOT = Path(__file__).resolve().parents[2]


def test_documented_v3_canvases_and_delivery_rules_match_gateway_plan():
    """Keep the public matrix aligned with Gateway planning."""
    doc=(ROOT/'docs/video-gateway/super-resolution.md').read_text()
    section=doc.split('## 1080P 白名单',1)[1].split('## 裁剪和缩放规则',1)[0]
    actual={}
    tier_window=33
    for line in section.splitlines():
        if line.startswith('## 2K 白名单'):
            tier_window=65
        if not line.startswith('| '):
            continue
        columns=[c.strip() for c in line.strip('|').split('|')]
        if len(columns)!=6 or not columns[1][0].isdigit():
            continue
        output=tuple(map(int,columns[1].split('x')))
        assert output not in actual
        actual[output]=(tuple(map(int,columns[2].split('x'))),tuple(map(int,columns[3].split('x'))),tuple(map(int,columns[4].split(','))),columns[5],tier_window)
    expected=H3_SR_V3_PRESETS
    assert set(actual)==set(expected)
    for output,row in expected.items():
        base,internal,_,_,window=actual[output]
        assert base==tuple(row[:2]) and internal==tuple(row[2:4]) and window==row[4]
    api=(ROOT/'docs/video-gateway/video-gateway-api.md').read_text()
    assert '(super-resolution.md)' in api
    assert 'path: video-gateway/super-resolution.md' in (ROOT/'docs/index.yml').read_text()
