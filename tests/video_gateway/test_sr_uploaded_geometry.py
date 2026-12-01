# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Common admission and exact-aspect pixel cropping for uploaded SR sources."""

import pytest

from dingo.common.video_sr_only import source_crop_box
from dingo.video_gateway.adapters.h3_resolution import BASE_CANVASES, RESOLUTION_CANVASES
from dingo.video_gateway.adapters.h3_output_policy import plan_h3_output
from dingo.common.video_super_resolution import H3_SR_PROFILE_V3

@pytest.mark.parametrize('ratio', list(BASE_CANVASES))
@pytest.mark.parametrize('tier', ['1080P', '2K'])
def test_all_normal_768p_outputs_are_admitted_with_exact_model_aspect(ratio, tier):
    sw, sh = BASE_CANVASES[ratio]; dw, dh = RESOLUTION_CANVASES[tier][ratio]
    plan = plan_h3_output(dw, dh, sr_profile=H3_SR_PROFILE_V3)
    crop = source_crop_box(sw, sh, dw, dh, plan.sr_width, plan.sr_height)
    x, y, w, h = crop
    assert all(v % 2 == 0 for v in crop)
    assert x + w <= sw and y + h <= sh
    assert w * plan.sr_height == h * plan.sr_width


def test_failed_21_9_case_crops_without_resizing_source_pixels():
    assert source_crop_box(1536, 672, 2208, 936, 2256, 960) == (16, 16, 1504, 640)


@pytest.mark.parametrize('size', [(256, 256), (1048, 1048), (1000, 1000)])
def test_bounded_noncanonical_square_sources_are_supported(size):
    crop = source_crop_box(*size, 1080, 1080, 1088, 1088)
    assert crop == (0, 0, *size)


@pytest.mark.parametrize('source, output, internal', [
    ((1536,672), (1920,1080), (2016,1152)),
    ((254,256), (1080,1080), (1088,1088)),
    ((1080,1080), (1080,1080), (1088,1088)),
    ((768,768), (1080,1080), (1920,1080)),
])
def test_uploaded_mode_does_not_widen_source_bounds_or_internal_canvases(source, output, internal):
    with pytest.raises(ValueError):source_crop_box(*source, *output, *internal)


@pytest.mark.parametrize('output', [(1800,1080),(2400,1440)])
def test_internal_legacy_pipeline_canvases_remain_supported(output):
    plan = plan_h3_output(*output, sr_profile=H3_SR_PROFILE_V3)
    assert source_crop_box(1280,768,*output,plan.sr_width,plan.sr_height)==(0,0,1280,768)
