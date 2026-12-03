#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu

# Accept frontend flags and the full executable command supported by the old
# framework image (for example args: [python3, -m, dingo.frontend, ...]).
if [ "$#" -eq 0 ]; then
    exec python3 -m dingo.frontend --dyn-chat-processor sglang
fi
case "$1" in
    -*) exec python3 -m dingo.frontend "$@" ;;
    *) exec "$@" ;;
esac
