"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

The layout of the gather tables that map every comma 4 output byte to a 3X source byte, built on the GPU by tinygrad's
examples/openpilot/compile_reproject_tables.py. Each output byte has one int32 `pw`: the 3X wide byte it reads, its
narrow/wide blend weight and whether it is valid. Byte b of the wide output is wide[pw[b]] (the fill value where invalid) and
ignores the weight; of the narrow composite, alpha * narrow[pn[b]] + (1 - alpha) * gain * wide[pw[b]]. The stage is
memory-bound, so the three share one int32."""

IDX_BITS, ALPHA_SHIFT, INVALID_BIT = 0x3fffff, 22, 1 << 30  # wide index | alpha << 22 | invalid
