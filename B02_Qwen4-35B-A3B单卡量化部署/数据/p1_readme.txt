2:library_name: transformers
4:pipeline_tag: image-text-to-text
10:> This repository contains model weights and configuration files for the post-trained model in the Hugging Face Transformers format. 
12:> These artifacts are compatible with Hugging Face Transformers, vLLM, SGLang, TokenSpeed, etc.
22:Since the release of Qwen3.8-Flash-Next, the community has embraced the Qwen4 architecture with remarkable creativity. Built for efficient inference, the Qwen4 architecture has already found its way into a wide range of new use cases through community-driven work, especially in local, self-hosted deployment.
92:> For production workloads or high-throughput scenarios, dedicated serving engines such as SGLang, vLLM, and TokenSpeed are strongly recommended.
94:Qwen4-35B-A3B can be deployed with popular inference frameworks for production-level serving, e.g.:
96:- [SGLang](https://www.sglang.io/): [Qwen4-35B-A3B Cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)
97:- [vLLM](https://vllm.ai/): [Qwen4-35B-A3B Recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
100:For local deployment, model repositories in compatible formats can be found in the model tree on the right.
145:Before starting, make sure it is installed and the API key and the API base URL is configured, e.g.:
147:pip install -U openai
274:    Alternatively, override the default values via engine startup parameters. For implementation details, refer to: [vLLM](https://github.com/vllm-project/vllm/pull/34330) / [SGLang](https://github.com/sgl-project/sglang/pull/18467).
276:4. **Video Frame Sampling**: When vLLM is launched with `--media-io-kwargs '{"video": {"num_frames": -1}}'`, video frame sampling can be configured via `extra_body` (e.g., by setting `fps`). This feature is currently supported only in vLLM. By default, `fps=2` and `do_sample_frames=True`.
===AUTO_MAP===
processor_config.json:3:    "auto_map": {
tokenizer_config.json:310:  "auto_map": {
===PY FILES===
-rw-r--r-- 1 root root  32K Dec 20 13:40 encoding_qwen4.py
-rw-r--r-- 1 root root  31K Dec 20 14:09 processing_qwen4.py
-rw-r--r-- 1 root root 7.6K Dec 20 14:09 qwen4_detector.py
-rw-r--r-- 1 root root  15K Dec 20 14:09 tokenization_qwen4.py
"""Qwen4 chat protocol encoder.

Input  : OpenAI-compatible messages (+ optional ``tools``).
Output : an ordered list of ``EncodeSegment`` -- each a chunk of text tagged
         with ``allow_special``. Concatenating the segment
         texts yields the string; tokenizing each segment
         with its own ``allow_special`` flag yields the training token ids with
         exact control-token control.

Why segments instead of a flat string + ``allowed_special="all"``?
    Only protocol delimiters use ``allow_special=True``; data cannot inject
    control tokens.

The module has no hard dependency on the tokenizer: segment construction is
pure Python. Tokenization is done lazily through any object exposing
``tokenize_segment(text, allow_special=bool)`` (see
``tokenization_qwen4.Qwen4Tokenizer``).
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol, TypeAlias, runtime_checkable

# PUBLIC API (stable).
#
