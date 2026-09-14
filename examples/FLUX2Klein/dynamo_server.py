# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve the tuned FLUX.2 Klein checkpoint through NVIDIA Dynamo."""

from io import BytesIO

from model import CHECKPOINT_PATH, generate, get_pipeline

import aitune.dynamo as dyn
import aitune.torch as ait

pipeline = None


def setup():
    global pipeline
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Run tune.py first to create {CHECKPOINT_PATH}")
    pipeline = ait.load(get_pipeline(), CHECKPOINT_PATH)


def generate_image(prompt):
    image = pipeline.image_processor.numpy_to_pil(generate(pipeline, prompt))[0]
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    config = dyn.DynamoWorkerConfig(
        type="image",
        model_path="black-forest-labs/FLUX.2-klein-4B",
        mapping=lambda request: {"prompt": request.prompt},
    )
    dyn.dynamo_worker(generate_image, config, setup=setup)


if __name__ == "__main__":
    main()
