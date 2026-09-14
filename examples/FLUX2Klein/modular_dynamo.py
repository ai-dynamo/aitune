# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve FLUX.2 Klein ModularPipeline stages as separate Dynamo workers."""

import asyncio
import sys
from io import BytesIO

import torch
from dynamo.common.protocols.image_protocol import NvCreateImageRequest
from dynamo.llm import ModelInput, ModelType, register_model
from model import MODEL_NAME
from modular_model import get_decoder, get_denoiser, get_encoder

import aitune.dynamo as dyn
from aitune.dynamo.protocol import get_register_model_kwargs, pack_response


def _serialize(value):
    buffer = BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def _deserialize(value):
    return torch.load(BytesIO(value), map_location="cuda:0", weights_only=True)


async def _generate(client, request):
    stream = await client.generate(request)
    async for response in stream:
        return response.data()
    raise RuntimeError("Dynamo stage returned no response")


class EncoderWorker(dyn.DynamoWorker):
    component = "encoder"

    def setup(self):
        self.pipeline = get_encoder()

    async def on_ready(self, runtime, endpoint):
        self.denoiser = await runtime.endpoint("aitune.denoiser.generate").client()
        self.decoder = await runtime.endpoint("aitune.decoder.generate").client()
        await asyncio.gather(self.denoiser.wait_for_instances(), self.decoder.wait_for_instances())
        await register_model(
            ModelInput.Text,
            ModelType.Images,
            endpoint,
            MODEL_NAME,
            model_name=MODEL_NAME,
            **get_register_model_kwargs(),
        )

    async def serve(self, request):
        request = NvCreateImageRequest(**request)
        width, height = (int(value) for value in (request.size or "1024x1024").split("x"))
        loop = asyncio.get_running_loop()
        state = await loop.run_in_executor(
            None,
            lambda: self.pipeline(prompt=request.prompt, max_sequence_length=512),
        )
        denoiser_response = await _generate(
            self.denoiser,
            {
                "inputs": _serialize(state.get_by_kwargs("denoiser_input_fields")),
                "height": height,
                "width": width,
            },
        )
        decoder_response = await _generate(self.decoder, denoiser_response)
        yield pack_response(decoder_response["image"], "image", MODEL_NAME)


class DenoiserWorker(dyn.DynamoWorker):
    component = "denoiser"

    def setup(self):
        self.pipeline = get_denoiser()

    async def serve(self, request):
        inputs = _deserialize(request["inputs"])
        loop = asyncio.get_running_loop()
        state = await loop.run_in_executor(
            None,
            lambda: self.pipeline(
                **inputs,
                height=request["height"],
                width=request["width"],
                num_inference_steps=4,
                generator=torch.Generator("cpu").manual_seed(0),
            ),
        )
        yield {"latents": _serialize(state.latents.cpu())}


class DecoderWorker(dyn.DynamoWorker):
    component = "decoder"

    def setup(self):
        self.pipeline = get_decoder()

    async def serve(self, request):
        latents = _deserialize(request["latents"])
        loop = asyncio.get_running_loop()
        state = await loop.run_in_executor(None, lambda: self.pipeline(latents=latents, output_type="pil"))
        buffer = BytesIO()
        state.images[0].save(buffer, format="PNG")
        yield {"image": buffer.getvalue()}


def main():
    workers = {"encoder": EncoderWorker, "denoiser": DenoiserWorker, "decoder": DecoderWorker}
    if len(sys.argv) != 2 or sys.argv[1] not in workers:
        raise SystemExit("Usage: modular_dynamo.py encoder|denoiser|decoder")
    workers[sys.argv[1]]().run()


if __name__ == "__main__":
    main()
