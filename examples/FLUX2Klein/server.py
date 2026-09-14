# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve the optimized FLUX.2 Klein pipeline with a serial HTTP server."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO

from model import CHECKPOINT_PATH, generate, get_pipeline

import aitune.torch as ait


def main():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Run tune.py first to create {CHECKPOINT_PATH}")
    pipeline = ait.load(get_pipeline(), CHECKPOINT_PATH)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            if self.path != "/generate":
                self.send_error(404)
                return

            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = request["prompt"]
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("A non-empty prompt is required")
            except (KeyError, TypeError, ValueError):
                self.send_error(400, "Expected a JSON object with a non-empty prompt")
                return

            image = pipeline.image_processor.numpy_to_pil(generate(pipeline, prompt))[0]
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            data = buffer.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    # HTTPServer handles requests on this thread, keeping all pipeline calls serial.
    with HTTPServer(("127.0.0.1", 8000), Handler) as server:
        print("Serving POST http://127.0.0.1:8000/generate")
        server.serve_forever()


if __name__ == "__main__":
    main()
