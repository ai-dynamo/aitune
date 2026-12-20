---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Execution Graphs"
---

## Overview

During the tuning process, AITune analyzes module inputs to detect unique **execution graphs**—distinct computational paths through your model based on input characteristics. Understanding execution graphs is crucial because:

- **Separate Optimization**: Each graph is tuned independently with its own optimized backend
- **Dynamic Shape Support**: Graphs capture relationships between batch sizes, dynamic dimensions, and static shapes
- **Input Routing**: At inference time, inputs are automatically routed to the correct optimized graph

## What Defines an Execution Graph?

AITune creates a new execution graph when it encounters inputs that differ in these ways:

- **Tensor Rank**: Tensors with different numbers of dimensions

   ```python
   module(torch.randn(1, 10))       # Graph 0: rank-2 tensor
   module(torch.randn(1, 10, 5))    # Graph 1: rank-3 tensor (different graph!)
   ```

- **Argument Structure**: Different supplied parameters or nested input structures

   ```python
   # Given forward(x, mask=False):
   module(x, True)                 # Graph 0
   module(x=x, mask=True)          # Graph 0: equivalent call
   module(x)                       # Graph 1: mask is not supplied
   ```

   Passing the same forward parameters positionally, by keyword, or with a mixture of both produces the same graph.

- **Non-Tensor Arguments** (in strict mode): Different primitive values or configurations

   ```python
   module(x, mode="train")    # Graph 0
   module(x, mode="eval")     # Graph 1 (if strict_mode=True)
   ```

**Important**: Tensors with the same rank but different shapes belong to the **same graph**. AITune handles shape variations through dynamic shape tracking (batch axes and dynamic dimensions).

## Why export uses flat tensors

AITune's shared Torch Export and ONNX preparation uses an explicit ordered tensor interface.
The original module can still accept and return nested Python structures:

```python
def forward(x, state):
    return {"result": x + state["bias"]}
```

For this call, recorded paths identify `x`, `state["bias"]`, and the output `result`.
The export adapter accepts `(x, bias)`, reconstructs the original call, and returns `(result,)`.
Input tensors and shape constraints follow the same recorded order. Non-tensor arguments
come from the sample used to prepare the adapter. When rebuilding a structured input, the
adapter can reuse a scalar such as `numpy.float64` as a constant. A scalar subclass with an
instance dictionary or nonempty slots can carry mutable state across calls. Keep that state
in a separate container or dataclass field.

Graph matching and replay have different requirements. Matching uses parameter names so
equivalent positional and keyword calls share metadata. Replay preserves the supplied call
layout because a decorator can reject positional arguments even when the signature accepts them.

### Why reconstruction also needs object identity

The flat interface is a foundation for mutable-input support. Consider a module that changes
a cache without returning it:

```python
def forward(x, cache):
    cache[0] = x + 1
    return x * 2
```

Returning only `x * 2` would lose the cache update. Backend integration therefore needs to
carry the updated tensor as an additional result and write it into the caller's cache.
If the module also returns that cache, the returned object must be the caller's original
container. Equal tensor values in a new container would not preserve that behavior.

`SampleMetadata` provides ordered tensor extraction and reconstruction from a template.
Reconstruction copies ordinary containers to isolate calls and can preserve selected objects
by identity. It does not itself detect or apply input mutations. Backend integration and
mutation restoration build on these operations separately from export preparation.

For input container subclasses, indexed reads and public attribute reads along an exported tensor
path must return the stored object unchanged. If a getter scales or copies a tensor, export raises
`AITuneUserInputError`. Move the transformation into `forward` so it runs once on the current input.
AITune records list entries by storage index even when `__iter__` changes the order.

When `forward` assigns a value through a custom `__setitem__`, the compiled result already includes
that transformation. AITune restores the resulting tensor or constant directly into the caller's
list, dictionary, or `UserDict` backing dictionary. It does not rerun the setter or its side effects.

The corresponding checks live in `tests/unit/torch/module/test_sample_metadata.py`
(tensor order, identity, container isolation, and conversion timings) and
`tests/unit/torch/libs/exporting/test_onnx_exporter.py`
(nested export, tensor names, and numerical comparison with ONNX Runtime).
Conversion timings measure Python overhead only; they do not establish end-to-end backend performance.

## Mutable inputs and caches

Some models retain intermediate results between inference calls so they can process new data without recomputing
earlier work. For example, a streaming audio model can cache features from previous audio chunks, while a video
model can retain features from earlier frames to provide temporal context for the next frame.

When the application passes this cache into a module, the forward call may update its tensors or replace entries
in the cache container. These are changes to mutable inputs: part of the result is stored in an object supplied by
the caller, rather than only in the return value. Later calls depend on those updates, so an optimized backend must
preserve them along with the module's outputs.

For backends that support restoring changes to mutable inputs, AITune records what the original forward call
changes and applies supported changes to the caller's objects after inference. This can include tensor updates,
replacing a tensor in a container, or returning the same container that the caller passed in. Support depends on
the backend and the kind of state the model changes. Keep input-dependent updates to ordinary Python counters
or similar non-tensor values outside the compiled module.

An autoregressive language model uses a similar pattern: its KV cache stores attention keys and values from earlier
tokens and is updated as generation proceeds. For Transformers, AITune tracks tensors and selected initialization
fields in `StaticCache`. Transformers 5 `DynamicCache` uses the input adapters described below.
The LLM recipe still uses Torch eager for its dynamic-cache configuration. See the [LLM recipe](../../../examples/LLM/README.md)
for cache configurations and [Known Issues](../../known_issues.md) for backend-specific limitations.

### Design the cache boundary

Start with the model's state, not the data structure used to manage it. Keep stream ownership, allocation,
eviction, and request scheduling in application code. Pass the compiled graph tensors and tensor-valued
indices or masks. A Python cache object can organize these tensors at the AITune boundary; the compiled
interface does not need a Python cache manager.

Classify the cache along two independent axes:

1. **Shape behavior:** fixed storage, growth along a tensor axis, growth in the number of entries, or indexing
   into a preallocated pool.
2. **Update behavior:** in-place write, tensor replacement, tensor-based reorder, or read-only reuse.

| Cache mechanism | Shape and update behavior | Non-LLM example |
| --- | --- | --- |
| Fixed recurrent state | Fixed tensors; overwrite or replace each step. | Speech enhancement, streaming RNNs, and state-space models. |
| Compute-once reuse | Fixed for a given input; read-only after preparation. | Audio encoder context or image embeddings. |
| Ring buffer | Fixed capacity; write at tensor-selected slots and read in logical order. | Causal audio convolutions and sliding-window video features. |
| Growing memory bank | Grow a tensor axis or add entries; replace tensors or create entries. | Online tracking, event history, and long audio context. |
| Diffusion feature reuse | Usually fixed per resolution; refresh or reuse features. | Reuse image or video denoiser features across selected steps. |
| Reordered state | Shape can stay fixed; gather or permute state with tensor indices. | Beam search in ASR and reassignment of tracked objects. |
| Quantized or offloaded state | Additional scale tensors or device transfers; shape and updates depend on the representation. | Large video or audio memory banks. Validate each backend separately. |

This table describes design patterns, not a backend support matrix. A ring buffer is a fixed-size indexed
store for one stream. Shared paged pools and radix or prefix caches add allocation, indirection, and ownership
rules. **Paged and radix caches are out of scope.**

Use a low-cardinality dispatch key only when calls need distinct compiled graphs. Readiness or a small
shape bucket can be useful. Do not use a raw sequence length, write offset, request identifier, or host tree
shape. Pass values that vary within one graph as tensors. Record representative lengths and transitions
instead of expecting a tuned graph to infer unobserved behavior.

### Choose a registration method

Concrete list and dictionary subclasses participate in input graph identity. Strict matching also records their
public instance attributes separately from mapping keys, so a scalar attribute named `scale` stays distinct
from a tensor stored under the key `"scale"`.

Use ordinary traversal for dicts, lists, and dataclasses. For a custom class with stable tensor paths, use
`Locator.register_user_type` as with `StaticCache`. Register `mutation_fields` only for Python fields whose
recorded value must be restored, such as an initialization flag. This does not make Python counters dynamic.
Use an `InputAdapter` if the cache needs a custom dispatch key, shared shape rules, or structural replay.
Do not add an adapter just because the contents change on every call.

### Application-defined objects and caches

Cache support is not limited to Transformers. A module can accept your own objects containing tensors,
including nested dictionaries, lists, and dataclasses. Dataclasses are traversed automatically. For an ordinary
Python class, register its concrete type with `Locator` before recording or inference so AITune can find its
public data attributes. Registration applies to that type; register subclasses separately.

For example, a streaming model can keep accumulated features in a caller-owned cache:

```python
from dataclasses import dataclass

import torch
from torch import nn

import aitune.torch as ait
from aitune.torch.module.locator import Locator


@dataclass
class ChunkOptions:
    gain: float = 0.5


class FeatureCache:
    def __init__(self):
        self.values: torch.Tensor | None = None
        self.initialized = False


# Track tensors and ordinary Python fields, including the initialization flag.
Locator.register_user_type(FeatureCache, only_tensors=False)


class StreamingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(128, 64)

    def forward(self, chunk, options, cache):
        projected = self.projection(chunk) * options.gain
        cache.values = projected if cache.values is None else cache.values + projected
        cache.initialized = True
        return projected + cache.values


model = ait.Module(StreamingModel().cuda().eval())


def record_stream(chunk):
    cache = FeatureCache()
    options = ChunkOptions()
    model(chunk, options, cache)       # Record cache initialization.
    return model(chunk + 1, options, cache)  # Record reuse of an initialized cache.


with torch.no_grad():
    samples = list(torch.randn(4, 128, device="cuda").unbind(0))
    ait.tune(record_stream, samples, batch_sizes=[2], device="cuda")

    cache = FeatureCache()
    options = ChunkOptions()
    first = model(torch.randn(2, 128, device="cuda"), options, cache)
    second = model(torch.randn(2, 128, device="cuda"), options, cache)
    assert cache.initialized
```

The cache is an input owned by the application. Keep it between chunks from the same stream and create a
separate cache for each independent stream. The model does not return the cache, but AITune records supported
changes to `values` and `initialized` and restores them on the caller's object after inference. Replacing
`cache.values` with a new tensor is supported by the mutation contract; the tensor's Python identity need not
stay the same.

An empty cache and an initialized cache have different input structures. Record both before deployment;
recording only initialization does not provide a compiled graph for later updates. Keep the gain at its recorded
value, or record additional values with strict mode enabled so they can select separate graphs. Dataclass fields
follow the same rule as ordinary non-tensor arguments.

You can replace `FeatureCache` with a dataclass containing the same fields without registering it. Registration
also applies to JIT tuning and must be repeated in a new process before loading a checkpoint and using the custom
type. The application supplies the live cache when calling the restored model. Some backends, including Inductor
AOT, also save copies of recorded tuning inputs. Those copies can contain cache tensors from tuning.

Use `only_tensors=False` when Python field values must participate in graph matching. For types intentionally
registered with `only_tensors=True`, `mutation_fields=("initialized",)` can expose selected Python fields for
mutation restoration, but does not add those fields to ordinary graph matching. Restored Python values are the
constants recorded for that graph; AITune does not recompute Python counters or other input-dependent updates.
Registration exposes state to AITune; the operations in `forward` still need support from the selected backend.

For caches with fixed fields such as `values` and `initialized`, run
[`test_custom_cache.py`](../../../tests/functional_ci/test_custom_cache.py) on your target backends.
It covers initialization and reuse for dataclasses and registered classes, checks that independent callers
keep separate state, and exercises AOT tuning, checkpoint reload, and JIT tuning.

### Worked example: a ring buffer for streaming audio

This model processes two frames per call. Five physical slots hold the latest frames, but the convolution only
needs the three most recent past frames. The next write offset points at the oldest slot. Read the last three
frames in logical order before overwriting the two oldest slots. Zero initialization supplies causal padding at
the beginning of a stream.

```python
import torch
from torch import nn

from aitune.torch.module.locator import Locator

CAPACITY = 5
CHANNELS = 4
CHUNK_SIZE = 2


class RingBuffer:
    """Hold the audio history for one stream."""

    def __init__(self, device):
        """Allocate zero-padded history.

        Args:
            device: Device for the buffer tensor.
        """
        self.frames = torch.zeros(1, CHANNELS, CAPACITY, device=device)


Locator.register_user_type(RingBuffer, only_tensors=True)


class StreamingConv(nn.Module):
    """Convolve each chunk with its cached history."""

    def __init__(self, device):
        """Create the convolution for the stream.

        Args:
            device: Device for the convolution weights.
        """
        super().__init__()
        self.conv = nn.Conv1d(CHANNELS, CHANNELS, CAPACITY - CHUNK_SIZE + 1, device=device)

    def forward(self, chunk, offset, cache):
        """Read history, convolve the chunk, and advance the buffer contents.

        Args:
            chunk: Current audio frames.
            offset: Tensor containing the next write slot.
            cache: Caller-owned ring buffer.

        Returns:
            Convolution output and the original cache object.
        """
        history_slots = (offset + torch.arange(CHUNK_SIZE, CAPACITY, device=chunk.device)) % CAPACITY
        history = cache.frames.index_select(2, history_slots)
        result = self.conv(torch.cat((history, chunk), dim=2))
        write_slots = (offset + torch.arange(CHUNK_SIZE, device=chunk.device)) % CAPACITY
        cache.frames.scatter_(2, write_slots.view(1, 1, -1).expand_as(chunk), chunk)
        return result, cache


def run_stream(model, chunks):
    """Run one complete stream with new cache state.

    Args:
        model: Streaming module or its tuned wrapper.
        chunks: Nonempty sequence of audio chunks.

    Returns:
        The model output for each chunk.
    """
    device = chunks[0].device
    cache = RingBuffer(device)
    outputs = []
    for step, chunk in enumerate(chunks):
        offset = torch.tensor([(step * CHUNK_SIZE) % CAPACITY], device=device)
        output, returned = model(chunk, offset, cache)
        assert returned is cache
        outputs.append(output)
    return outputs
```

The offset sequence is `0, 2, 4, 1, 3, 0`. At offset 4, one update writes slots 4 and 0. The buffer shape and
offset tensor shape never change, so all offsets can use one graph. The offset is a tensor input even if the
application computes it on the host. Do not call `.item()` on it inside `forward` to pick a Python branch or
slice.

Wrap the module with `aitune.torch.Module` and record a complete stream with a fresh buffer per sample.
Each sample below contains six chunks, so tuning observes the write that crosses the end of the buffer.

```python
import aitune.torch as ait

device = torch.device("cuda")
model = ait.Module(StreamingConv(device).eval())
samples = [torch.randn(6, CHANNELS, CHUNK_SIZE, device=device)]


def record(stream):
    """Replay the chunks in one batched stream.

    Args:
        stream: Tensor with batch, chunk, channel, and frame dimensions.

    Returns:
        The model output for each chunk.
    """
    return run_stream(model, stream.unbind(dim=1))


with torch.no_grad():
    ait.tune(record, samples, batch_sizes=[1], device=device)
    outputs = record(samples[0].unsqueeze(0))
```

For validation, run an independent eager stream with the same weights and chunks. Compare outputs and the full
buffer after each call. Interleave another stream to check that the first stream's state is not overwritten.

The eager module writes in place. A tuned backend may copy the result back or replace a tensor leaf, depending
on its restoration policy. The caller keeps the same `RingBuffer` object; read the current `cache.frames` from
it instead of retaining a separate tensor reference. This does not guarantee zero-copy buffer updates.
After saving and loading the tuned model, register the custom type in the new process and provide a fresh
buffer for a new stream. A model checkpoint does not resume a live stream.

The GPU test in `tests/functional_ci/test_ring_buffer_cache.py` exercises this boundary with AOT tuning,
checkpoint reload, and JIT tuning. It checks that the same selected backend handles every offset. The test
marks Torch-TensorRT JIT as an expected failure because it drops the in-place buffer write.

### Caches that grow new entries

Add an `InputAdapter` when ordinary traversal cannot describe a cache that grows between calls. For example, this
feature history starts with no streams. Its producer appends one tensor per stream on the first call, then
concatenates along axis 1 of each stream on later calls.

```python
from aitune.torch.module.locator import InputAdapter, Locator, ObjectType, TensorInputRule


class FeatureHistory:
    """Hold streams that grow along their sequence axes."""

    def __init__(self):
        """Start without any initialized streams."""
        self.streams = []


def describe(path, history):
    """Tie the sequence axes of the recorded streams.

    Args:
        path: Absolute path to the history input.
        history: History object to describe.

    Returns:
        Stream count and the layout rule for each stream.
    """
    parent = (*path.path_iter(), ("streams", ObjectType.USER_TYPE))
    rules = tuple(
        TensorInputRule(Locator((*parent, (i, ObjectType.SEQUENCE))), axis=1, group=0)
        for i in range(len(history.streams))
    )
    return len(history.streams), rules


Locator.register_user_type(
    FeatureHistory,
    only_tensors=True,
    input_adapter=InputAdapter(
        "example.feature-history.v1",
        describe=describe,
        snapshot=lambda history: len(history.streams),
        effect=lambda history, before: len(history.streams) - before or None,
        replay=lambda history, count: history.streams.extend([None] * count),
    ),
)
```

The key returned by `describe` distinguishes empty and initialized calls without recording exact sequence lengths.
Rules in the same group within one object share their axis size, independent of batch size. Record multiple
lengths to infer bounds. An explicit `DynamicDim` on one group member applies to the shared axis of other
members; their unconfigured axes retain bounds inferred from all recorded samples. Use `contiguous=True` on a rule only when the compiled input requires that layout.

The effect callback returns `None` when nothing changes. Replay creates slots before AITune writes the compiled
tensor results, preserving the caller's history object. Return only scalars or tuples of such data in keys,
snapshots, and effects. Register the same adapter name and contract before using a saved graph in a new process.
All calls matched to one graph must have the same structural effect.

The [Transformers DynamicCache adapter](../../../aitune/torch/integrations/transformers/dynamic_cache.py) uses the same API.
It records layer readiness, groups populated tensors by shared length, and creates missing layers on replay.

For a Transformers 5 `DynamicSlidingWindowLayer`, the tensors returned for attention include the current
tokens. The cache keeps only the last `sliding_window - 1` tokens for the next call. AITune tracks the
window tensor and derives the logical position from the keys while they hold the full history.
Once the retained history reaches capacity, Python attention-mask calculations can depend on the
absolute position. Record every position you intend to use from that point onward. Each can require
a separate graph. Keep the number of tokens appended per call consistent within a graph that evicts
tokens. Offloading and speculative decoding with past-state recording are outside this adapter's scope.

For Voxtral Realtime on Transformers 5.15.1, leave `cache_implementation` unset to let the model create
its default sliding layers. The model rejects the explicit value `"dynamic"`. Verify which layer type
the first forward call receives when comparing against a run with `cache_implementation="static"`.

Some Transformers text encoders create a `DynamicCache` during eager execution and skip creation
during legacy ONNX tracing. If tracing omits a recorded `past_key_values` or `cache` output,
AITune raises `AITuneUserInputError`. AITune leaves the original call unchanged because an encoder
can behave differently when the caller supplies an empty cache.

Try Dynamo export (`use_dynamo=True`). If you need legacy tracing and your model accepts a
caller-owned cache, compare the hidden states and cache contents of both calls in eager mode
before tuning. If they agree, supply the cache explicitly during both recording and inference.
For example, start each independent sequence with `cache = DynamicCache(config=model.config)`,
call `model(input_ids, past_key_values=cache, use_cache=True)`, and reuse that cache for later
tokens in the same sequence.

For plain initialized layers, the DynamicCache adapter checks the current layer layout and
key and value ranks together. It reuses the matching rules while these stay compatible as
the sequence grows. The optional `dispatch` callback must produce the same structure, rules
and tensor ranks as full recording. Custom adapters can also supply `tensor_values` to return
all visible tensors in the same order as the rules from `describe`. Either callback should
return `None` if additional state or nested containers require ordinary traversal.
Recording still inspects the full input structure to capture shapes and mutations.

See [`test_input_adapter.py`](../../../tests/unit/torch/module/test_input_adapter.py) for a `FeatureHistory`
example that verifies replay creates the initial stream entries and later calls extend both streams along
the same sequence axis. On your target backends, run
[`test_transformers_dynamic_cache.py`](../../../tests/functional_ci/test_transformers_dynamic_cache.py)
to compare cache growth against eager execution during prefill and decode after AOT tuning, checkpoint
reload, and JIT tuning.

## Graph Detection in the Tuning Workflow

Execution graphs are detected during the **Sample Gathering Phase** of tuning:

1. Your model is executed with samples from the dataset
2. Each wrapped module records input/output metadata using `SampleMetadata`
3. AITune compares metadata to identify unique graph patterns
4. Each unique pattern becomes a separate `GraphSpec`
5. During **Module Tuning**, each graph is optimized independently

For a complete overview of the tuning process, see [Tuning Workflow](tuning_workflow.md).

## Mutable Inputs and the Forward Contract

Modules may update inputs during inference, such as writing tensors into a cache and returning that same cache.
Each `GraphSpec` stores a `ForwardEffectsSpec` that describes the recorded output structure, input leaf changes,
and outputs that are the same objects as inputs. For the flat Torch export interface, `GraphSpec.prepare_inputs`
flattens normalized arguments and applies tensor layout rules such as contiguity. `GraphSpec.restore_outputs`
applies recorded input changes and rebuilds structured outputs from flat backend results.

The supported restoration operations are:

| Operation | Runtime behavior |
| --- | --- |
| Copy a changed tensor | Copy the backend result into the existing input tensor. A backend policy may instead replace the tensor inside a caller-owned mutable container. |
| Replace a tensor leaf | Assign the backend result at the recorded input path. |
| Replace a non-tensor leaf | Assign a copy of the value recorded during contract capture. This value is constant, not a runtime computation. |
| Restore an output-to-input alias | Return the corresponding input tensor or container so the output shares its object identity. |

Only values reached by `Locator` are checked for changes. A leaf is a value inside the input structure that
`Locator` does not inspect further, such as a tensor or a Python primitive (for example, a number).
Integrations can register non-tensor fields to check in otherwise tensor-only objects, such as the initialization
fields of Transformers static cache layers. The contract does not describe deleted leaves, arbitrary Python side effects, or hidden module
attributes and buffers. Exporters and backends handle module state separately. Restoring an alias means returning
the same object. It does not support rebuilding every possible tensor view that shares memory with an input.

### One Contract per Input Graph

The first recorded call for an input graph establishes its mutation and alias rules. Later samples update
observed input shapes, output shapes, and input shapes after the call, without recording or checking those rules
again. Calls grouped into the same graph must therefore agree on which input values change, how they change,
the output structure, and which outputs are the same objects as inputs. Recorded non-tensor replacement values
must also remain valid for later calls.

Collecting more samples improves shape coverage, but does not create a separate contract for behavior controlled
only by tensor contents or hidden state. To separate such behavior into different graphs, use inputs that graph
detection can distinguish. Otherwise, execute that behavior through a different model path.

### Whisper Static Encoder-Decoder Caches

Whisper callers can select `cache_implementation="static"` in `model.generate()`.
Transformers then wraps static self-attention and cross-attention caches in an `EncoderDecoderCache`.
AITune's Transformers integration inspects both nested caches and preserves the wrapper's per-layer
`is_updated` flags, which control initialization and reuse of cross-attention state. AITune does not
change the model's cache selection.

Keep `ait.config.strict_mode=True` (the default) so metadata distinguishes readiness flags.
When a special `cache_position` input activates LLM phase matching, graph identity includes the
prefill/decode phase and strict non-tensor values, including readiness flags. Tensor metadata remains
excluded so cache initialization and changing decode positions do not by themselves create new graphs.
Non-strict mode matches only the phase and does not distinguish readiness states within that phase.
Record both cross-attention initialization and subsequent decode calls; registering the cache type
does not provide a compiled graph for a phase that was never recorded. Static cache capacity and
encoder sequence length must cover the workload used during tuning and inference.

This integration targets wrappers containing static caches. Nested `DynamicCache` objects remain
unsupported. Cache-contract tests do not establish complete Whisper generation or backend support;
those require model-level functional validation.

## What This Guide Covers

This guide explores the technical details of execution graphs through the lens of `SampleMetadata`, the core class responsible for:

- Capturing tensor metadata (shapes, dtypes, structure)
- Detecting batch axes vs. dynamic dimensions
- Tracking shape ranges (min/max) across samples
- Enabling dynamic batching and shape inference

By the end of this guide, you'll understand how AITune:

- Identifies which inputs belong to the same graph
- Learns dynamic shape patterns from multiple samples
- Uses this information to optimize each execution path separately

## Introduction to SampleMetadata

### What is SampleMetadata?

`SampleMetadata` is a class designed to capture and track metadata about function inputs and outputs, particularly focusing on PyTorch tensors. It serves several important purposes:

- **Tensor Tracking**: Automatically discovers and tracks all tensors in complex nested data structures
- **Shape Inference**: Learns about dynamic dimensions and batch axes by observing multiple samples
- **Model Optimization**: Enables optimization backends to understand input/output characteristics
- **Dynamic Batching**: Supports scaling tensors to different batch sizes based on learned patterns

### Key Concepts

1. **Locators**: Navigate through nested structures (tuples, lists, dicts, dataclasses and registered user types) to find tensors
2. **TensorSpec**: Underlying representation that tracks shape, dtype, and batch axis information
3. **Dynamic Dimensions**: Dimensions that vary across samples (e.g., sequence length in NLP)
4. **Batch Axes**: Dimensions that scale proportionally with batch size

Let's start with a simple example:

```python
from dataclasses import dataclass
import torch
from aitune.torch.module.sample_metadata import SampleMetadata, InfoLevel

# Create a simple tensor and capture its metadata
simple_tensor = torch.randn(2, 3, 4)
inputs = {"simple_tensor": simple_tensor}

metadata = SampleMetadata.from_inputs(inputs)
print(repr(metadata))
```

```text
Tensors:
╒═══════════════╤═════════════════╤═══════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape     │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪═══════════╪═════════════╪═════════════╪═══════════════╡
│ simple_tensor │ simple_tensor   │ [2, 3, 4] │ [2, 3, 4]   │ [2, 3, 4]   │ torch.float32 │
╘═══════════════╧═════════════════╧═══════════╧═════════════╧═════════════╧═══════════════╛
```

The output shows that `SampleMetadata` automatically detected the tensor and captured its forward parameter path,
shape, and data type.

## Creating Metadata from Inputs

The primary way to create `SampleMetadata` is through the `from_inputs()` static method. This method accepts:

- `inputs`: A dictionary keyed by the module's forward parameter names
- `strict`: Boolean flag controlling whether to track non-tensor data (default: `False`)

AITune obtains this dictionary by binding a normalized `(args, kwargs)` call to its saved forward signature:

```python
forward_inputs = forward_signature.normalize(args, kwargs)
metadata = SampleMetadata.from_inputs(forward_inputs.arguments)
```

Equivalent positional and keyword calls therefore produce the same parameter-keyed input representation.

Binding inputs for metadata does not change how AITune calls the module. Recorded samples and backend dispatch
preserve the original positional and keyword arguments, including for decorators that require keyword calls despite
exposing a positional-or-keyword signature. Batching, export preparation, and dynamic-shape correctness checks
restore the captured call layout after transforming the parameter-keyed inputs.

Let's explore different input patterns:

```python
# Example 1: Multiple tensor parameters
inputs = {
    "first": torch.randn(2, 3),
    "second": torch.randn(4, 5),
}

meta1 = SampleMetadata.from_inputs(inputs)
print("Example 1 - Multiple parameters:")
print(repr(meta1))

```

```text
Example 1 - Multiple parameters:
Tensors:
╒═══════════════╤═════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
│ first         │ first           │ [2, 3]  │ [2, 3]      │ [2, 3]      │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ second        │ second          │ [4, 5]  │ [4, 5]      │ [4, 5]      │ torch.float32 │
╘═══════════════╧═════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
```

```python
# Example 2: Mixed primitives and tensors
inputs = {
    "label": "some_string",       # Primitive - ignored by default
    "tensor": torch.randn(2, 2),   # Tensor - tracked
    "steps": 42,                   # Primitive - ignored by default
    "data": torch.randn(3, 3),
    "learning_rate": 0.001,        # Primitive - ignored by default
}

meta2 = SampleMetadata.from_inputs(inputs)
print("Example 2 - Mixed types (strict=False):")
print(repr(meta2))
print("\nNotice that only tensors are tracked!")

```

```text
Example 2 - Mixed types (strict=False):
Tensors:
╒═══════════════╤═════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
│ tensor        │ tensor          │ [2, 2]  │ [2, 2]      │ [2, 2]      │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ data          │ data            │ [3, 3]  │ [3, 3]      │ [3, 3]      │ torch.float32 │
╘═══════════════╧═════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
```

Notice that only tensors are tracked!

## Strict vs. Non-Strict Mode

By default during tuning, AITune operates in **strict mode** (`config.strict_mode=True`), which means `SampleMetadata` captures both tensors and non-tensor data (primitives, strings, etc.). This ensures different argument values create different execution graphs.

For list and dictionary subclasses, strict matching includes public instance attributes and initialized
public `__slots__`, including inherited slots. For example, if `forward` multiplies a tensor by `state.scale`,
setting the slot to `2` and then `3` selects separate graphs.

With `strict=False`, changing that scalar alone reuses the same graph. Both modes track the concrete
container type and tensors stored in public slots.

**Strict mode** (`strict=True`) is useful for:

- Validating that function signatures match expected patterns
- Debugging data flow through complex pipelines
- Ensuring reproducibility of function calls

Let's compare the two modes:

```python
# Same inputs, different modes
inputs = {
    "values": (1, 2, 3, torch.randn(2, 2)),
    "t": torch.randn(2, 3),
    "other": "abc",
}

# Non-strict mode (default)
meta_non_strict = SampleMetadata.from_inputs(inputs, strict=False)
print("Non-Strict Mode (strict=False):")
print(repr(meta_non_strict))
print("\n" + "="*80 + "\n")

# Strict mode
meta_strict = SampleMetadata.from_inputs(inputs, strict=True)
print("Strict Mode (strict=True):")
print(repr(meta_strict))

```

```text
Non-Strict Mode (strict=False):
Tensors:
╒═══════════════╤═════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
│ values[3]     │ ('values', 3)   │ [2, 2]  │ [2, 2]      │ [2, 2]      │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ t             │ t               │ [2, 3]  │ [2, 3]      │ [2, 3]      │ torch.float32 │
╘═══════════════╧═════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛

================================================================================

Strict Mode (strict=True):
Tensors:
╒═══════════════╤═════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
│ values[3]     │ ('values', 3)   │ [2, 2]  │ [2, 2]      │ [2, 2]      │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ t             │ t               │ [2, 3]  │ [2, 3]      │ [2, 3]      │ torch.float32 │
╘═══════════════╧═════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
Other:
╒═══════════════╤═════════════════╤═════════╕
│ Access Path   │ Semantic Path   │ Value   │
╞═══════════════╪═════════════════╪═════════╡
│ values[0]     │ ('values', 0)   │ 1       │
├───────────────┼─────────────────┼─────────┤
│ values[1]     │ ('values', 1)   │ 2       │
├───────────────┼─────────────────┼─────────┤
│ values[2]     │ ('values', 2)   │ 3       │
├───────────────┼─────────────────┼─────────┤
│ other         │ other           │ abc     │
╘═══════════════╧═════════════════╧═════════╛
```

Notice that in strict mode, we see an additional "Other" section that includes the primitive values (1, 2, 3, and "abc").

## Working with Nested Structures

One of the most powerful features of `SampleMetadata` is its ability to handle deeply nested data structures. Real-world model inputs often involve complex combinations of:

- **Tuples and Lists**: For variable-length sequences
- **Dictionaries**: For named parameters
- **Dataclasses**: For structured configuration objects

`SampleMetadata` uses **Locators** to navigate these structures and find all tensors, no matter how deeply nested they are.

Let's create a complex nested example:

```python
# Define a custom dataclass
@dataclass
class ModelInput:
    data: torch.Tensor
    metadata: str

# Create complex nested structure keyed by forward parameter name
inputs = {
    "values": [
        "first_arg",
        torch.randn(1),                                      # Simple tensor
        (torch.randn(2), torch.randn(3)),                    # Tuple of tensors
        {"t": torch.randn(4)},                              # Dict with tensor
        ModelInput(data=torch.randn(5), metadata="info"),   # Dataclass with tensor
    ],
    "t1": torch.randn(1, 1),
    "t2": [torch.randn(2, 2), torch.randn(3, 3)],        # List of tensors
    "t3": ModelInput(data=torch.randn(4, 4), metadata="xyz"),
    "last": "other",
}

nested_meta = SampleMetadata.from_inputs(inputs, strict=True)
print(repr(nested_meta))

```

```text
Tensors:
╒════════════════╤═══════════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path    │ Semantic Path         │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
╞════════════════╪═══════════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
│ values[1]      │ ('values', 1)         │ [1]     │ [1]         │ [1]         │ torch.float32 │
├────────────────┼───────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ values[2][0]   │ ('values', 2, 0)      │ [2]     │ [2]         │ [2]         │ torch.float32 │
├────────────────┼───────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ values[2][1]   │ ('values', 2, 1)      │ [3]     │ [3]         │ [3]         │ torch.float32 │
├────────────────┼───────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ values[3]["t"] │ ('values', 3, 't')    │ [4]     │ [4]         │ [4]         │ torch.float32 │
├────────────────┼───────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ values[4].data │ ('values', 4, 'data') │ [5]     │ [5]         │ [5]         │ torch.float32 │
├────────────────┼───────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ t1             │ t1                    │ [1, 1]  │ [1, 1]      │ [1, 1]      │ torch.float32 │
├────────────────┼───────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ t2[0]          │ ('t2', 0)             │ [2, 2]  │ [2, 2]      │ [2, 2]      │ torch.float32 │
├────────────────┼───────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ t2[1]          │ ('t2', 1)             │ [3, 3]  │ [3, 3]      │ [3, 3]      │ torch.float32 │
├────────────────┼───────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ t3.data        │ ('t3', 'data')        │ [4, 4]  │ [4, 4]      │ [4, 4]      │ torch.float32 │
╘════════════════╧═══════════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
Other:
╒════════════════════╤═══════════════════════════╤═══════════╕
│ Access Path        │ Semantic Path             │ Value     │
╞════════════════════╪═══════════════════════════╪═══════════╡
│ values[0]          │ ('values', 0)             │ first_arg │
├────────────────────┼───────────────────────────┼───────────┤
│ values[4].metadata │ ('values', 4, 'metadata') │ info      │
├────────────────────┼───────────────────────────┼───────────┤
│ t3.metadata        │ ('t3', 'metadata')        │ xyz       │
├────────────────────┼───────────────────────────┼───────────┤
│ last               │ last                      │ other     │
╘════════════════════╧═══════════════════════════╧═══════════╛
```

### Understanding Paths

The **Access Path** column uses Python-like access syntax rooted at the real forward parameter name:

- `values[1]`: Second element of the `values` parameter
- `values[2][0]`: First element of the tuple at `values[2]`
- `values[3]["t"]`: Value at key `"t"` in the dictionary at `values[3]`
- `values[4].data`: The `data` attribute of the dataclass at `values[4]`
- `t2[0]`: First element of the `t2` parameter
- `t3.data`: The `data` attribute of the `t3` parameter

The **Semantic Path** column shows the stable identity used to match inputs and configure them, for example
`("values", 3, "t")`. Internally, a `Locator` also retains the container details required to retrieve or replace the
value. Access paths are used in reports and as backend tensor IDs.

## Describing Metadata - InfoLevel

`SampleMetadata` provides three levels of detail when displaying information, controlled by the `InfoLevel` enum:

1. **`InfoLevel.SHORT`**: Compact representation with just tensor access paths
2. **`InfoLevel.MEDIUM`**: Includes access paths, semantic paths, and current shapes (simple table format)
3. **`InfoLevel.FULL`**: Complete details including both paths, min/max shapes, and dtypes (fancy table format)

Let's see the same metadata displayed at all three levels:

```python
# Create sample metadata
inputs = {
    "first": torch.randn(2, 3),
    "second": torch.randn(4, 5, 6),
    "mask": torch.randn(2, 1),
}
meta = SampleMetadata.from_inputs(inputs)

print("InfoLevel.SHORT:")
print(meta.describe(InfoLevel.SHORT))
print("\n" + "="*80 + "\n")

print("InfoLevel.MEDIUM:")
print(meta.describe(InfoLevel.MEDIUM))
print("\n" + "="*80 + "\n")

print("InfoLevel.FULL:")
print(meta.describe(InfoLevel.FULL))

```

```text
InfoLevel.SHORT:
Tensors: first, second, mask

================================================================================

InfoLevel.MEDIUM:
Tensors:
Access Path    Semantic Path    Shape
-------------  ---------------  ---------
first          first            [2, 3]
second         second           [4, 5, 6]
mask           mask             [2, 1]

================================================================================

InfoLevel.FULL:
Tensors:
╒═══════════════╤═════════════════╤═══════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape     │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪═══════════╪═════════════╪═════════════╪═══════════════╡
│ first         │ first           │ [2, 3]    │ [2, 3]      │ [2, 3]      │ torch.float32 │
├───────────────┼─────────────────┼───────────┼─────────────┼─────────────┼───────────────┤
│ second        │ second          │ [4, 5, 6] │ [4, 5, 6]   │ [4, 5, 6]   │ torch.float32 │
├───────────────┼─────────────────┼───────────┼─────────────┼─────────────┼───────────────┤
│ mask          │ mask            │ [2, 1]    │ [2, 1]      │ [2, 1]      │ torch.float32 │
╘═══════════════╧═════════════════╧═══════════╧═════════════╧═════════════╧═══════════════╛
```

The `FULL` level is particularly useful because it shows:

- **Min Shape**: The smallest dimensions seen for each axis
- **Max Shape**: The largest dimensions seen for each axis
- **Dtype**: The PyTorch data type of the tensor

These become interesting when we start tracking multiple samples with different shapes.

## Dynamic Shape Tracking

One of the most sophisticated features of `SampleMetadata` is its ability to learn about **dynamic dimensions** and **batch axes** by observing multiple samples with different shapes.

### How It Works

When you call `update_shapes_seen()` with metadata from a different sample:

1. **Batch Axis Detection**: If a dimension scales proportionally with batch size and the multiplier is an integer, it's marked as a batch axis (e.g., `batch0`, `batch1`)
2. **Dynamic Dimension Detection**: If a dimension changes but not proportionally to batch size, it's marked as a dynamic dimension (e.g., `dim0`, `dim1`)
3. **Min/Max Tracking**: The minimum and maximum values seen for each dimension are tracked

Let's see this in action:

```python
# Create initial metadata with batch size 1
inputs_initial = {
    "first": torch.randn(1),
    "second": torch.randn(2),
    "third": torch.randn(5),
    "data": torch.randn(1, 10),  # First dim batch, second dynamic
}

meta_initial = SampleMetadata.from_inputs(inputs_initial, strict=False, batch_size=1)
print("Initial Metadata (batch_size=1):")
print(meta_initial.describe(InfoLevel.FULL))

```

```text
Initial Metadata (batch_size=1):
Tensors:
╒═══════════════╤═════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
│ first         │ first           │ [1]     │ [1]         │ [1]         │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ second        │ second          │ [2]     │ [2]         │ [2]         │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ third         │ third           │ [5]     │ [5]         │ [5]         │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ data          │ data            │ [1, 10] │ [1, 10]     │ [1, 10]     │ torch.float32 │
╘═══════════════╧═════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
```

```python
# Create second metadata with different shapes and batch size 2
inputs_second = {
    "first": torch.randn(2),   # Doubled (batch axis)
    "second": torch.randn(5),  # Changed but not proportionally (dynamic)
    "third": torch.randn(15),  # Changed but not proportionally (dynamic)
    "data": torch.randn(2, 25),  # First dim doubled, second changed
}

meta_second = SampleMetadata.from_inputs(inputs_second, strict=False, batch_size=2)
print("Second Metadata (batch_size=2):")
print(meta_second.describe(InfoLevel.FULL))

```

```text
Second Metadata (batch_size=2):
Tensors:
╒═══════════════╤═════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
│ first         │ first           │ [2]     │ [2]         │ [2]         │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ second        │ second          │ [5]     │ [5]         │ [5]         │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ third         │ third           │ [15]    │ [15]        │ [15]        │ torch.float32 │
├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ data          │ data            │ [2, 25] │ [2, 25]     │ [2, 25]     │ torch.float32 │
╘═══════════════╧═════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
```

```python
# Update the initial metadata with information from the second sample
meta_initial.update_shapes_seen(meta_second)
print("Updated Metadata (after seeing both samples):")
print(meta_initial.describe(InfoLevel.FULL))

```

```text
Updated Metadata (after seeing both samples):
Tensors:
╒═══════════════╤═════════════════╤════════════════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape              │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪════════════════════╪═════════════╪═════════════╪═══════════════╡
│ first         │ first           │ ['batch0']         │ [1]         │ [2]         │ torch.float32 │
├───────────────┼─────────────────┼────────────────────┼─────────────┼─────────────┼───────────────┤
│ second        │ second          │ ['dim0']           │ [2]         │ [5]         │ torch.float32 │
├───────────────┼─────────────────┼────────────────────┼─────────────┼─────────────┼───────────────┤
│ third         │ third           │ ['dim0']           │ [5]         │ [15]        │ torch.float32 │
├───────────────┼─────────────────┼────────────────────┼─────────────┼─────────────┼───────────────┤
│ data          │ data            │ ['batch0', 'dim1'] │ [1, 10]     │ [2, 25]     │ torch.float32 │
╘═══════════════╧═════════════════╧════════════════════╧═════════════╧═════════════╧═══════════════╛
```

### Understanding the Results

After updating, notice how the shapes have been transformed:

- **`batch0`**: Dimensions that doubled when batch size doubled (1→2)
- **`dim0`, `dim1`**: Dimensions that changed but not proportionally to batch size
- **Min/Max Shape**: Now show the range of values observed

This information is crucial for:

- **Model compilation**: Backends can create optimized graphs for dynamic shapes
- **Memory planning**: Knowing the range helps allocate appropriate buffers
- **Validation**: Ensuring new inputs fall within expected ranges

## Batch Manipulation

Once `SampleMetadata` has learned about batch axes through `update_shapes_seen()`, it can use the `make_batch()` method to scale tensors to a target batch size.

### How `make_batch()` Works

The method uses **batch axis multipliers** to determine how to scale each dimension:

1. **Multiplier = 1**: Standard batch axis, scales linearly with batch size
2. **Multiplier > 1**: Stacked batch axis (e.g., when inputs are vertically stacked)
3. **Slicing**: If current size > target, slice the tensor
4. **Repeating**: If current size < target, repeat the tensor

Let's see this in action:

```python
# First, create metadata and teach it about batch axes
inputs1 = {
    "features": torch.randn(1, 5),
    "stacked": torch.randn(2, 3),
    "mask": torch.randn(1, 10),
}

meta = SampleMetadata.from_inputs(inputs1, batch_size=1)

# Second sample with batch size 2
inputs2 = {
    "features": torch.randn(2, 5),
    "stacked": torch.randn(4, 3),
    "mask": torch.randn(2, 10),
}

meta2 = SampleMetadata.from_inputs(inputs2, batch_size=2)
meta.update_shapes_seen(meta2)

print("Learned Metadata:")
print(meta.describe(InfoLevel.FULL))

```

```text
Learned Metadata:
Tensors:
╒═══════════════╤═════════════════╤════════════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape          │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪════════════════╪═════════════╪═════════════╪═══════════════╡
│ features      │ features        │ ['batch0', 5]  │ [1, 5]      │ [2, 5]      │ torch.float32 │
├───────────────┼─────────────────┼────────────────┼─────────────┼─────────────┼───────────────┤
│ stacked       │ stacked         │ ['batch0', 3]  │ [2, 3]      │ [4, 3]      │ torch.float32 │
├───────────────┼─────────────────┼────────────────┼─────────────┼─────────────┼───────────────┤
│ mask          │ mask            │ ['batch0', 10] │ [1, 10]     │ [2, 10]     │ torch.float32 │
╘═══════════════╧═════════════════╧════════════════╧═════════════╧═════════════╧═══════════════╛
```

```python
# Now use make_batch to scale to a larger batch size
original_inputs = {
    "features": torch.randn(1, 5),
    "stacked": torch.randn(2, 3),
    "mask": torch.randn(1, 10),
}

print("Original shapes:")
print(f"  features: {original_inputs['features'].shape}")
print(f"  stacked: {original_inputs['stacked'].shape}")
print(f"  mask: {original_inputs['mask'].shape}")
print()

# Scale to batch size 10
batched_inputs = meta.make_batch(original_inputs, batch_size=10)

print("After make_batch(batch_size=10):")
print(f"  features: {batched_inputs['features'].shape}")
print(f"  stacked: {batched_inputs['stacked'].shape}")
print(f"  mask: {batched_inputs['mask'].shape}")

```

```text
Original shapes:
  features: torch.Size([1, 5])
  stacked: torch.Size([2, 3])
  mask: torch.Size([1, 10])

After make_batch(batch_size=10):
  features: torch.Size([10, 5])
  stacked: torch.Size([20, 3])
  mask: torch.Size([10, 10])
```

Notice how:

- The first dimensions (batch axes) scaled to match the target batch size of 10
- `stacked` has a multiplier of 2, so it scaled to 20 (10 × 2)
- Non-batch dimensions (like the 5, 3, 10) remained unchanged

## TensorSpec Deep Dive

`SampleMetadata` is actually a container for multiple `TensorSpec` objects, where each `TensorSpec` represents one tensor in the input/output structure.

### TensorSpec Attributes

- **`shape`**: Current shape representation (may include symbolic dimensions)
- **`min_shape`**: Minimum dimensions observed
- **`max_shape`**: Maximum dimensions observed
- **`dtype`**: PyTorch data type
- **`_bs_multipliers`**: Internal batch size multipliers for each axis

Input identity is not part of `TensorSpec`. The paired `Locator` provides the parameter path, while `TensorSpec`
contains only tensor properties.

Let's inspect TensorSpec objects directly:

```python
# Create metadata with dynamic shapes
inputs1 = {"features": torch.randn(1, 5), "data": torch.randn(1, 10)}
meta = SampleMetadata.from_inputs(inputs1, batch_size=1)

inputs2 = {"features": torch.randn(2, 5), "data": torch.randn(2, 20)}
meta2 = SampleMetadata.from_inputs(inputs2, batch_size=2)
meta.update_shapes_seen(meta2)

# Access individual TensorSpec objects
print("Individual TensorSpec objects:\n")
for locator, tensor_spec in meta.tensor_data:
    print(f"Path: {locator.display_path}")
    print(f"  Shape: {tensor_spec.shape}")
    print(f"  Min Shape: {tensor_spec.min_shape}")
    print(f"  Max Shape: {tensor_spec.max_shape}")
    print(f"  Dtype: {tensor_spec.dtype}")
    print(f"  Has batch axis: {tensor_spec.has_batch_axis()}")
    print(f"  Has dynamic axis: {tensor_spec.has_dynamic_axis()}")
    print(f"  Batch multipliers: {tensor_spec.get_batch_axis_multipliers()}")
```

```text
Individual TensorSpec objects:

Path: features
  Shape: ['batch0', 5]
  Min Shape: [1, 5]
  Max Shape: [2, 5]
  Dtype: torch.float32
  Has batch axis: True
  Has dynamic axis: False
  Batch multipliers: {0: 1}
Path: data
  Shape: ['batch0', 'batch1']
  Min Shape: [1, 10]
  Max Shape: [2, 20]
  Dtype: torch.float32
  Has batch axis: True
  Has dynamic axis: False
  Batch multipliers: {0: 1, 1: 10}
```

### Useful TensorSpec Methods

- **`has_batch_axis()`**: Returns True if the tensor has at least one batch dimension
- **`has_dynamic_axis()`**: Returns True if the tensor has at least one dynamic dimension
- **`get_batch_axis_multipliers()`**: Returns a dict mapping axis index to its batch multiplier
- **`matches(other)`**: Checks if two TensorSpecs are compatible

These methods are used internally by `SampleMetadata` to perform operations like `make_batch()`.

## Practical Example - Complete Workflow

Let's put everything together with a realistic scenario: profiling a model with variable-length sequences (like in NLP tasks).

### Scenario

We have a language model that takes:

- Input IDs with shape `(batch_size, sequence_length)`
- Attention mask with shape `(batch_size, sequence_length)`
- Position IDs with shape `(batch_size, sequence_length)`

We'll profile it with different batch sizes and sequence lengths to learn the dynamic shapes.

```python
# Simulate model profiling
@dataclass
class ModelInputs:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor

# Sample 1: batch_size=1, seq_len=10
sample1_inputs = {
    "inputs": ModelInputs(
        input_ids=torch.randint(0, 1000, (1, 10)),
        attention_mask=torch.ones(1, 10),
        position_ids=torch.arange(10).unsqueeze(0),
    )
}

metadata = SampleMetadata.from_inputs(sample1_inputs, batch_size=1, strict=False)
print("After Sample 1 (batch=1, seq_len=10):")
print(metadata.describe(InfoLevel.FULL))
```

```text
After Sample 1 (batch=1, seq_len=10):
Tensors:
╒═══════════════════════╤══════════════════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path           │ Semantic Path                │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════════════╪══════════════════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
│ inputs.input_ids      │ ('inputs', 'input_ids')      │ [1, 10] │ [1, 10]     │ [1, 10]     │ torch.int64   │
├───────────────────────┼──────────────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ inputs.attention_mask │ ('inputs', 'attention_mask') │ [1, 10] │ [1, 10]     │ [1, 10]     │ torch.float32 │
├───────────────────────┼──────────────────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
│ inputs.position_ids   │ ('inputs', 'position_ids')   │ [1, 10] │ [1, 10]     │ [1, 10]     │ torch.int64   │
╘═══════════════════════╧══════════════════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
```

```python
# Sample 2: batch_size=2, seq_len=15
sample2_inputs = {
    "inputs": ModelInputs(
        input_ids=torch.randint(0, 1000, (2, 15)),
        attention_mask=torch.ones(2, 15),
        position_ids=torch.arange(15).unsqueeze(0).repeat(2, 1),
    )
}

metadata2 = SampleMetadata.from_inputs(sample2_inputs, batch_size=2, strict=False)
metadata.update_shapes_seen(metadata2)

print("After Sample 2 (batch=2, seq_len=15):")
print(metadata.describe(InfoLevel.FULL))

```

```text
After Sample 2 (batch=2, seq_len=15):
Tensors:
╒═══════════════════════╤══════════════════════════════╤════════════════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path           │ Semantic Path                │ Shape              │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════════════╪══════════════════════════════╪════════════════════╪═════════════╪═════════════╪═══════════════╡
│ inputs.input_ids      │ ('inputs', 'input_ids')      │ ['batch0', 'dim1'] │ [1, 10]     │ [2, 15]     │ torch.int64   │
├───────────────────────┼──────────────────────────────┼────────────────────┼─────────────┼─────────────┼───────────────┤
│ inputs.attention_mask │ ('inputs', 'attention_mask') │ ['batch0', 'dim1'] │ [1, 10]     │ [2, 15]     │ torch.float32 │
├───────────────────────┼──────────────────────────────┼────────────────────┼─────────────┼─────────────┼───────────────┤
│ inputs.position_ids   │ ('inputs', 'position_ids')   │ ['batch0', 'dim1'] │ [1, 10]     │ [2, 15]     │ torch.int64   │
╘═══════════════════════╧══════════════════════════════╧════════════════════╧═════════════╧═════════════╧═══════════════╛
```

```python
# Sample 3: batch_size=4, seq_len=20
sample3_inputs = {
    "inputs": ModelInputs(
        input_ids=torch.randint(0, 1000, (4, 20)),
        attention_mask=torch.ones(4, 20),
        position_ids=torch.arange(20).unsqueeze(0).repeat(4, 1),
    )
}

metadata3 = SampleMetadata.from_inputs(sample3_inputs, batch_size=4, strict=False)
metadata.update_shapes_seen(metadata3)

print("After Sample 3 (batch=4, seq_len=20):")
print(metadata.describe(InfoLevel.FULL))

```

```text
After Sample 3 (batch=4, seq_len=20):
Tensors:
╒═══════════════════════╤══════════════════════════════╤════════════════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path           │ Semantic Path                │ Shape              │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════════════╪══════════════════════════════╪════════════════════╪═════════════╪═════════════╪═══════════════╡
│ inputs.input_ids      │ ('inputs', 'input_ids')      │ ['batch0', 'dim1'] │ [1, 10]     │ [4, 20]     │ torch.int64   │
├───────────────────────┼──────────────────────────────┼────────────────────┼─────────────┼─────────────┼───────────────┤
│ inputs.attention_mask │ ('inputs', 'attention_mask') │ ['batch0', 'dim1'] │ [1, 10]     │ [4, 20]     │ torch.float32 │
├───────────────────────┼──────────────────────────────┼────────────────────┼─────────────┼─────────────┼───────────────┤
│ inputs.position_ids   │ ('inputs', 'position_ids')   │ ['batch0', 'dim1'] │ [1, 10]     │ [4, 20]     │ torch.int64   │
╘═══════════════════════╧══════════════════════════════╧════════════════════╧═════════════╧═════════════╧═══════════════╛
```

### Analysis

After observing three samples with different batch sizes and sequence lengths:

- **First dimension**: Identified as `batch0` because it scaled proportionally (1→2→4)
- **Second dimension**: Identified as `dim1` because it varied dynamically (10→15→20)
- **Min/Max ranges**: Captured the observed ranges for both dimensions

This information can now be used by optimization backends to compile efficient code for these dynamic shapes.

```python
# Now we can create inputs for any batch size!
test_inputs = {
    "inputs": ModelInputs(
        input_ids=torch.randint(0, 1000, (2, 12)),
        attention_mask=torch.ones(2, 12),
        position_ids=torch.arange(12).unsqueeze(0).repeat(2, 1),
    )
}

print("Original test input shapes:")
print(f"  input_ids: {test_inputs['inputs'].input_ids.shape}")
print(f"  attention_mask: {test_inputs['inputs'].attention_mask.shape}")
print(f"  position_ids: {test_inputs['inputs'].position_ids.shape}")
print()

# Scale to batch size 8
scaled_inputs = metadata.make_batch(test_inputs, batch_size=8)

print("After scaling to batch_size=8:")
print(f"  input_ids: {scaled_inputs['inputs'].input_ids.shape}")
print(f"  attention_mask: {scaled_inputs['inputs'].attention_mask.shape}")
print(f"  position_ids: {scaled_inputs['inputs'].position_ids.shape}")
print("\nNote: Batch dimension scaled to 8, but sequence length (dim1) remained at 12")

```

```text
Original test input shapes:
  input_ids: torch.Size([2, 12])
  attention_mask: torch.Size([2, 12])
  position_ids: torch.Size([2, 12])

After scaling to batch_size=8:
  input_ids: torch.Size([8, 12])
  attention_mask: torch.Size([8, 12])
  position_ids: torch.Size([8, 12])

Note: Batch dimension scaled to 8, but sequence length (dim1) remained at 12
```

## Summary

### Key Takeaways

1. **Purpose**: `SampleMetadata` captures and tracks metadata about tensors in complex data structures, enabling model optimization and dynamic batching.

2. **Creation**: Use `SampleMetadata.from_inputs(inputs, strict=bool)` with inputs keyed by forward parameter name.

3. **Strict Mode**: Controls whether only tensors (`strict=False`) or all data types (`strict=True`) are tracked.

4. **Nested Structures**: Automatically handles tuples, lists, dicts, and dataclasses using Locators.

5. **InfoLevel**: Three display modes (SHORT, MEDIUM, FULL) provide different levels of detail.

6. **Dynamic Shape Learning**: `update_shapes_seen()` learns about batch axes and dynamic dimensions by observing multiple samples.

7. **Batch Manipulation**: `make_batch()` can scale tensors to any batch size based on learned batch axis multipliers.

8. **TensorSpec**: The underlying representation of each tensor, containing shape, dtype, and batch information.

### Use in AI-Tune Pipeline

`SampleMetadata` is a fundamental building block in the AITune library, used by:

- **RecordingModule**: Captures input/output metadata during profiling
- **Backends**: Use metadata to configure optimized execution (TensorRT, TorchScript, etc.)
- **Graph Compilation**: Enables the creation of optimized graphs for dynamic shapes

### Source Code

For more details, see:

- `aitune/torch/module/sample_metadata.py`
- `aitune/torch/module/tensor_spec.py`
- `aitune/torch/module/locator.py`

If you would like to tinker with `SampleMetadata`, you can find this example in `notebooks/sample_metadata_walkthrough.ipynb`.
