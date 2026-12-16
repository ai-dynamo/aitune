---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# AITune API inventory

Read [API design](api_design.md) first. See the [backend source index](backend_inventory.md) for implementations and guides.
The [docs update skill](../../.claude/skills/aitune-docs-update/SKILL.md) describes how to refresh this inventory from source.
This index covers package `__all__` declarations, including internal packages, then selected workflow types.
An export alone does not guarantee compatibility. Follow the source links for behavior.
Classes list declared methods, fields and abstract hooks. Follow base classes for inherited members.
For generated constructors, use the field declarations and decorators in the source.

## `aitune.torch`

### [`aitune_cache_dir`](../../aitune/torch/config.py#L33)

```python
aitune_cache_dir() -> Path
```

### [`config`](../../aitune/torch/config.py#L136)

```python
config = AITuneConfig()
```

### [`jit_config`](../../aitune/torch/jit/config.py#L85)

```python
jit_config = Config()
```

### [`inspect`](../../aitune/torch/inspecting/inspecting.py#L37)

```python
inspect(obj: Callable | torch.nn.Module, dataset: DatasetLike | DataLoaderFactory | torch.Tensor, inference_function: Callable | None=None, number_of_iterations: int=DEFAULT_INSPECT_ITERATIONS, warmup_iterations: int=DEFAULT_WARMUP_ITERATIONS, min_depth: int=0, max_depth: int=5, call_tree: bool=False, max_timing_depth: int | None=1) -> InspectedModulesInfo
```

### [`wrap`](../../aitune/torch/inspecting/wrapping.py#L28)

```python
wrap(obj: T, modules: list[ModuleInfo], strategy: StrategyOption | None=None, strategies: StrategyList | StrategyMap | None=None) -> T | Module
```

### [`tune`](../../aitune/torch/tuning.py#L37)

```python
@annotate(color='yellow') tune(func: Callable, dataset: DatasetLike | DataLoaderFactory | torch.Tensor, batch_sizes: list[int] | None=None, max_num_batches_per_batch_size: int | None=None, device: str | torch.device | None=None, dry_run: bool=False, disable_external_logging: bool=False, clear_cache: bool=False, ignore_failing_modules: bool=True) -> None
```

### [`load`](../../aitune/torch/tuning.py#L171)

```python
load(module: T, path: str | Path, storage: Storage | None=None, device_map: dict[str, torch.device] | None=None, disable_external_logging: bool=True) -> T | Module
```

### [`save`](../../aitune/torch/tuning.py#L129)

```python
save(module: torch.nn.Module | Module | Callable[..., Any], path: str | Path, storage: Storage | None=None) -> None
```

### [`snapshot_tuning_data`](../../aitune/torch/tune_data/reporting.py#L75)

```python
snapshot_tuning_data(path: Path | None=None) -> Path | None
```

### [`ONNXExportPatch`](../../aitune/torch/libs/exporting/patches/onnx/registry.py#L29)

```python
@dataclass(frozen=True)
class ONNXExportPatch
    name: str
    symbolics: Mapping[str, tuple[Callable, int]] = field(default_factory=dict)
    translations: Callable[[], dict[Callable, Callable]] | None = None
    onnx_rewrite: Callable[[ir.Model], None] | None = None
```

### [`register_onnx_export_patch`](../../aitune/torch/libs/exporting/patches/onnx/registry.py#L56)

```python
register_onnx_export_patch(patch: ONNXExportPatch) -> None
```

### [`ModuleFunctionKernelProfiler`](../../aitune/torch/kernel_forge/module_function_kernel_profiler.py#L82)

```python
class ModuleFunctionKernelProfiler
    __init__(self, function_names: set[str] | None=None)
    profile(self, function: Callable, data: Sequence[Sample] | None=None, *, module: nn.Module | None=None, warmup_iterations: int=3) -> tuple[pd.DataFrame, dict[str, FunctionData]]
    describe_results(self, profiling_df: pd.DataFrame, function_data: dict[str, FunctionData], top_k: int=10) -> pd.DataFrame
    get_functions_to_patch(self, module=F) -> list[tuple[str, Any]]
```

### [`PerformanceProfile`](../../aitune/torch/performance/profile.py#L28)

```python
@dataclass(frozen=True)
class PerformanceProfile
    data: dict[str, Any]
    trace_file: Path | None = None
    markdown(self, options: Any | None=None) -> str
```

### [`profile`](../../aitune/torch/performance/profile.py#L41)

```python
profile(obj: Any, input_data: Any, *, inference_function: Callable | None=None, warmup_runs: int=3, measured_runs: int=10, trace_file: str | Path | None=None) -> PerformanceProfile
```

### [`CallNode`](../../aitune/torch/call_tree/nodes.py#L144)

```python
@dataclass
class CallNode
    path: CallPath
    label: str
    owner_class: str
    method: str
    module: nn.Module | None = None
    total_bytes_in: int = 0
    total_bytes_out: int = 0
    signatures: list[CallSignature] = field(default_factory=list)
    children: list[CallPath] = field(default_factory=list)
    first_seen: int = 0
    inside_compiled_part: bool = False
    @property calls_per_sample(self) -> list[int]
    @property time_ms_per_sample(self) -> list[float] | None
    @property total_time_ms(self) -> float | None
    calls_passing(self, name: str, side: Literal['inputs', 'outputs']='inputs') -> list[int]
    shapes(self, name: str, side: Literal['inputs', 'outputs']='inputs') -> list[tuple[int, ...]]
    @property total_calls(self) -> int
    @property parent_path(self) -> CallPath
    @functools.cached_property path_str(self) -> str
```

### [`CallTree`](../../aitune/torch/call_tree/call_tree.py#L48)

```python
@dataclass
class CallTree
    nodes: dict[CallPath, CallNode] = field(default_factory=dict)
    samples: list[Sample] = field(default_factory=list)
    weight_accesses: dict[str, set[WeightAccess]] = field(default_factory=dict)
    modules: list[tuple[str, nn.Module]] = field(default_factory=list)
    @property roots(self) -> list[CallNode]
    @property total_time_ms(self) -> float
    descendants(self, node: CallNode) -> list[CallNode]
    nodes_of(self, module: nn.Module, method: str='forward') -> list[CallNode]
    copy(self) -> 'CallTree'
    find(self, text: str) -> list[CallNode]
    to_dict(self) -> dict[str, Any]
```

### [`SharedWeight`](../../aitune/torch/call_tree/weights/sharing.py#L32)

```python
@dataclass
class SharedWeight
    name: str
    aliases: list[str] = field(default_factory=list)
    bytes: int = 0
    accesses: list[WeightAccess] = field(default_factory=list)
```

### [`WeightAccess`](../../aitune/torch/call_tree/weights/accesses.py#L71)

```python
class WeightAccess(NamedTuple)
    by: str
    kind: Literal['read', 'device', 'move']
```

### [`Module`](../../aitune/torch/module/wrapper_module.py#L58)

```python
class Module(wrapt.CallableObjectProxy)
    TYPE_KEY = 'type'
    NAME_KEY = 'name'
    KEPT_ON_DEVICE_KEY = 'kept_on_device'
    DYNAMIC_SHAPES_KEY = 'dynamic_shapes'
    TUNED_MODULE_KEY = 'tuned_module'
    __init__(self, module: torch.nn.Module, name: str | None=None, strategy: StrategyOption | None=None, strategies: StrategyList | StrategyMap | None=None, dynamic_shapes: DynamicShapes | None=None)
    @property name(self) -> str
    @property cache_dir(self) -> Path
    @property device(self) -> torch.device | None
    @property graph_specs(self) -> list[GraphSpec]
    @property state(self) -> ModuleState
    @property module(self)
    enable_passthrough(self, force: bool=False)
    enable_recording(self, force: bool=False)
    activate(self)
    deactivate(self)
    artifact(self) -> DeploymentArtifact
    @staticmethod is_state_dict_valid(state_dict: dict)
    @staticmethod from_dict(module: torch.nn.Module, state_dict: dict, device: torch.device | None=None)
    to_dict(self, *args, destination=None, prefix='', keep_vars=False)
    state_dict = to_dict
    tune(self, device: str | torch.device | None=None, strategy: StrategyOption | None=None, dry_run: bool=False)
    set_proxy_forward(self, forward: Callable) -> None
```

### [`DynamicDim`](../../aitune/torch/dynamic_shapes.py#L14)

```python
@dataclass(frozen=True, slots=True)
class DynamicDim
    name: str
    min: int
    max: int
    opt: int | None = None
    to_dict(self) -> dict[str, Any]
```

### [`BatchDim`](../../aitune/torch/dynamic_shapes.py#L50)

```python
@dataclass(frozen=True, slots=True)
class BatchDim(DynamicDim)
```

### [`PatchedModule`](../../aitune/torch/jit/patched_module.py#L81)

```python
class PatchedModule
    stack: ClassVar[deque['PatchedModule']] = deque()
    heads: ClassVar[list['PatchedModule']] = []
    history: ClassVar[list[str]] = []
    patched_classes: ClassVar[Counter[str]] = Counter()
    fq_name_counter: ClassVar[Counter[str]] = Counter()
    attempted_tuning: ClassVar[bool] = False
    deferred_tuning_enabled: ClassVar[bool] = False
    module_counter: ClassVar[int] = 0
    tuned_devices: ClassVar[dict[torch.nn.Module, torch.device]] = {}
    __init__(self, module: torch.nn.Module)
    @property fq_name(self) -> str
    try_tune(self)
    @annotate(name='tune', color='yellow') tune(self)
    inspection_report(self) -> ModuleInspectionReport
    inspection_subtree_reports(self) -> list[ModuleInspectionReport]
    @property cache_dir(self) -> Path
    @staticmethod print_hierarchy(sink=print)
    @staticmethod print_history(sink=print)
    @staticmethod reset()
    @staticmethod on_python_exit()
```

### [`TuneStrategy`](../../aitune/torch/tune_strategy/tune_strategy.py#L34)

```python
class TuneStrategy(ABC)
    __init__(self, sink: Callable | None=None, profiling_config: ProfilingConfig | None=None)
    calibrates(self) -> bool
    tune_dry_run(self, module: nn.Module, name: str, graph_spec: GraphSpec, samples: SampleStore, device: torch.device, cache_dir: Path)
    describe(self) -> str
    tune(self, module: nn.Module, name: str, graph_spec: GraphSpec, samples: SampleStore, device: torch.device, cache_dir: Path) -> Backend
    check_correctness(self, backend: Backend, name: str, graph_spec: GraphSpec, samples: SampleStore)
    enable_correctness_check(self, enable: bool=True) -> 'TuneStrategy'
    clone(self) -> 'TuneStrategy'
    @abstractmethod to_json_dict(self) -> dict[str, Any]
    @abstractmethod _tune(self, module: nn.Module, name: str, graph_spec: GraphSpec, samples: SampleStore, device: torch.device, cache_dir: Path) -> Backend
    @abstractmethod _describe_parts(self) -> list[str]
```

### [`OneBackendStrategy`](../../aitune/torch/tune_strategy/one_backend_strategy.py#L18)

```python
class OneBackendStrategy(PerformanceValidationMixin, FindMaxBatchSizeMixin)
    __init__(self, backend: Backend, **kwargs)
    calibrates(self) -> bool
    to_json_dict(self) -> dict[str, Any]
```

### [`Constraint`](../../aitune/torch/tune_strategy/resolver.py#L37)

```python
class Constraint(BaseModel)
    model_config = ConfigDict(frozen=True, extra='forbid')
    metric: Objective
    relation: Relation
    value: PositiveFloat
    unit: Unit = 'ms'
    @classmethod max_latency_ms(cls, milliseconds: float) -> Self
```

### [`FirstWinsStrategy`](../../aitune/torch/tune_strategy/first_wins_strategy.py#L19)

```python
class FirstWinsStrategy(PerformanceValidationMixin, MultiBackendStrategy)
    __init__(self, backends: list[Backend], **kwargs)
    to_json_dict(self) -> dict[str, Any]
```

### [`LatencyBudgetStrategy`](../../aitune/torch/tune_strategy/latency_budget_strategy.py#L90)

```python
class LatencyBudgetStrategy(ProfilingTuneStrategy)
    __init__(self, latency_budget_ms: float, *args, **kwargs)
    to_json_dict(self) -> dict[str, Any]
```

### [`MaxThroughputStrategy`](../../aitune/torch/tune_strategy/max_throughput_strategy.py#L54)

```python
class MaxThroughputStrategy(ProfilingTuneStrategy)
```

### [`MinLatencyStrategy`](../../aitune/torch/tune_strategy/min_latency_strategy.py#L33)

```python
class MinLatencyStrategy(ProfilingTuneStrategy)
    __init__(self, *args, **kwargs)
```

### [`PerformanceValidationMode`](../../aitune/torch/tune_strategy/performance_validation.py#L8)

```python
class PerformanceValidationMode(str, Enum)
    ENABLED = 'enabled'
    DIAGNOSTIC = 'diagnostic'
    DISABLED = 'disabled'
```

### [`resolve_strategy`](../../aitune/torch/tune_strategy/resolver.py#L140)

```python
@validate_call resolve_strategy(*, objective: Objective='throughput', compilation: Compilation='any', constraints: Sequence[Constraint]=()) -> DynamicTuneStrategy
```

### [`LocalTorchStorage`](../../aitune/torch/checkpoint/local_torch_storage.py#L23)

```python
class LocalTorchStorage(Storage)
    __init__(self, base_folder: str | Path='checkpoints', compress_checkpoint: bool=True, overwrite_checkpoint_on_tune: bool=True, remove_checkpoint_after_tune: bool=False, sha_type: Literal['256', '512']='256')
```

### [`DataLoaderFactory`](../../aitune/torch/dataloader.py#L67)

```python
class DataLoaderFactory
    dataset: DatasetLike
    collate_fn: Callable | None = None
    num_workers: int = 0
    __init__(self, dataset: DatasetLike, collate_fn: Callable | None=None, num_workers: int=0)
    create_dataloader(self, batch_size: int) -> torch.utils.data.DataLoader
```

### [`patch_for_jit_tuning`](../../aitune/torch/jit/patcher.py#L182)

```python
patch_for_jit_tuning(func: Callable[..., T]) -> Callable[..., T]
```

## `aitune`

### [`__version__`](../../aitune/__version__.py#L7)

```python
__version__ = version('aitune')
```

## `aitune.dynamo`

### [`DynamoWorker`](../../aitune/dynamo/worker.py#L64)

```python
class DynamoWorker
    namespace: str = 'aitune'
    component: str = 'backend'
    endpoint_name: str = 'generate'
    setup(self) -> None
    warmup(self) -> None
    async on_ready(self, runtime: Any, endpoint: Any) -> None
    async serve(self, request: Any) -> AsyncGenerator[Any, None]
    run(self, enable_nats: bool=False) -> None
```

### [`DynamoWorkerConfig`](../../aitune/dynamo/worker.py#L33)

```python
@dataclass
class DynamoWorkerConfig
    type: Modality
    model_path: str
    mapping: Callable | None = None
    namespace: str = 'aitune'
    component: str = 'backend'
    endpoint: str = 'generate'
    enable_nats: bool = False
    model_name: str | None = None
```

### [`dynamo_worker`](../../aitune/dynamo/worker.py#L122)

```python
dynamo_worker(model_or_fn: nn.Module | Callable, config: DynamoWorkerConfig, *, setup: Callable[[], None] | None=None, warmup: Callable[[], None] | None=None) -> None
```

## `aitune.records`

### [`BoundedTensorSpec`](../../aitune/records/shapes.py#L20)

```python
@dataclass(frozen=True, slots=True, kw_only=True)
class BoundedTensorSpec
    name: str
    dtype: DType
    min_shape: tuple[int, ...]
    max_shape: tuple[int, ...]
    batch_axis: int | None = 0
    @property min_batch_size(self) -> int | None
    @property max_batch_size(self) -> int | None
```

### [`DType`](../../aitune/records/dtypes.py#L8)

```python
class DType(Enum)
    BOOL = 'bool'
    UINT8 = 'uint8'
    INT8 = 'int8'
    INT16 = 'int16'
    INT32 = 'int32'
    INT64 = 'int64'
    BFLOAT16 = 'bfloat16'
    FLOAT16 = 'float16'
    FLOAT32 = 'float32'
    FLOAT64 = 'float64'
```

### [`DeploymentArtifact`](../../aitune/records/artifact.py#L148)

```python
@dataclass(frozen=True, kw_only=True)
class DeploymentArtifact
    model: ModelFiles
    inputs: tuple[BoundedTensorSpec, ...]
    outputs: tuple[BoundedTensorSpec, ...]
    runtime: RuntimeConfig
    sample_inputs: tuple[TensorSample, ...] = ()
    @property input_names(self) -> tuple[str, ...]
    @property output_names(self) -> tuple[str, ...]
    @property max_batch_size(self) -> int | None
```

### [`ModelFiles`](../../aitune/records/artifact.py#L17)

```python
@dataclass(frozen=True, kw_only=True)
class ModelFiles
    format: str
    path: Path
    additional_files: tuple[Path, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    @property files(self) -> tuple[Path, ...]
    export_files(self, path: str | os.PathLike[str]) -> Path
```

### [`RuntimeConfig`](../../aitune/records/artifact.py#L103)

```python
@dataclass(frozen=True, kw_only=True)
class RuntimeConfig
    name: str
    options: Mapping[str, Any] = field(default_factory=dict)
```

### [`TensorSample`](../../aitune/records/artifact.py#L123)

```python
@dataclass(frozen=True, kw_only=True)
class TensorSample
    name: str
    shape: tuple[int, ...]
    values: tuple[bool | int | float, ...]
    to_dict(self) -> dict[str, Any]
    @classmethod from_dict(cls, data: Mapping[str, Any]) -> 'TensorSample'
```

## `aitune.torch.backend`

### [`ArtifactPath`](../../aitune/torch/checkpoint/artifact.py#L10)

```python
@dataclass(frozen=True, init=False)
class ArtifactPath
    root: Path
    relative_path: Path
    __init__(self, root: str | Path, relative_path: str | Path) -> None
    @property path(self) -> Path
    @classmethod from_existing(cls, path: str | Path, *, root: str | Path) -> 'ArtifactPath'
```

### [`Backend`](../../aitune/torch/backend/backend.py#L189)

```python
@with_backend_context
class Backend(ABC, Generic[ConfigType])
    __init__(self, config: ConfigType=None)
    @annotate(color='orange') build(self, module: nn.Module, graph_spec: GraphSpec, samples: SampleStore, device: torch.device, cache_dir: Path, log_file: Path | None=None) -> Self
    @annotate(color='cyan') activate(self)
    @annotate(color='red') deactivate(self)
    @annotate(color='cyan') deploy(self, device: torch.device | None)
    @annotate(color='green') infer(self, *args: Any, **kwargs: Any) -> Any
    artifact(self) -> DeploymentArtifact
    @abstractmethod key(self) -> str
    @abstractmethod describe(self) -> str
    calibrates(self) -> bool
    @abstractmethod to_dict(self) -> dict[str, Any]
    @classmethod @abstractmethod from_dict(cls, module: torch.nn.Module | None, state_dict: dict) -> Self
    @property name(self) -> str
    @property device(self) -> torch.device
    @property build_mode(self) -> BuildMode
    @property is_active(self) -> bool
    @abstractmethod _build(self, module: nn.Module, graph_spec: GraphSpec, samples: SampleStore, cache_dir: Path) -> Self
    @abstractmethod _activate(self)
    @abstractmethod _deactivate(self)
    @abstractmethod _deploy(self)
    @abstractmethod _infer(self, *args, **kwargs)
```

### [`BuildMode`](../../aitune/torch/backend/backend.py#L115)

```python
class BuildMode(str, Enum)
    AHEAD_OF_TIME = 'ahead_of_time'
    JUST_IN_TIME = 'just_in_time'
```

### [`ExecutionMode`](../../aitune/torch/backend/backend.py#L101)

```python
class ExecutionMode(str, Enum)
    SINGLE_GPU = 'single_gpu'
    MULTI_GPU = 'multi_gpu'
```

### [`ModuleFormat`](../../aitune/torch/backend/backend.py#L108)

```python
class ModuleFormat(str, Enum)
    TORCH = 'torch'
    ONNX = 'onnx'
```

### [`TensorRTProfileMode`](../../aitune/torch/backend/tensorrt/tensorrt_backend.py#L74)

```python
class TensorRTProfileMode(Enum)
    SINGLE = 'single'
    SAMPLES_USED = 'samples_used'
```

### [`KernelSelectorBackend`](../../aitune/torch/backend/kernel_selector_backend.py#L154)

```python
class KernelSelectorBackend(Backend[KernelSelectorBackendConfig | None])
    STATE_TYPE = 'type'
    STATE_VERSION = 'version'
    STATE_DEVICE = 'device'
    STATE_KERNEL_PLAN = 'kernel_plan'
    STATE_DELEGATE_BACKEND = 'delegate_backend'
    state_version = 1
    __init__(self, config: KernelSelectorBackendConfig | None=None, delegate_backend: Backend | None=None) -> None
    key(self) -> str
    describe(self) -> str
    calibrates(self) -> bool
    artifact(self) -> DeploymentArtifact
    to_dict(self) -> dict[str, Any]
    @classmethod from_dict(cls, module: nn.Module | None, state_dict: dict) -> 'KernelSelectorBackend'
```

### [`KernelSelectorBackendConfig`](../../aitune/torch/backend/kernel_selector_backend.py#L53)

```python
@dataclass
class KernelSelectorBackendConfig(BackendConfig)
    kernel_providers: KernelProvider | list[KernelProvider] | None = field(default_factory=_default_kernel_providers)
    kernel_generators: KernelGenerator | list[KernelGenerator] | None = None
    provider_min_time_share_percent: float = 0.0
    generator_min_time_share_percent: float = 10.0
    generation_timeout: float = AITUNE_KERNEL_GENERATION_TIMEOUT
    describe(self) -> str
    @classmethod from_dict(cls, data: dict) -> 'KernelSelectorBackendConfig'
    to_dict(self) -> dict[str, Any]
```

### [`ONNXAutoCastConfig`](../../aitune/torch/backend/tensorrt/onnx_autocast.py#L33)

```python
@dataclass
class ONNXAutoCastConfig
    precision: MixedPrecision = 'fp16'
    keep_io_types: bool = True
    @classmethod from_dict(cls, state_dict: dict)
```

### [`ONNXExecutionProvider`](../../aitune/torch/backend/onnx_runtime_backend.py#L35)

```python
class ONNXExecutionProvider(str, Enum)
    CUDA = 'cuda'
    TENSORRT = 'tensorrt'
```

### [`ONNXQuantizationConfig`](../../aitune/torch/backend/tensorrt/onnx_quantization.py#L56)

```python
@dataclass
class ONNXQuantizationConfig
    precision: QuantizationPrecision
    calibration_method: CalibrationMethod | None = None
    use_model_opt_post_processing: bool = False
    modelopt_kwargs: dict[str, Any] = field(default_factory=dict)
    validate_modelopt_kwargs(self) -> None
    @classmethod from_dict(cls, state_dict: dict)
```

### [`ONNXRuntimeBackend`](../../aitune/torch/backend/onnx_runtime_backend.py#L128)

```python
class ONNXRuntimeBackend(Backend[ONNXRuntimeBackendConfig])
    STATE_TYPE = 'type'
    STATE_ONNX_MODEL_PATH = 'onnx_model_path'
    STATE_ONNX_DATA_PATH = 'onnx_data_path'
    STATE_DEVICE = 'device'
    STATE_CONFIG = 'config'
    STATE_GRAPH_SPEC = 'graph_spec'
    STATE_SAMPLES = 'samples'
    STATE_EXTERNAL_DATA_PATHS = 'external_data_paths'
    __init__(self, config: ONNXRuntimeBackendConfig | None=None)
    key(self) -> str
    describe(self) -> str
    artifact(self) -> DeploymentArtifact
    to_dict(self) -> dict
    @classmethod from_dict(cls, module: nn.Module | None, state_dict: dict) -> 'ONNXRuntimeBackend'
```

### [`ONNXRuntimeBackendConfig`](../../aitune/torch/backend/onnx_runtime_backend.py#L83)

```python
@dataclass
class ONNXRuntimeBackendConfig(BackendConfig)
    use_dynamo: bool = True
    execution_provider: ONNXExecutionProvider | None = None
    opset_version: int | None = None
    @classmethod from_dict(cls, data: dict) -> 'ONNXRuntimeBackendConfig'
```

### [`TensorRTBackend`](../../aitune/torch/backend/tensorrt/tensorrt_backend.py#L193)

```python
class TensorRTBackend(Backend[TensorRTBackendConfig])
    STATE_TYPE = 'type'
    STATE_ENGINE_PATH = 'engine_path'
    STATE_TRT_OPTIMIZATION_PROFILES_PATH = 'trt_optimization_profiles_path'
    STATE_GRAPH_SPEC = 'graph_spec'
    STATE_DEVICE = 'device'
    STATE_QUANTIZATION_CONFIG = 'quantization_config'
    STATE_CONFIG = 'config'
    STATE_USE_CUDA_GRAPHS = 'use_cuda_graphs'
    STATE_SAMPLES = 'samples'
    __init__(self, config: TensorRTBackendConfig | None=None)
    key(self) -> str
    describe(self) -> str
    calibrates(self) -> bool
    artifact(self) -> DeploymentArtifact
    get_profiles(self, graph_spec: GraphSpec, samples: Sequence[Sample]) -> list[Profile]
    to_dict(self)
    @classmethod from_dict(cls, module: torch.nn.Module | None, state_dict: dict)
```

### [`TensorRTBackendConfig`](../../aitune/torch/backend/tensorrt/tensorrt_backend.py#L87)

```python
@dataclass
class TensorRTBackendConfig(BackendConfig)
    use_dynamo: bool = True
    workspace_size: int | None = None
    opset_version: int | None = None
    optimization_level: int | None = None
    compatibility_level: int | None = None
    timing_cache: Path | None = None
    profiles: TensorRTProfileMode | list[TensorRTProfile] = TensorRTProfileMode.SINGLE
    device: str = 'cuda'
    quantization_config: ONNXAutoCastConfig | ONNXQuantizationConfig | TorchQuantizationConfig | None = None
    enable_tf32: bool = True
    use_cuda_graphs: bool = True
    max_cuda_graphs: int = 8
    cuda_graph_cache_policy: CudaGraphCachePolicy = 'lfu'
    @classmethod from_dict(cls, data: dict) -> 'TensorRTBackendConfig'
    @classmethod profiles_from_dict(cls, data: str | list[dict]) -> TensorRTProfileMode | list[TensorRTProfile]
    @classmethod quantization_config_from_dict(cls, data: dict) -> ONNXAutoCastConfig | ONNXQuantizationConfig | TorchQuantizationConfig
    to_dict(self) -> dict
```

### [`TensorRTProfile`](../../aitune/torch/backend/tensorrt/tensorrt_profile.py#L16)

```python
class TensorRTProfile
    __init__(self)
    add_input_shape(self, path: ForwardInputPath, min_shape: tuple[int, ...], opt_shape: tuple[int, ...], max_shape: tuple[int, ...]) -> 'TensorRTProfile'
    @property profile(self) -> Profile
    to_dict(self) -> dict
    @classmethod from_dict(cls, data: dict) -> 'TensorRTProfile'
    @classmethod profile_to_dict(cls, profile: Profile) -> dict
```

### [`TorchInductorAotBackend`](../../aitune/torch/backend/torch_inductor_aot_backend.py#L56)

```python
class TorchInductorAotBackend(Backend[TorchInductorAotBackendConfig])
    STATE_TYPE = 'type'
    STATE_COMPILED_MODEL_PATH = 'compiled_model_path'
    STATE_DEVICE = 'device'
    STATE_GRAPH_SPEC = 'graph_spec'
    STATE_PT2_CALL_CONTRACT = 'pt2_call_contract'
    STATE_SAMPLES = 'samples'
    __init__(self, config: TorchInductorAotBackendConfig | None=None)
    key(self) -> str
    describe(self) -> str
    artifact(self) -> DeploymentArtifact
    to_dict(self) -> dict
    @classmethod from_dict(cls, module: nn.Module | None, state_dict: dict) -> 'TorchInductorAotBackend'
```

### [`TorchInductorAotBackendConfig`](../../aitune/torch/backend/torch_inductor_aot_backend.py#L43)

```python
@dataclass
class TorchInductorAotBackendConfig(BackendConfig)
    inductor_configs: dict[str, Any] | None = None
```

### [`TorchInductorJitBackend`](../../aitune/torch/backend/torch_inductor_jit_backend.py#L94)

```python
class TorchInductorJitBackend(Backend[TorchInductorJitBackendConfig])
    STATE_TYPE = 'type'
    STATE_CONFIG = 'config'
    STATE_ORIG_MODULE = 'orig_module'
    STATE_SAMPLES = 'samples'
    STATE_OUTPUT_DTYPE = 'output_dtype'
    STATE_DEVICE = 'device'
    STATE_COMPILE_DYNAMIC = 'compile_dynamic'
    __init__(self, config: TorchInductorJitBackendConfig | None=None)
    key(self) -> str
    describe(self) -> str
    to_dict(self)
    @classmethod from_dict(cls, module: torch.nn.Module | None, state_dict: dict)
```

### [`TorchInductorJitBackendConfig`](../../aitune/torch/backend/torch_inductor_jit_backend.py#L25)

```python
@dataclass
class TorchInductorJitBackendConfig(BackendConfig)
    fullgraph: bool = False
    dynamic: bool | None = None
    mode: TorchCompileMode | None = None
    options: dict[str, str | int | bool] | None = None
    autocast_enabled: bool = False
    autocast_dtype: torch.dtype | None = None
```

### [`TorchAOBackend`](../../aitune/torch/backend/torchao_backend.py#L201)

```python
class TorchAOBackend(Backend[TorchAOBackendConfig])
    STATE_TYPE = 'type'
    STATE_CONFIG = 'config'
    STATE_ORIG_MODULE = 'orig_module'
    STATE_SAMPLES = 'samples'
    STATE_DEVICE = 'device'
    STATE_COMPILE_DYNAMIC = 'compile_dynamic'
    __init__(self, config: TorchAOBackendConfig | None=None)
    key(self) -> str
    describe(self) -> str
    to_dict(self)
    @classmethod from_dict(cls, module: torch.nn.Module | None, state_dict: dict)
```

### [`TorchAOBackendConfig`](../../aitune/torch/backend/torchao_backend.py#L77)

```python
@dataclass
class TorchAOBackendConfig(BackendConfig)
    fullgraph: bool = False
    dynamic: bool | None = None
    mode: TorchCompileMode | None = 'max-autotune'
    quantization: QuantizationType | None = None
    quantization_config: AOBaseConfig | None = None
    filter_fn: Callable[[nn.Module, str], bool] | None = None
    key(self) -> str
    describe(self) -> str
    to_dict(self)
    @classmethod from_dict(cls, data: dict) -> 'TorchAOBackendConfig'
```

### [`TorchEagerBackend`](../../aitune/torch/backend/torch_eager.py#L34)

```python
class TorchEagerBackend(Backend[TorchEagerBackendConfig])
    STATE_TYPE = 'type'
    STATE_CONFIG = 'config'
    STATE_ORIG_MODULE = 'orig_module'
    STATE_DEVICE = 'device'
    STATE_OUTPUT_DTYPE = 'output_dtype'
    __init__(self, config: TorchEagerBackendConfig | None=None)
    key(self) -> str
    describe(self) -> str
    to_dict(self)
    @classmethod from_dict(cls, module: torch.nn.Module | None, state_dict: dict)
```

### [`TorchEagerBackendConfig`](../../aitune/torch/backend/torch_eager.py#L22)

```python
@dataclass
class TorchEagerBackendConfig(BackendConfig)
    autocast_enabled: bool = False
    autocast_dtype: torch.dtype | None = None
```

### [`TorchTensorRTAotBackend`](../../aitune/torch/backend/torch_tensorrt_aot_backend.py#L130)

```python
class TorchTensorRTAotBackend(Backend[TorchTensorRTAotBackendConfig])
    STATE_TYPE = 'type'
    EXPORTED_MODEL_PATH_KEY = 'exported_model_path'
    STATE_DEVICE = 'device'
    STATE_GRAPH_SPEC = 'graph_spec'
    __init__(self, config: TorchTensorRTAotBackendConfig | None=None)
    key(self) -> str
    describe(self) -> str
    to_dict(self) -> dict
    @classmethod from_dict(cls, module: torch.nn.Module | None, state_dict: dict) -> 'TorchTensorRTAotBackend'
```

### [`TorchTensorRTAotBackendConfig`](../../aitune/torch/backend/torch_tensorrt_aot_backend.py#L82)

```python
@dataclass
class TorchTensorRTAotBackendConfig(BackendConfig)
    compile_config: TorchTensorRTConfig = field(default_factory=TorchTensorRTConfig)
    pickle_protocol: int = 5
    describe(self) -> str
    to_dict(self)
    @classmethod from_dict(cls, data: dict) -> 'TorchTensorRTAotBackendConfig'
```

### [`TorchTensorRTConfig`](../../aitune/torch/backend/torch_tensorrt_jit_backend.py#L27)

```python
from torch_tensorrt.dynamo import CompilationSettings as TorchTensorRTConfig  # Optional dependency. See source for fallback.
```

### [`TorchTensorRTJitBackend`](../../aitune/torch/backend/torch_tensorrt_jit_backend.py#L116)

```python
class TorchTensorRTJitBackend(Backend[TorchTensorRTJitBackendConfig])
    STATE_TYPE = 'type'
    STATE_CONFIG = 'config'
    STATE_ORIG_MODULE = 'orig_module'
    STATE_SAMPLES = 'samples'
    STATE_DEVICE = 'device'
    STATE_COMPILE_DYNAMIC = 'compile_dynamic'
    __init__(self, config: TorchTensorRTJitBackendConfig | None=None)
    key(self) -> str
    describe(self) -> str
    to_dict(self)
    @classmethod from_dict(cls, module: torch.nn.Module | None, state_dict: dict)
```

### [`TorchTensorRTJitBackendConfig`](../../aitune/torch/backend/torch_tensorrt_jit_backend.py#L59)

```python
@dataclass
class TorchTensorRTJitBackendConfig(BackendConfig)
    compile_config: TorchTensorRTConfig = field(default_factory=TorchTensorRTConfig)
    fullgraph: bool = False
    dynamic: bool | None = None
    autocast_enabled: bool = False
    autocast_dtype: torch.dtype | None = None
    describe(self) -> str
    to_dict(self)
    @classmethod from_dict(cls, data: dict) -> 'TorchTensorRTJitBackendConfig'
```

### [`TorchQuantizationConfig`](../../aitune/torch/backend/tensorrt/torch_quantization.py#L47)

```python
@dataclass
class TorchQuantizationConfig
    quantization_config: QuantizationConfig | dict[str, Any] = 'FP8_DEFAULT_CFG'
    device: str = 'cuda'
    @classmethod from_dict(cls, state_dict: dict)
```

## `aitune.torch.backend.tensorrt`

- [`TensorRTBackend`](../../aitune/torch/backend/tensorrt/tensorrt_backend.py#L193) also appears under `aitune.torch.backend`.

- [`TensorRTBackendConfig`](../../aitune/torch/backend/tensorrt/tensorrt_backend.py#L87) also appears under `aitune.torch.backend`.

- [`TensorRTProfile`](../../aitune/torch/backend/tensorrt/tensorrt_profile.py#L16) also appears under `aitune.torch.backend`.

- [`TensorRTProfileMode`](../../aitune/torch/backend/tensorrt/tensorrt_backend.py#L74) also appears under `aitune.torch.backend`.

- [`ONNXAutoCastConfig`](../../aitune/torch/backend/tensorrt/onnx_autocast.py#L33) also appears under `aitune.torch.backend`.

- [`ONNXQuantizationConfig`](../../aitune/torch/backend/tensorrt/onnx_quantization.py#L56) also appears under `aitune.torch.backend`.

- [`TorchQuantizationConfig`](../../aitune/torch/backend/tensorrt/torch_quantization.py#L47) also appears under `aitune.torch.backend`.

## `aitune.torch.call_tree`

- [`CallNode`](../../aitune/torch/call_tree/nodes.py#L144) also appears under `aitune.torch`.

- [`CallTree`](../../aitune/torch/call_tree/call_tree.py#L48) also appears under `aitune.torch`.

### [`Sample`](../../aitune/torch/call_tree/nodes.py#L288)

```python
@dataclass
class Sample
    inputs: dict[str, Leaf] = field(default_factory=dict)
    calls: dict[CallPath, int] = field(default_factory=dict)
    time_ms: dict[CallPath, float] = field(default_factory=dict)
```

- [`SharedWeight`](../../aitune/torch/call_tree/weights/sharing.py#L32) also appears under `aitune.torch`.

### [`StructureRecorder`](../../aitune/torch/call_tree/recording/structure_recorder.py#L45)

```python
class StructureRecorder(CallRecorder)
    __init__(self) -> None
    register_module(self, label_prefix: str, module: nn.Module) -> None
    begin_call(self, label: str, obj: Any, method: str, args: tuple[Any, ...], kwargs: dict[str, Any] | None=None) -> _Frame | None
    end_call(self, frame: _Frame | None, result: Any=NO_RESULT) -> None
    @contextlib.contextmanager record_sample(self, args: Sequence[Any]=(), kwargs: Mapping[str, Any] | None=None) -> Generator[None]
    result(self) -> CallTree
```

### [`TimingRecorder`](../../aitune/torch/call_tree/recording/timing_recorder.py#L28)

```python
class TimingRecorder(CallRecorder)
    __init__(self, tree: CallTree, max_depth: int | None=None) -> None
    @property tree(self) -> CallTree
    depths_per_sample(self) -> list[list[int]]
    @contextmanager time_replay(self, depth: int, sample_index: int) -> Generator[None]
    begin_call(self, label: str, obj: Any, method: str, args: tuple[Any, ...], kwargs: dict[str, Any] | None=None) -> _TimedCall
    end_call(self, frame: _TimedCall | None, result: Any=NO_RESULT) -> None
```

- [`WeightAccess`](../../aitune/torch/call_tree/weights/accesses.py#L71) also appears under `aitune.torch`.

### [`shared_weights_of`](../../aitune/torch/call_tree/weights/sharing.py#L49)

```python
shared_weights_of(tree: CallTree, unit: UnitSpec) -> list[SharedWeight]
```

## `aitune.torch.call_tree.recording`

### [`NO_RESULT`](../../aitune/torch/call_tree/recording/call_recorder.py#L22)

```python
NO_RESULT = object()
```

### [`CallRecorder`](../../aitune/torch/call_tree/recording/call_recorder.py#L25)

```python
class CallRecorder(ABC)
    @classmethod active(cls) -> CallRecorder | None
    @final call(self, original: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], *, label: str, obj: Any, method: str) -> Any
    @abstractmethod begin_call(self, label: str, obj: Any, method: str, args: tuple[Any, ...], kwargs: dict[str, Any] | None=None) -> Any
    @abstractmethod end_call(self, frame: Any, result: Any=NO_RESULT) -> None
```

- [`StructureRecorder`](../../aitune/torch/call_tree/recording/structure_recorder.py#L45) also appears under `aitune.torch.call_tree`.

- [`TimingRecorder`](../../aitune/torch/call_tree/recording/timing_recorder.py#L28) also appears under `aitune.torch.call_tree`.

### [`describe_sample_inputs`](../../aitune/torch/call_tree/recording/structure_recorder.py#L583)

```python
describe_sample_inputs(args: Sequence[Any]=(), kwargs: Mapping[str, Any] | None=None) -> dict[str, Leaf]
```

## `aitune.torch.inspecting`

- [`inspect`](../../aitune/torch/inspecting/inspecting.py#L37) also appears under `aitune.torch`.

- [`wrap`](../../aitune/torch/inspecting/wrapping.py#L28) also appears under `aitune.torch`.

### [`InspectedModulesInfo`](../../aitune/torch/inspecting/module_info.py#L116)

```python
class InspectedModulesInfo
    __init__(self, total_execution_time: float, number_of_batches: int, call_tree: CallTree | None=None)
    @property call_tree(self) -> CallTree | None
    add_module(self, module: ModuleInfo)
    get_modules(self, min_execution_ratio: float | None=None, limit: int | None=None) -> list[ModuleInfo]
    describe(self) -> None
```

## `aitune.torch.kernel_forge`

### [`KernelUtils`](../../aitune/torch/kernel_forge/kernel_utils.py#L18)

```python
class KernelUtils
    validate_function(self, real_function: Callable, new_function: Callable, samples: list[Sample], atol: float=10.0, rtol: float=10.0) -> list[str]
    benchmark_function(self, function: Callable, samples: list[Sample], return_mode: Literal['min', 'max', 'mean', 'median', 'all']='mean', warmup: int=25, repeats: int=100) -> float
```

### [`KernelOptimizationPlan`](../../aitune/torch/kernel_forge/kernel_optimization_plan.py#L18)

```python
@dataclass(frozen=True)
class KernelOptimizationPlan
    providers: tuple[KernelProvider, ...] = ()
    to_dict(self) -> dict[str, Any]
    @classmethod from_dict(cls, state_dict: dict[str, Any]) -> 'KernelOptimizationPlan'
    @contextmanager apply(self, module: nn.Module) -> Generator[None, None, None]
```

### [`KernelProviderRuntime`](../../aitune/torch/kernel_forge/kernel_provider_runtime.py#L17)

```python
class KernelProviderRuntime
    __init__(self, module: nn.Module, plan: KernelOptimizationPlan) -> None
    @property is_active(self) -> bool
    activate(self) -> None
    deactivate(self) -> None
    @contextmanager applied(self) -> Generator[None, None, None]
```

- [`ModuleFunctionKernelProfiler`](../../aitune/torch/kernel_forge/module_function_kernel_profiler.py#L82) also appears under `aitune.torch`.

### [`KernelOptimizer`](../../aitune/torch/kernel_forge/kernel_optimizer.py#L68)

```python
class KernelOptimizer
    __init__(self, kernel_providers: KernelProvider | list[KernelProvider] | None=None, kernel_generators: KernelGenerator | list[KernelGenerator] | None=None, kernel_profiler_factory: Callable[..., ModuleFunctionKernelProfiler]=ModuleFunctionKernelProfiler, kernel_utils: KernelUtils | None=None, provider_min_time_share_percent: float=0.0, generator_min_time_share_percent: float=10.0, generation_timeout: float=AITUNE_KERNEL_GENERATION_TIMEOUT)
    make_plan(self, function: Callable, data: Sequence[Sample] | None=None, *, module: nn.Module | None=None) -> KernelOptimizationPlan
```

## `aitune.torch.kernel_forge.kernel_provider`

### [`DiffusersAttentionBackend`](../../aitune/torch/kernel_forge/kernel_provider/diffusers_attention_provider.py#L32)

```python
class DiffusersAttentionBackend(str, Enum)
    FLEX = 'flex'
    FLASH = 'flash'
    FLASH_HUB = 'flash_hub'
    FLASH_3 = '_flash_3'
    FLASH_3_HUB = '_flash_3_hub'
    FLASH_4_HUB = 'flash_4_hub'
    SAGE = 'sage'
    SAGE_HUB = 'sage_hub'
    SAGE_QK_INT8_PV_FP8_CUDA = '_sage_qk_int8_pv_fp8_cuda'
    SAGE_QK_INT8_PV_FP8_CUDA_SM90 = '_sage_qk_int8_pv_fp8_cuda_sm90'
    SAGE_QK_INT8_PV_FP16_CUDA = '_sage_qk_int8_pv_fp16_cuda'
    SAGE_QK_INT8_PV_FP16_TRITON = '_sage_qk_int8_pv_fp16_triton'
    XFORMERS = 'xformers'
```

### [`DiffusersAttentionKernelProvider`](../../aitune/torch/kernel_forge/kernel_provider/diffusers_attention_provider.py#L50)

```python
class DiffusersAttentionKernelProvider(KernelProvider)
    __init__(self, backend: DiffusersAttentionBackend) -> None
    @property supported_function(self) -> str
    @property name(self) -> str
```

### [`FlashAttention4KernelProvider`](../../aitune/torch/kernel_forge/kernel_provider/flash_attention4_provider.py#L35)

```python
class FlashAttention4KernelProvider(KernelProvider)
    __init__(self) -> None
    @property supported_function(self) -> str
    @property name(self) -> str
```

### [`KernelGenerationResult`](../../aitune/torch/kernel_forge/kernel_provider/kernel_generator.py#L14)

```python
@dataclass(frozen=True)
class KernelGenerationResult
    function: str
    provider: KernelProvider | None
    description: str
    error: str | None = None
    @property succeeded(self) -> bool
```

### [`KernelGenerator`](../../aitune/torch/kernel_forge/kernel_provider/kernel_generator.py#L40)

```python
class KernelGenerator(ABC)
    @abstractmethod __repr__(self) -> str
    @property name(self) -> str
    @abstractmethod supports_functions(self) -> list[str]
    @abstractmethod prepare(self, function: str, samples: list[Sample]) -> bool
    @abstractmethod submit(self, function: str, samples: list[Sample]) -> Future[KernelGenerationResult]
```

### [`KernelProvider`](../../aitune/torch/kernel_forge/kernel_provider/kernel_provider.py#L25)

```python
class KernelProvider(ABC)
    __init__(self) -> None
    @property @abstractmethod supported_function(self) -> str
    @property name(self) -> str
    prepare(self, samples: list[Sample]) -> bool
    @abstractmethod _prepare(self, samples: list[Sample]) -> bool
    __call__(self, *args: Any, **kwargs: Any) -> Any
    @abstractmethod _infer(self, *args: Any, **kwargs: Any) -> Any
    to_dict(self) -> dict[str, Any]
    @abstractmethod _to_dict(self) -> dict[str, Any]
    @classmethod from_dict(cls, state_dict: dict[str, Any]) -> Self
    @classmethod @abstractmethod _from_dict(cls: type[KernelProviderType], state_dict: dict[str, Any]) -> KernelProviderType
```

### [`KernelProviderState`](../../aitune/torch/kernel_forge/kernel_provider/kernel_provider.py#L18)

```python
class KernelProviderState(Enum)
    INIT = 'init'
    READY = 'ready'
```

### [`SageAttentionKernelProvider`](../../aitune/torch/kernel_forge/kernel_provider/sage_attention_provider.py#L37)

```python
class SageAttentionKernelProvider(KernelProvider)
    __init__(self) -> None
    @property supported_function(self) -> str
    @property name(self) -> str
```

### [`TorchSDPAKernelProvider`](../../aitune/torch/kernel_forge/kernel_provider/torch_sdpa_provider.py#L17)

```python
class TorchSDPAKernelProvider(KernelProvider)
    __init__(self, backend: SDPBackend=SDPBackend.FLASH_ATTENTION) -> None
    @property supported_function(self) -> str
    @property name(self) -> str
```

### [`kernel_provider_from_dict`](../../aitune/torch/kernel_forge/kernel_provider/kernel_provider.py#L148)

```python
kernel_provider_from_dict(state_dict: dict[str, Any]) -> KernelProvider
```

## `aitune.torch.libs.exporting`

### [`ONNXExporter`](../../aitune/torch/libs/exporting/onnx_exporter.py#L32)

```python
class ONNXExporter
    __init__(self, output_path: Path, use_dynamo: bool=False, opset_version: int | None=None)
    export(self, module: nn.Module, sample: Sample, graph_spec: GraphSpec, verbose: bool=False, *, device: torch.device | str | None=None) -> Path
    @staticmethod verify_model(onnx_path: str | Path) -> None
```

### [`TensorExportAdapter`](../../aitune/torch/libs/exporting/tensor_export_adapter.py#L16)

```python
class TensorExportAdapter(nn.Module)
    __init__(self, module: nn.Module, sample: Sample, graph_spec: GraphSpec)
    forward(self, *flat_inputs: torch.Tensor) -> tuple[torch.Tensor, ...]
```

### [`TensorExportPreparation`](../../aitune/torch/libs/exporting/preparation.py#L18)

```python
@dataclass(frozen=True)
class TensorExportPreparation
    adapter: TensorExportAdapter
    flat_inputs: tuple[torch.Tensor, ...]
```

### [`TorchExporter`](../../aitune/torch/libs/exporting/torch_exporter.py#L43)

```python
class TorchExporter
    __init__(self, *, use_dynamic: bool=True, strict: bool | None=None, fallback_to_dynamic_hints: bool=False)
    export(self, module: nn.Module, sample: Sample, graph_spec: GraphSpec, *, device: torch.device | str | None=None) -> TorchExportResult
```

### [`TorchExportResult`](../../aitune/torch/libs/exporting/torch_exporter.py#L30)

```python
@dataclass(frozen=True)
class TorchExportResult
    exported_program: torch.export.ExportedProgram
    dynamic_shapes: TorchDynamicShapes | None
```

### [`prepare_tensor_export`](../../aitune/torch/libs/exporting/preparation.py#L34)

```python
prepare_tensor_export(module: nn.Module, sample: Sample, graph_spec: GraphSpec, *, device: torch.device | str | None=None) -> TensorExportPreparation
```

## `aitune.torch.libs.exporting.patches.onnx`

- [`ONNXExportPatch`](../../aitune/torch/libs/exporting/patches/onnx/registry.py#L29) also appears under `aitune.torch`.

### [`merge_dynamo_translations`](../../aitune/torch/libs/exporting/patches/onnx/registry.py#L85)

```python
merge_dynamo_translations() -> dict[Callable, Callable]
```

### [`register_legacy_symbolics`](../../aitune/torch/libs/exporting/patches/onnx/registry.py#L75)

```python
@contextlib.contextmanager register_legacy_symbolics() -> Generator[None, None, None]
```

- [`register_onnx_export_patch`](../../aitune/torch/libs/exporting/patches/onnx/registry.py#L56) also appears under `aitune.torch`.

### [`rewrite_onnx_model`](../../aitune/torch/libs/exporting/patches/onnx/registry.py#L92)

```python
rewrite_onnx_model(model: ir.Model) -> None
```

## `aitune.torch.module`

- [`Module`](../../aitune/torch/module/wrapper_module.py#L58) also appears under `aitune.torch`.

### [`OnnxModule`](../../aitune/torch/module/onnx_module.py#L17)

```python
class OnnxModule(nn.Module)
    __init__(self, path: str | Path) -> None
    @cached_property graph_info(self) -> ONNXModelInfo
    preserve_tensor_names(self, graph_spec: GraphSpec) -> None
    forward(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> dict[str, torch.Tensor]
    offload(self, device: str | torch.device='cpu') -> None
    deactivate(self) -> None
```

### [`onnx_checkpoint_placeholder`](../../aitune/torch/module/onnx_module.py#L116)

```python
onnx_checkpoint_placeholder() -> nn.Identity
```

## `aitune.torch.performance`

- [`PerformanceProfile`](../../aitune/torch/performance/profile.py#L28) also appears under `aitune.torch`.

- [`profile`](../../aitune/torch/performance/profile.py#L41) also appears under `aitune.torch`.

## `aitune.torch.task`

### [`MeasuringStrategy`](../../aitune/torch/task/profiling/measuring_strategy.py#L15)

```python
class MeasuringStrategy(ABC)
    @abstractmethod do_measurement(self, batch_size: int, model: Callable, sample: tuple[list | tuple, dict], **kwargs) -> list[ProfilingResultEvent]
```

### [`ModelExecutionTimeMeasuringStrategy`](../../aitune/torch/task/profiling/measuring_strategy.py#L35)

```python
class ModelExecutionTimeMeasuringStrategy(MeasuringStrategy)
    counter: int = 0
    __init__(self)
    do_measurement(self, batch_size: int, model: Callable, sample: tuple[list | tuple, dict], **measurement_kwargs) -> list[ProfilingResultEvent]
```

### [`MeasuringStopStrategy`](../../aitune/torch/task/profiling/measuring_stop_strategy.py#L13)

```python
class MeasuringStopStrategy(ABC)
    @abstractmethod should_stop(self, results: list[ProfilingResultEvent]) -> bool
    @abstractmethod get_events(self, results: list[ProfilingResultEvent]) -> list[ProfilingResultEvent]
```

### [`NumStepsMeasuringStopStrategy`](../../aitune/torch/task/profiling/measuring_stop_strategy.py#L32)

```python
class NumStepsMeasuringStopStrategy(MeasuringStopStrategy)
    __init__(self, num_steps: int=20, warmup_samples: int=10)
    should_stop(self, results: list[ProfilingResultEvent]) -> bool
    get_events(self, results: list[ProfilingResultEvent]) -> list[ProfilingResultEvent]
```

### [`StableWindowMeasuringStopStrategy`](../../aitune/torch/task/profiling/measuring_stop_strategy.py#L61)

```python
class StableWindowMeasuringStopStrategy(MeasuringStopStrategy)
    __init__(self, window_size: int=20, max_cv_ratio: float=0.1, warmup_samples: int=10, max_samples: int=100)
    should_stop(self, results: list[ProfilingResultEvent]) -> bool
    get_events(self, results: list[ProfilingResultEvent]) -> list[ProfilingResultEvent]
```

### [`ProfilingConfig`](../../aitune/torch/task/profiling/config.py#L18)

```python
@dataclass(init=False)
class ProfilingConfig
    batch_sizes: list[int]
    batching: bool
    measuring_strategy: MeasuringStrategy
    measurement_stop_strategy: MeasuringStopStrategy
    profiling_stop_strategy: ProfilingStopStrategy
    __init__(self, batch_sizes: Sequence[int], batching: bool=True, measuring_strategy: MeasuringStrategy | None=None, measurement_stop_strategy: MeasuringStopStrategy | None=None, profiling_stop_strategy: ProfilingStopStrategy | None=None)
```

### [`ProfilingResultEvent`](../../aitune/torch/task/profiling/events.py#L9)

```python
@dataclass
class ProfilingResultEvent
    timestamp: float
    model_name: str
    backend_details: str
    batch_size: int
    phase: str
    measurement_id: int = 0
    execution_time: float = 0.0
```

### [`get_inference_events`](../../aitune/torch/task/profiling/events.py#L31)

```python
get_inference_events(events: list[ProfilingResultEvent]) -> list[ProfilingResultEvent]
```

### [`ProfilingResults`](../../aitune/torch/task/profiling/profiling.py#L53)

```python
@dataclass
class ProfilingResults
    entries: list[ProfilingResultEvent] = field(default_factory=list)
    batches: list[BatchProfilingResults] = field(default_factory=list)
    add_batch(self, batch: BatchProfilingResults) -> None
    batch_latencies(self, measuring_stop_strategy: MeasuringStopStrategy) -> dict[int, tuple[float, ...]]
```

### [`ProfilingStatus`](../../aitune/torch/task/profiling/profiling.py#L85)

```python
@dataclass
class ProfilingStatus
    status: Status
    error: Any | None = None
    results: ProfilingResults = field(default_factory=ProfilingResults)
```

### [`profile`](../../aitune/torch/task/profiling/profiling.py#L100)

```python
profile(func: Callable, dataset: DatasetLike | DataLoaderFactory | torch.Tensor, profiling_config: ProfilingConfig, model_name: str | None=None, backend_details: str | None=None) -> ProfilingStatus
```

## `aitune.torch.task.profiling`

### [`ProfilingStopStrategy`](../../aitune/torch/task/profiling/profiling_stop_strategy.py#L14)

```python
class ProfilingStopStrategy(ABC)
    should_stop_samples(self, samples: Sequence[list[ProfilingResultEvent]]) -> bool
    @abstractmethod should_stop(self, results: list[ProfilingResultEvent]) -> bool
```

### [`AllSamplesProfilingStopStrategy`](../../aitune/torch/task/profiling/profiling_stop_strategy.py#L34)

```python
@dataclass
class AllSamplesProfilingStopStrategy(ProfilingStopStrategy)
    should_stop(self, results: list[ProfilingResultEvent]) -> bool
```

### [`ThroughputSaturatedProfilingStopStrategy`](../../aitune/torch/task/profiling/profiling_stop_strategy.py#L43)

```python
@dataclass
class ThroughputSaturatedProfilingStopStrategy(ProfilingStopStrategy)
    min_throughput_gain_ratio: float = 0.05
    throughput_backoff_limit: int = 2
    should_stop(self, results: list[ProfilingResultEvent]) -> bool
```

- [`MeasuringStrategy`](../../aitune/torch/task/profiling/measuring_strategy.py#L15) also appears under `aitune.torch.task`.

- [`ModelExecutionTimeMeasuringStrategy`](../../aitune/torch/task/profiling/measuring_strategy.py#L35) also appears under `aitune.torch.task`.

- [`MeasuringStopStrategy`](../../aitune/torch/task/profiling/measuring_stop_strategy.py#L13) also appears under `aitune.torch.task`.

- [`NumStepsMeasuringStopStrategy`](../../aitune/torch/task/profiling/measuring_stop_strategy.py#L32) also appears under `aitune.torch.task`.

- [`StableWindowMeasuringStopStrategy`](../../aitune/torch/task/profiling/measuring_stop_strategy.py#L61) also appears under `aitune.torch.task`.

- [`ProfilingConfig`](../../aitune/torch/task/profiling/config.py#L18) also appears under `aitune.torch.task`.

- [`ProfilingResultEvent`](../../aitune/torch/task/profiling/events.py#L9) also appears under `aitune.torch.task`.

- [`ProfilingResults`](../../aitune/torch/task/profiling/profiling.py#L53) also appears under `aitune.torch.task`.

### [`BatchProfilingResults`](../../aitune/torch/task/profiling/profiling.py#L34)

```python
@dataclass
class BatchProfilingResults
    batch_size: int
    sample_events: list[list[ProfilingResultEvent]]
    latencies(self, measuring_stop_strategy: MeasuringStopStrategy) -> tuple[float, ...]
```

- [`ProfilingStatus`](../../aitune/torch/task/profiling/profiling.py#L85) also appears under `aitune.torch.task`.

- [`profile`](../../aitune/torch/task/profiling/profiling.py#L100) also appears under `aitune.torch.task`.

### [`get_throughput`](../../aitune/torch/task/profiling/metrics.py#L125)

```python
get_throughput(results: list[ProfilingResultEvent], batch_size: int | None=None) -> float
```

### [`is_throughput_saturated`](../../aitune/torch/task/profiling/metrics.py#L56)

```python
is_throughput_saturated(profiling_result: list[ProfilingResultEvent], min_throughput_gain_ratio: float, prev_results: list[ProfilingResultEvent]) -> bool
```

## `aitune.torch.tune_strategy`

- [`FirstWinsStrategy`](../../aitune/torch/tune_strategy/first_wins_strategy.py#L19) also appears under `aitune.torch`.

- [`Constraint`](../../aitune/torch/tune_strategy/resolver.py#L37) also appears under `aitune.torch`.

- [`LatencyBudgetStrategy`](../../aitune/torch/tune_strategy/latency_budget_strategy.py#L90) also appears under `aitune.torch`.

- [`MaxThroughputStrategy`](../../aitune/torch/tune_strategy/max_throughput_strategy.py#L54) also appears under `aitune.torch`.

- [`MinLatencyStrategy`](../../aitune/torch/tune_strategy/min_latency_strategy.py#L33) also appears under `aitune.torch`.

- [`OneBackendStrategy`](../../aitune/torch/tune_strategy/one_backend_strategy.py#L18) also appears under `aitune.torch`.

- [`PerformanceValidationMode`](../../aitune/torch/tune_strategy/performance_validation.py#L8) also appears under `aitune.torch`.

- [`TuneStrategy`](../../aitune/torch/tune_strategy/tune_strategy.py#L34) also appears under `aitune.torch`.

- [`resolve_strategy`](../../aitune/torch/tune_strategy/resolver.py#L140) also appears under `aitune.torch`.

## `aitune.torch.tune_strategy.mixin`

### [`FindMaxBatchSizeMixin`](../../aitune/torch/tune_strategy/mixin/find_max_batch_size_mixin.py#L31)

```python
class FindMaxBatchSizeMixin(TuneStrategy)
    __init__(self, *args, **kwargs)
    enable_find_max_batch_size(self, enable: bool=True) -> 'FindMaxBatchSizeMixin'
    set_find_max_batch_size_default_backend_class(self, default_backend_class: type[Backend]) -> 'FindMaxBatchSizeMixin'
    find_max_batch_size(self, module: nn.Module, name: str, graph_spec: GraphSpec, samples: SampleStore, device: torch.device, cache_dir: Path)
```

### [`PerformanceValidationMixin`](../../aitune/torch/tune_strategy/mixin/performance_validation_mixin.py#L41)

```python
class PerformanceValidationMixin(TuneStrategy)
    __init__(self, *args, min_speedup_threshold_percent: float=1.0, **kwargs)
    enable_performance_validation(self, mode: PerformanceValidationMode | str | bool=PerformanceValidationMode.ENABLED) -> 'PerformanceValidationMixin'
    @property performance_validation_mode(self) -> PerformanceValidationMode
```

### [`PerformanceValidationMixinResult`](../../aitune/torch/tune_strategy/mixin/performance_validation_mixin.py#L31)

```python
@dataclass
class PerformanceValidationMixinResult
    backend_description: str
    throughput: float
    baseline_throughput: float
    speedup: float
    passed: bool
```

## `aitune.triton`

### [`DynamicBatcher`](../../aitune/triton/config/options.py#L25)

```python
class DynamicBatcher(_Options)
    preferred_batch_size: tuple[PositiveInt, ...] = ()
    max_queue_delay_microseconds: NonNegativeInt = 0
    preserve_ordering: bool = False
    priority_levels: NonNegativeInt = 0
    default_priority_level: NonNegativeInt = 0
    default_queue_policy: QueuePolicy | None = None
    priority_queue_policy: dict[int, QueuePolicy] = Field(default_factory=dict)
```

### [`ExecutionAccelerator`](../../aitune/triton/config/options.py#L107)

```python
class ExecutionAccelerator(_Options)
    name: str = Field(min_length=1)
    parameters: dict[str, str] = Field(default_factory=dict)
```

### [`InstanceGroup`](../../aitune/triton/config/options.py#L71)

```python
class InstanceGroup(_Options)
    name: str | None = None
    kind: Literal['KIND_AUTO', 'KIND_CPU', 'KIND_GPU', 'KIND_MODEL'] = 'KIND_AUTO'
    count: PositiveInt = 1
    gpus: tuple[NonNegativeInt, ...] = ()
    profile: tuple[str, ...] = ()
    passive: bool = False
    host_policy: str | None = None
    rate_limiter: dict[str, Any] | None = None
    secondary_devices: tuple[dict[str, Any], ...] = ()
```

### [`ModelAnalyzerConfig`](../../aitune/triton/model_analyzer.py#L36)

```python
class ModelAnalyzerConfig(BaseModel)
    model_config = ConfigDict(validate_assignment=True, extra='forbid')
    latency_budget_ms: int | None = Field(default=None, ge=1, strict=True)
    latency_percentile: Literal[90, 95, 99] = Field(default=95)
```

### [`ModelWarmup`](../../aitune/triton/config/options.py#L94)

```python
class ModelWarmup(_Options)
    name: str = Field(min_length=1)
    batch_size: PositiveInt = 1
    inputs: dict[str, dict[str, Any]] = Field(min_length=1)
    count: NonNegativeInt = 0
```

### [`QueuePolicy`](../../aitune/triton/config/options.py#L16)

```python
class QueuePolicy(_Options)
    timeout_action: Literal['REJECT', 'DELAY'] = 'REJECT'
    default_timeout_microseconds: NonNegativeInt = 0
    allow_timeout_override: bool = False
    max_queue_size: NonNegativeInt = 0
```

### [`SequenceBatcher`](../../aitune/triton/config/options.py#L49)

```python
class SequenceBatcher(_Options)
    direct: dict[str, Any] | None = None
    oldest: dict[str, Any] | None = None
    max_sequence_idle_microseconds: NonNegativeInt | None = None
    control_input: tuple[dict[str, Any], ...] = ()
    state: tuple[dict[str, Any], ...] = ()
    iterative_sequence: bool = False
```

### [`ONNXRuntimeModelConfig`](../../aitune/triton/config/onnx_runtime.py#L15)

```python
class ONNXRuntimeModelConfig(BaseModelConfig)
    platform: Literal['onnxruntime_onnx'] = 'onnxruntime_onnx'
    execution_provider: Literal['cuda', 'tensorrt']
    gpu_execution_accelerators: tuple[ExecutionAccelerator, ...] = ()
    cpu_execution_accelerators: tuple[ExecutionAccelerator, ...] = ()
    to_protobuf(self) -> model_config_pb2.ModelConfig
```

### [`PublicationError`](../../aitune/triton/model_repository.py#L18)

```python
PublicationError = AITunePublicationError
```

### [`TensorRTModelConfig`](../../aitune/triton/config/tensorrt.py#L14)

```python
class TensorRTModelConfig(BaseModelConfig)
    platform: Literal['tensorrt_plan'] = 'tensorrt_plan'
    optimization_profile_indices: tuple[StrictInt, ...]
    cuda_graphs: bool = False
    eager_batching: bool | None = None
    gather_kernel_buffer_threshold: NonNegativeInt | None = None
    to_protobuf(self) -> model_config_pb2.ModelConfig
```

### [`TorchAOTIModelConfig`](../../aitune/triton/config/torch_aoti.py#L13)

```python
class TorchAOTIModelConfig(BaseModelConfig)
    platform: Literal['torch_aoti'] = 'torch_aoti'
    structured_call: bool
```

### [`TritonDataType`](../../aitune/triton/config/common.py#L18)

```python
class TritonDataType(str, Enum)
    BOOL = 'TYPE_BOOL'
    UINT8 = 'TYPE_UINT8'
    UINT16 = 'TYPE_UINT16'
    UINT32 = 'TYPE_UINT32'
    UINT64 = 'TYPE_UINT64'
    BFLOAT16 = 'TYPE_BF16'
    STRING = 'TYPE_STRING'
    INT8 = 'TYPE_INT8'
    INT16 = 'TYPE_INT16'
    INT32 = 'TYPE_INT32'
    INT64 = 'TYPE_INT64'
    FLOAT16 = 'TYPE_FP16'
    FLOAT32 = 'TYPE_FP32'
    FLOAT64 = 'TYPE_FP64'
```

### [`TritonTensorConfig`](../../aitune/triton/config/common.py#L51)

```python
class TritonTensorConfig(BaseModel)
    model_config = ConfigDict(frozen=True, extra='forbid')
    name: str = Field(min_length=1)
    data_type: TritonDataType
    dims: tuple[int, ...]
    reshape: tuple[int, ...] | None = None
    is_shape_tensor: bool = False
    is_non_linear_format_io: bool = False
    optional: bool = False
    format: Literal['FORMAT_NONE', 'FORMAT_NHWC', 'FORMAT_NCHW'] = 'FORMAT_NONE'
    allow_ragged_batch: bool = False
    label_filename: str | None = None
    to_config_dict(self, *, output: bool) -> dict[str, Any]
```

### [`publish`](../../aitune/triton/model_repository.py#L30)

```python
publish(model: DeploymentArtifact | str | os.PathLike[str], /, *, path: str | os.PathLike[str], model_name: str | None=None, model_version: int=1, model_analyzer: ModelAnalyzerConfig | None=None, config: TensorRTModelConfig | ONNXRuntimeModelConfig | TorchAOTIModelConfig | None=None, additional_files: Sequence[str | os.PathLike[str]]=(), resources: Mapping[str, str | os.PathLike[str]] | None=None) -> Path
```

## `aitune.triton.config`

### [`BaseModelConfig`](../../aitune/triton/config/common.py#L98)

```python
class BaseModelConfig(BaseModel, ABC)
    model_config = ConfigDict(validate_assignment=True, extra='forbid')
    name: str = Field(min_length=1)
    platform: Literal['tensorrt_plan', 'onnxruntime_onnx', 'torch_aoti']
    max_batch_size: int = Field(ge=0)
    inputs: tuple[TritonTensorConfig, ...] = Field(min_length=1)
    outputs: tuple[TritonTensorConfig, ...] = Field(min_length=1)
    batcher: DynamicBatcher | SequenceBatcher | None = Field(default_factory=DynamicBatcher)
    instance_groups: tuple[InstanceGroup, ...] = ()
    parameters: dict[str, str] = Field(default_factory=dict)
    response_cache: bool | None = None
    decoupled: bool | None = None
    warmup: tuple[ModelWarmup, ...] = ()
    default_model_filename: str | None = None
    version_policy: dict[str, Any] | None = None
    optimization: dict[str, Any] | None = None
    batch_input: tuple[dict[str, Any], ...] = ()
    batch_output: tuple[dict[str, Any], ...] = ()
    metric_tags: dict[str, str] = Field(default_factory=dict)
    @classmethod from_artifact(cls, artifact: DeploymentArtifact, *, name: str) -> Self
    to_protobuf(self) -> model_config_pb2.ModelConfig
    to_pbtxt(self) -> str
    @classmethod @abstractmethod _artifact_options(cls, artifact: DeploymentArtifact) -> dict[str, Any]
```

- [`DynamicBatcher`](../../aitune/triton/config/options.py#L25) also appears under `aitune.triton`.

- [`ExecutionAccelerator`](../../aitune/triton/config/options.py#L107) also appears under `aitune.triton`.

- [`InstanceGroup`](../../aitune/triton/config/options.py#L71) also appears under `aitune.triton`.

- [`ModelWarmup`](../../aitune/triton/config/options.py#L94) also appears under `aitune.triton`.

- [`QueuePolicy`](../../aitune/triton/config/options.py#L16) also appears under `aitune.triton`.

- [`SequenceBatcher`](../../aitune/triton/config/options.py#L49) also appears under `aitune.triton`.

- [`ONNXRuntimeModelConfig`](../../aitune/triton/config/onnx_runtime.py#L15) also appears under `aitune.triton`.

- [`TensorRTModelConfig`](../../aitune/triton/config/tensorrt.py#L14) also appears under `aitune.triton`.

- [`TorchAOTIModelConfig`](../../aitune/triton/config/torch_aoti.py#L13) also appears under `aitune.triton`.

- [`TritonDataType`](../../aitune/triton/config/common.py#L18) also appears under `aitune.triton`.

- [`TritonTensorConfig`](../../aitune/triton/config/common.py#L51) also appears under `aitune.triton`.

### [`tensor_config`](../../aitune/triton/config/common.py#L235)

```python
tensor_config(spec: BoundedTensorSpec, *, batched: bool) -> TritonTensorConfig
```

## `aitune.utils`

### [`Timer`](../../aitune/utils/timer.py#L33)

```python
class Timer
    __init__(self, name: str | None=None, sink: Callable | None=None, silent: bool=False, depth: int=0, track_depth: bool=False)
    @property elapsed(self) -> float
    start(self, log: bool=False) -> 'Timer'
    stop(self) -> float
    log_elapsed(self, message: str | None=None, depth: int=0) -> float
    checkpoint(self, name: str) -> float
```

### [`log_to_file`](../../aitune/utils/logging.py#L239)

```python
log_to_file(log_file: str | Path | None, message: str, exception: Exception | None=None) -> None
```

### [`control_output`](../../aitune/utils/logging.py#L399)

```python
@contextmanager control_output(log_file: str | Path | None=None)
```

### [`set_module_level`](../../aitune/utils/logging.py#L115)

```python
set_module_level(module_name: str, level: int | str)
```

### [`setup_logging`](../../aitune/utils/logging.py#L29)

```python
setup_logging(level: int | str | None=None, format_string: str='%(asctime)s - %(name)s - %(filename)s:%(lineno)d - %(levelname)s - %(message)s', log_file: str | Path | None=None, capture_warnings: bool=True)
```

## `aitune.utils.monitoring`

### [`annotate`](../../aitune/utils/monitoring/annotation.py#L15)

```python
class annotate
    __init__(self, name: str | None=None, color: str | int | None=None)
    __call__(self, func: Callable[P, R]) -> Callable[P, R]
```

### [`annotate_with_nvtx`](../../aitune/utils/monitoring/nvtx_annotation.py#L14)

```python
class annotate_with_nvtx
    __init__(self, name: str | None=None, color: str | int | None=None)
    __call__(self, func)
```

### [`collect_hardware_metrics`](../../aitune/utils/monitoring/hardware_metrics_annotation.py#L10)

```python
class collect_hardware_metrics
    __init__(self, name: str | None=None)
    __call__(self, func)
```

### [`disable_hardware_metrics`](../../aitune/utils/monitoring/setup_hardware_metrics.py#L133)

```python
disable_hardware_metrics() -> None
```

### [`dump_metrics`](../../aitune/utils/monitoring/setup_hardware_metrics.py#L180)

```python
dump_metrics(metrics: pd.DataFrame)
```

### [`enable_hardware_metrics`](../../aitune/utils/monitoring/setup_hardware_metrics.py#L124)

```python
enable_hardware_metrics() -> None
```

### [`get_hardware_metrics`](../../aitune/utils/monitoring/setup_hardware_metrics.py#L154)

```python
get_hardware_metrics() -> pd.DataFrame | None
```

### [`snapshot`](../../aitune/utils/monitoring/setup_hardware_metrics.py#L144)

```python
snapshot(path: Path, reset_metrics: bool=True) -> None
```

### [`with_backend_context`](../../aitune/utils/monitoring/context/backend_context.py#L11)

```python
with_backend_context(cls)
```

# Related workflow types and entry points

## `aitune.torch.config`

### [`AITuneConfig`](../../aitune/torch/config.py#L49)

```python
class AITuneConfig
    __init__(self) -> None
    device_after_tuning: str = DEFAULT_DEVICE_AFTER_TUNING
    strict_mode: bool = True
    enable_diffusers_integration: bool = AITUNE_DIFFUSERS_INTEGRATION
    enable_transformers_integration: bool = AITUNE_TRANSFORMERS_INTEGRATION
    @property max_num_samples_stored(self) -> int | float
    @max_num_samples_stored.setter max_num_samples_stored(self, value: int | float) -> None
    @property max_num_calibration_samples(self) -> int | float
    @max_num_calibration_samples.setter max_num_calibration_samples(self, value: int | float) -> None
    @property cache_dir(self) -> Path
    @cache_dir.setter cache_dir(self, cache_dir: str | Path) -> None
    @property tuning_data_output_path(self) -> Path
    @tuning_data_output_path.setter tuning_data_output_path(self, output_path: str | Path) -> None
    @property uses_default_tuning_data_output_path(self) -> bool
    to_dict(self) -> dict[str, Any]
```

### [`AITuneMode`](../../aitune/torch/config.py#L42)

```python
class AITuneMode(str, Enum)
    JIT = 'JIT'
    DECLARATIVE = 'DECLARATIVE'
```

## `aitune.torch.jit.config`

### [`Config`](../../aitune/torch/jit/config.py#L37)

```python
@dataclass
class Config
    mode: JITMode = JITMode.TUNE_EAGER
    dry_run: bool = False
    dry_run_failure_probability: float = 0.2
    device: str | torch.device | None = None
    min_samples: int = 1
    batch_axis_required: bool = True
    max_depth_level: int = 1
    min_parameters: int = 0
    detect_graph_breaks: bool = False
    skip_modules: list[str] = field(default_factory=list)
    patch_exclude: tuple[str, ...] = ()
    cache_dir: Path = field(default_factory=lambda: _AITUNE_JIT_CACHE_DIR)
    strategy: 'StrategyOption' = field(default_factory=_default_strategy_resolver)
    resolve_strategy(self, module: nn.Module) -> 'TuneStrategy'
    reset_to_defaults(self) -> None
```

### [`JITMode`](../../aitune/torch/jit/config.py#L21)

```python
class JITMode(enum.Enum)
    INSPECT = 'inspect'
    TUNE_EAGER = 'tune_eager'
    TUNE_DEFERRED = 'tune_deferred'
```

## `aitune.torch.jit.tune`

### [`deferred`](../../aitune/torch/jit/tune.py#L11)

```python
deferred()
```

## `aitune.torch.inspecting.module_info`

### [`ModuleInfo`](../../aitune/torch/inspecting/module_info.py#L19)

```python
@dataclass
class ModuleInfo
    module: torch.nn.Module
    name: str = ''
    parent: ModuleInfo | None = None
    forward_called: bool = False
    execution_count: int = 0
    total_execution_time: float = 0.0
    input_types: list[dict[str, Any]] = field(default_factory=list)
    output_types: list[dict[str, Any]] = field(default_factory=list)
    object_path: str | None = None
    depth: int = 0
    inspection: InspectedModulesInfo | None = field(default=None, repr=False, compare=False)
    @property module_type(self) -> type
    @property average_execution_time(self) -> float
    @property num_layers(self) -> int
    @property num_parameters(self) -> int
    @property precisions(self) -> set
    set_wrapped(self, name: str, wrapped: Any)
```

## `aitune.torch.dataloader`

### [`DatasetLike`](../../aitune/torch/dataloader.py#L64)

```python
DatasetLike = Sequence | torch.utils.data.Dataset
```

## `aitune.torch.dynamic_shapes`

### [`DynamicShapes`](../../aitune/torch/dynamic_shapes.py#L55)

```python
DynamicShapes = dict[ForwardInputPath, ShapeDefinition]
```

### [`ShapeDefinition`](../../aitune/torch/dynamic_shapes.py#L54)

```python
ShapeDefinition = tuple[int | DynamicDim, ...]
```

## `aitune.torch.module.wrapper_module`

### [`StrategyList`](../../aitune/torch/module/wrapper_module.py#L54)

```python
StrategyList = list[StrategyOption]
```

### [`StrategyMap`](../../aitune/torch/module/wrapper_module.py#L55)

```python
StrategyMap = dict[SampleMetadata, StrategyOption]
```

## `aitune.torch.tune_strategy.resolver`

### [`StrategyOption`](../../aitune/torch/tune_strategy/resolver.py#L136)

```python
StrategyOption = TuneStrategy | DynamicTuneStrategy
```

### [`DynamicTuneStrategy`](../../aitune/torch/tune_strategy/resolver.py#L60)

```python
class DynamicTuneStrategy(BaseModel)
    objective: Objective
    compilation: Compilation = 'any'
    constraints: Sequence[Constraint] = Field(default_factory=list)
    enable_find_max_batch_size(self, enable: bool=True) -> Self
    materialize(self, module: nn.Module) -> TuneStrategy
    clone(self) -> Self
    to_json_dict(self) -> dict
```

### [`Objective`](../../aitune/torch/tune_strategy/resolver.py#L29)

```python
Objective = Literal['throughput', 'latency']
```

### [`Compilation`](../../aitune/torch/tune_strategy/resolver.py#L30)

```python
Compilation = Literal['aot', 'jit', 'any']
```

## `aitune.torch.tune_strategy.multi_backend_strategy`

### [`MultiBackendStrategy`](../../aitune/torch/tune_strategy/multi_backend_strategy.py#L9)

```python
class MultiBackendStrategy(FindMaxBatchSizeMixin)
    __init__(self, backends: list[Backend], **kwargs)
    calibrates(self) -> bool
```

## `aitune.torch.tune_strategy.profiling_tune_strategy`

### [`ProfilingTuneStrategy`](../../aitune/torch/tune_strategy/profiling_tune_strategy.py#L80)

```python
class ProfilingTuneStrategy(MultiBackendStrategy)
    __init__(self, backends: list[Backend], profiling_config: ProfilingConfig | None=None, **kwargs: Any)
    enable_performance_validation(self, mode: PerformanceValidationMode | str | bool=PerformanceValidationMode.ENABLED) -> 'ProfilingTuneStrategy'
    @property performance_validation_mode(self) -> PerformanceValidationMode
    to_json_dict(self) -> dict[str, Any]
    @abstractmethod _measure(self, backend: Backend, name: str, graph_spec: GraphSpec, samples: SampleStore, profiling_cfg: ProfilingConfig) -> BackendProfilingResult
    @abstractmethod _is_better(self, result: BackendProfilingResult, other: BackendProfilingResult) -> bool
    @abstractmethod _speedup(self, result: BackendProfilingResult, baseline_result: BackendProfilingResult) -> float
```

## `aitune.torch.checkpoint.storage`

### [`Storage`](../../aitune/torch/checkpoint/storage.py#L10)

```python
class Storage
    __init__(self, save_tasks: list[SaveTask], load_tasks: list[LoadTask])
    save(self, path: str | Path, state_dict: dict) -> None
    load(self, path: str | Path) -> dict
```

## `aitune.torch.backend.backend`

### [`BackendConfig`](../../aitune/torch/backend/backend.py#L123)

```python
@dataclass
class BackendConfig
    key(self) -> str
    describe(self) -> str
    @classmethod from_dict(cls, data: dict) -> 'BackendConfig'
    to_dict(self)
    to_json(self, path: Path)
```

### [`BackendState`](../../aitune/torch/backend/backend.py#L37)

```python
class BackendState(Enum)
    INIT = 'init'
    INACTIVE = 'inactive'
    ACTIVE = 'active'
    CHECKPOINT_LOADED = 'checkpoint_loaded'
    DEPLOYED = 'deployed'
    RELEASED = 'released'
```

## `aitune.torch.module.graph_spec`

### [`GraphSpec`](../../aitune/torch/module/graph_spec.py#L23)

```python
@dataclass
class GraphSpec
    name: str
    input_spec: SampleMetadata
    output_spec: SampleMetadata
    forward_signature: ForwardSignature
    forward_effects_spec: ForwardEffectsSpec
    dynamic_shapes: DynamicShapes = field(default_factory=dict)
    post_input_spec: SampleMetadata | None = None
    @staticmethod tensor_name(locator: Locator, spec: TensorSpec, kind: Literal['input', 'output']) -> str
    update_shapes_seen(self, inputs_metadata: SampleMetadata, outputs_metadata: SampleMetadata, post_inputs_metadata: SampleMetadata | None=None)
    extra_tensor_mutations(self) -> tuple[InputMutation, ...]
    output_names(self) -> tuple[str, ...]
    restore_outputs(self, flat_outputs: Any, arguments: dict[str, Any], tensor_mutation_policies: Mapping[int, TensorMutationPolicy] | None=None) -> Any
    make_batch(self, args: tuple, kwargs: dict[str, Any], batch_size: int) -> tuple[tuple, dict[str, Any]]
    update_max_batch_size(self, max_batch_size: int) -> None
    get_shape_definition(self, locator: Locator) -> ShapeDefinition | None
    get_effective_input_shapes(self, locator: Locator, tensor_spec: TensorSpec) -> tuple[list[int], list[int], list[int]]
    batch_size_range(self) -> tuple[int, int] | None
    get_effective_output_shapes(self, tensor_spec: TensorSpec) -> tuple[list[int], list[int]]
    to_dict(self) -> dict[str, Any]
    @staticmethod from_dict(data: dict[str, Any]) -> 'GraphSpec'
```

## `aitune.torch.module.forward_effects_spec`

### [`ForwardEffectsSpec`](../../aitune/torch/module/forward_effects_spec.py#L130)

```python
@dataclass(frozen=True)
class ForwardEffectsSpec
    output_template: Any
    input_mutations: tuple[InputMutation, ...] = ()
    output_input_aliases: tuple[OutputInputAlias, ...] = ()
    ignored_input_paths: tuple[Locator, ...] = ()
    extra_tensor_mutations(self, user_output_count: int) -> tuple[InputMutation, ...]
    restore_outputs(self, flat_outputs: Any, arguments: dict[str, Any], output_spec: SampleMetadata, tensor_mutation_policies: Mapping[int, TensorMutationPolicy] | None=None, *, output_reconstruction: OutputReconstruction | None=None) -> Any
```
