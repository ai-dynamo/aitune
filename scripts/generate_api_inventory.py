# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Index AITune declarations without importing PyTorch or optional backends."""

import argparse
import ast
import os
import sys
from collections.abc import Iterator
from functools import cache
from pathlib import Path

from backend_inventory import render_backends

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "docs" / "internal" / "api_inventory.md"
BACKENDS = INVENTORY.with_name("backend_inventory.md")

# Literal choices referenced by backend configs but absent from the package exports.
BACKEND_OPTIONS = {
    "aitune.torch.utils.torch_compile": ["TorchCompileMode"],
    "aitune.torch.backend.torchao_backend": ["QuantizationType"],
    "aitune.torch.backend.tensorrt.cuda_graphs": ["CudaGraphCachePolicy"],
    "aitune.torch.backend.tensorrt.onnx_autocast": ["MixedPrecision"],
    "aitune.torch.backend.tensorrt.onnx_quantization": ["CalibrationMethod", "QuantizationPrecision"],
    "aitune.torch.backend.tensorrt.torch_quantization": ["QuantizationConfig"],
}

# These types and entry points appear in public workflows outside package __all__ lists.
RELATED = {
    "aitune.torch.config": ["AITuneConfig", "AITuneMode"],
    "aitune.torch.jit.config": ["Config", "JITMode"],
    "aitune.torch.jit.tune": ["deferred"],
    "aitune.torch.inspecting.module_info": ["ModuleInfo"],
    "aitune.torch.dataloader": ["DatasetLike"],
    "aitune.torch.dynamic_shapes": ["DynamicShapes", "ShapeDefinition"],
    "aitune.torch.module.wrapper_module": ["StrategyList", "StrategyMap"],
    "aitune.torch.tune_strategy.resolver": ["StrategyOption", "DynamicTuneStrategy", "Objective", "Compilation"],
    "aitune.torch.tune_strategy.multi_backend_strategy": ["MultiBackendStrategy"],
    "aitune.torch.tune_strategy.profiling_tune_strategy": ["ProfilingTuneStrategy"],
    "aitune.torch.checkpoint.storage": ["Storage"],
    "aitune.torch.backend.backend": ["BackendConfig", "BackendState"],
    "aitune.torch.module.graph_spec": ["GraphSpec"],
    "aitune.torch.module.forward_effects_spec": ["ForwardEffectsSpec"],
}


@cache
def parse(path: Path) -> ast.Module:
    """Read each referenced source once.

    Args:
        path: Repository-relative Python file.

    Returns:
        Parsed declarations with source locations.
    """
    return ast.parse((ROOT / path).read_text(encoding="utf-8"), filename=str(path))


def statements(path: Path) -> Iterator[ast.stmt]:
    """Include primary imports inside optional dependency guards.

    Args:
        path: Python file relative to the repository.

    Yields:
        Module-level statements from the normal import path.
    """
    for node in parse(path).body:
        if isinstance(node, ast.Try):
            yield from node.body
        else:
            yield node


def resolve(namespace: str, name: str) -> tuple[Path, ast.stmt]:
    """Follow AITune re-exports, including renamed imports.

    Args:
        namespace: Import path containing the symbol.
        name: Symbol as exposed in that namespace.

    Returns:
        Source path and the defining statement.
    """
    path = Path(*namespace.split("."))
    path = path / "__init__.py" if (ROOT / path).is_dir() else path.with_suffix(".py")
    for node in statements(path):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    if not node.module.startswith("aitune."):
                        return path, node
                    return resolve(node.module, alias.name)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return path, node
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == name:
            return path, node
        if isinstance(node, ast.AnnAssign) and ast.unparse(node.target) == name:
            return path, node
    raise ValueError(f"Cannot locate {namespace}.{name} in {path}")


def signature(node: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> str:
    """Render a signature with positional and keyword markers intact.

    Args:
        node: Function or method declaration.
        name: Exported name or method name.

    Returns:
        Decorated signature without implementation details.
    """
    decorators = " ".join(f"@{ast.unparse(d)}" for d in node.decorator_list)
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    result = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{decorators} {prefix}{name}({ast.unparse(node.args)}){result}".strip()


def class_members(node: ast.ClassDef) -> Iterator[str]:
    """Collect declared members including explicit configuration defaults.

    Args:
        node: Class definition.

    Yields:
        Public members and required abstract extension hooks.
    """
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            abstract = any(ast.unparse(d) == "abstractmethod" for d in item.decorator_list)
            if not item.name.startswith("_") or item.name in ("__init__", "__call__") or abstract:
                yield signature(item, item.name)
            if node.name == "AITuneConfig" and item.name == "__init__":
                for field in item.body:
                    if (
                        isinstance(field, ast.AnnAssign)
                        and isinstance(field.target, ast.Attribute)
                        and not field.target.attr.startswith("_")
                    ):
                        yield ast.unparse(field).removeprefix("self.")
        elif isinstance(item, (ast.Assign, ast.AnnAssign)) and not ast.unparse(item).startswith("_"):
            yield ast.unparse(item)


def declarations(node: ast.stmt, name: str) -> list[str]:
    """Describe the declarations owned by this symbol.

    Args:
        node: Definition after resolving package aliases.
        name: Exported symbol.

    Returns:
        Signatures, fields, enum members or an assigned expression.
    """
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [signature(node, name)]
    if isinstance(node, ast.ImportFrom):
        return [f"{ast.unparse(node)}  # Optional dependency. See source for fallback."]
    if isinstance(node, ast.Assign):
        return [f"{name} = {ast.unparse(node.value)}"]
    if not isinstance(node, ast.ClassDef):
        return [ast.unparse(node)]

    bases = ", ".join(ast.unparse(base) for base in node.bases)
    lines = [f"@{ast.unparse(d)}" for d in node.decorator_list]
    lines.append(f"class {name}({bases})" if bases else f"class {name}")
    lines.extend(f"    {member}" for member in class_members(node))
    return lines


def package_exports() -> dict[str, list[str]]:
    """Collect explicitly exported names without importing any packages.

    Returns:
        Package namespaces and their exports in declaration order.
    """
    sections = {}
    for init in sorted((ROOT / "aitune").rglob("__init__.py")):
        path = init.relative_to(ROOT)
        for node in parse(path).body:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
                sections[".".join(path.parent.parts)] = ast.literal_eval(node.value)

    return sections


def generate(sections: dict[str, list[str]]) -> str:
    """Describe the package exports and related workflow types.

    Args:
        sections: Names exported by each package.

    Returns:
        Markdown for the checked-out source tree.
    """
    lines = [
        "---",
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "# SPDX-License-Identifier: Apache-2.0",
        "---",
        "# AITune API inventory",
        "",
        "Generated by `python3 scripts/generate_api_inventory.py`. Read [API design](api_design.md) first.",
        "See the [backend inventory](backend_inventory.md) for options, capabilities and constraints.",
        "This index covers package `__all__` declarations, including internal packages, then selected workflow types.",
        "An export alone does not guarantee compatibility. Follow the source links for behavior.",
        "Classes list declared methods, fields and abstract hooks. Follow base classes for inherited members.",
        "For generated constructors, use the field declarations and decorators in the source.",
        "",
    ]
    seen = {}
    ordered = {"aitune.torch": sections["aitune.torch"], **sections}
    for namespace, names in {**ordered, **RELATED}.items():
        if namespace == next(iter(RELATED)):
            lines.extend(["# Related workflow types and entry points", ""])
        lines.extend([f"## `{namespace}`", ""])
        for name in names:
            path, node = resolve(namespace, name)
            relative_path = Path(os.path.relpath(ROOT / path, INVENTORY.parent))
            location = f"{relative_path.as_posix()}#L{node.lineno}"
            if location in seen:
                lines.extend([f"- [`{name}`]({location}) also appears under `{seen[location]}`.", ""])
                continue
            seen[location] = namespace
            lines.extend([f"### [`{name}`]({location})", "", "```python", *declarations(node, name), "```", ""])
    return "\n".join(lines)


def main() -> None:
    """Regenerate both indexes, check freshness or print a single backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Report stale inventories without writing files")
    mode.add_argument(
        "--backend", metavar="CLASS", help="Print one backend by exported class name without writing files"
    )
    args = parser.parse_args()
    sections = package_exports()
    namespace = "aitune.torch.backend"
    symbols = {name: resolve(namespace, name) for name in sections[namespace]}
    for module, options in BACKEND_OPTIONS.items():
        for option in options:
            symbols[option] = resolve(module, option)
    try:
        backends = render_backends(symbols, args.backend)
    except ValueError as error:
        parser.error(str(error))
    if args.backend:
        sys.stdout.write(backends)
        return

    outputs = {INVENTORY: generate(sections), BACKENDS: backends}
    if args.check:
        stale = [
            str(path.relative_to(ROOT))
            for path, content in outputs.items()
            if not path.exists() or path.read_text(encoding="utf-8") != content
        ]
        if stale:
            sys.exit(f"Stale inventories: {', '.join(stale)}. Run python3 scripts/generate_api_inventory.py")
        return
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
