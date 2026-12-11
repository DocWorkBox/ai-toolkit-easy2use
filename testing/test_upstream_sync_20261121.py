"""CPU regressions for the eight upstream changes merged into AIgate."""

import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("shape", [(2, 4, 8, 8), (2, 4, 3, 8, 8)])
@pytest.mark.parametrize("candidates", [8, -8])
def test_optimal_noise_handles_images_videos_and_zero_latents(shape, candidates):
    file = ROOT / "jobs/process/BaseSDTrainProcess.py"
    cls = next(node for node in ast.parse(file.read_text(encoding="utf-8")).body
               if isinstance(node, ast.ClassDef) and node.name == "BaseSDTrainProcess")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "get_optimal_noise")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(file), "exec"), namespace)
    holder = SimpleNamespace(train_config=SimpleNamespace(optimal_noise_pairing_samples=candidates))
    for empty in (False, True):
        latents = torch.zeros(shape) if empty else torch.randn(shape)
        torch.manual_seed(123)
        result = namespace[method.name](holder, latents, dtype=torch.float32)
        assert result.shape == latents.shape
        assert torch.isfinite(result).all()
        torch.manual_seed(123)
        if empty:
            torch.testing.assert_close(result, torch.randn_like(latents), rtol=0, atol=0)
        else:
            dims = tuple(range(2, len(shape)))
            alignment = (result * latents).sum(dim=dims)
            assert (alignment.mean() > 0).item() == (candidates > 0)


def test_flush_only_collects_when_requested():
    import toolkit.basic as basic

    with patch.object(basic.gc, "collect") as collect:
        basic.flush()
        collect.assert_not_called()
        basic.flush(garbage_collect=True)
        collect.assert_called_once()


def test_lora_merge_keeps_per_weight_precision(tmp_path):
    spec = importlib.util.spec_from_file_location("_merge_loras_test", ROOT / "ui_scripts/merge_loras.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    first, second, output = [tmp_path / name for name in ("first.safetensors", "second.safetensors", "out.safetensors")]
    save_file({"mixed": torch.ones(2, dtype=torch.bfloat16), "bf16": torch.ones(2, dtype=torch.bfloat16)}, first)
    save_file({"mixed": torch.ones(2, dtype=torch.float16), "fp32": torch.ones(2, dtype=torch.float32)}, second)
    entries = [{"path": str(file), "strength": 1} for file in (first, second)]
    with patch.object(sys, "argv", ["merge_loras", "--loras", json.dumps(entries), "--output", str(output)]):
        assert module.main() == 0
    weights = load_file(output)
    assert weights["mixed"].dtype == torch.float16
    assert weights["bf16"].dtype == torch.bfloat16
    assert weights["fp32"].dtype == torch.float32
    torch.testing.assert_close(weights["mixed"], torch.full((2,), 2, dtype=torch.float16))
