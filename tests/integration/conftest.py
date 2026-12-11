"""
集成测试基座：真实 GPT-2、离线加载、CPU 运行。

运行方式：
    uv run python -m pytest tests/integration -m integration -v

与单元测试完全隔离：
- 根目录 pytest.ini 默认 `-m "not integration"`，集成测试不会被误触发
- 离线环境变量在本文件顶部、任何 transformers/matplotlib 导入之前设置
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "gpt2"

# 必须在任何 transformers / matplotlib 导入之前设置：
# - 离线模式，杜绝意外联网（模型通过本地路径加载，双保险）
# - Agg 后端，可视化测试无头运行、不弹窗
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest
import torch

SEED = 42

# GPT-2 (124M) 固定结构：embedding + 12 个 transformer block = 13 组 hidden states
GPT2_NUM_BLOCKS = 12
GPT2_NUM_HIDDEN_STATES = GPT2_NUM_BLOCKS + 1
GPT2_HIDDEN_DIM = 768
GPT2_NUM_HEADS = 12


@pytest.fixture(autouse=True)
def _deterministic_seed():
    """每个测试前固定随机种子，保证采样/训练可复现。"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    yield


@pytest.fixture(scope="session")
def real_wrapper():
    """session 级共享的真实模型包装器（CPU + 本地 gpt2 权重）。

    显式指向仓库内 models/gpt2 目录，不依赖 HF 缓存的下载运气；
    权重缺失时 skip 而非 fail，保证无模型的机器上套件仍然绿色。
    """
    if not MODEL_DIR.exists() or not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip(f"未找到本地模型权重，跳过集成测试: {MODEL_DIR}")

    from model_probe.core.config import ModelConfig
    from model_probe.core.wrapper import ModelWrapper

    config = ModelConfig(
        name_or_path=str(MODEL_DIR),
        device="cpu",
        dtype=torch.float32,
        use_cache=False,
        output_attentions=True,
    )
    wrapper = ModelWrapper(config).load_model(for_generation=True)
    yield wrapper


@pytest.fixture(scope="session")
def sample_prompts():
    """短输入样本，控制 CPU 上的前向/生成耗时。"""
    return [
        "The capital of France is",
        "Water boils at a temperature of",
        "The sun rises in the east and",
    ]


@pytest.fixture(scope="session")
def encoded_inputs(real_wrapper, sample_prompts):
    """第一条样本的 tokenize 结果，供多数测试复用。"""
    return real_wrapper.tokenizer(sample_prompts[0], return_tensors="pt")
