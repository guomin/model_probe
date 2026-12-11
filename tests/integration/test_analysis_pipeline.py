"""动态分析集成测试：ActivationAnalyzer / Attributor 在真实激活值上运行。

注意：归因类方法的代价参数（IG steps）显式收小，保证 CPU 上可在数秒内完成。
"""

import numpy as np
import pytest
import torch

from tests.integration.conftest import GPT2_HIDDEN_DIM, GPT2_NUM_HIDDEN_STATES

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def activation_analyzer(real_wrapper):
    from model_probe.analysis import ActivationAnalyzer

    return ActivationAnalyzer(real_wrapper)


@pytest.fixture(scope="module")
def attributor(real_wrapper):
    from model_probe.analysis import Attributor

    return Attributor(real_wrapper)


class TestActivationAnalyzer:
    """激活统计与重要神经元发现。"""

    def test_compute_layer_statistics(self, activation_analyzer, encoded_inputs):
        stats = activation_analyzer.compute_layer_statistics(
            encoded_inputs["input_ids"], encoded_inputs["attention_mask"]
        )

        assert len(stats) == GPT2_NUM_HIDDEN_STATES
        for layer_name, layer_stats in stats.items():
            assert set(layer_stats.keys()) == {"mean", "std", "min", "max", "sparsity"}
            assert all(np.isfinite(v) for v in layer_stats.values())
            assert layer_stats["std"] > 0
            assert 0.0 <= layer_stats["sparsity"] <= 1.0

    def test_find_important_neurons(self, activation_analyzer, encoded_inputs):
        top_k = 10
        neurons = activation_analyzer.find_important_neurons(
            encoded_inputs["input_ids"], top_k=top_k
        )

        assert len(neurons) == GPT2_NUM_HIDDEN_STATES
        for layer_name, indices in neurons.items():
            assert layer_name.startswith("layer_")
            assert len(indices) == top_k
            assert all(0 <= i < GPT2_HIDDEN_DIM for i in indices)

    def test_attention_patterns(self, activation_analyzer, encoded_inputs):
        patterns = activation_analyzer.analyze_attention_patterns(
            encoded_inputs["input_ids"], encoded_inputs["attention_mask"]
        )

        seq_len = encoded_inputs["input_ids"].shape[1]
        # gpt2: 12 层 × 12 头
        assert len(patterns) == 144
        for name, matrix in patterns.items():
            assert matrix.shape == (seq_len, seq_len)
            assert np.isfinite(matrix).all()
            assert (matrix >= 0).all()


class TestAttributor:
    """归因分析器：输入对输出的贡献。"""

    def test_integrated_gradients(self, attributor, encoded_inputs):
        """积分梯度：固定目标 token 的标量目标；steps=3 仅为 CPU 快速验证。"""
        input_ids = encoded_inputs["input_ids"]
        scores, logits = attributor.integrated_gradients(input_ids, steps=3, target_idx=-1)

        assert scores.shape == (1, input_ids.shape[1], GPT2_HIDDEN_DIM)
        assert torch.isfinite(scores).all()
        assert logits.ndim == 2  # (seq_len, vocab)

    def test_attention_rollout(self, attributor, encoded_inputs):
        """标准 rollout：(A+I)/2 行归一化逐层累乘；行和应为 1，且支持 attention_mask。"""
        rollout = attributor.attention_rollout(
            encoded_inputs["input_ids"], encoded_inputs["attention_mask"]
        )

        seq_len = encoded_inputs["input_ids"].shape[1]
        assert rollout.shape == (seq_len, seq_len)
        assert np.isfinite(rollout).all()
        assert (rollout >= 0).all()
        # 行归一化保证每行和为 1（此前按 1/(num_heads+1) 逐层衰减，行和远小于 1）
        assert np.allclose(rollout.sum(axis=-1), 1.0, atol=1e-4)

    def test_layerwise_importance(self, attributor, encoded_inputs):
        importance = attributor.compute_layerwise_importance(encoded_inputs["input_ids"])

        assert len(importance) == GPT2_NUM_HIDDEN_STATES
        for name, value in importance.items():
            assert name.startswith("layer_")
            assert value > 0
            assert np.isfinite(value)

    def test_layer_activation_similarity(self, attributor, encoded_inputs):
        similarity = attributor.compute_layer_activation_similarity(
            encoded_inputs["input_ids"], metric="cka"
        )

        assert len(similarity) > 0
        for (layer_a, layer_b), value in similarity.items():
            assert layer_a.startswith("layer_")
            assert layer_b.startswith("layer_")
            assert np.isfinite(value)
            # CKA 相似度应落在 [-1, 1]
            assert -1.001 <= value <= 1.001

    def test_gradient_x_input(self, attributor, encoded_inputs):
        """grad×input 经 inputs_embeds 求梯度，返回逐位置归因 (batch, seq)。"""
        input_ids = encoded_inputs["input_ids"]
        scores, logits = attributor.gradient_x_input(input_ids)

        assert scores.shape == input_ids.shape
        assert torch.isfinite(scores).all()
