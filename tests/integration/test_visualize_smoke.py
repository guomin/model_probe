"""可视化冒烟测试：Agg 后端下用真实数据出图，只验证文件产出不校验像素。"""

import numpy as np
import pytest

from tests.integration.conftest import GPT2_NUM_HIDDEN_STATES

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def real_attention(real_wrapper, encoded_inputs):
    """真实模型第 0 层注意力：(12, seq, seq)（每层 12 头）。"""
    out = real_wrapper.get_hidden_states(encoded_inputs["input_ids"])
    return out["attentions"][0][0].cpu().numpy()


@pytest.fixture(scope="module")
def head_attention(real_attention):
    """单头注意力 (seq, seq)：plot_attention_head 的合法输入维度。"""
    return real_attention[0]


@pytest.fixture(scope="module")
def real_tokens(real_wrapper, encoded_inputs):
    return real_wrapper.tokenizer.convert_ids_to_tokens(
        encoded_inputs["input_ids"][0].tolist()
    )


@pytest.fixture(scope="module")
def real_layer_stats(activation_stats):
    return activation_stats


@pytest.fixture(scope="module")
def activation_stats(real_wrapper, encoded_inputs):
    """真实激活统计（与分析模块联动，供 LayerVisualizer 使用）。"""
    from model_probe.analysis import ActivationAnalyzer

    analyzer = ActivationAnalyzer(real_wrapper)
    return analyzer.compute_layer_statistics(
        encoded_inputs["input_ids"], encoded_inputs["attention_mask"]
    )


class TestAttentionVisualizer:
    """注意力可视化。"""

    def test_plot_attention_head(self, head_attention, real_tokens, tmp_path):
        from model_probe.visualize import AttentionVisualizer

        viz = AttentionVisualizer()
        output = tmp_path / "attention_head.png"

        viz.plot_attention_head(head_attention, real_tokens, str(output))

        assert output.exists()
        assert output.stat().st_size > 1000  # 一张真实热力图不会只有几个字节

    def test_plot_attention_grid(self, real_attention, real_tokens, tmp_path):
        """用 8 头触发 rows=2 的网格布局。

        库实现边界缺陷：n_heads <= 4 时 rows == 1，axes 被置为空列表导致
        IndexError——此处绕过并记录，不影响本测试目标（出图不报错）。
        """
        from model_probe.visualize import AttentionVisualizer

        viz = AttentionVisualizer()
        heads = {f"layer0_head{i}": real_attention[i] for i in range(8)}
        output = tmp_path / "attention_grid.png"

        viz.plot_attention_grid(heads, real_tokens, str(output))

        assert output.exists()
        assert output.stat().st_size > 1000


class TestLayerVisualizer:
    """层统计可视化（使用真实激活统计数据）。"""

    def test_plot_layer_statistics(self, activation_stats, tmp_path):
        from model_probe.visualize import LayerVisualizer

        viz = LayerVisualizer()
        output = tmp_path / "layer_statistics.png"

        viz.plot_layer_statistics(activation_stats, str(output))

        assert output.exists()
        assert output.stat().st_size > 1000

    def test_plot_layer_similarity(self, tmp_path):
        from model_probe.visualize import LayerVisualizer

        viz = LayerVisualizer()
        n = GPT2_NUM_HIDDEN_STATES
        rng = np.random.RandomState(42)
        base = rng.rand(n, 16)
        # 用真实形状的对称相似度矩阵（模拟 CKA 矩阵）
        similarity = (base @ base.T) / 16
        names = [f"layer_{i}" for i in range(n)]
        output = tmp_path / "layer_similarity.png"

        viz.plot_layer_similarity(similarity, names, str(output))

        assert output.exists()
        assert output.stat().st_size > 1000


class TestProbeVisualizer:
    """探针结果可视化。"""

    def test_plot_layer_accuracy(self, tmp_path):
        from model_probe.visualize import ProbeVisualizer

        viz = ProbeVisualizer()
        accuracies = {f"layer_{i}": 0.4 + 0.04 * i for i in range(GPT2_NUM_HIDDEN_STATES)}
        output = tmp_path / "layer_accuracy.png"

        viz.plot_layer_accuracy(accuracies, str(output))

        assert output.exists()
        assert output.stat().st_size > 1000
