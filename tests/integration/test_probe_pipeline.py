"""探针流水线集成测试：真实模型激活 → 特征提取 → LinearProbe 训练/预测。

用真实 GPT-2 的 hidden states 作为特征训练线性探针，
验证「表征 → 分类」全链路在真实数据上成立。
"""

import numpy as np
import pytest
import torch

from tests.integration.conftest import GPT2_HIDDEN_DIM

pytestmark = pytest.mark.integration

# 同模板、末词决定类别的词法锚定探针任务（知识探针的标准做法）：
# 类别信号集中在末尾实体词上，真实隐藏状态中方向一致、可线性区分
COUNTRIES = [
    "France", "Germany", "Italy", "Spain", "Portugal", "Greece",
    "Poland", "Austria", "Norway", "Sweden", "Denmark", "Finland",
]
PROMPTS_CLASS_0 = [f"The capital of {c} is Paris." for c in COUNTRIES]
PROMPTS_CLASS_1 = [f"The capital of {c} is London." for c in COUNTRIES]

NUM_CLASSES = 2


def _extract_pooled_features(wrapper, prompts):
    """提取真实模型的句子级特征（last hidden state 对序列取均值）。"""
    features = []
    for prompt in prompts:
        inputs = wrapper.tokenizer(prompt, return_tensors="pt")
        out = wrapper.get_hidden_states(inputs["input_ids"], inputs["attention_mask"])
        pooled = out["last_hidden_state"].mean(dim=1).squeeze(0)  # (768,)
        features.append(pooled.numpy())
    return np.stack(features)  # (n, 768)


@pytest.fixture(scope="module")
def probe_dataset(real_wrapper):
    prompts = PROMPTS_CLASS_0 + PROMPTS_CLASS_1
    labels = np.array([0] * len(PROMPTS_CLASS_0) + [1] * len(PROMPTS_CLASS_1))
    X = _extract_pooled_features(real_wrapper, prompts)
    return X, labels


@pytest.fixture(scope="module")
def probe_dataset_triple(real_wrapper):
    """三分类：同模板、末词决定类别（Paris / London / Berlin）。"""
    prompts = PROMPTS_CLASS_0 + PROMPTS_CLASS_1 + [
        f"The capital of {c} is Berlin." for c in COUNTRIES
    ]
    labels = np.array(
        [0] * len(PROMPTS_CLASS_0)
        + [1] * len(PROMPTS_CLASS_1)
        + [2] * len(COUNTRIES)
    )
    X = _extract_pooled_features(real_wrapper, prompts)
    return X, labels


class TestProbeOnRealFeatures:
    """用真实激活值训练线性探针。"""

    def test_feature_extraction_shape(self, probe_dataset):
        X, y = probe_dataset
        n = len(PROMPTS_CLASS_0) + len(PROMPTS_CLASS_1)
        assert X.shape == (n, GPT2_HIDDEN_DIM)
        assert y.shape == (n,)
        # 特征应有实质数值内容
        assert np.isfinite(X).all()
        assert np.abs(X).std() > 0

    def test_linear_probe_fit_predict(self, probe_dataset):
        from model_probe.probes import LinearProbe, ProbeConfig

        X, y = probe_dataset
        config = ProbeConfig(hidden_dim=GPT2_HIDDEN_DIM, num_classes=2)
        probe = LinearProbe(config)

        history = probe.fit(X, y, epochs=50, verbose=False)

        assert probe.is_fitted
        # 训练损失应显著下降（真实特征下二分类任务可学习）
        assert history["train_loss"][0] > history["train_loss"][-1]
        assert history["train_loss"][-1] < history["train_loss"][0] * 0.9

        pred = probe.predict(X)
        assert len(pred) == len(X)
        assert set(np.unique(pred)).issubset({0, 1})

    def test_binary_predict_uses_threshold(self, probe_dataset):
        """二分类 predict 走 sigmoid 阈值：训练收敛后应能分开两类（此前恒返回 0）。"""
        from model_probe.probes import LinearProbe, ProbeConfig

        X, y = probe_dataset
        probe = LinearProbe(ProbeConfig(hidden_dim=GPT2_HIDDEN_DIM, num_classes=2))
        probe.fit(X, y, epochs=50, verbose=False)

        pred = probe.predict(X)
        assert len(np.unique(pred)) == 2  # 两类都应被预测到
        accuracy = float((pred == y).mean())
        assert accuracy >= 0.9

    def test_probe_learns_separable_classes(self, probe_dataset_triple):
        """multiclass 探针（out_dim>=2 时 argmax 正常）应学到词法锚定的类别。"""
        from model_probe.probes import LinearProbe, ProbeConfig

        X, y = probe_dataset_triple
        config = ProbeConfig(hidden_dim=GPT2_HIDDEN_DIM, num_classes=3)
        probe = LinearProbe(config)
        history = probe.fit(X, y, epochs=50, verbose=False)

        assert history["train_loss"][-1] < history["train_loss"][0]

        pred = probe.predict(X)
        accuracy = float((pred == y).mean())
        assert accuracy >= 0.9, f"探针准确率过低: {accuracy:.2f}"


class TestRepresentationAnalysisOnRealFeatures:
    """真实特征的表示分析（PCA）。"""

    def test_pca_on_real_features(self, probe_dataset):
        from model_probe.probes import RepresentationAnalyzer

        X, _ = probe_dataset
        analyzer = RepresentationAnalyzer()
        n_components = 16
        X_pca, pca = analyzer.compute_pca(X, n_components=n_components)

        assert X_pca.shape == (len(X), n_components)
        # 主成分方差应递减（PCA 的基本性质）
        ratios = pca.explained_variance_ratio_
        assert (np.diff(ratios) <= 1e-9).all()
        # 前几个主成分应解释相当比例的方差
        assert ratios.sum() > 0.5
