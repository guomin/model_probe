"""知识编辑与验证集成测试：Locator 定位 → LoRA 编辑 → validate → 困惑度评估。

编辑测试使用独立的 module 级 fresh_wrapper，避免 LoRA 补丁污染
session 级共享模型（探针/报告/可视化文件依赖干净的 session 模型）。
"""

import numpy as np
import pytest
import torch

from tests.integration.conftest import GPT2_HIDDEN_DIM, GPT2_NUM_BLOCKS, GPT2_NUM_HIDDEN_STATES, MODEL_DIR

pytestmark = pytest.mark.integration

PPL_TEXTS = [
    "The capital of France is Paris.",
    "Water boils at one hundred degrees Celsius.",
    "The cat sat on the mat and fell asleep.",
]


@pytest.fixture(scope="module")
def fresh_wrapper():
    """独立加载一份模型，供会产生补丁副作用的编辑测试使用。"""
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


class TestLocator:
    """知识定位器（只读操作，可安全使用 session 共享模型）。"""

    def test_find_knowledge_location(self, real_wrapper):
        from model_probe.editor import Locator

        locator = Locator(real_wrapper)
        results = locator.find_knowledge_location("Paris", prompt_template="{} is a {}.")

        assert len(results) == GPT2_NUM_HIDDEN_STATES
        for layer_name, info in results.items():
            assert layer_name.startswith("layer_")
            assert info["hidden_dim"] == GPT2_HIDDEN_DIM
            # 消融效果现为真实的相对能量误差（此前是占位字符串且必然崩溃）
            effect = info["ablation_effect"]
            assert isinstance(effect, float)
            assert np.isfinite(effect)
            assert effect >= 0

    def test_compute_knowledge_neurons(self, real_wrapper):
        from model_probe.editor import Locator

        locator = Locator(real_wrapper)
        result = locator.compute_knowledge_neurons(
            "The capital of France is Paris", "Paris", top_k=10
        )

        neurons = result["knowledge_neurons"]
        assert len(neurons) == 10
        assert all(0 <= i < GPT2_HIDDEN_DIM for i in neurons)

    def test_attention_based_locate(self, real_wrapper, encoded_inputs):
        from model_probe.editor import Locator

        locator = Locator(real_wrapper)
        attention_map = locator.attention_based_locate(
            encoded_inputs["input_ids"], target_pos=-1
        )

        seq_len = encoded_inputs["input_ids"].shape[1]
        # 返回按注意力层组织（gpt2 共 12 层），而非 hidden states 的 13 组
        assert len(attention_map) == GPT2_NUM_BLOCKS
        for layer_name, weights in attention_map.items():
            assert layer_name.startswith("layer_")
            assert weights.shape == (seq_len,)
            assert (weights >= 0).all()


class TestKnowledgeEditor:
    """LoRA 知识编辑。

    库实现：LoRA 权重零初始化。单层补丁时数学上等价恒等映射；
    多层补丁存在闭包晚绑定缺陷（所有 lora_forward 共享同一个
    original_forward 变量，全部指向最后一层），会破坏模型行为——
    以 xfail 单独记录。
    """

    def test_single_layer_lora_is_identity(self, fresh_wrapper):
        """单层 LoRA（零初始化）不应改变模型行为：困惑度逐位不变。"""
        from model_probe.editor import KnowledgeEditor
        from model_probe.verify import ModelEvaluator

        evaluator = ModelEvaluator(fresh_wrapper)
        ppl_before = evaluator.evaluate_perplexity(PPL_TEXTS)

        editor = KnowledgeEditor(fresh_wrapper)
        editor.apply_lora(["transformer.h.0.attn.c_attn"])  # 只命中 h.0 一层
        assert len(editor.lora_modules) == 2  # 一组 (A, B)

        ppl_after = evaluator.evaluate_perplexity(PPL_TEXTS)
        assert ppl_after == pytest.approx(ppl_before, rel=1e-9)

    def test_multi_layer_lora_is_identity(self, fresh_wrapper):
        """多层 LoRA（零初始化）应等价恒等映射。

        此前因闭包晚绑定全部引用最后一层的 original_forward，导致困惑度
        53.7→6218；改为默认参数绑定后，12 层补丁后行为应逐位不变。
        """
        from model_probe.editor import KnowledgeEditor
        from model_probe.verify import ModelEvaluator

        evaluator = ModelEvaluator(fresh_wrapper)
        ppl_before = evaluator.evaluate_perplexity(PPL_TEXTS)

        editor = KnowledgeEditor(fresh_wrapper)
        editor.apply_lora(["attn.c_attn"])  # 命中全部 12 层
        assert len(editor.lora_modules) == 24

        ppl_after = evaluator.evaluate_perplexity(PPL_TEXTS)
        assert ppl_after == pytest.approx(ppl_before, rel=1e-9)

    def test_lora_reset_restores_model(self, fresh_wrapper):
        """reset() 应恢复原始 forward：编辑可逆，困惑度回到编辑前水平。"""
        from model_probe.editor import KnowledgeEditor
        from model_probe.verify import ModelEvaluator

        evaluator = ModelEvaluator(fresh_wrapper)
        ppl_before = evaluator.evaluate_perplexity(PPL_TEXTS)

        editor = KnowledgeEditor(fresh_wrapper)
        editor.apply_lora(["attn.c_proj"])
        editor.reset()

        assert len(editor.lora_modules) == 0
        ppl_after_reset = evaluator.evaluate_perplexity(PPL_TEXTS)
        assert ppl_after_reset == pytest.approx(ppl_before, rel=1e-9)

    def test_validate_edit_structure(self, fresh_wrapper):
        from model_probe.editor import KnowledgeEditor

        editor = KnowledgeEditor(fresh_wrapper)
        editor.apply_lora(["mlp.c_fc"])

        report = editor.validate_edit(
            ["The capital of France is"], expected_outputs=["Paris"]
        )

        assert set(report.keys()) == {"results", "accuracy"}
        assert 0.0 <= report["accuracy"] <= 1.0
        assert len(report["results"]) == 1
        entry = report["results"][0]
        assert set(entry.keys()) == {"prompt", "expected", "generated", "match"}
        assert isinstance(entry["match"], bool)


class TestModelEvaluator:
    """困惑度评估（只读，使用干净的 session 模型）。"""

    def test_perplexity_on_real_model(self, real_wrapper):
        from model_probe.verify import ModelEvaluator

        evaluator = ModelEvaluator(real_wrapper)
        perplexity = evaluator.evaluate_perplexity(PPL_TEXTS)

        assert isinstance(perplexity, float)
        assert 1.0 < perplexity < 1000.0  # 简单英文文本，gpt2 困惑度的合理量级

    def test_perplexity_sensible_sentences_vs_gibberish(self, real_wrapper):
        """通顺文本的困惑度应显著低于乱码——量化验证评估器本身的判别力。"""
        from model_probe.verify import ModelEvaluator

        evaluator = ModelEvaluator(real_wrapper)
        ppl_normal = evaluator.evaluate_perplexity(PPL_TEXTS)
        ppl_gibberish = evaluator.evaluate_perplexity(
            ["zx qwv flk mmp ttx bbg hh nm zz", "qq vv kk ww pp jj xx cc nn mm zz"]
        )

        assert ppl_gibberish > ppl_normal
