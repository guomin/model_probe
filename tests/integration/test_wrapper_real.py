"""真实 GPT-2 上的 ModelWrapper 集成测试。

验证加载、hidden states 结构、生成、hook 捕获与内存工具，
全部使用真实权重而非 mock。
"""

import pytest
import torch

from tests.integration.conftest import (
    GPT2_HIDDEN_DIM,
    GPT2_NUM_BLOCKS,
    GPT2_NUM_HEADS,
    GPT2_NUM_HIDDEN_STATES,
)

pytestmark = pytest.mark.integration


class TestRealModelLoading:
    """真实模型加载与基本结构。"""

    def test_loads_local_gpt2(self, real_wrapper):
        assert real_wrapper.model is not None
        assert real_wrapper.tokenizer is not None
        # 确认加载的是本地路径指向的 GPT-2，而非其他模型
        assert real_wrapper.model.config.model_type == "gpt2"
        # 加载路径必须指向仓库内权重目录
        assert str(real_wrapper.config.name_or_path).endswith("models\\gpt2") or str(
            real_wrapper.config.name_or_path
        ).endswith("models/gpt2")

    def test_device_is_cpu(self, real_wrapper):
        assert real_wrapper.config.device == "cpu"
        assert next(real_wrapper.model.parameters()).device.type == "cpu"


class TestHiddenStates:
    """真实模型的 hidden states 结构。"""

    def test_all_hidden_states_shape(self, real_wrapper, encoded_inputs):
        out = real_wrapper.get_hidden_states(
            encoded_inputs["input_ids"], encoded_inputs["attention_mask"]
        )
        hidden = out["all_hidden_states"]
        assert len(hidden) == GPT2_NUM_HIDDEN_STATES

        seq_len = encoded_inputs["input_ids"].shape[1]
        for h in hidden:
            assert h.shape == (1, seq_len, GPT2_HIDDEN_DIM)

    def test_hidden_states_differ_across_layers(self, real_wrapper, encoded_inputs):
        out = real_wrapper.get_hidden_states(encoded_inputs["input_ids"])
        hidden = out["all_hidden_states"]
        # 各层输出应有实质差异（不是恒等复制）
        assert not torch.allclose(hidden[0], hidden[-1])
        assert not torch.allclose(hidden[3], hidden[8])

    def test_attentions_structure(self, real_wrapper, encoded_inputs):
        out = real_wrapper.get_hidden_states(
            encoded_inputs["input_ids"], encoded_inputs["attention_mask"]
        )
        assert "attentions" in out
        attentions = out["attentions"]
        assert len(attentions) == GPT2_NUM_BLOCKS
        seq_len = encoded_inputs["input_ids"].shape[1]
        for attn in attentions:
            assert attn.shape == (1, GPT2_NUM_HEADS, seq_len, seq_len)


class TestGeneration:
    """真实模型文本生成。"""

    def test_generate_continues_prompt(self, real_wrapper):
        prompt = "The capital of France is"
        ids = real_wrapper.tokenizer(prompt, return_tensors="pt")["input_ids"]
        out = real_wrapper.generate(ids, max_new_tokens=8, do_sample=False)
        # 贪婪解码 + 固定输入：输出长度 = 输入长度 + 新 token 数
        assert out.shape == (1, ids.shape[1] + 8)
        text = real_wrapper.tokenizer.decode(out[0], skip_special_tokens=True)
        assert text.lower().startswith(prompt.lower())

    def test_generate_is_deterministic_when_greedy(self, real_wrapper):
        ids = real_wrapper.tokenizer("The sun rises in the", return_tensors="pt")["input_ids"]
        out1 = real_wrapper.generate(ids, max_new_tokens=5, do_sample=False)
        out2 = real_wrapper.generate(ids, max_new_tokens=5, do_sample=False)
        assert torch.equal(out1, out2)


class TestHooks:
    """hook 注册与激活捕获（统一经 HookManager）。"""

    def test_duplicate_registration_raises(self, real_wrapper):
        """同名层重复注册应显式报错（防止 handle 泄漏与捕获翻倍）"""
        from model_probe.core.wrapper import HookManager

        hm = HookManager(real_wrapper.model)
        hm.register_hooks(["transformer.h.0"])

        with pytest.raises(ValueError, match="已注册"):
            hm.register_hooks(["transformer.h.0"])

        hm.remove_hooks()

    def test_invalid_layer_name_raises(self, real_wrapper):
        """无法解析的层名应显式报错（此前静默跳过，会导致捕获为空且无告警）"""
        from model_probe.core.wrapper import HookManager

        hm = HookManager(real_wrapper.model)
        with pytest.raises(ValueError, match="无法解析层名"):
            hm.register_hooks(["transformer.h.999"])
        assert len(hm.hooks) == 0

    def test_max_samples_capacity(self, real_wrapper, encoded_inputs):
        """max_samples 限制每层保留最近 N 次捕获（多次前向不无限堆积内存）"""
        from model_probe.core.wrapper import HookManager

        hm = HookManager(real_wrapper.model)
        hm.register_hooks(["transformer.h.0"], max_samples=2)
        for _ in range(3):
            real_wrapper.get_hidden_states(encoded_inputs["input_ids"])
        acts = hm.get_activations(clear=True)

        assert acts["transformer.h.0"].shape[0] == 2
        hm.remove_hooks()

    def test_hook_manager_captures_named_layers(self, real_wrapper, encoded_inputs):
        from model_probe.core.wrapper import HookManager

        hm = HookManager(real_wrapper.model)
        hm.register_hooks(["transformer.h.0", "transformer.h.11"])
        real_wrapper.get_hidden_states(encoded_inputs["input_ids"])
        acts = hm.get_activations(clear=True)

        assert set(acts.keys()) == {"transformer.h.0", "transformer.h.11"}
        for name, activation in acts.items():
            assert activation.shape[-1] == GPT2_HIDDEN_DIM
        # 首尾层激活应有差异
        assert not torch.allclose(acts["transformer.h.0"], acts["transformer.h.11"])

        hm.remove_hooks()


class TestMemoryTools:
    """MemoryOptimizer 在 CPU 环境下的行为。"""

    def test_memory_usage_keys(self):
        from model_probe.core.wrapper import MemoryOptimizer

        mem = MemoryOptimizer.get_memory_usage()
        assert set(mem.keys()) == {"allocated", "reserved", "max_allocated"}

    def test_memory_usage_zero_on_cpu(self):
        from model_probe.core.wrapper import MemoryOptimizer

        if torch.cuda.is_available():
            pytest.skip("存在 GPU，CPU 分支不适用")
        mem = MemoryOptimizer.get_memory_usage()
        assert mem["allocated"] == 0.0
