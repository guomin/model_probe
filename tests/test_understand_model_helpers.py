"""understand_model 脚本辅助函数的单元测试(无需模型权重)。

集成测试(需本地 models/gpt2 权重)标记为 @pytest.mark.integration，
默认被 pytest.ini 的 addopts 排除，用 `pytest -m integration` 显式触发。
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "examples" / "scripts" / "understand_model.py"


def load_understand_model():
    spec = importlib.util.spec_from_file_location("understand_model_test", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("understand_model_test", mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def um():
    return load_understand_model()


def fake_offsets(sent):
    """按空格切分构造近似 token offsets，用于无模型的纯单元测试。"""
    out, i = [], 0
    for w in sent.split(" "):
        if not w:
            continue
        out.append((i, i + len(w)))
        i += len(w) + 1
    return out


class TestFindTokenPosition:
    SENT_MIXED = "The suitcase wouldn't fit the trophy because it was too small."

    def test_whole_word_match(self, um):
        sent = "The cat sat on the mat because it was tired."
        pos = um.find_token_position(fake_offsets(sent), sent, "it")
        assert sent.split(" ")[pos] == "it"

    def test_skips_inner_substring_of_suitcase(self, um):
        # "suitcase" 内部含 "it" 子串，必须匹配到独立的 "it"
        pos = um.find_token_position(fake_offsets(self.SENT_MIXED), self.SENT_MIXED, "it")
        assert self.SENT_MIXED.split(" ")[pos] == "it"
        assert pos != 1

    def test_finds_it_after_quite(self, um):
        # "quite" 内部含 "it" 子串
        sent = "In winter it snows quite often here."
        pos = um.find_token_position(fake_offsets(sent), sent, "it")
        assert sent.split(" ")[pos] == "it"

    def test_word_not_found_raises(self, um):
        sent = "The cat sat."
        with pytest.raises(ValueError):
            um.find_token_position(fake_offsets(sent), sent, "dog")


class TestAttentionRollout:
    def test_identity_layers_stay_identity(self, um):
        I = np.eye(3)
        R = um.attention_rollout([I.copy(), I.copy(), I.copy()])
        assert np.allclose(R, I)

    def test_rows_normalized(self, um):
        rng = np.random.default_rng(0)
        layers = [rng.random((4, 4)) for _ in range(3)]
        R = um.attention_rollout(layers)
        assert np.allclose(R.sum(axis=-1), 1.0)

    def test_two_layer_hand_computed(self, um):
        A1 = np.array([[0.0, 1.0], [0.0, 0.0]])  # token1 全部关注 token0
        A2 = np.eye(2)
        R = um.attention_rollout([A1, A2])
        # A_res1 = 0.5I + 0.5A1，行归一后 row1=[0,1]；A_res2 = 0.5I + 0.5I = I → R = 归一后的 A_res1
        expected = np.array([[0.5, 0.5], [0.0, 1.0]])
        assert np.allclose(R, expected)
        assert R[1, 0] == 0.0 and R[1, 1] == 1.0


class TestToJsonable:
    def test_numpy_types(self, um):
        out = um.to_jsonable({
            "arr": np.array([1.0, 2.0]),
            "f": np.float32(3.5),
            "i": np.int64(7),
            "t": (1, (np.float64(2.0),)),
        })
        assert out["arr"] == [1.0, 2.0]
        assert out["f"] == 3.5 and isinstance(out["f"], float)
        assert out["i"] == 7 and isinstance(out["i"], int)
        assert out["t"] == [1, [2.0]]

    def test_nested_dict_keys_strified(self, um):
        out = um.to_jsonable({(9, 0): {"a": np.float64(1.0)}})
        assert out == {"(9, 0)": {"a": 1.0}}


@pytest.mark.integration
class TestExtractTargetSpanIntegration:
    def test_span_shapes_and_semantics(self, um):
        if not Path("models/gpt2").exists():
            pytest.skip("需要本地 models/gpt2")
        import torch
        from model_probe.core import ModelWrapper, ModelConfig

        w = ModelWrapper(ModelConfig(name_or_path="models/gpt2", device="cpu"))
        w.load_model(for_generation=False)
        sent = "The cat sat on the mat because it was tired."
        span_reps, last_reps = um._extract_target_span(w, sent, "cat")
        assert len(span_reps) == 13 and len(last_reps) == 13
        assert span_reps[0].shape == (768,)
        # cat 的 span 表示 != 句末 token 表示
        assert not np.allclose(span_reps[0], last_reps[0])
