"""
核心模块：模型封装、Hook管理、显存优化
"""

import torch
import torch.nn as nn
from collections import deque
from typing import Dict, List, Optional, Callable, Any, Union
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
import gc

from .config import ModelConfig


class ModelWrapper:
    """
    统一模型封装，支持PyTorch原生模型和HuggingFace模型
    """
    
    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.model: Optional[nn.Module] = None
        self.tokenizer: Optional[Any] = None
        
    def load_model(self, for_generation: bool = True) -> "ModelWrapper":
        """加载模型
        
        Args:
            for_generation: 是否加载带生成能力的模型
        """
        print(f"Loading model: {self.config.name_or_path}")
        
        load_kwargs = {
            "torch_dtype": self.config.dtype,
            "trust_remote_code": True,
            "attn_implementation": "eager" if self.config.output_attentions else "sdpa"
        }
        
        if for_generation:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.name_or_path,
                **load_kwargs
            )
        else:
            self.model = AutoModel.from_pretrained(
                self.config.name_or_path,
                **load_kwargs
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.name_or_path,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.to(self.config.device)
        self.model.eval()
        
        if not self.config.use_cache:
            self.model.config.use_cache = False
        
        if self.config.output_attentions and hasattr(self.model.config, 'output_attentions'):
            try:
                self.model.config.output_attentions = True
            except ValueError:
                if hasattr(self.model.config, 'attn_implementation'):
                    self.model.config.attn_implementation = 'eager'
                self.model.config.output_attentions = True
            
        return self
    
    def get_hidden_states(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True
    ) -> Dict[str, torch.Tensor]:
        """获取隐藏层输出"""
        mask = attention_mask.to(self.config.device) if attention_mask is not None else None
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids.to(self.config.device),
                attention_mask=mask,
                output_hidden_states=output_hidden_states,
                use_cache=self.config.use_cache
            )
        
        hidden_states = outputs.hidden_states if output_hidden_states else outputs.last_hidden_state
        
        result = {
            "last_hidden_state": hidden_states[-1],
            "all_hidden_states": hidden_states if isinstance(hidden_states, tuple) else tuple(hidden_states),
            "pooler_output": outputs.pooler_output if hasattr(outputs, "pooler_output") else None,
        }
        
        if hasattr(outputs, "attentions") and outputs.attentions:
            result["attentions"] = outputs.attentions
            
        return result
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = True,
        **kwargs
    ) -> torch.Tensor:
        """文本生成"""
        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids.to(self.config.device),
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        # 采样参数仅在采样模式下传递，贪婪解码时传入会触发 transformers 警告
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        gen_kwargs.update(kwargs)

        self.model.eval()

        with torch.no_grad():
            outputs = self.model.generate(**gen_kwargs)

        return outputs
    
    def get_module_names(self) -> List[str]:
        """获取所有子模块名称（含注意力/MLP/LayerNorm 等子结构）"""
        return [name for name, _ in self.model.named_modules() if len(name.split(".")) > 1]

    def get_decoder_layers(self) -> List[str]:
        """获取顶层 Transformer 块名称（如 gpt2 的 transformer.h.0~11）

        按常见命名模式探测，返回按层序号排序的结果；未匹配到则返回空列表。
        """
        common_prefixes = (
            "transformer.h",
            "model.layers",
            "encoder.layer",
            "transformer.encoder.layers",
            "layers",
        )
        all_names = [name for name, _ in self.model.named_modules()]
        for prefix in common_prefixes:
            suffix_start = len(prefix) + 1  # 跳过分隔点
            layers = [
                n for n in all_names
                if n.startswith(prefix + ".") and n[suffix_start:].isdigit()
            ]
            if layers:
                return sorted(layers, key=lambda n: int(n[suffix_start:]))
        return []
    
    def get_parameter_count(self) -> int:
        """获取参数数量"""
        return sum(p.numel() for p in self.model.parameters())
    
    def get_device(self) -> str:
        """获取设备"""
        return next(self.model.parameters()).device.type
    
    def clear_cache(self):
        """清理内存缓存（gc + CUDA 显存）"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def __repr__(self):
        return f"ModelWrapper(model={self.config.name_or_path}, params={self.get_parameter_count():,})"


class HookManager:
    """
    Hook管理器：用于捕获中间层激活值
    """
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.hooks: Dict[str, torch.utils.hooks.RemovableHandle] = {}
        self.activations: Dict[str, deque] = {}
        
    def register_hooks(
        self,
        layer_names: List[str],
        max_samples: Optional[int] = None,
    ) -> "HookManager":
        """注册多个层的Hook（前向激活捕获）

        Args:
            layer_names: 层名称列表（如 "transformer.h.0"）
            max_samples: 每层最多保留的捕获条数（None=不限）。
                批量实验建议设置，防止 CPU 内存随捕获次数线性堆积。

        Returns:
            self（支持链式调用）

        Raises:
            ValueError: 层名无法解析；或与已注册层重名——重复注册会导致
                旧 handle 泄漏且同一前向被捕获两次，显式报错优于静默污染数据。
        """
        for name in layer_names:
            if name in self.hooks:
                raise ValueError(
                    f"层 '{name}' 已注册 hook；请先 remove_hooks() 或换用其他层名"
                )
            module = self._get_module_by_name(name)
            if module is None:
                raise ValueError(f"无法解析层名: '{name}'（可用 get_module_names() 查看合法名称）")
            self.activations[name] = deque(maxlen=max_samples)
            self.hooks[name] = module.register_forward_hook(
                self._make_hook_fn(name)
            )
        return self

    def _make_hook_fn(self, name: str) -> Callable:
        """创建hook函数（None 输出直接跳过，不产生占位元素）"""
        def hook_fn(module, input, output):
            if isinstance(output, torch.Tensor):
                self.activations[name].append(output.detach().cpu())
            elif isinstance(output, tuple) and len(output) > 0 and output[0] is not None:
                self.activations[name].append(output[0].detach().cpu())
        return hook_fn
    
    def _get_module_by_name(self, name: str) -> Optional[nn.Module]:
        """通过名称获取模块（解析失败返回 None，由调用方决定报错策略）"""
        parts = name.split(".")
        module = self.model
        for part in parts:
            if part.isdigit():
                try:
                    module = module[int(part)]
                except (IndexError, KeyError, TypeError):
                    return None
            else:
                module = getattr(module, part, None)
            if module is None:
                return None
        return module
    
    def get_activations(self, clear: bool = True) -> Dict[str, torch.Tensor]:
        """获取激活值（合并batch维度）"""
        result = {}
        for name, acts in self.activations.items():
            if len(acts) > 0:
                result[name] = torch.cat(list(acts), dim=0)
        if clear:
            self.clear()
        return result
    
    def clear(self):
        """清空激活值"""
        for acts in self.activations.values():
            acts.clear()
            
    def remove_hooks(self):
        """移除所有hooks"""
        for handle in self.hooks.values():
            handle.remove()
        self.hooks.clear()
        self.activations.clear()


class MemoryOptimizer:
    """
    显存优化工具
    """
    
    @staticmethod
    def enable_gradient_checkpointing(model: nn.Module):
        """启用梯度检查点以节省显存"""
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        elif hasattr(model, "enable_gradient_checkpointing"):
            model.enable_gradient_checkpointing()
            
    @staticmethod
    def enable_cpu_offload(model: nn.Module, accelerator: Any = None):
        """启用CPU卸载"""
        if accelerator is not None:
            accelerator.prepare_model(model, device_placement=True)
            
    @staticmethod
    def get_memory_usage() -> Dict[str, float]:
        """获取显存使用情况（MB；仅 CUDA 设备有意义，CPU 分支返回全 0 占位）"""
        if torch.cuda.is_available():
            return {
                "allocated": torch.cuda.memory_allocated() / 1024**2,
                "reserved": torch.cuda.memory_reserved() / 1024**2,
                "max_allocated": torch.cuda.max_memory_allocated() / 1024**2,
            }
        return {"allocated": 0, "reserved": 0, "max_allocated": 0}
    
    @staticmethod
    def print_memory_usage(prefix: str = ""):
        """打印显存使用"""
        mem = MemoryOptimizer.get_memory_usage()
        if mem["allocated"] > 0:
            print(f"{prefix}GPU Memory: {mem['allocated']:.1f}MB allocated, {mem['reserved']:.1f}MB reserved")
