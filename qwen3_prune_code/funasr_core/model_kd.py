# Copyright 2026 Plaud-AI.
"""Qwen3-ASR decoder 剪枝的蒸馏恢复训练(渐进剪枝实验设计说明 §5)。

结构:冻结的 28 层 Teacher + 剪层 Student,统一损失
    L = L_CE + λ_logit·T²·KL(teacher/T ‖ student/T) + λ_hidden·锚点归一化MSE

冻结约定(§5.2 第一轮):
  - Student audio_tower(含 projector)、embed_tokens、lm_head 冻结;
  - Student thinker.model.layers + final norm 训练;
  - Teacher 全冻结、常驻 eval;
  - unfreeze_projector=True 为补救开关(配 param_groups 降 LR 用)。

Hidden KD 用 forward hook 抓锚点层输出(不依赖 output_hidden_states 透传,
且只保留锚点、不留全部 hidden)。锚点默认在 student 浅/中/深/末各取一层,
teacher 侧按 teacher_map.json 的累计映射对齐。

funasr trainer 契约:forward -> (loss, stats, weight)。
"""
import json
import logging
import os
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from funasr.metrics.compute_acc import compute_accuracy
from funasr.register import tables
from funasr.train_utils.device_funcs import force_gatherable

DTYPE_MAP = {
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "float16": torch.float16, "fp16": torch.float16,
    "float32": torch.float32, "fp32": torch.float32,
}


def _freeze(m: nn.Module):
    for p in m.parameters():
        p.requires_grad = False


class _AnchorTap:
    """挂在 decoder layer 上的 hook,记录该层输出 hidden(layer 输出为 tuple 的 [0])。"""

    def __init__(self):
        self.value = None

    def __call__(self, module, args, output):
        self.value = output[0] if isinstance(output, tuple) else output


@tables.register("model_classes", "Qwen3AsrKD")
class Qwen3AsrKD(nn.Module):
    def __init__(
        self,
        student_path: str,
        teacher_path: str,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        kd_temperature: float = 2.0,
        lambda_logit: float = 0.5,
        lambda_hidden: float = 0.1,
        hidden_anchors: Optional[List[int]] = None,  # student 层号;None=浅/中/深/末自动
        unfreeze_projector: bool = False,            # 补救开关(§5.2)
        gradient_checkpointing: bool = False,
        length_normalized_loss: bool = False,
        **kwargs,
    ):
        super().__init__()
        from .processor import Qwen3ASRForConditionalGeneration

        torch_dtype = DTYPE_MAP[dtype] if isinstance(dtype, str) else dtype
        rank = int(os.environ.get("RANK", 0))

        self.student = Qwen3ASRForConditionalGeneration.from_pretrained(
            student_path, dtype=torch_dtype, attn_implementation=attn_implementation
        )
        self.teacher = Qwen3ASRForConditionalGeneration.from_pretrained(
            teacher_path, dtype=torch_dtype, attn_implementation=attn_implementation
        )
        _freeze(self.teacher)
        self.teacher.eval()

        # ---- student 冻结边界:只训 decoder layers + final norm ----
        _freeze(self.student)
        for p in self.student.thinker.model.layers.parameters():
            p.requires_grad = True
        for p in self.student.thinker.model.norm.parameters():
            p.requires_grad = True
        if unfreeze_projector:
            # Qwen3-ASR 的 projector 在 audio_tower 内(proj* 命名)
            n_un = 0
            for name, p in self.student.thinker.audio_tower.named_parameters():
                if "proj" in name:
                    p.requires_grad = True
                    n_un += p.numel()
            if rank == 0:
                logging.info(f"Qwen3AsrKD 补救:解冻 projector {n_un/1e6:.2f}M 参数")

        # embed 与 lm_head 若 tied 则天然共享;都冻结,无需 untie
        s_head = self.student.thinker.lm_head
        s_embed = self.student.thinker.model.get_input_embeddings()
        self._head_tied = s_head.weight.data_ptr() == s_embed.weight.data_ptr()

        # ---- 层映射与锚点 ----
        map_f = os.path.join(student_path, "teacher_map.json")
        with open(map_f) as f:
            self.student_to_teacher = json.load(f)["student_to_teacher"]
        n_s = len(self.student.thinker.model.layers)
        n_t = len(self.teacher.thinker.model.layers)
        assert len(self.student_to_teacher) == n_s, "teacher_map 与 student 层数不符"
        assert max(self.student_to_teacher) < n_t

        if hidden_anchors is None:
            hidden_anchors = sorted({
                max(0, round(n_s * 0.25) - 1), round(n_s * 0.5) - 1,
                round(n_s * 0.75) - 1, n_s - 1,
            })
        self.hidden_anchors = list(hidden_anchors)
        self.teacher_anchors = [self.student_to_teacher[i] for i in self.hidden_anchors]

        # ---- 锚点 hook ----
        self._s_taps = [_AnchorTap() for _ in self.hidden_anchors]
        self._t_taps = [_AnchorTap() for _ in self.teacher_anchors]
        for tap, i in zip(self._s_taps, self.hidden_anchors):
            self.student.thinker.model.layers[i].register_forward_hook(tap)
        for tap, i in zip(self._t_taps, self.teacher_anchors):
            self.teacher.thinker.model.layers[i].register_forward_hook(tap)

        if gradient_checkpointing:
            self.student.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.T = float(kd_temperature)
        self.lambda_logit = float(lambda_logit)
        self.lambda_hidden = float(lambda_hidden)
        self.length_normalized_loss = length_normalized_loss
        self._dtype = torch_dtype

        if rank == 0:
            n_train = sum(p.numel() for p in self.student.parameters() if p.requires_grad)
            n_stu = sum(p.numel() for p in self.student.parameters())
            logging.info(
                f"Qwen3AsrKD: student {n_s}L/{n_stu/1e9:.3f}B(可训 {n_train/1e6:.1f}M) "
                f"teacher {n_t}L(冻结); T={self.T} λ_logit={self.lambda_logit} "
                f"λ_hidden={self.lambda_hidden}; 锚点 s{self.hidden_anchors}->t{self.teacher_anchors}; "
                f"head_tied={self._head_tied}"
            )

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()  # teacher 永远 eval
        return self

    def forward(
        self,
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        input_features: torch.Tensor = None,
        feature_attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        **kwargs,
    ):
        if input_features is not None and input_features.dtype != self._dtype:
            input_features = input_features.to(self._dtype)

        # ---- teacher 前向(no_grad,先跑完及时释放中间激活)----
        with torch.no_grad():
            t_out = self.teacher.thinker(
                input_ids=input_ids, attention_mask=attention_mask,
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
                return_dict=True,
            )
            t_hiddens = [tap.value.detach() for tap in self._t_taps]
            tgt = labels != -100                    # 转写目标 token 位置
            t_logit_tgt = t_out.logits[tgt].float()  # (N_tgt, V)
            del t_out

        # ---- student 前向(CE 由 thinker 内部按 labels 计算)----
        s_out = self.student.thinker(
            input_ids=input_ids, attention_mask=attention_mask,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            labels=labels, return_dict=True,
        )
        ce = s_out.loss
        s_logit_tgt = s_out.logits[tgt].float()

        # ---- Logit KD(仅目标位置,T 缩放,fp32)----
        T = self.T
        kd_logit = F.kl_div(
            F.log_softmax(s_logit_tgt / T, dim=-1),
            F.softmax(t_logit_tgt / T, dim=-1),
            reduction="batchmean",
        ) * (T * T)

        # ---- Hidden KD(锚点,LayerNorm 归一后 MSE,有效序列位置)----
        valid = attention_mask.bool()
        kd_hidden = s_logit_tgt.new_zeros(())
        for tap_s, h_t in zip(self._s_taps, t_hiddens):
            h_s = tap_s.value
            d = h_s.shape[-1]
            hs = F.layer_norm(h_s.float(), (d,))[valid]
            ht = F.layer_norm(h_t.float(), (d,))[valid]
            kd_hidden = kd_hidden + F.mse_loss(hs, ht)
        kd_hidden = kd_hidden / max(len(self._s_taps), 1)

        loss = ce + self.lambda_logit * kd_logit + self.lambda_hidden * kd_hidden

        stats = {}
        with torch.no_grad():
            preds = torch.argmax(s_out.logits, dim=-1)
            stats["acc"] = compute_accuracy(preds[:, :-1], labels[:, 1:], ignore_label=-100)
        stats["loss"] = torch.clone(loss.detach())
        stats["ce"] = torch.clone(ce.detach())
        stats["kd_logit"] = torch.clone(kd_logit.detach())
        stats["kd_hidden"] = torch.clone(kd_hidden.detach())
        batch_size = int(input_ids.shape[0])
        stats["batch_size"] = batch_size

        weight = max(int((labels >= 0).sum()), 1) if self.length_normalized_loss else batch_size
        loss, stats, weight = force_gatherable((loss, stats, weight), loss.device)
        return loss, stats, weight

    # 评测/导出时只要 student
    def generate(self, *args, **kwargs):
        return self.student.generate(*args, **kwargs)
