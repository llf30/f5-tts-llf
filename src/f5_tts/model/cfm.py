"""
ein notation:
b - batch
n - sequence
nt - text sequence
nw - raw wave length
d - dimension
"""

from __future__ import annotations

from random import random
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchdiffeq import odeint

from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import (
    default,
    exists,
    get_epss_timesteps,
    lens_to_mask,
    list_str_to_idx,
    list_str_to_tensor,
    mask_from_frac_lengths,
)


class CFM(nn.Module):
    def __init__(
        self,
        transformer: nn.Module,
        sigma=0.0,
        odeint_kwargs: dict = dict(
            # atol = 1e-5,
            # rtol = 1e-5,
            method="euler"  # 'midpoint'
        ),
        audio_drop_prob=0.3,
        cond_drop_prob=0.2,
        num_channels=None,
        mel_spec_module: nn.Module | None = None,
        mel_spec_kwargs: dict = dict(),
        frac_lengths_mask: tuple[float, float] = (0.7, 1.0),
        vocab_char_map: dict[str:int] | None = None,
    ):
        super().__init__()
        # transformer: nn.Module: 传入一个 transformer 模型，用于处理输入数据。
		# sigma: 生成过程中使用的噪声参数，用于控制条件生成的程度。
		# odeint_kwargs: 定义数值积分方法，默认为 euler。
		# audio_drop_prob 和 cond_drop_prob: 控制音频和条件数据丢弃的概率，用于训练时增强模型鲁棒性。
		# num_channels: 用于设置模型的通道数量，默认为 None。
		# mel_spec_module 和 mel_spec_kwargs: 传入一个梅尔频谱模块和它的参数，用于将音频信号转换为梅尔频谱。
		# frac_lengths_mask: 用于生成掩码的比例范围。
		# vocab_char_map: 用于字符到词汇映射的字典，用于处理文本输入。

        # mel spec
        self.mel_spec = default(mel_spec_module, MelSpec(**mel_spec_kwargs))# **mel_spec_kwargs将字典参数解包传递给MelSpec构造函数（音频波形转换为Mel频谱图）
        num_channels = default(num_channels, self.mel_spec.n_mel_channels)# 设置通道数，默认使用mel频谱的mel通道数量，n_mel_channels通常是mel频谱图的频带数量（如80、128等）
        self.num_channels = num_channels

        # classifier-free guidance
        self.audio_drop_prob = audio_drop_prob# 音频 dropout 概率：在训练时随机丢弃音频条件信息的概率
        self.cond_drop_prob = cond_drop_prob# 条件 dropout 概率：在训练时随机丢弃其他条件信息的概率

        # transformer
        self.transformer = transformer
        dim = transformer.dim
        self.dim = dim

        # conditional flow related
        self.sigma = sigma# 条件流匹配相关参数，噪声水平参数，控制扩散过程中的噪声强度

        # sampling related
        self.odeint_kwargs = odeint_kwargs# 用于ODE（常微分方程）求解器的配置参数，通常包含atol(绝对误差容限)、rtol(相对误差容限)、method(求解方法)等

        # vocab map for tokenization
        self.vocab_char_map = vocab_char_map
        self.frac_lengths_mask = frac_lengths_mask

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.no_grad()
    def sample(
        self,
        cond: float["b n d"] | float["b nw"],  # noqa: F722
        text: int["b nt"] | list[str],  # noqa: F722
        duration: int | int["b"],  # noqa: F821
        *,
        lens: int["b"] | None = None,  # noqa: F821
        steps=32,
        cfg_strength=1.0,
        sway_sampling_coef=None,
        seed: int | None = None,
        max_duration=4096,
        vocoder: Callable[[float["b d n"]], float["b nw"]] | None = None,  # noqa: F722
        use_epss=True,
        no_ref_audio=False,
        duplicate_test=False,
        t_inter=0.1,
        edit_mask=None,
    ):
        self.eval()
        # raw wave

        if cond.ndim == 2: # 如果输入是2维（原始波形）
            cond = self.mel_spec(cond)#print("n_fft (帧长用于FFT):", cond.n_fft)# 帧长（FFT点数）print("hop_length:", cond.hop_length)# 帧移print("win_length:", cond.win_length)# 实际窗口长度（通常等于 n_fft）
            cond = cond.permute(0, 2, 1)
            cond_load_path = "/data/llf491176/F5-TTS/src/f5_tts/data/conditioning_mel.pt"
            torch.save(cond.cpu(), cond_load_path)
            assert cond.shape[-1] == self.num_channels

        cond = cond.to(next(self.parameters()).dtype)

        batch, cond_seq_len, device = *cond.shape[:2], cond.device
        if not exists(lens):
            lens = torch.full((batch,), cond_seq_len, device=device, dtype=torch.long)#若未提供 lens（各序列有效长度），则默认全部有效（全 cond_seq_len）
        # text
        if isinstance(text, list):
            if exists(self.vocab_char_map):# 如果存在词汇表映射
                text = list_str_to_idx(text, self.vocab_char_map).to(device)#已经是嵌入了
                print(text.shape)
            else:
                text = list_str_to_tensor(text).to(device)
            assert text.shape[0] == batch

        # duration

        cond_mask = lens_to_mask(lens)#参考音频的掩码
        if edit_mask is not None: # 如果有编辑掩码，进行合并
            cond_mask = cond_mask & edit_mask

        if isinstance(duration, int):
            duration = torch.full((batch,), duration, device=device, dtype=torch.long)

        duration = torch.maximum(
            torch.maximum((text != -1).sum(dim=-1), lens) + 1, duration
        )  # duration at least text/audio prompt length plus one token, so something is generated# 至少为 text 长度、cond 长度 +1，确保有内容生成
        duration = duration.clamp(max=max_duration)
        max_duration = duration.amax()#最大时长为当前批次最大值

        # duplicate test corner for inner time step oberservation 重复测试用于内部时间步长观察
        if duplicate_test:
            test_cond = F.pad(cond, (0, 0, cond_seq_len, max_duration - 2 * cond_seq_len), value=0.0)

        cond = F.pad(cond, (0, 0, 0, max_duration - cond_seq_len), value=0.0)# 填充条件序列到最大时长
        if no_ref_audio:# 如果不使用参考音频，置零
            cond = torch.zeros_like(cond)

        cond_mask = F.pad(cond_mask, (0, max_duration - cond_mask.shape[-1]), value=False)
        cond_mask = cond_mask.unsqueeze(-1)
        step_cond = torch.where(# 生成步进条件（允许通过lens直接控制条件音频）
            cond_mask, cond, torch.zeros_like(cond)
        )  # allow direct control (cut cond audio) with lens passed in

        if batch > 1:
            mask = lens_to_mask(duration)
        else:  # save memory and speed up, as single inference need no mask currently
            mask = None

        # neural ode# 定义神经ODE函数
        def fn(t, x):
            # at each step, conditioning is fixed
            # step_cond = torch.where(cond_mask, cond, torch.zeros_like(cond))

            # predict flow (cond)
            if cfg_strength < 1e-5:# 如果CFG强度很小，不使用分类器引导
                pred = self.transformer(
                    x=x,
                    cond=step_cond,
                    text=text,
                    time=t,
                    mask=mask,
                    drop_audio_cond=False,
                    drop_text=False,
                    cache=True,
                )
                return pred

            # predict flow (cond and uncond), for classifier-free guidance # 预测流（有条件和无条件）
            pred_cfg = self.transformer(
                x=x,
                cond=step_cond,
                text=text,
                time=t,
                mask=mask,
                cfg_infer=True,
                cache=True,
            )
            pred, null_pred = torch.chunk(pred_cfg, 2, dim=0) # 分割条件和无条件预测
            return pred + (pred - null_pred) * cfg_strength

        # noise input
        # to make sure batch inference result is same with different batch size, and for sure single inference
        # still some difference maybe due to convolutional layers
        y0 = []
        for dur in duration:# 为每个样本生成对应长度的噪声
            if exists(seed):
                torch.manual_seed(seed)
            y0.append(torch.randn(dur, self.num_channels, device=self.device, dtype=step_cond.dtype))
        y0 = pad_sequence(y0, padding_value=0, batch_first=True)

        t_start = 0

        # duplicate test corner for inner time step oberservation
        if duplicate_test:# 重复测试的特殊处理
            t_start = t_inter
            y0 = (1 - t_start) * y0 + t_start * test_cond# 时间插值
            steps = int(steps * (1 - t_start))

        if t_start == 0 and use_epss:  # use Empirically Pruned Step Sampling for low NFE# 使用经验剪枝步长采样（低NFE优化）
            t = get_epss_timesteps(steps, device=self.device, dtype=step_cond.dtype)
        else:
            t = torch.linspace(t_start, 1, steps + 1, device=self.device, dtype=step_cond.dtype)
        if sway_sampling_coef is not None:# 应用摆动采样系数
            t = t + sway_sampling_coef * (torch.cos(torch.pi / 2 * t) - 1 + t)

        trajectory = odeint(fn, y0, t, **self.odeint_kwargs)# 执行ODE积分求解
        self.transformer.clear_cache()
        # 获取最终采样结果
        sampled = trajectory[-1]
        out = sampled
        out = torch.where(cond_mask, cond, out)

        if exists(vocoder):
            out = out.permute(0, 2, 1)
            out = vocoder(out)

        return out, trajectory# 返回生成结果和轨迹

    def forward(#前向传播函数，实现条件流匹配的训练过程
        self,
        inp: float["b n d"] | float["b nw"],  # mel or raw wave  # noqa: F722前向传播函数，实现条件流匹配的训练过程
        text: int["b nt"] | list[str],  # noqa: F722
        *,
        lens: int["b"] | None = None,  # noqa: F821
        noise_scheduler: str | None = None,
    ):
        # handle raw wave  处理原始音频波形输入
        if inp.ndim == 2: # 如果输入是2维，说明是原始波形，需要转换为Mel频谱图
            inp = self.mel_spec(inp)# 提取Mel频谱图

            inp = inp.permute(0, 2, 1)# 调整维度顺序为 [batch, time, mel_channels]
            assert inp.shape[-1] == self.num_channels

        batch, seq_len, dtype, device, _σ1 = *inp.shape[:2], inp.dtype, self.device, self.sigma

        # handle text as string 处理文本
        if isinstance(text, list):# 处理文本输入为字符串的情况
            if exists(self.vocab_char_map):# 如果存在词汇映射表，将字符串转换为token索引
                text = list_str_to_idx(text, self.vocab_char_map).to(device)
            else:# 否则将字符串转换为张量
                text = list_str_to_tensor(text).to(device)
            assert text.shape[0] == batch

        # lens and mask处理序列长度和掩码
        if not exists(lens):
            lens = torch.full((batch,), seq_len, device=device)

        mask = lens_to_mask(lens, length=seq_len)  # useless here, as collate_fn will pad to max length in batch根据长度信息生成掩码（注释说这里没用，因为collate_fn会处理填充）
        # 生成随机片段用于掩码，实现条件填充训练
        # 从指定范围内随机选择掩码片段长度比例
        # get a random span to mask out for training conditionally
        frac_lengths = torch.zeros((batch,), device=self.device).float().uniform_(*self.frac_lengths_mask)#这是样本的掩码比例
        rand_span_mask = mask_from_frac_lengths(lens, frac_lengths)#遮蔽区间掩码

        if exists(mask):
            rand_span_mask &= mask#只有当两个对应位置都为 True 时

        # mel is x1
        x1 = inp# 设置条件流匹配的目标：x1是目标Mel频谱（真实数据）

        # x0 is gaussian noise
        x0 = torch.randn_like(x1)# x0是起始噪声（高斯噪声）

        # time step
        time = torch.rand((batch,), dtype=dtype, device=self.device)# 生成随机时间步
        # TODO. noise_scheduler

        # sample xt (φ_t(x) in the paper)采样中间状态 xt（论文中的φ_t(x)） # 使用线性插值：φ = (1-t) * x0 + t * x1
        t = time.unsqueeze(-1).unsqueeze(-1)# 扩展维度以支持广播
        φ = (1 - t) * x0 + t * x1 # 插值结果
        flow = x1 - x0 # 流向量（目标梯度）

        # only predict what is within the random mask span for infilling
        cond = torch.where(rand_span_mask[..., None], torch.zeros_like(x1), x1)#对张量 x1 做“选择性置零

        # transformer and cfg training with a drop rate # 使用classifier-free guidance进行训练，根据概率随机丢弃条件
        drop_audio_cond = random() < self.audio_drop_prob  # 训练阶段的条件丢弃
        if random() < self.cond_drop_prob:  # p_uncond in voicebox paper# 按概率同时丢弃音频和文本条件（voicebox论文中的p_uncond）
            drop_audio_cond = True
            drop_text = True
        else:
            drop_text = False

        # apply mask will use more memory; might adjust batchsize or batchsampler long sequence threshold
        # 应用Transformer进行预测
        pred = self.transformer(
            x=φ, cond=cond, text=text, time=time, drop_audio_cond=drop_audio_cond, drop_text=drop_text, mask=mask
        )

        # flow matching loss
        loss = F.mse_loss(pred, flow, reduction="none")# 计算每个元素的MSE
        loss = loss[rand_span_mask]# 只计算掩码片段内的损失

        return loss.mean(), cond, pred# 返回平均损失、条件和预测结果
