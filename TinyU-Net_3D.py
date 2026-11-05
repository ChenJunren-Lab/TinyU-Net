"""将 ChenJunren-Lab/TinyU-Net 的官方 2D 网络逐项扩展到三维。

本文件是本项目的三维扩展，并非作者发布的官方三维实现。
保留 CMRF、四级编码/解码、BatchNorm 与默认通道；Conv/Pool/BN 升为 3D。
2D bicubic 无对应的三维接口，因此使用 trilinear，仍设 align_corners=False。
输入/输出分别为 [N, C, D, H, W] / [N, num_classes, D, H, W]，输出为 logits。
"""



# 直接运行本文件时也能找到项目工具，并兼容服务器的 MKL/OpenMP 导入顺序。

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.runtime import record_model_parameters
import numpy as np
from thop import clever_format, profile
from torchsummary import summary

def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def autopad(k, p=None, d=1):
    """与原版相同：按有效卷积核大小计算保持空间尺寸的 padding。"""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv3D(nn.Module):
    """原版 Conv 的三维扩展：Conv3d → BatchNorm3d → GELU。"""
    default_act = nn.GELU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv3d(c1, c2, k, s, autopad(k, p, d), groups=g,
                              dilation=d, bias=False)
        # 保留官方参数，不能用 GroupNorm 替换，否则已改变原架构。
        self.bn = nn.BatchNorm3d(c2, eps=0.001, momentum=0.03,
                                 affine=True, track_running_stats=True)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """仅供外部已完成 Conv-BN 融合时调用；正常推理仍使用 forward。"""
        return self.act(self.conv(x))


class DWConv3D(Conv3D):
    """保留原版 groups=gcd(c1,c2) 的分组规则。"""
    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class CMRFM3D(nn.Module):
    """Lightweight Cascade Multi-Receptive Fields Module 的三维扩展。"""
    def __init__(self, c1, c2, N=8, shortcut=True, g=1, e=0.5):
        super().__init__()
        _positive_int(c1, "c1")
        _positive_int(c2, "c2")
        _positive_int(N, "N")
        if c2 % (2 * N):
            raise ValueError(f"c2 must be divisible by 2*N ({2 * N}), got {c2}")
        if e != 0.5:
            raise ValueError("CMRFM3D preserves the official expansion e=0.5")
        # g 是原 CMRF 构造函数保留但未使用的参数，保留该接口以便逐行对照。
        _positive_int(g, "g")
        self.N = N
        self.c = int(c2 * e / self.N)
        self.add = shortcut and c1 == c2
        self.pwconv1 = Conv3D(c1, c2 // self.N, 1, 1)
        self.pwconv2 = Conv3D(c2 // 2, c2, 1, 1)
        self.m = nn.ModuleList(DWConv3D(self.c, self.c, k=3, act=False) for _ in range(N - 1))

    def forward(self, x):
        x_residual = x
        x = self.pwconv1(x)
        # 交错取偶数/奇数通道；不是按前后两半做 torch.chunk。
        x = [x[:, 0::2, :, :, :], x[:, 1::2, :, :, :]]
        # 每个卷积读取前一个分支，形成串行级联；不能改成并行卷积。
        x.extend(m(x[-1]) for m in self.m)
        x[0] = x[0] + x[1]
        x.pop(1)
        y = self.pwconv2(torch.cat(x, dim=1))
        return x_residual + y if self.add else y


class UNetEncoder3D(nn.Module):
    def __init__(self, in_channels, out_channels, cmrf_branches=8):
        super().__init__()
        self.cmrf = CMRFM3D(in_channels, out_channels, N=cmrf_branches)
        self.downsample = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.cmrf(x)
        return self.downsample(x), x


class UNetDecoder3D(nn.Module):
    def __init__(self, in_channels, out_channels, cmrf_branches=8):
        super().__init__()
        self.cmrf = CMRFM3D(in_channels, out_channels, N=cmrf_branches)
        self.upsample = F.interpolate

    def forward(self, x, skip_connection):
        x = self.upsample(x, scale_factor=2, mode="trilinear", align_corners=False)
        return self.cmrf(torch.cat([x, skip_connection], dim=1))


class TinyUNet3D(nn.Module):
    """按官方二维 TinyU-Net 源码扩展的本项目四级 3D 网络。

    channels 默认保留 64/128/256/512，可显式缩小用于资源受限实验；
    每项必须能被 2*cmrf_branches 整除，保证 CMRF 交错通道与拼接成立。
    旧版通用基线的 base_channels/depth/dropout/norm_groups 不属于本架构。
    """
    architecture_id = "tinyunet_official_3d_v1"
    source_repository = "https://github.com/ChenJunren-Lab/TinyU-Net"
    source_commit = "73147721edf36dcb0101f1ec383cb97fe42e36df"
    reproduction_status = "official_2d_to_3d_port"

    def __init__(self, num_classes=2, in_channels=2, channels=(64, 128, 256, 512),
                 cmrf_branches=8):
        super().__init__()
        record_model_parameters(self, locals())
        self.num_classes = _positive_int(num_classes, "num_classes")
        self.in_channels = _positive_int(in_channels, "in_channels")
        self.cmrf_branches = _positive_int(cmrf_branches, "cmrf_branches")
        if isinstance(channels, (str, bytes)) or not isinstance(channels, Sequence) or len(channels) != 4:
            raise ValueError("channels must contain exactly four positive integers")
        self.channels = tuple(_positive_int(c, "channels entry") for c in channels)
        if any(c % (2 * self.cmrf_branches) for c in self.channels):
            raise ValueError("every channels entry must be divisible by 2*cmrf_branches")
        c1, c2, c3, c4 = self.channels
        self.encoder1 = UNetEncoder3D(in_channels, c1, cmrf_branches)
        self.encoder2 = UNetEncoder3D(c1, c2, cmrf_branches)
        self.encoder3 = UNetEncoder3D(c2, c3, cmrf_branches)
        self.encoder4 = UNetEncoder3D(c3, c4, cmrf_branches)
        # 默认拼接通道与原版逐项一致：1024 → 768 → 384 → 192。
        self.decoder4 = UNetDecoder3D(c4 + c4, c4, cmrf_branches)
        self.decoder3 = UNetDecoder3D(c4 + c3, c3, cmrf_branches)
        self.decoder2 = UNetDecoder3D(c3 + c2, c2, cmrf_branches)
        self.decoder1 = UNetDecoder3D(c2 + c1, c1, cmrf_branches)
        self.final_conv = nn.Conv3d(c1, num_classes, kernel_size=1)

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError(f"Expected [N,C,D,H,W] input, got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {x.shape[1]}")
        original_shape = x.shape[-3:]
        if any(size < 1 for size in original_shape) or x.shape[0] < 1:
            raise ValueError("batch and spatial dimensions must be nonempty")
        # 四次 /2 要求输入为 16 的倍数。仅在各轴高侧补零，最后裁回原网格；
        # 最小补到 16，训练 batch=1 时最深 CMRF 仍有 2*2*2 个体素供 BN 使用。
        pd, ph, pw = ((16 - size % 16) % 16 for size in original_shape)
        if pd or ph or pw:
            x = F.pad(x, (0, pw, 0, ph, 0, pd))
        x, skip1 = self.encoder1(x)
        x, skip2 = self.encoder2(x)
        x, skip3 = self.encoder3(x)
        x, skip4 = self.encoder4(x)
        x = self.decoder4(x, skip4)
        x = self.decoder3(x, skip3)
        x = self.decoder2(x, skip2)
        x = self.decoder1(x, skip1)
        x = self.final_conv(x)
        d, h, w = original_shape
        return x[:, :, :d, :h, :w]


__all__ = ["TinyUNet3D", "Conv3D", "DWConv3D", "CMRFM3D", "UNetEncoder3D", "UNetDecoder3D"]


if __name__ == '__main__':

    model         = TinyUNet3D(in_channels=3, num_classes=2)
    
    device        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model         = model.to(device)

        
    dummy_input   = torch.randn(1, 3, 32, 128, 128).to(device)
    macs, params = profile(model, (dummy_input, ), verbose=False)
    #-------------------------------------------------------------------------------#
    #   macs * 2 because profile does not consider convolution as two operations.
    #-------------------------------------------------------------------------------#
    flops         = macs * 2
    flops, params = clever_format([flops, params], "%.4f")
    print(f'Total GFLOPs: {flops}')
    print(f'Total Params: {params}')
