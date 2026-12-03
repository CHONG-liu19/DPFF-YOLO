import torch
import torch.nn as nn
from ultralytics.utils.tal import dist2bbox, make_anchors
import math
import torch.nn.functional as F

__all__ = ['ASFFHead']


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class DWConv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=1):
        super().__init__()
        self.dw = nn.Conv2d(c1, c1, k, s, p, groups=c1, bias=False)
        self.pw = nn.Conv2d(c1, c2, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class DFL(nn.Module):
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        # 使用 buffer 确保设备跟随模型
        self.register_buffer("proj", torch.arange(c1, dtype=torch.float))
        self.conv.weight.data[:] = self.proj.view(1, c1, 1, 1)
        self.c1 = c1

    def forward(self, x):
        b, _, a = x.shape
        # 变形为 (b, 4, c1, a)，在 c1 维度上 softmax
        y = x.view(b, 4, self.c1, a).softmax(2)  # (b, 4, c1, a)
        # 转置为 (b, c1, 4, a) 后送入 1x1 卷积（卷积核权重为 arange(c1)）
        return self.conv(y.transpose(1, 2)).view(b, 4, a)


class ASFFV5(nn.Module):
    def __init__(self, level, ch, multiplier=1, rfb=False, vis=False, noise_aware=True):
        super(ASFFV5, self).__init__()
        self.level = level
        self.vis = vis
        self.noise_aware = noise_aware

        self.dim = [int(ch[2] * multiplier), int(ch[1] * multiplier), int(ch[0] * multiplier)]
        self.inter_dim = self.dim[self.level]

        if level == 0:
            self.stride_level_1 = DWConv(int(ch[1] * multiplier), self.inter_dim, k=3, s=2, p=1)
            self.stride_level_2 = DWConv(int(ch[0] * multiplier), self.inter_dim, k=3, s=2, p=1)
        elif level == 1:
            self.compress_level_0 = Conv(int(ch[2] * multiplier), self.inter_dim, 1, 1)
            self.stride_level_2 = DWConv(int(ch[0] * multiplier), self.inter_dim, k=3, s=2, p=1)
        elif level == 2:
            self.compress_level_0 = Conv(int(ch[2] * multiplier), self.inter_dim, 1, 1)
            self.compress_level_1 = Conv(int(ch[1] * multiplier), self.inter_dim, 1, 1)

        if level == 0:
            self.expand = DWConv(self.inter_dim, int(ch[2] * multiplier), k=3, s=1, p=1)
        elif level == 1:
            self.expand = DWConv(self.inter_dim, int(ch[1] * multiplier), k=3, s=1, p=1)
        elif level == 2:
            self.expand = DWConv(self.inter_dim, int(ch[0] * multiplier), k=3, s=1, p=1)

        self.weight_convs = nn.ModuleList([nn.Conv2d(self.inter_dim, 1, 1) for _ in range(3)])

        if self.noise_aware:
            compress_c = 8 if rfb else 16
            self.shared_noise = nn.Sequential(
                DWConv(self.inter_dim, compress_c, k=3, s=1, p=1),
                DWConv(compress_c, compress_c, k=3, s=1, p=1),
                nn.Conv2d(compress_c, 1, 1),
                nn.Sigmoid()
            )

    def forward(self, x):
        x_level_0 = x[2]
        x_level_1 = x[1]
        x_level_2 = x[0]

        if self.level == 0:
            level_0_resized = x_level_0
            level_1_resized = self.stride_level_1(x_level_1)
            level_2_downsampled = F.max_pool2d(x_level_2, 3, stride=2, padding=1)
            level_2_resized = self.stride_level_2(level_2_downsampled)
        elif self.level == 1:
            level_0_compressed = self.compress_level_0(x_level_0)
            level_0_resized = F.interpolate(level_0_compressed, scale_factor=2, mode='nearest')
            level_1_resized = x_level_1
            level_2_resized = self.stride_level_2(x_level_2)
        elif self.level == 2:
            level_0_compressed = self.compress_level_0(x_level_0)
            level_0_resized = F.interpolate(level_0_compressed, scale_factor=4, mode='nearest')
            x_level_1_compressed = self.compress_level_1(x_level_1)
            level_1_resized = F.interpolate(x_level_1_compressed, scale_factor=2, mode='nearest')
            level_2_resized = x_level_2
        else:
            raise ValueError(f"Invalid level: {self.level}")

        aligned_feats = [level_0_resized, level_1_resized, level_2_resized]
        init_weights = [self.weight_convs[i](aligned_feats[i]) for i in range(3)]

        if self.noise_aware:
            conf_maps = [self.shared_noise(feat) for feat in aligned_feats]
            adjusted_weights = [init_weights[i] * conf_maps[i] for i in range(3)]
        else:
            adjusted_weights = init_weights

        stacked_weights = torch.cat(adjusted_weights, dim=1)
        final_weights = F.softmax(stacked_weights, dim=1)
        fused = sum(aligned_feats[i] * final_weights[:, i:i+1, :, :] for i in range(3))
        out = self.expand(fused)

        if self.vis:
            return out, final_weights, fused.sum(dim=1, keepdim=True)
        else:
            return out


class ASFFHead(nn.Module):
    dynamic = False
    export = False
    shape = None

    def __init__(self, nc=1, ch=(), multiplier=1, rfb=False, noise_aware=True):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 8
        self.no = nc + self.reg_max * 4
        # 将 stride 注册为 buffer，使其随模型自动移动
        self.register_buffer("stride", torch.zeros(self.nl), persistent=False)

        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch)
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch)
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        self.l0_fusion = ASFFV5(level=0, ch=ch, multiplier=multiplier, rfb=rfb, noise_aware=noise_aware)
        self.l1_fusion = ASFFV5(level=1, ch=ch, multiplier=multiplier, rfb=rfb, noise_aware=noise_aware)
        self.l2_fusion = ASFFV5(level=2, ch=ch, multiplier=multiplier, rfb=rfb, noise_aware=noise_aware)

    def forward(self, x):
        x1 = self.l0_fusion(x)
        x2 = self.l1_fusion(x)
        x3 = self.l2_fusion(x)
        x = [x3, x2, x1]   # 恢复为 [small, medium, large] 顺序
        shape = x[0].shape
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)

        if self.training:
            return x

        # ========== 推理模式：每次动态生成 anchors / strides，不依赖成员变量 ==========
        # 确保 stride 在正确的设备上（理论上 buffer 已随模型移动，但保险起见手动同步）
        device = x[0].device
        if self.stride.device != device:
            self.stride = self.stride.to(device)

        # 生成 anchors 和 strides（make_anchors 内部会使用 self.stride，生成的张量自动与输入特征设备一致）
        anchors, strides = make_anchors(x, self.stride, 0.5)
        # 转换为 (1, H*W, 4) 格式，与 dist2bbox 期望匹配
        anchors = anchors.transpose(0, 1).to(device)
        strides = strides.transpose(0, 1).to(device)

        # 拼接所有层输出
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)

        if self.export and hasattr(self, 'format') and self.format in ('saved_model', 'pb', 'tflite', 'edgetpu', 'tfjs'):
            box = x_cat[:, :self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4:]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)

        # 解码预测框
        dbox = dist2bbox(self.dfl(box), anchors.unsqueeze(0), xywh=True, dim=1) * strides

        if self.export and hasattr(self, 'format') and self.format in ('tflite', 'edgetpu'):
            img_h = shape[2] * self.stride[0]
            img_w = shape[3] * self.stride[0]
            img_size = torch.tensor([img_w, img_h, img_w, img_h], device=dbox.device).reshape(1, 4, 1)
            dbox /= img_size

        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def bias_init(self):
        m = self
        for a, b, s in zip(m.cv2, m.cv3, m.stride):
            a[-1].bias.data[:] = 0.0
            b[-1].bias.data[:m.nc] = math.log(1.0 / m.nc)


if __name__ == "__main__":
    image1 = torch.rand(1, 64, 32, 32)
    image2 = torch.rand(1, 128, 16, 16)
    image3 = torch.rand(1, 256, 8, 8)
    image = [image1, image2, image3]
    channel = (64, 128, 256)

    model = ASFFHead(nc=1, ch=channel, noise_aware=True)
    out = model(image)
    print("Output:", out[0].shape if isinstance(out, tuple) else out.shape)