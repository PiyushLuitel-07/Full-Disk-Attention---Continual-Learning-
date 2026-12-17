"""The supplied full-disk attention CNN, with its original 256-pixel geometry."""

import torch
from torch import nn
from torch.nn import functional as F


class ProjectorBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.op = nn.Conv2d(in_features, out_features, kernel_size=1, bias=False)

    def forward(self, inputs):
        return self.op(inputs)


class LinearAttentionBlock(nn.Module):
    def __init__(self, in_features, normalize_attn=True):
        super().__init__()
        self.normalize_attn = normalize_attn
        self.op = nn.Conv2d(in_features, 1, kernel_size=1, bias=False)

    def forward(self, l, g):
        n, c, h, w = l.shape
        compatibility = self.op(l + g)
        if self.normalize_attn:
            attention = F.softmax(compatibility.reshape(n, 1, -1), dim=2).reshape(n, 1, h, w)
            pooled = (attention.expand_as(l) * l).reshape(n, c, -1).sum(dim=2)
        else:
            attention = torch.sigmoid(compatibility)
            pooled = F.adaptive_avg_pool2d(attention.expand_as(l) * l, (1, 1)).reshape(n, c)
        return compatibility.reshape(n, 1, h, w), pooled


class AttnNet(nn.Module):
    def __init__(self, num_classes=2, attention=True, normalize_attn=True):
        super().__init__()
        self.attention = attention
        channels = ((1, 64), (64, 128), (128, 256),
                    (256, 512), (512, 512), (512, 512))
        for index, (in_channels, out_channels) in enumerate(channels, start=1):
            kwargs = {"kernel_size": 3, "padding": 1}
            if index == 6:
                kwargs = {"kernel_size": 3, "stride": 3, "padding": 0}
            block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, bias=True, **kwargs),
                nn.BatchNorm2d(out_channels, affine=True),
                nn.ReLU(),
            )
            setattr(self, f"conv_block{index}", block)
        self.dense = nn.Conv2d(512, 512, kernel_size=2, stride=2, bias=True)
        if attention:
            self.projector1 = ProjectorBlock(256, 512)
            self.attn1 = LinearAttentionBlock(512, normalize_attn)
            self.attn2 = LinearAttentionBlock(512, normalize_attn)
            self.attn3 = LinearAttentionBlock(512, normalize_attn)
            self.classify = nn.Linear(512 * 3, num_classes)
        else:
            self.classify = nn.Linear(512, num_classes)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.uniform_(module.weight, a=0, b=1)
            nn.init.constant_(module.bias, 0)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (1, 256, 256):
            raise ValueError("AttnNet requires N x 1 x 256 x 256 input")
        x = F.max_pool2d(self.conv_block1(x), 2, 2)
        x = F.max_pool2d(self.conv_block2(x), 2, 2)
        l1 = self.conv_block3(x)
        x = F.max_pool2d(l1, 2, 2)
        l2 = self.conv_block4(x)
        x = F.max_pool2d(l2, 2, 2)
        l3 = self.conv_block5(x)
        x = F.max_pool2d(l3, 2, 2)
        x = self.conv_block6(x)
        g = self.dense(x)
        if self.attention:
            c1, g1 = self.attn1(self.projector1(l1), g)
            c2, g2 = self.attn2(l2, g)
            c3, g3 = self.attn3(l3, g)
            return self.classify(torch.cat((g1, g2, g3), dim=1)), c1, c2, c3
        return self.classify(g.flatten(1)), None, None, None
