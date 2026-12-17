"""MobileNetV3-Large binary classifier for Phase 2 Experiment 1 (full fine-tuning)."""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


def build_model(
    pretrained=True,
    input_channels=3,
    freeze_backbone=False,
    trainable_backbone_blocks=2,
    hidden_dim=1280,
    dropout=0.0,
    bn_momentum=0.1,
):
    """Build MobileNetV3-Large with a 2-class (NF/FL) classifier head."""
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_large(weights=weights)

    if input_channels not in (1, 3):
        raise ValueError("input_channels must be 1 or 3")
    if input_channels == 1:
        old_conv = model.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            dilation=old_conv.dilation,
            groups=old_conv.groups,
            bias=old_conv.bias is not None,
        )
        if pretrained:
            # Repeated grayscale produces sum_c W_c * x. Summing the RGB
            # filters preserves that first-convolution response exactly.
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.sum(dim=1, keepdim=True))
                if old_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
        model.features[0][0] = new_conv

    if bn_momentum is not None:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.momentum = float(bn_momentum)

    if freeze_backbone:
        frozen_blocks = len(model.features) - trainable_backbone_blocks
        for idx, block in enumerate(model.features):
            trainable = idx >= frozen_blocks
            for parameter in block.parameters():
                parameter.requires_grad = trainable
        model.frozen_feature_blocks = frozen_blocks
    else:
        for parameter in model.features.parameters():
            parameter.requires_grad = True
        model.frozen_feature_blocks = 0

    input_features = model.classifier[0].in_features
    layers = [nn.Linear(input_features, hidden_dim), nn.Hardswish()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, 2))
    model.classifier = nn.Sequential(*layers)
    return model
