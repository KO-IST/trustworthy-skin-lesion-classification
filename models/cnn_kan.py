import torch
import torch.nn as nn
import timm
from kan import KANLayer


class CNN_KAN(nn.Module):
    def __init__(self, backbone_name, num_classes, input_size, pretrained=True):
        super().__init__()

        # Backbone without classifier
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_size, input_size)
            feat = self.backbone(dummy)
            if feat.ndim > 2:
                feat = torch.flatten(feat, 1)
            in_features = feat.shape[1]

        print(f"[KAN] {backbone_name} backbone output dim = {in_features}")

        # KAN classifier
        self.classifier = KANLayer(
            in_features=in_features,
            out_features=num_classes
        )

    def forward(self, x):
        x = self.backbone(x)
        if x.ndim > 2:
            x = torch.flatten(x, 1)
        return self.classifier(x)
