import torch
import torch.nn as nn
import timm


class SpatialCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=False
        )

        in_features = self.backbone.classifier.in_features

        # IMPORTANT: Must match training
        self.backbone.classifier = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.backbone(x)


def load_model(model_path: str, device: str):
    model = SpatialCNN().to(device)

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)

    model.eval()
    return model
