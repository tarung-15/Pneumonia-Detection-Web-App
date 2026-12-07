"""DenseNet121 initialized from ImageNet for transfer learning."""
from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121


def build_model(pretrained=False):
    model = densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None)
    model.features.requires_grad_(False)
    for name in ("denseblock4", "norm5"):
        getattr(model.features, name).requires_grad_(True)
    model.classifier = nn.Sequential(nn.Dropout(.3), nn.Linear(1024, 2))
    return model


def training_mode(model):
    model.train()
    # Keep running statistics fixed in the frozen blocks.
    for block in list(model.features.children())[:-2]:
        block.eval()
