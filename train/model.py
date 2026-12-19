# 实现模型类
from torch import nn
from torchvision import models


class Model(nn.Module):
    def __init__(self, class_num):
        super().__init__()
        self.core = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        final_dimension = self.core.fc.in_features
        self.core.fc = nn.Linear(final_dimension, class_num)

    def forward(self, tensor):
        return self.core(tensor)
