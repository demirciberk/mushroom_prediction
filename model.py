import torch
import torch.nn as nn

class MushroomClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.LinearLayerStack = nn.Sequential(
            nn.Linear(in_features=input_dim, out_features=16),
            nn.ReLU(),
            nn.Linear(in_features=16, out_features=16),
            nn.ReLU(),
            nn.Linear(in_features=16, out_features=1)
        )
    def forward(self, x):
        return self.LinearLayerStack(x)
