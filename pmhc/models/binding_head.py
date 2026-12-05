import torch
import torch.nn as nn


class BindingHead(nn.Module):
    def __init__(self, d_input=128):
        super().__init__()
        self.classifier = nn.Linear(d_input, 1)

    def forward(self, x):
        """
        Args:
            x: [B, d_input]
        
        Returns:
            logits: [B]
        """
        return self.classifier(x).squeeze(-1)

    @staticmethod
    def probability(logits):
        """logits -> binding probability"""
        return torch.sigmoid(logits)
