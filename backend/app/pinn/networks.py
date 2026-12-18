"""Fully connected network: (x, y, t) -> temperature."""
import torch
import torch.nn as nn
from .activations import get_activation
from .model_config import ModelConfig


class PINNNet(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate()
        layers = [nn.Linear(config.input_dim, config.hidden_units),
                  get_activation(config.activation)]
        for _ in range(config.hidden_layers - 1):
            layers += [nn.Linear(config.hidden_units, config.hidden_units),
                       get_activation(config.activation)]
        layers.append(nn.Linear(config.hidden_units, config.output_dim))
        self.net = nn.Sequential(*layers)
        self.config = config

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)
