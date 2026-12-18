"""Settings for the PINN model."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    input_dim: int = 3          # x, y, t
    output_dim: int = 1         # temperature T
    hidden_layers: int = 4
    hidden_units: int = 64
    activation: str = "tanh"
    alpha: float = 1e-5         # thermal diffusivity (m^2/s)

    def validate(self):
        if self.input_dim < 1 or self.output_dim < 1:
            raise ValueError("input_dim and output_dim must be >= 1")
        if self.hidden_layers < 1 or self.hidden_units < 1:
            raise ValueError("hidden_layers and hidden_units must be >= 1")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
