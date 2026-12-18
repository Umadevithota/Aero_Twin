"""Build a ready-to-use model from a config."""
from .initialization import init_weights
from .model_config import ModelConfig
from .networks import PINNNet


def build_model(config: ModelConfig = None) -> PINNNet:
    model = PINNNet(config or ModelConfig())
    init_weights(model)
    return model
