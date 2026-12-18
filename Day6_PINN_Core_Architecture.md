# Day 6 - PINN Core Architecture

Files added in `backend/app/pinn/`:

| File | Purpose |
|------|---------|
| model_config.py | Model settings (layers, units, activation, alpha) |
| activations.py | tanh, silu, gelu |
| networks.py | Fully connected network (x, y, t) -> T |
| initialization.py | Xavier weight initialisation |
| model_factory.py | Builds a model from the config |
| model_registry.py | Stores named models |
| heat_equation.py | PDE residual using autograd |
| initial_conditions.py | Initial condition loss |
| physics_loss.py | Combined PINN loss |
| loss_audit.py | Checks loss values are valid |

Usage:
```python
from backend.app.pinn import build_model, ModelConfig
model = build_model(ModelConfig(hidden_layers=4, hidden_units=64))
```

Next: training loop and NASA data loading into the PINN.
