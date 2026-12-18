"""Total PINN loss = physics + initial condition + measured data."""
import torch
from .heat_equation import residual
from .initial_conditions import initial_loss


def total_loss(model, alpha, collocation_xyt, initial_xy, t0_temp,
               data_xyt=None, data_temp=None, weights=(1.0, 1.0, 1.0)):
    w_pde, w_ic, w_data = weights
    pde = torch.mean(residual(model, collocation_xyt, alpha) ** 2)
    ic = initial_loss(model, initial_xy, t0_temp)
    if data_xyt is not None and data_temp is not None:
        data = torch.mean((model(data_xyt) - data_temp) ** 2)
    else:
        data = torch.zeros((), dtype=pde.dtype, device=pde.device)
    total = w_pde * pde + w_ic * ic + w_data * data
    return total, {"pde": pde.item(), "initial": ic.item(), "data": data.item(),
                   "total": total.item()}
