"""Heat equation residual:  dT/dt - alpha * (d2T/dx2 + d2T/dy2) = 0"""
import torch


def _grad(out, inp):
    return torch.autograd.grad(out, inp, grad_outputs=torch.ones_like(out),
                               create_graph=True)[0]


def residual(model, xyt: torch.Tensor, alpha: float) -> torch.Tensor:
    """xyt has columns [x, y, t]."""
    xyt = xyt.clone().requires_grad_(True)
    temp = model(xyt)
    d1 = _grad(temp, xyt)
    t_x, t_y, t_t = d1[:, 0:1], d1[:, 1:2], d1[:, 2:3]
    t_xx = _grad(t_x, xyt)[:, 0:1]
    t_yy = _grad(t_y, xyt)[:, 1:2]
    return t_t - alpha * (t_xx + t_yy)
