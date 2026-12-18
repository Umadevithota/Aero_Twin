"""Initial condition: temperature at t = 0."""
import torch


def initial_loss(model, xy: torch.Tensor, t0_temp) -> torch.Tensor:
    """xy has columns [x, y]; t0_temp is a number or a tensor of start temperatures."""
    t = torch.zeros(xy.shape[0], 1, dtype=xy.dtype, device=xy.device)
    pred = model(torch.cat([xy, t], dim=1))
    target = torch.as_tensor(t0_temp, dtype=pred.dtype, device=pred.device).expand_as(pred)
    return torch.mean((pred - target) ** 2)
