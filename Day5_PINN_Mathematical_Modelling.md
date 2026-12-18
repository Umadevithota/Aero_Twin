# Day 5 - PINN Mathematical Modelling

## Problem
Predict the temperature T(x, y, t) on a turbine blade surface.

## Governing equation (2D heat equation)
dT/dt = alpha * (d2T/dx2 + d2T/dy2)

- T = temperature
- alpha = thermal diffusivity of the blade material
- x, y = position on the blade, t = time

## How a PINN uses it
1. A neural network takes (x, y, t) and outputs T.
2. Automatic differentiation gives dT/dt and the second derivatives.
3. The PDE residual r = dT/dt - alpha * (T_xx + T_yy) should be 0.

## Loss function
Loss = w1 * mean(r^2)  +  w2 * mean((T(x,y,0) - T0)^2)  +  w3 * mean((T_pred - T_measured)^2)

- Physics loss: the PDE residual at random collocation points
- Initial-condition loss: temperature at t = 0
- Data loss: error against the NASA measured temperatures

## Assumptions
- 2D conduction only, constant alpha
- Inputs and outputs are normalised before training

Next: implement the network (Day 6).
