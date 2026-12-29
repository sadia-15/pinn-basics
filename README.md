# pinn-basics

My first Physics-Informed Neural Networks (PINNs), built in PyTorch.
A PINN learns to solve a differential equation from the equation itself, without any training data.

## Examples

| Notebook | Equation | What it models |
|---|---|---|
| `pinn.ipynb` | dy/dt = −y, y(0) = 1 | Exponential decay |
| `falling_object.ipynb` | d²h/dt² = −g, h(0) = 10, h'(0) = 0 | A ball dropped from 10 m |
| `air_drag.ipynb` | dv/dt = g − kv, v(0) = 0 | Falling with air drag, reaching terminal velocity |

## Results

**Exponential decay**
![decay](decay.png)

**Falling ball**
![falling](falling.png)

**Falling with air drag**
![drag](drag.png)

## How it works

The loss has two parts:
1. **Equation loss:** how much the network's output breaks the differential equation (derivatives computed with PyTorch autograd)
2. **Initial-condition loss:** how far the output is from the known starting values

In all three cases, the PINN matches the exact analytical solution.

## What I learned
- Using autograd to compute first and second derivatives of a network
- Why Tanh works better than ReLU for PINNs (smooth derivatives)
- A second-order equation needs two initial conditions

## Resources
- Ben Moseley, [So, what is a physics-informed neural network?](https://benmoseley.blog/my-research/so-what-is-a-physics-informed-neural-network/)
