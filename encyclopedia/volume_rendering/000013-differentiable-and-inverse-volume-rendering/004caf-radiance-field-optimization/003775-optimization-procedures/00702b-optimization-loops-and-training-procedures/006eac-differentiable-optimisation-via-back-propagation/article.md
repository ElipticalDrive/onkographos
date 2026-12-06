# Differentiable Optimisation via Back-Propagation

Also called: TomOpt optimisation

## Overview
Differentiable Optimisation via Back-Propagation computes gradients of a task-specific loss function with respect to system parameters using automatic differentiation [S1]. It updates parameters by stepping in the direction of steepest descent of the loss surface through standard optimisers [S1].

## How it works
**Inputs:**
- Parameters $\theta$ to be optimized [S1].
- A task-specific loss function $L$ computed from the model output [S1].
- An optimization algorithm (e.g., SGD, Adam) [S1].

**Outputs:**
- Updated parameters $\theta'$ that minimize $L$ [S1].

**Data Structures:**
- Parameters $\theta$: Learnable values tracked by the optimization routine [S1].
- Loss $L$: Scalar value derived from the model output [S1].

**Steps:**
1. Compute the loss $L$ from the model output under conditions representative of actual operation [S1].
2. Back-propagate the derivative of $L$ through the inference and hit-recording steps to compute the analytic effects of each parameter [S1].
3. Update $\theta$ by stepping in the direction of steepest descent of the loss surface using a standard optimiser [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# theta: array of learnable parameters
# forward_model: function evaluating inference and hit-recording steps for theta
# loss_fn: function returning scalar loss L from model output and target
# compute_gradients: function back-propagating derivative of L through inference and hit-recording steps
# optimizer_step: function stepping theta in the direction of steepest descent of L
# num_epochs: integer loop count
for epoch in range(num_epochs):
    # 1. Compute loss under representative conditions
    output = forward_model(theta)
    loss = loss_fn(output, target)
    # 2. Back-propagate derivative of loss
    gradients = compute_gradients(loss, theta)
    # 3. Update parameters via stepping in direction of steepest descent
    theta = optimizer_step(theta, gradients)
```

**Parameters:**
- Optimizer: Standard optimisers like SGD or Adam [S1].
- Learning rate: Not given in the sources.

**Edge Cases:**
- The loss function must be computed under conditions representative of actual operation (e.g., number of muons) to ensure valid gradients [S1].

## Subtopics

### [TomOpt Two-Stage Differentiable Optimization](21741-tomopt-two-stage-differentiable-optimization.md)
A variant that uses a two-stage annealing strategy for detector geometry and decouples transverse ($xy$) and longitudinal ($z$) optimization phases.

## Operating characteristics
- **Strengths:** The loss is purely based on performance, requiring no balancing coefficients between performance and cost [S1].
- **Limitations:** Not given in the sources.

## Background
The method leverages automatic differentiation techniques to compute parameter gradients [S1]. Training is supported by a callback system that allows adjustments to modules and the training procedure without writing new modules [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
