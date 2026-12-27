# Differentiable Optimisation via Back-Propagation

Also called: TomOpt optimisation

## Overview
This method enables the optimization of physical detector parameters (e.g., panel positions, budget assignments) by treating the entire inference and hit-recording pipeline as a differentiable function [S1]. It aligns optimization objectives directly with task-specific performance metrics, strictly adhering to budget constraints without requiring loss-function balancing coefficients [S1]. It is distinguished from standard differentiable rendering by its specific application to particle detector geometry and its decoupling of transverse ($xy$) and longitudinal ($z$) optimization phases in its two-stage variant [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Detector parameters $\theta$ (e.g., positions, orientations), input data (e.g., muon trajectories), and a task-specific loss function $\mathcal{L}$ [S1].
*   **Outputs:** Updated detector parameters $\theta'$ that minimize $\mathcal{L}$ [S1].

**Data Structures:**
Parameters are tracked by an automatic differentiation framework (e.g., PyTorch) to enable gradient computation [S1].

**Steps:**
1.  **Forward Pass (Inference & Hit-Recording):** Compute the detector response and record hits based on current parameters $\theta$ [S1].
2.  **Loss Computation:** Compute the value of the task-specific loss function $\mathcal{L}$ from the detector response [S1].
3.  **Back-Propagation:** Compute the analytic effects of each detector parameter by back-propagating the derivative of the loss through the inference and hit-recording steps [S1].
4.  **Parameter Update:** Update parameters via stepping in the direction of steepest descent of the loss surface using a standard optimizer (e.g., SGD, Adam) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
for step in range(num_steps):
    # 1. Forward pass: compute detector response and record hits
    # (Implementation-specific differentiable simulation [G])
    hits = forward_pass(params, data)
    
    # 2. Loss computation: compute task-specific loss value
    # (Implementation-specific task metric [G])
    loss = loss_function(hits)
    
    # 3. Back-propagation: compute analytic effects of each parameter
    # by back-propagating the derivative of the loss through the inference and hit-recording steps
    loss.backward()
    
    # 4. Parameter update: step in direction of steepest descent of the loss surface
    optimizer.step()
    optimizer.zero_grad()
```

**Parameters:**
*   **Optimizer:** Standard optimizers built into PyTorch (SGD, Adam) [S1].
*   **Loss Function:** Purely performance-based, with no balancing coefficients required for cost constraints [S1].

**Edge Cases and Pitfalls:**
*   The loss function must be computed under conditions representative of actual operation (e.g., number of muons) to ensure valid gradients [S1].
*   Training is supported by a callback system to adjust modules and procedures without writing new modules [S1].

## Subtopics

### [TomOpt Two-Stage Differentiable Optimization](21741-tomopt-two-stage-differentiable-optimization.md)
A variant using a two-stage annealing strategy for detector geometry, decoupling transverse ($xy$) and longitudinal ($z$) optimization phases.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Strengths:** Direct optimization of task performance; exact budget constraint satisfaction without loss balancing [S1].
*   **Limitations:** Requires the entire pipeline (inference, hit-recording) to be differentiable [S1].
*   **When to use:** When optimizing physical detector parameters for a specific task with strict budget constraints [S1].
*   **When not to use:** Not given in the sources. [S1]

## Background
Originated in the context of muon tomography and particle detector design [S1]. The method leverages automatic differentiation frameworks (PyTorch) to enable gradient-based optimization of detector geometry [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
