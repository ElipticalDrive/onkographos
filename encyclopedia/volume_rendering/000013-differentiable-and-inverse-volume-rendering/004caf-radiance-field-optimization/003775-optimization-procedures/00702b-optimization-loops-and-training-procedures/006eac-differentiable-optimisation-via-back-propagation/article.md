# Differentiable Optimisation via Back-Propagation

Also called: TomOpt optimisation

## Overview
This method optimizes system parameters by computing gradients of a performance-based loss function with respect to those parameters via automatic differentiation through the inference and hit-recording pipeline [S1]. It is distinguished from standard differentiable rendering by its explicit focus on updating physical detector geometry and budget assignments directly, ensuring parameter changes impact final task performance rather than proxy metrics [S1].

## How it works
**Inputs:** System parameters $\theta$ (e.g., detector panel positions, budget assignments) [S1].
**Outputs:** Updated parameters $\theta'$ after one or more optimization steps [S1].
**Data Structures:** Parameters $\theta$ are managed as PyTorch tensors to enable automatic differentiation [S1].
**Steps:**
1. **Forward Pass:** Evaluate the differentiable forward model through the inference and hit-recording steps to generate predictions based on current parameters $\theta$ [S1].
2. **Loss Computation:** Calculate a scalar loss $\mathcal{L}$ purely based on task performance, ensuring it is computed under conditions representative of actual operation (e.g., appropriate number of muons) [S1].
3. **Backward Pass:** Compute the gradients $\nabla_\theta \mathcal{L}$ by back-propagating the derivative of the loss through the inference and hit-recording steps [S1].
4. **Parameter Update:** Update $\theta$ by stepping in the direction of the steepest descent of the loss surface using a standard optimizer [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_step(parameters, target_data, forward_model, optimizer):
    # 1. Forward Pass
    predictions = forward_model(parameters)
    # 2. Loss Computation
    loss = sum((predictions - target_data) ** 2) / len(predictions)  # Standard loss computation [G]
    # 3. Backward Pass
    optimizer.zero_grad()
    loss.backward()
    # 4. Parameter Update
    optimizer.step()
    return parameters
```

**Parameters:** Optimizer: Standard optimizers such as SGD [41] or Adam [42] are used [S1].
**Edge Cases and Pitfalls:** The loss function must be computed under conditions representative of actual operation to ensure valid gradients [S1].

## Subtopics

### [TomOpt Two-Stage Differentiable Optimization](21741-tomopt-two-stage-differentiable-optimization.md)
TomOpt is a differentiable optimization pipeline that updates detector panel positions and budget assignments by minimizing a task-specific loss function using automatic differentiation. It ensures that parameter changes directly impact final task performance (e.g., fill-level prediction) rather than optimizing proxy metrics like track resolution. It is distinguished from standard differentiable rendering by its specific two-stage annealing strategy for detector geometry and the explicit decoupling of transverse ($xy$) and longitudinal ($z$) optimization phases.

## Operating characteristics
- **Time Complexity:** Depends on the forward model evaluation and the depth of the computational graph for back-propagation [G]. Automatic differentiation adds overhead proportional to the forward pass [G].
- **Memory Complexity:** Requires storing intermediate values for back-propagation, proportional to the forward pass memory usage [G].
- **Strengths:** Eliminates the need for balancing coefficients between performance and cost in the loss function; ensures direct optimization of task performance [S1].
- **Limitations:** Requires the entire inference and hit-recording pipeline to be differentiable; may be computationally expensive for complex forward models [G].
- **When to use:** When optimizing physical system parameters (e.g., detector geometry) for a specific task performance metric [G].
- **When not to use:** When the forward model is not differentiable or when proxy metrics are sufficient [G].

## Background
TomOpt is a differentiable optimization pipeline designed for the task- and constraint-aware design of particle detectors in the context of muon tomography [S1]. It leverages automatic differentiation to update detector parameters, ensuring that optimization directly impacts final task performance [S1]. The method was introduced in the paper "TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography" [S1].

## Sources
[S1] TomOpt: Differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography, https://doi.org/10.1088/2632-2153/ad52e7, fetched 2026-10-26
