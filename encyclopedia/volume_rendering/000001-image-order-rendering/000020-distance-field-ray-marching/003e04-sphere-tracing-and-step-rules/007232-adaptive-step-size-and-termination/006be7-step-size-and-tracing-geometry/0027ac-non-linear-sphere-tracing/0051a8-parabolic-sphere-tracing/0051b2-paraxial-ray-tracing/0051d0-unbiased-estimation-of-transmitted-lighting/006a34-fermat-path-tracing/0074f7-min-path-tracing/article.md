# Min-Path-Tracing


## Overview
Min-Path-Tracing (MPT) is a path-finding method that simulates any number and any type of interactions by minimizing a cost function [S1]. It distinguishes itself from sibling methods by encoding path validity into a loss function that evaluates to zero for valid paths, with convergence checked via a continuous smoothing function rather than a discontinuous binary test [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Scene geometry, transmitter/receiver positions, initial path configuration, and smoothing parameter $\alpha$ [S1].
*   **Output:** A valid path connecting the endpoints through scene interactions [S1].

**Data Structures:**
Not given in the sources [S1]. The method operates on a set of path nodes optimized iteratively [S1].

**Steps:**
1. **Initialize:** Set the initial positions for the path nodes (e.g., transmitter location) and the smoothing parameter $\alpha$ (e.g., $\alpha = 1$) [S1].
2. **Evaluate Loss:** Compute the MPT loss function $L$ for the current path configuration [S1].
3. **Optimize:** Iteratively adjust the path nodes to minimize $L$ using gradient-based optimization [S1].
4. **Check Convergence:** Evaluate the smoothing function $s$ to approximate the discontinuous condition $L = 0$ [S1].
5. **Terminate:** If the smoothed convergence check passes, return the path; otherwise, return to Step 2 [S1].

**Formulas:**
*   **MPT Loss Function:** $L(\text{path})$ evaluates to zero when the path is valid [S1]. The exact mathematical formulation is not provided in the source text and is referenced to the original paper [10] (Eertmans et al., 2023) [S1].
*   **Smoothing Function:** $s(L, \alpha)$ approximates the discontinuous comparison to zero for the convergence check [S1]. The exact definition is not provided in the source text [S1].

**Parameters:**
*   **Smoothing Parameter ($\alpha$):** Controls the approximation of the discontinuous validity check [S1]. An initial value of $\alpha = 1$ is used in demonstrations [S1].

**Edge Cases and Pitfalls:**
*   **Discontinuity:** The method contains only one discontinuity: the convergence check [S1]. This is mitigated by the smoothing function $s$ [S1].
*   **Implementation Detail:** The specific implementations of the loss function and smoothing function are located in the original paper [10] or the DiffeRT2d toolbox code [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def min_path_tracing(tx_pos, rx_pos, alpha=1.0, max_iter=1000, tol=1e-6, lr=0.1):
    # Initialize path nodes between transmitter and receiver
    # Note: The specific initialization strategy for intermediate nodes is not given in the sources [S1]. [G]
    path_nodes = [tx_pos, rx_pos]

    for i in range(max_iter):
        # Evaluate the MPT loss function.
        # The loss evaluates to zero when the path is valid.
        # The exact formula for loss(path, alpha) is in [10] [S1].
        loss = 0.0  # Not given in the sources. [S1]

        # Check convergence using the smoothing function s.
        # The exact formula for s(loss, alpha) is in [10] [S1].
        # This approximates the discontinuous check: loss == 0.
        converged = False  # Convergence check logic using s is not given in the sources. [S1]

        if converged:
            break

        # Perform gradient-based optimization step.
        # The gradients are computed via the differentiable framework.
        gradients = [0.0, 0.0]  # Not given in the sources. [S1]
        path_nodes = [node - lr * g for node, g in zip(path_nodes, gradients)]

    return path_nodes
```

## Subtopics

### [Differentiable Ray Tracing Framework (DiffeRT)](23882-differentiable-ray-tracing-framework-differt.md)
DiffeRT is a ray tracing framework designed for radio network optimization that replaces discontinuous path validity checks with continuous, differentiable smoothing functions. Unlike traditional ray tracing which yields binary valid/invalid results, DiffeRT enables gradient-based optimization of transmitter and receiver positions by ensuring the received power function is smooth. It builds on [Min-Path-Tracing](23144-min-path-tracing.md) by providing a differentiable evaluation of path costs, allowing the use of gradient descent to find optimal antenna locations.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1]. The method is iterative, so complexity depends on the convergence rate of the optimization algorithm [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Can simulate any number and any type of interactions [S1]. Enables gradient-based optimization due to differentiability (in the DiffeRT context) [S1].
*   **Limitations:** The convergence check is the only discontinuity, requiring careful handling via smoothing [S1]. Implementation details are not fully self-contained in the provided source text [S1].
*   **When to use:** When simulating complex ray interactions in radio network optimization where gradient-based optimization of antenna positions is desired [S1].

## Background
Min-Path-Tracing was described in [10] (Eertmans et al., 2023) [S1]. It is used in the context of radio network optimization, specifically within the DiffeRT framework for differentiable ray tracing [S1].

## Sources
[S1] Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization, https://doi.org/10.23919/eucap60739.2024.10501570, fetched 2026-10-29
