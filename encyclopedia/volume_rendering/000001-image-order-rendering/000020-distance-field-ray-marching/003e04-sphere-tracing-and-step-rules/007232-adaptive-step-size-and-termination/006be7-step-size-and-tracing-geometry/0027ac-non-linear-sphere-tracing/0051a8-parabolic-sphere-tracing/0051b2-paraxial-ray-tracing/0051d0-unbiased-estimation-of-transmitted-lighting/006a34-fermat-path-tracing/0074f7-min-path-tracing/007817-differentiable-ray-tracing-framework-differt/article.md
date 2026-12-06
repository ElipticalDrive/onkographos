# Differentiable Ray Tracing Framework (DiffeRT)

Also called: DiffeRT2d, DiffeRT3d

## Overview
DiffeRT is a ray tracing framework for radio network optimization that replaces discontinuous path validity checks with continuous, differentiable smoothing functions [S1]. Unlike traditional ray tracing which yields binary valid/invalid results, DiffeRT enables gradient-based optimization of transmitter and receiver positions by ensuring the received power function is smooth [S1].

## How it works
**Inputs:**
*   Scene geometry (objects, boundaries) [S1].
*   Transmitter (Tx) and Receiver (Rx) positions [S1].
*   A visibility matrix between all objects in the scene [S1].
*   Smoothing parameter $\alpha$ [S1].

**Outputs:**
*   Total received electric field $E$ at the receiver [S1].
*   Gradient of the objective function with respect to Tx/Rx coordinates [S1].

**Data Structures:**
*   **Path Candidate List:** An exhaustive list of all possible path candidates generated from the scene geometry and visibility matrix [S1].
*   **Path Coordinates:** Determined in a "relaxed environment" assuming infinitely large objects, typically using the Image Method (IM) or similar path-finding methods [S1].
*   **Dyadic Coefficient $C(P)$:** A matrix representing the product of all Fresnel coefficients, path attenuation factors, and polarization changes from the first interaction point to the receiver [S1]. In Line-of-Sight (LOS), $C(P)$ is the identity matrix [S1].

**Smoothing Functions:**
The framework uses activation functions (smoothing functions) $s(x; \alpha)$ to approximate discontinuous validity checks [S1]. The parameter $\alpha$ controls the sharpness of the transition [S1].
*   **Sigmoid:** $s(x; \alpha) = \frac{1}{1 + e^{-\alpha x}}$ [S1].
*   **Hard Sigmoid:** A piecewise linear approximation, scaled by $\alpha$ [S1].
*   The general parametrization is reached by scaling the input: $s(x; \alpha) = s(\alpha x)$ [S1].

**Algorithm Steps:**
1.  **Generate Candidates:** Create an exhaustive list of all possible path candidates $S$ based on the scene and visibility matrix [S1].
2.  **Determine Coordinates:** For each candidate path $P$, determine the path coordinates in a relaxed environment (assuming infinitely large objects) using a path-finding method like the Image Method (IM) [S1].
3.  **Compute Dyadic Coefficient:** Calculate $C(P)$ for each path, incorporating Fresnel coefficients, attenuation, and polarization [S1].
4.  **Continuous Validity Check:** Instead of a binary check, evaluate the validity $V(P)$ using a smoothing function [S1]. The discontinuous validity condition (e.g., intersection, reflection angle) is mapped to a continuous value using $s(x; \alpha)$ [S1].
5.  **Compute Received Field:** Calculate the total received electric field $E$ using the smoothed validity:
    $$ E = \sum_{P \in S} V(P) C(P) \cdot E(P_1) $$
    where $E(P_1)$ is the received field at the first interaction point on path $P$ [S1].
6.  **Optimization Loop:**
    a. Define an objective function $F$, such as minimizing the maximum power received by multiple receivers: $F(x, y) = \min (P_{Rx0}(x, y), P_{Rx1}(x, y))$ [S1].
    b. Initialize $\alpha$ to a small value to smooth zero-gradient regions [S1].
    c. Perform gradient descent to optimize Tx/Rx coordinates [S1].
    d. Increase $\alpha$ geometrically over iterations to approach the true objective function value [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sigmoid(x, alpha):
    """Smoothing function for validity check."""
    return 1.0 / (1.0 + np.exp(-alpha * x))

def diffrt_optimize(scene, tx_pos, rx_positions, num_iterations=100, alpha_start=1.0, alpha_end=100.0, learning_rate=0.01):
    """
    Optimize transmitter position using DiffeRT.
    """
    # 1. Generate exhaustive list of path candidates from scene and visibility matrix
    # Not given in the sources.
    path_candidates = [] 
    
    # 2. Initialize parameters
    alpha = alpha_start
    # Geometric progression for alpha from start to end over num_iterations
    alpha_step = (alpha_end / alpha_start) ** (1.0 / num_iterations)
    
    for i in range(num_iterations):
        total_field = 0.0
        
        # 3. Process each path candidate
        for candidate in path_candidates:
            # Determine coordinates in relaxed environment (infinitely large objects)
            # Not given in the sources.
            coords = []
            
            # Compute dyadic coefficient C(P)
            # Not given in the sources.
            C_P = np.eye(3)
            
            # Compute smoothed validity V(P)
            # geometry_check_value depends on specific discontinuity (intersection, angle)
            # Not given in the sources.
            check_val = 0.0
            V_P = sigmoid(check_val, alpha)
            
            # Compute field contribution
            # E(P1) is field at first interaction point
            # Not given in the sources.
            E_P1 = np.zeros(3)
            
            total_field += V_P * np.dot(C_P, E_P1)
            
        # 4. Compute Objective Function
        # Example: Min-max power for multiple receivers
        # Not given in the sources.
        powers = [0.0] * len(rx_positions)
        objective = min(powers)
        
        # 5. Gradient Descent Step
        # Compute gradient of objective w.r.t tx_pos via automatic differentiation
        # Not given in the sources.
        gradient = np.zeros_like(tx_pos)
        tx_pos = tx_pos - learning_rate * gradient
        
        # 6. Increase alpha geometrically
        alpha *= alpha_step
        
    return tx_pos
```

**Parameters:**
*   $\alpha$: Smoothing parameter. Starts at 1 to eliminate zero-gradient regions, then increases geometrically to 100 over 100 iterations to approach the true function [S1].
*   Smoothing Function: Sigmoid or Hard Sigmoid [S1].
*   Learning Rate: Step size for gradient descent [G].

**Edge Cases and Pitfalls:**
*   **Zero-Gradient Regions:** If the starting point lies in a zero-gradient region of the objective function, convergence fails [S1]. Using a sufficiently small $\alpha$ reduces or eliminates these regions [S1].
*   **Convergence Rate:** Approximation increases convergence success rate by 1.5 to 2 times [S1]. For cases already converging without approximation, it still converges 92% to 98% of the time [S1].
*   **Computational Cost:** The trade-off between desired smoothing and computational cost is dictated by $\alpha$ and the number of path candidates [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of path candidates and the complexity of the smoothing function evaluation [S1]. 3D implementation lengthens computation time compared to 2D [S1].
*   **Memory Complexity:** Requires storing an exhaustive list of path candidates and their associated dyadic coefficients [S1].
*   **Strengths:** Enables gradient-based optimization for antenna placement; handles discontinuities smoothly; allows simulation of semi-transparent objects, refraction, and attenuation by using intermediary $\alpha$ values [S1].
*   **Limitations:** Approximation may not reflect true physical behavior if $\alpha$ is not increased sufficiently; 3D efficiency is not fully optimized [S1].
*   **When to Use:** Radio network optimization, antenna location planning, scenarios requiring differentiable path tracing [S1].
*   **When Not to Use:** When exact, non-smooth path validity is required without optimization [S1].

## Background
DiffeRT was proposed in 2024 by researchers in the field of radio network optimization [S1]. It is available as the DiffeRT2d Python module on GitHub and PyPI, with full compatibility for 3D scenes [S1]. The framework draws inspiration from machine learning activation functions, using them as smoothing functions for ray tracing discontinuities [S1].

## Sources
[S1] Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization, https://doi.org/10.23919/eucap60739.2024.10501570, fetched 2026-10-29
