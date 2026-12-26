# 1D Slice Reconstruction with Piecewise Constant Model

Also called: 1D Piecewise Constant Slice Reconstruction, Constrained Minimization for 1D Slice Reconstruction

## Overview
This method reconstructs a 2D slice from parallel projections by modeling the slice as a 1D piecewise constant function with $n$ parameters, solving for these parameters by comparing projected data with model projections [S1, unofficial]. It builds on the differentiability of the forward projection operator and its adjoint detailed in [Tomographic reconstruction as inverse rendering](45-tomographic-reconstruction-as-inverse-rendering.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Measured parallel projection data for a specific 2D slice [S1, unofficial].
*   **Input:** The number of parameters $n$, corresponding to the number of zones in the 1D piecewise constant model [S1, unofficial].
*   **Output:** The estimated parameters defining the 1D piecewise constant function [S1, unofficial].

**Data Structures:**
The model represents the 2D slice as a function constant along one dimension and piecewise constant along the other [S1, unofficial]. The model is described by zones and contains $n$ parameters [S1, unofficial]. The exact layout of these parameters (e.g., boundary positions versus intensity values) is not specified in the sources [G].

**Numbered Steps:**
1.  **Model Definition:** Define the 1D piecewise constant model for the slice with $n$ parameters [S1, unofficial].
2.  **Forward Projection:** Compute the theoretical projections of the current model to compare with measured data [S1, unofficial].
3.  **Criterion Formulation:** Formulate the problem as the constrained minimization of a quadratic criterion comparing the model projections to the measured data [S1, unofficial].
4.  **Regularization:** Apply specialized regularization techniques to handle the non-differentiability of the quadratic criterion [S1, unofficial].
5.  **Optimization:** Solve for the parameters that minimize the regularized criterion under constraints [S1, unofficial].

**Formulas:**
The core optimization problem is defined as the minimization of a quadratic criterion $J(\theta)$ under constraints:
$$ \min_{\theta} J(\theta) \quad \text{subject to constraints} $$
Where $\theta$ is the vector of $n$ parameters [S1, unofficial]. The specific form of $J(\theta)$ is implied by the evidence as a quadratic measure comparing model projections to measured data, but is not explicitly written in the sources [S1, unofficial]. The criterion is non-differentiable, which requires specialized handling during optimization [S1, unofficial].

**Parameters:**
*   $n$: Number of parameters in the 1D piecewise constant model, corresponding to the number of zones [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-differentiability:** The quadratic criterion is non-differentiable, which prevents the direct use of standard gradient-based optimization methods without specialized techniques [S1, unofficial].
*   **Instability:** The reconstruction problem is inherently unstable without proper modeling and regularization [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def reconstruct_1d_slice(projections, angles, x_coords, y_coords, n_params, max_iterations, tolerance=1e-6):
    """
    Reconstructs a 2D slice using a 1D piecewise constant model.
    """
    # Initialize parameter vector theta with n parameters [G]
    theta = [0.0] * n_params

    # Evaluate 1D piecewise constant model from parameters [G]
    def evaluate_model(theta, x):
        boundaries = sorted(theta[:n_params // 2])
        values = theta[n_params // 2:]
        result = []
        for xi in x:
            val = values[0]
            for i, b in enumerate(boundaries):
                if xi >= b:
                    val = values[i + 1]
                else:
                    break
            result.append(val)
        return result

    # Compute parallel projections of the model [G]
    def compute_projections(theta, angles, x, y):
        proj_model = []
        for angle in angles:
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            x_rot = [xi * cos_a + yi * sin_a for xi, yi in zip(x, y)]
            model_vals = evaluate_model(theta, x_rot)
            proj_val = 0.0
            for i in range(len(x_rot) - 1):
                dx = x_rot[i+1] - x_rot[i]
                proj_val += 0.5 * (model_vals[i] + model_vals[i+1]) * dx
            proj_model.append(proj_val)
        return proj_model

    # Quadratic criterion comparing model projections to measured data [S1, unofficial]
    def criterion(theta):
        proj_model = compute_projections(theta, angles, x_coords, y_coords)
        return sum((p_m - p) ** 2 for p_m, p in zip(proj_model, projections))

    # Iterative constrained minimization loop [G]
    prev_loss = float('inf')
    for _ in range(max_iterations):
        proj_model = compute_projections(theta, angles, x_coords, y_coords)
        # Compute gradient of the quadratic criterion [G]
        grad = [0.0] * n_params
        for i in range(n_params):
            eps = 1e-5
            theta_plus = theta.copy()
            theta_plus[i] += eps
            grad[i] = (criterion(theta_plus) - criterion(theta)) / eps

        # Update parameters with step size [G]
        step_size = 0.01
        theta = [t - step_size * g for t, g in zip(theta, grad)]

        # Apply regularization techniques to handle non-differentiability [S1, unofficial]
        # The source proposes three specific techniques but does not detail them in the provided text [G]
        theta = [max(0.0, t) for t in theta]  # Example constraint enforcement [G]

        # Enforce constraints (e.g., boundary ordering) [G]
        boundaries = sorted(theta[:n_params // 2])
        theta = boundaries + theta[n_params // 2:]

        current_loss = criterion(theta)
        if abs(prev_loss - current_loss) < tolerance:
            break
        prev_loss = current_loss

    return theta
```

## Subtopics

### [Noise Sensitivity Analysis via Covariance Matrix](10676-noise-sensitivity-analysis-via-covariance-matrix.md)
This method analyzes the sensitivity of the reconstructed parameter vector to noise present in the input projection data using the computed covariance matrix. It builds on [1D Slice Reconstruction with Piecewise Constant Model](10645-1d-slice-reconstruction-with-piecewise-constant-model.md) by evaluating parameter stability after the inverse rendering step. Unlike [Regularization of Non-Differentiable Quadratic Criterion](10680-regularization-of-non-differentiable-quadratic-criterion.md), which modifies the optimization criterion to handle non-differentiability during reconstruction, this method operates post-reconstruction to quantify uncertainty.

### [Regularization of Non-Differentiable Quadratic Criterion](10680-regularization-of-non-differentiable-quadratic-criterion.md)
This method addresses the non-differentiability of a quadratic criterion minimized under constraints for a 1D piecewise constant model. It applies regularization techniques to stabilize parameter estimation when the objective function lacks smoothness. It differs from conventional Model-Based Iterative Reconstruction (MBIR) by employing non-differentiable penalties and coordinate descent rather than simple L2-norm regularization and gradient descent.

### 3D Reconstruction via Iterative 1D Slices with Smoothing
This variant reconstructs all slices of a 3D object by iterating the 1D reconstruction approach for each slice [S1, unofficial]. It adds a smoothing term between adjacent slices during the iteration to enforce consistency across the 3D volume [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Reduces the number of unknowns by modeling the slice as a piecewise constant function with $n$ parameters, which can improve stability in ill-posed problems [S1, unofficial].
*   **Limitations:** The quadratic criterion is non-differentiable, requiring specialized regularization techniques [S1, unofficial]. The problem is inherently unstable without proper regularization [S1, unofficial].

**When to Use:**
Not given in the sources.

**When Not to Use:**
Not given in the sources.

## Background
**Origin:**
The method originates from research on tomographic reconstruction from a small number of views [S1, unofficial]. The author initially addressed the instability of reconstruction by modeling the object, specifically studying the reconstruction of a planar slice using a 1D model described by zones with $n$ parameters [S1, unofficial].

**History and Development:**
The work progressed from 1D slice reconstruction to 3D object modeling characterized by separating surfaces and density fields [S1, unofficial]. The 1D piecewise constant approach was a foundational step in this research, leading to the development of regularization techniques for non-differentiable criteria and noise sensitivity analysis [S1, unofficial].

**Where it is Used:**
Not given in the sources.

## Sources
[S1] Reconstruction tomographique à partir d'un petit nombre de vues, https://openalex.org/W650467298, fetched 2026-10-29 (unofficial)
