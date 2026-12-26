# Differentiable uncalibrated imaging optimization

Also called: Joint optimization of volume and measurement coordinates, Uncalibrated tomographic reconstruction via differentiable rendering

## Overview
This method jointly optimizes the reconstruction of a volume (or radiance field) and the measurement coordinates (e.g., view angles, detector positions) by minimizing an objective function using automatic differentiation [S1, unofficial]. It solves the problem of tomographic reconstruction when the imaging geometry is unknown or inaccurate, a scenario known as uncalibrated imaging [S1, unofficial]. Unlike methods that assume fixed, known projection matrices, this approach treats the measurement coordinates as learnable parameters alongside the volume representation [S1, unofficial]. It is distinguished from sibling methods like [Stage-based Differentiable Volume/Radiance Field Training](4241-stage-based-differentiable-volume-radiance-field-training.md) by its specific focus on co-optimizing geometric parameters (angles/detectors) with the scene representation, rather than just resolution or material properties [S1, unofficial].

## How it works
The method formulates a joint optimization problem where the objective function $\mathcal{J}$ includes a data fidelity term and a regularization term [S1, unofficial]. The parameters $\theta$ are partitioned into volume representation parameters (neural network weights or spline coefficients) and measurement coordinate parameters (angles or detector positions) [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** Noisy or uncalibrated projection images; initial estimates of measurement coordinates (optional); choice of volume representation (Implicit Neural Network or Spline/NURBS) [S1, unofficial].
*   **Outputs:** Optimized volume representation (density/opacity field); optimized measurement coordinates (angles/detector positions) [S1, unofficial].

### Data Structures
1.  **Volume Representation:**
    *   **Implicit Neural Network (NN):** A multi-layer perceptron (MLP) mapping 3D coordinates (and potentially view directions) to density/opacity [S1, unofficial].
    *   **Spline/NURBS:** Non-Uniform Rational B-Splines [S1, unofficial]. For 2D measurement coordinates, the NURBS surface is a tensor product of two 1D NURBS curves [S1, unofficial].
2.  **Measurement Coordinates:**
    *   Stored as learnable parameters. For angular data, the implementation encodes circularity by using the cosine of the view angle as the input coordinate to the implicit NN, rather than the raw angle [S1, unofficial].

### Objective Function
The objective function $\mathcal{J}$ is defined as:
$$ \mathcal{J} = \mathcal{L}_{data} + \lambda \mathcal{R} $$
where $\mathcal{L}_{data}$ is the reconstruction loss (e.g., mean squared error between rendered and observed projections), $\mathcal{R}$ is a regularization term, and $\lambda$ is the regularization weight [S1, unofficial]. If any term in the loss is zero, it is taken to be zero [S1, unofficial].

### Parameters and Typical Values
*   **Optimizer:** Adam [S1, unofficial].
*   **Termination:** Stop when the absolute difference in loss between successive iterations falls below a threshold [S1, unofficial].

**Implicit NN Parameters:**
*   **Iterations:** 8,000 to 20,000 [S1, unofficial].
*   **Termination Threshold:** $1 \times 10^{-10}$ for 2D CT; $1 \times 10^{-11}$ for 3D CT [S1, unofficial].
*   **Regularization ($\lambda$):** 0.1 for both 2D and 3D [S1, unofficial].
*   **Learning Rates:**
    *   2D: NN params $5 \times 10^{-4}$; Input coords $5 \times 10^{-4}$ [S1, unofficial].
    *   3D: NN params $1 \times 10^{-3}$; Input coords $1 \times 10^{-4}$ [S1, unofficial].

**Spline/NURBS Parameters:**
*   **Termination Threshold:** $1 \times 10^{-11}$ for all runs [S1, unofficial].
*   **Regularization ($\lambda$):**
    *   2D, angle-only uncertainty: 0.025 [S1, unofficial].
    *   2D, detector-only uncertainty: 0.25 [S1, unofficial].
    *   3D: 0.6 [S1, unofficial].
*   **Learning Rates:**
    *   2D: NN params $5 \times 10^{-2}$; Input coords $2 \times 10^{-4}$ [S1, unofficial].
    *   3D: NN params $5 \times 10^{-3}$; Input coords $1 \times 10^{-4}$ [S1, unofficial].
*   **Iterations:**
    *   With angle/tilt uncertainty: 2,000 to 5,000 [S1, unofficial].
    *   With detector-only uncertainty: 6,000 to 15,000 [S1, unofficial].

### Algorithm Steps
1.  **Initialize:** Set initial values for volume representation parameters (NN weights or spline coefficients) and measurement coordinates (angles/detectors) [G]. If using an implicit NN, encode angular coordinates as their cosine values [S1, unofficial].
2.  **Render:** Differentiably render the current volume estimate using the current measurement coordinates to generate synthetic projections [G].
3.  **Compute Loss:** Calculate $\mathcal{L}_{data}$ between synthetic projections and observed images. Add regularization $\lambda \mathcal{R}$ [S1, unofficial].
4.  **Backpropagate:** Compute gradients of $\mathcal{J}$ with respect to both volume parameters and measurement coordinates using automatic differentiation [G].
5.  **Update:** Update all parameters using the Adam optimizer with the specified learning rates [S1, unofficial].
6.  **Check Convergence:** Calculate the absolute difference in loss between the current and previous iteration. If the difference is below the modality-specific threshold (or iteration count exceeds max), terminate [S1, unofficial]. Otherwise, return to Step 2.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def differentiable_uncalibrated_optimization(observed_projections, initial_angles, initial_detectors, rep_type, dim, unc_type):
    # Initialize parameters [G]
    if rep_type == 'nn':
        nn_params = [0.0] * num_nn_params
        input_coords = [cos(a) for a in initial_angles] # Encode circularity [S1, unofficial]
    else:
        spline_params = [0.0] * num_spline_params
        input_coords = initial_angles

    # Set hyperparameters [S1, unofficial]
    if rep_type == 'nn':
        lr_nn = 5e-4 if dim == 2 else 1e-3
        lr_coords = 5e-4 if dim == 2 else 1e-4
        max_iter, min_iter = 20000, 8000
        thresh = 1e-10 if dim == 2 else 1e-11
        lam = 0.1
    else:
        lam = 0.025 if unc_type == 'angle' else (0.25 if unc_type == 'detector' else 0.6)
        max_iter = 5000 if unc_type == 'angle' else 15000
        lr_nn = 5e-2 if dim == 2 else 5e-3
        lr_coords = 2e-4 if dim == 2 else 1e-4
        min_iter, thresh = 2000, 1e-11

    prev_loss = float('inf')
    for i in range(max_iter):
        # Differentiable rendering step [G]
        rendered = differentiable_render(rep_type, nn_params if rep_type=='nn' else spline_params, input_coords)
        # Compute data loss and regularization [S1, unofficial]
        loss_data = sum((r - o)**2 for r, o in zip(rendered, observed_projections)) / len(rendered)
        loss_reg = compute_regularization(rep_type, nn_params if rep_type=='nn' else spline_params) # Not given in the sources.
        loss = loss_data + lam * loss_reg

        # Automatic differentiation to compute gradients [G]
        grad_nn = compute_gradients(loss, nn_params)
        grad_coords = compute_gradients(loss, input_coords)

        # Adam optimizer update [S1, unofficial]
        nn_params = adam_update(nn_params, grad_nn, lr_nn)
        input_coords = adam_update(input_coords, grad_coords, lr_coords)

        # Convergence check [S1, unofficial]
        if i >= min_iter and abs(prev_loss - loss) < thresh:
            break
        prev_loss = loss

    return nn_params if rep_type == 'nn' else spline_params, input_coords

# Helper definitions for standard operations [G]
def differentiable_render(rep, params, coords): ... # Standard differentiable volume rendering
def compute_regularization(rep, params): ... # Not given in the sources.
def compute_gradients(loss, params): ... # Standard autograd
def adam_update(params, grads, lr): ... # Standard Adam step
```

### Edge Cases and Pitfalls
*   **Circularity of Angles:** Raw angles cause discontinuities at $\pm\pi$. The implementation must encode circularity by passing the cosine of the view angle as the input coordinate to the implicit NN [S1, unofficial].
*   **Precision:** Termination thresholds are very tight ($10^{-10}$ to $10^{-11}$), requiring high-precision arithmetic or careful monitoring of loss plateaus [S1, unofficial].
*   **Representation Choice:** The iteration counts and hyperparameters differ significantly between implicit NNs and splines [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of iterations (8,000–20,000 for NN; 2,000–15,000 for splines) and the cost of differentiable rendering per iteration [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
This method originates from the work on differentiable uncalibrated imaging, specifically addressing tomographic reconstruction where measurement coordinates are uncertain [S1, unofficial]. It builds on the principles of differentiable rendering and inverse problems, extending them to jointly optimize geometric parameters [S1, unofficial]. The approach has been applied to 2D and 3D CT imaging, demonstrating robustness to angle and detector position uncertainties [S1, unofficial].

## Sources
[S1] Differentiable Uncalibrated Imaging, https://doi.org/10.48550/arXiv.2211.10525, fetched 2026-10-26 (unofficial)
