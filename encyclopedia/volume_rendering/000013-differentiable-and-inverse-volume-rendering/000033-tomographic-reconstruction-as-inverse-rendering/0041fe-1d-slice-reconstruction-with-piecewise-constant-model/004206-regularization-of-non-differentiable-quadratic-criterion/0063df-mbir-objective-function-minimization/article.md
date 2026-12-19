# MBIR Objective Function Minimization

Also called: Conventional MBIR, MBIR, MBIR Reconstruction

## Overview
Conventional Model-Based Iterative Reconstruction (MBIR) solves the inverse problem of reconstructing a volume $\mathbf{f}$ from measured projection data $\mathbf{p}$ by minimizing a quadratic objective function [S2]. Unlike advanced methods that explicitly model and deblur motion or system blur, conventional MBIR does not deblur measured views and instead relies on photon weighting to handle noise and blur [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Measured projection data vector $\mathbf{p}$, forward projection operator $\mathbf{R}_s$, regularization parameter $\beta$, and volume dimension $N$ [S2].
*   **Output:** Reconstructed volume vector $\mathbf{f}$ [S2].

**Data Structures:**
*   $\mathbf{f}$: Volume vector initialized to the zero vector [S2].
*   $\mathbf{p}$: Projection measurements from a $512 \times 512$ image using $\mathbf{R}_r$ with 8× oversampling and 8×8 bin averaging [S2].
*   $\mathbf{R}_s$: Forward projection operator mapping the volume to the projection space [S2].

**Objective Function:**
The method minimizes the convex objective function $\Psi(\mathbf{f})$ [S2]:
$$
\Psi(\mathbf{f}) = \frac{1}{2} \|\mathbf{R}_s \mathbf{f} - \mathbf{p}\|_2^2 + \frac{\beta}{2} \|\mathbf{f}\|_2^2
$$
Where $\|\cdot\|_2$ denotes the L2 norm, $\mathbf{R}_s \mathbf{f}$ is the projection of the volume $\mathbf{f}$, $\mathbf{p}$ is the measured projection data, and $\beta$ is the regularization parameter [S2].

**Parameters:**
*   $\beta = 2 \times 10^{-2}$ ensures strong convexity of the cost function and guarantees uniqueness of the minimizer [S2].
*   Iteration count: 400 iterations are used for computing the baseline reconstruction [S1].

**Algorithm Steps:**
1. Initialize the volume vector $\mathbf{f}$ to the zero vector [S2].
2. Compute the gradient of the objective function $\nabla \Psi(\mathbf{f}) = \mathbf{R}_s^T (\mathbf{R}_s \mathbf{f} - \mathbf{p}) + \beta \mathbf{f}$ [S2].
3. Update the volume estimate using gradient descent: $\mathbf{f} \leftarrow \mathbf{f} - \alpha \nabla \Psi(\mathbf{f})$ [S2].
4. Repeat steps 2 and 3 for 400 iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mbir_minimize(p, R_s_mat, R_s_T_mat, beta, N, max_iterations=400):
    # [G: Step size alpha is not specified in sources; a constant or line-search is implied]
    alpha = 1e-3
    f = [0.0] * N
    for _ in range(max_iterations):
        # Forward projection: p_est = R_s_mat @ f
        p_est = [sum(R_s_mat[i][j] * f[j] for j in range(N)) for i in range(len(p))]
        # Compute residual: r = p_est - p
        residual = [p_est[i] - p[i] for i in range(len(p))]
        # Adjoint projection: grad = R_s_T_mat @ residual
        grad = [sum(R_s_T_mat[j][i] * residual[i] for i in range(len(p))) for j in range(N)]
        # Add regularization gradient: grad += beta * f
        for i in range(N):
            grad[i] += beta * f[i]
        # Update volume: f -= alpha * grad
        for i in range(N):
            f[i] -= alpha * grad[i]
    return f
```

**Edge Cases and Pitfalls:**
*   **Blur:** Conventional MBIR produces severely blurred images when applied to data acquired over large angular spans (e.g., $40.17^\circ$) because it lacks a forward model for motion blur [S1].
*   **Convexity:** The choice of $\beta > 0$ is critical for ensuring strong convexity and uniqueness of the solution [S2].

## Subtopics

### [MAP/Bayesian Reconstruction](20222-map-bayesian-reconstruction.md)
MAP/Bayesian Reconstruction is a statistical inverse problem method that incorporates prior knowledge of the object to stabilize the reconstruction and improve image quality. It sets itself apart from standard least-squares or Maximum Likelihood methods by explicitly balancing the likelihood of the observed data against a prior probability distribution, allowing for constraints such as positivity, smoothness, or support.

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Baseline reconstruction requires 400 iterations [S1].
*   **Strengths:** Strong convexity with $\beta > 0$ guarantees a unique minimizer [S2]. Simple gradient descent implementation [S2].
*   **Limitations:** Produces severely blurred images for large angular spans due to the lack of a motion blur forward model [S1].
*   **Implementation:** Baseline implementations use packages like SVMBIR, which apply Markov random field regularization and cache-optimized iterative coordinate descent [S1].

## Background
Conventional MBIR serves as a baseline reconstruction method in tomographic imaging, particularly for coded exposures or sparse views [S1]. It was used as a comparison baseline in the CodEx framework for joint temporal de-blurring and tomographic reconstruction [S1]. The specific L2-regularized formulation with gradient descent is detailed in studies on magnification-driven B-spline interpolation [S2].

## Sources
[S1] CodEx: A Modular Framework for Joint Temporal De-blurring and Tomographic Reconstruction, https://arxiv.org/abs/2111.06069v3, fetched 2026-10-26
[S2] Magnification-driven B-spline Interpolation for Cone Beam Projection and Backprojection, https://doi.org/10.1002/mp.15179, fetched 2026-10-26
