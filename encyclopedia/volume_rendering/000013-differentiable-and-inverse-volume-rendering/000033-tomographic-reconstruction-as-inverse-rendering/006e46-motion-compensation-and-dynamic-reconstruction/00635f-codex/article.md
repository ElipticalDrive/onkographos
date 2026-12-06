# CodEx

Also called: CodEx Reconstruction Parameters, CodEx partial update settings, Coded Exposure Tomography, Joint Temporal De-blurring and Tomographic Reconstruction

## Overview
CodEx is a modular framework for joint temporal de-blurring and tomographic reconstruction that inverts motion blur introduced in sparse-view fly-scanning by encoding acquisition with a known binary code and using a non-convex Bayesian reconstruction algorithm [S1]. It differs from linear deconvolution methods by handling sparse view sampling without aliasing issues, and differs from previous iterative methods like Cant et al. and Ching et al. by not requiring dense view samples [S1].

## How it works
**Inputs and Outputs:**
- **Input:** Coded projection measurements $\bar{y}$ (vector of photon counts), the binary code $c$, the blur angle $\Delta \theta$, the number of micro-projections $K$, the system geometry defining the forward projection operator $A$, and the photon flux $\lambda_0$ [S1].
- **Output:** Reconstructed image $x$ [S1].

**Data Structures:**
- **Binary Code $c$:** A vector $[c_0, c_1, \dots, c_{K-1}]$ where $c_k \in \{0, 1\}$ [S1].
- **Coded Sum Matrix $C$:** A sparse matrix $C \in \mathbb{R}^{M_\theta M_d \times N_\theta M_d}$ that performs the coded sum, normalized such that each row sums to 1 [S1].
- **Forward Projection Operator $A$:** $A \in \mathbb{R}^{N_\theta M_d \times N}$, where $N_\theta$ is the number of unique micro-projection angles, $M_d$ is the number of detector pixels, and $N$ is the number of image voxels [S1].
- **Photon Flux $\lambda_0$:** Scalar representing the photon-flux per unit rotation angle [S1].

**Formulas:**
The expected photon counts for a standard boxcar exposure (no coding) at angle $\theta_0$ are:
$$ \bar{\Lambda}_{boxcar} = \Lambda_0 \int_{\theta_0}^{\theta_0 + \Delta \theta} \exp \{-A_\theta x\} d\theta $$
where $A_\theta \in \mathbb{R}^{M_d \times N}$ is the forward projection operator at angle $\theta$ [S1].

Discrete approximation over $K$ micro-projection angles:
$$ \bar{\lambda}_{boxcar} = \lambda_0 \sum_{k=0}^{K-1} \exp \left\{ -A_{\theta_0 + k\frac{\Delta \theta}{K}} x \right\} $$
where $K$ is the number of closely spaced angles (micro-projections) [S1].

Expected photon counts with coded exposure:
$$ \bar{\lambda}_{\theta_0} = \lambda_0 \sum_{k=0}^{K-1} c_k \exp \left\{ -A_{\theta_0 + k\frac{\Delta \theta}{K}} x \right\} $$
where $c = [c_0, c_1, \dots, c_{K-1}]$ is the binary code [S1].

Vectorized coded measurement model for all $M_\theta$ angles:
$$ \bar{\lambda} = \bar{c} \lambda_0 C \exp \{-Ax\} $$
where $\bar{\lambda} \in \mathbb{R}^{M_\theta M_d}$ is the vector of expected photon counts, $\bar{c} = \sum_{k=0}^{K-1} c_k$ is the normalizing constant, and $C$ is normalized such that each row sums to 1 [S1].

**Parameters:**
- $K$: Number of micro-projection angles used to discretize the blur integration range $\Delta \theta$ [S1].
- $\Delta \theta$: The blur-angle, representing the range of projection angles over which the detector integrates photons during a single view acquisition [S1].
- $c$: The binary code vector [S1].
- Partial update iterations: $n_p = 5$ iterations for computing the deblurring step $\tilde{F}_d$, and $n_t = 5$ iterations for computing the reconstruction step $\tilde{F}_t$ [S1].

**Algorithm Steps:**
The reconstruction uses the Alternating Direction Method of Multipliers (ADMM) to split the inverse problem into iterative deblurring and reconstruction sub-problems [S1].
1. **Initialization:** Initialize the image estimate $x$, auxiliary variables $z$ (for deblurring), and Lagrange multipliers $u$ [G].
2. **Iterate until convergence:**
   a. **Deblurring Step ($\tilde{F}_d$):** Update $z$ by solving a non-linear deblurring problem that inverts the coded exposure model. This step uses $n_p = 5$ partial updates [S1].
   b. **Reconstruction Step ($\tilde{F}_t$):** Update $x$ by solving a Model Based Iterative Reconstruction (MBIR) problem using the updated $z$. This step uses $n_t = 5$ partial updates [S1].
   c. **Multiplier Update:** Update the Lagrange multipliers $u$ based on the difference between $x$ and $z$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def codex_reconstruction(y, c, lambda_0, C, A, K, n_p=5, n_t=5, rho=1.0, max_iter=100):
    """
    y: observed photon counts (vector of size M_theta * M_d)
    c: binary code vector [c_0, ..., c_{K-1}]
    lambda_0: photon flux per unit angle
    C: coded sum sparse matrix (size M_theta*M_d x N_theta*M_d)
    A: forward projection operator (size N_theta*M_d x N)
    K: number of micro-projections
    n_p: partial updates for deblurring
    n_t: partial updates for reconstruction
    rho: ADMM penalty parameter
    max_iter: maximum ADMM iterations
    """
    M_total = y.shape[0]
    N_theta_Md = C.shape[1]
    N = A.shape[1]

    # Initialize variables [G]
    x = np.zeros(N)
    z = np.zeros(N_theta_Md)
    u = np.zeros(N_theta_Md)

    # Precompute normalizing constant
    c_bar = np.sum(c)

    for _ in range(max_iter):
        # Step 1: Deblurring Update (F_tilde_d)
        # Solve for z given x and u. This involves inverting the coded blur.
        # The sources specify n_p partial updates for this step.
        z_current = z
        for p in range(n_p):
            # Compute expected measurements for current x
            transmission = np.exp(-A @ x)
            # Apply coded sum matrix C to map to measurement space
            coded_transmission = C @ transmission
            # Expected counts
            lambda_expected = c_bar * lambda_0 * coded_transmission
            # [G] Gradient-like update for non-linear deblurring subproblem
            residual = y - lambda_expected
            # Project residual back to projection space for ADMM coupling
            residual_proj = C.T @ residual
            z_current = z_current + (1.0 / rho) * (residual_proj + u)
        z = z_current

        # Step 2: Reconstruction Update (F_tilde_t)
        # Solve for x given z and u. This is an MBIR step.
        x_current = x
        for t in range(n_t):
            # MBIR typically minimizes a data fidelity term plus a regularizer
            # Data fidelity: ||z - A @ x||^2 (assuming linearized model for this step)
            residual_recon = z - A @ x_current
            # [G] Gradient step for data fidelity
            x_current = x_current + (1.0 / rho) * (A.T @ residual_recon)
            # Apply regularizer proximal operator (e.g., TV denoising) [G]
            # The specific regularizer is not detailed in the sources.
            x_current = proximal_regularizer(x_current, threshold=0.1)
        x = x_current

        # Step 3: Multiplier Update
        u = u + (x - z)

    return x

def proximal_regularizer(x, threshold):
    """[G] Placeholder for standard regularizer proximal operator (e.g., TV or L2)."""
    return x
```

**Edge Cases and Pitfalls:**
- Linear deconvolution as a preprocessing step fails for sparse view sampling because it cannot fully correct the aliasing introduced by sparse sampling [S1].
- Fast-rotation fly-scanning causes each view to be acquired over a significant blur angle, leading to blurry reconstructions if conventional reconstruction methods are used [S1].
- Modulating the photon flux results in loss of photons compared to the boxcar case, but many more photons are collected relative to the step-and-shoot case [S1].

## Subtopics

### DynTomo
Dynamic Tomographic Reconstruction with Motion Identification. Uses motion identification to handle dynamic scenes. Choose when motion is complex and needs explicit identification rather than just de-blurring. [DynTomo](7376-dynamic-tomographic-reconstruction-with-motion-identificatio.md)

## Operating characteristics
- **Time Complexity:** The method uses ADMM with partial updates ($n_p=5, n_t=5$) per iteration, making it practical to implement compared to full iterative solutions [S1].
- **Memory Complexity:** Depends on the size of the sparse matrix $C$ and the forward projection operator $A$ [S1].
- **Performance:** CodEx produces sharp reconstructions even with large blur angles (e.g., $40.17^\circ$) where MBIR produces blurry images [S1]. It outperforms MBIR on coded exposures by jointly solving for deblurring and reconstruction [S1].
- **Strengths:** Handles sparse view sampling without aliasing; modular framework; effective for fast-rotation fly-scanning [S1].
- **Limitations:** Requires a known binary code for acquisition; non-linear reconstruction is computationally intensive compared to linear methods [S1].
- **When to use:** When using fast-rotation fly-scanning with sparse views and motion blur is a significant issue [S1].
- **When not to use:** When dense view sampling is available and linear deconvolution is sufficient, or when the acquisition system cannot modulate the X-ray flux with a known code [S1].

## Background
CodEx was introduced in a paper by the authors of [S1] in 2021. It addresses the problem of motion blur in sparse-view fly-scanning CT [S1]. Previous methods like linear deconvolution [S1] or iterative methods like Cant et al. [S1] and Ching et al. [S1] required dense view sampling. CodEx combines a novel coded exposure acquisition method with a non-convex Bayesian reconstruction algorithm using ADMM [S1]. It has been demonstrated on simulated and binned experimental data [S1].

## Sources
[S1] CodEx: A Modular Framework for Joint Temporal De-blurring and Tomographic Reconstruction, https://arxiv.org/abs/2111.06069v3, fetched 2026-10-26
