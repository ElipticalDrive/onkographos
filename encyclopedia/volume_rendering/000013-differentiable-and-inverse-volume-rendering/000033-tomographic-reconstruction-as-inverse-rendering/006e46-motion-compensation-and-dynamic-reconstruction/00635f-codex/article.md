# CodEx

Also called: CodEx Reconstruction Parameters, CodEx partial update settings, Coded Exposure Tomography, Joint Temporal De-blurring and Tomographic Reconstruction

## Overview
CodEx is a modular framework for joint temporal de-blurring and tomographic reconstruction that inverts motion blur introduced in sparse-view fly-scanning by encoding acquisition with a known binary code and using a non-convex Bayesian reconstruction algorithm [S1]. It differs from linear deconvolution methods, which fail to correct aliasing from sparse sampling, and from standard Model Based Iterative Reconstruction (MBIR), which treats coded blur as noise or ignores it, by jointly solving for deblurring and reconstruction within an Alternating Direction Method of Multipliers (ADMM) loop [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Measured photon counts $y \in \mathbb{R}^{M_\theta M_d}$, where $M_\theta$ is the number of views and $M_d$ is the number of detector pixels [S1].
*   **Input:** Forward model parameters: photon flux $\lambda_0$, blur angle $\Delta \theta$, number of micro-projections $K$, and binary code $c$ [S1].
*   **Output:** Reconstructed image $x \in \mathbb{R}^N$, where $N$ is the number of voxels [S1].

**Data Structures:**
*   **Forward Projection Operator $A$:** A sparse matrix of size $N_\theta M_d \times N$, where $N_\theta$ is the number of unique micro-projection angles [S1].
*   **Coded Sum Matrix $C$:** A sparse matrix of size $M_\theta M_d \times N_\theta M_d$ [S1]. Each row corresponds to a measurement angle and sums the relevant micro-projections weighted by the binary code $c$ [S1]. The matrix is normalized such that each row sums to 1 [S1].
*   **Binary Code $c$:** A vector $[c_0, c_1, \dots, c_{K-1}]$ where $c_k \in \{0, 1\}$ [S1].

**Formulas:**
The expected photon counts for a standard boxcar exposure (no coding) over a blur angle $\Delta \theta$ starting at $\theta_0$ is:
$$ \bar{\Lambda}_{boxcar} = \Lambda_0 \int_{\theta_0}^{\theta_0 + \Delta \theta} \exp \{-A_\theta x\} d\theta $$
where $A_\theta \in \mathbb{R}^{M_d \times N}$ is the forward projection operator at angle $\theta$, $\Lambda_0$ is the photon-flux per unit rotation angle, and $\Delta \theta$ is the blur-angle [S1].

Discretizing this integration into $K$ micro-projection angles:
$$ \bar{\lambda}_{boxcar} = \lambda_0 \sum_{k=0}^{K-1} \exp \left\{ -A_{\theta_0 + k\frac{\Delta \theta}{K}} x \right\} $$
where $K$ is the number of closely spaced angles [S1].

With coded exposure, the expected photon counts at angle $\theta_0$ are:
$$ \bar{\lambda}_{\theta_0} = \lambda_0 \sum_{k=0}^{K-1} c_k \exp \left\{ -A_{\theta_0 + k\frac{\Delta \theta}{K}} x \right\} $$
where $c = [c_0, c_1, \dots, c_{K-1}]$ is the binary code [S1].

The vectorized measurement model for all $M_\theta$ views is:
$$ \bar{\lambda} = \bar{c} \lambda_0 C \exp \{-Ax\} $$
where $\bar{\lambda} \in \mathbb{R}^{M_\theta M_d}$ is the vector of expected photon counts, $C$ is the sparse coded sum matrix, and $\bar{c} = \sum_{k=0}^{K-1} c_k$ is the normalizing constant [S1].

**Algorithm Steps:**
The reconstruction uses the Alternating Direction Method of Multipliers (ADMM) to split the inverse problem into iterative deblurring and reconstruction sub-problems [S1]. The algorithm iteratively applies a non-linear deblurring operation followed by a Model Based Iterative Reconstruction (MBIR) operation [S1].

1.  **Initialization:** Initialize the image estimate $x$, auxiliary variables for the deblurring and reconstruction steps, and ADMM Lagrange multipliers [G].
2.  **Iterative Loop:** Repeat until convergence:
    a.  **Deblurring Step ($\tilde{F}_d$):** Solve for the intermediate variable representing the deblurred projection data [S1]. This step inverts the coded blur model using the current image estimate [S1]. The sources specify running $n_p = 5$ partial updates for this step [S1].
    b.  **Reconstruction Step ($\tilde{F}_t$):** Solve for the image $x$ using the deblurred data from step (a) as input to an MBIR solver [S1]. This step incorporates the tomographic forward model and regularization [S1]. The sources specify running $n_t = 5$ partial updates for this step [S1].
    c.  **Update Multipliers:** Update the ADMM Lagrange multipliers to enforce consistency between the deblurring and reconstruction sub-problems [S1].
3.  **Output:** Return the final image $x$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def codex_reconstruction(y, lambda_0, C, A, c, n_p=5, n_t=5, max_iter=100, alpha=1e-3):
    """
    Joint de-blurring and tomographic reconstruction using ADMM.
    
    Args:
        y: Measured photon counts (vector of size M_theta * M_d).
        lambda_0: Photon flux per unit rotation angle.
        C: Sparse coded sum matrix (size M_theta*M_d x N_theta*M_d).
        A: Forward projection operator (size N_theta*M_d x N).
        c: Binary code vector (size K).
        n_p: Number of partial updates for deblurring step.
        n_t: Number of partial updates for reconstruction step.
        max_iter: Maximum number of ADMM outer iterations.
        alpha: Step size for gradient descent in MBIR step [G].
        
    Returns:
        x: Reconstructed image.
    """
    c_bar = np.sum(c)
    M = y.shape[0]
    N_theta_Md = C.shape[1]
    N = A.shape[1]
    
    # Initialize variables [G]
    z_d = np.zeros(M)
    z_t = np.zeros(N_theta_Md)
    u_d = np.zeros(M)
    u_t = np.zeros(N_theta_Md)
    x = np.zeros(N)
    
    for iteration in range(max_iter):
        # Step 1: Deblurring Sub-problem (F_d)
        # Inverts the coded blur model: y ~ c_bar * lambda_0 * C * exp(-A*x)
        for p in range(n_p):
            transmission = np.exp(-A @ x)
            coded_projection = C @ transmission
            predicted_y = c_bar * lambda_0 * coded_projection
            
            # Proximal update for deblurring variable [G]
            residual = y - predicted_y
            z_d = z_d + residual + u_d
            
        # Step 2: Reconstruction Sub-problem (F_t)
        # Solves MBIR using deblurred data z_d
        for t in range(n_t):
            transmission = np.exp(-A @ x)
            coded_projection = C @ transmission
            predicted_y = c_bar * lambda_0 * coded_projection
            
            # Gradient of data fidelity ||y - predicted_y||^2 w.r.t x
            error = y - predicted_y
            # Jacobian of predicted_y w.r.t x: J = -lambda_0 * C * diag(exp(-Ax)) * A
            # Gradient = -2 * J^T * error = 2 * lambda_0 * A^T * diag(exp(-Ax)) * C^T * error
            CTE = C.T @ error
            diag_exp = np.exp(-A @ x)
            grad_data = 2 * lambda_0 * (A.T @ (diag_exp * CTE))
            
            # Gradient descent update for x [G]
            x = x - alpha * grad_data
            
        # Step 3: Update ADMM Multipliers
        # Enforce consistency between deblurring and reconstruction variables [G]
        # Standard ADMM dual update: u = u + (z_d - z_t)
        # Mapping between measurement space and micro-projection space handled by C [G]
        u_d = u_d + (z_d - C @ z_t)
        u_t = u_t + (z_t - C.T @ z_d)
        
    return x
```

**Parameters:**
*   $K$: The number of micro-projection angles used to discretize the blur integration range $\Delta \theta$ [S1].
*   $\Delta \theta$: The blur-angle, representing the range of projection angles over which the detector integrates photons during a single view acquisition [S1].
*   $c$: The binary code vector $[c_0, c_1, \dots, c_{K-1}]$ used to modulate the photon flux at each micro-projection angle [S1].
*   $n_p$: Number of partial updates for the deblurring step ($\tilde{F}_d$). Typical value: 5 [S1].
*   $n_t$: Number of partial updates for the reconstruction step ($\tilde{F}_t$). Typical value: 5 [S1].

**Edge Cases and Pitfalls:**
*   Linear deconvolution as a preprocessing step fails for sparse view sampling because it cannot fully correct the aliasing introduced by sparse sampling [S1].
*   Fast-rotation fly-scanning causes each view to be acquired over a significant blur angle, leading to blurry reconstructions if conventional reconstruction methods are used [S1].
*   Modulating the photon flux results in a loss of photons compared to the boxcar case ($c=[1, \dots, 1]$), but collects many more photons than the step-and-shoot case ($c=[1, 0, \dots, 0]$) [S1].

## Operating characteristics
*   **Time Complexity:** The method is iterative, using ADMM [S1]. Each iteration involves a deblurring step and an MBIR step [S1]. The deblurring step inverts a non-linear coded blur model, and the MBIR step solves a regularized inverse problem [S1]. The sources specify $n_p=5$ and $n_t=5$ partial updates per ADMM iteration [S1]. Baseline MBIR uses 400 iterations for comparison [S1].
*   **Memory Complexity:** Depends on the storage of the sparse matrices $A$ and $C$ [S1]. $A$ is size $N_\theta M_d \times N$, and $C$ is size $M_\theta M_d \times N_\theta M_d$ [S1].
*   **Measured Performance:** CodEx produces sharp reconstructions from sparse-view data acquired with fast-rotation fly-scans, outperforming MBIR which produces blurry images under the same conditions [S1]. CodEx-Raskar (using a Raskar code) is sharper than CodEx-boxcar (using a boxcar code) [S1].
*   **Strengths:** Handles sparse view sampling without aliasing issues; jointly solves for deblurring and reconstruction; modular framework adaptable to different CT geometries [S1].
*   **Limitations:** Requires a known binary code for acquisition; involves non-convex optimization which may be sensitive to initialization; requires careful choice of code $c$ [S1].
*   **When to use:** When acquiring sparse-view data with fast-rotation fly-scanning where motion blur is significant and conventional methods fail [S1].
*   **When not to use:** When dense view sampling is available and linear deconvolution is sufficient, or when the acquisition system cannot modulate the X-ray flux with a known code [S1].

## Background
CodEx was introduced to address the problem of motion blur in sparse-view fly-scanning CT [S1]. The method combines a novel coded exposure acquisition scheme with a non-convex Bayesian reconstruction algorithm using ADMM [S1]. It was demonstrated on simulated and binned experimental data [S1]. The work builds on previous research in view-sampling and prior modeling for time-resolved CT, but specifically targets the limitations of linear deconvolution and iterative methods like SIRT and ART which require dense view sampling [S1].

## Sources
[S1] CodEx: A Modular Framework for Joint Temporal De-blurring and Tomographic Reconstruction, https://arxiv.org/abs/2111.06069v3, fetched 2026-10-26
