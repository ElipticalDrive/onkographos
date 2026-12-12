# SIRT (Simultaneous Iterative Reconstruction Technique)

Also called: SIRT Reconstruction, Simultaneous Iterative Reconstruction Algorithm

## Overview

SIRT is an iterative algebraic reconstruction technique that solves the discrete linear system $Ax = b$ arising from tomographic projection data by updating the volume estimate simultaneously for all rays in a subset of projections [S2][S9, unofficial]. It improves upon single-ray methods like ART by normalizing the backprojection by the number of rays intersecting each voxel, which reduces streak artifacts and accelerates convergence [S2][S3, unofficial]. It is preferred over direct methods like FDK for limited projection scenarios and over Conjugate Gradient (CG) for sparse-view settings due to better convergence properties in matrix-free implementations [S2][S9, unofficial].

## How it works

**Inputs and Outputs:**
*   **Inputs:**
    *   $y \in \mathbb{R}^m$: The projection data (sinogram/radiographs) vector [S2].
    *   $A \in \mathbb{R}^{m \times n}$: The forward projection operator (system matrix) mapping volume to projections [S2].
    *   $A^T \in \mathbb{R}^{n \times m}$: The backward projection operator (transpose of $A$) mapping projections to volume [S2].
    *   $n$: Number of voxels in the volume.
    *   $m$: Number of projection rays/pixels.
    *   $N_{iters}$: Number of iterations [S4, unofficial].
    *   $\omega$: Relaxation parameter (step size) [S1, S8, unofficial].
*   **Outputs:**
    *   $x \in \mathbb{R}^n$: The reconstructed volume vector [S2].

**Data Structures:**
*   **Volume ($x$):** A dense vector or tensor of shape $(n)$ or $(D, H, W)$ representing voxel values [S2][S4, unofficial].
*   **Sinogram ($y$):** A dense vector or tensor of shape $(m)$ or $(N_\theta, N_\rho)$ representing projection measurements [S2][S9, unofficial].
*   **Preconditioners ($R, C$):**
    *   $R \in \mathbb{R}^m$: Row scaling vector. $R_i = 1 / \sum_{j=1}^n A_{ij}$ if $\sum_{j=1}^n A_{ij} > 0$, else $0$ [S2][S5, unofficial]. This normalizes each ray residual by its total intersected length [S5, unofficial].
    *   $C \in \mathbb{R}^n$: Column scaling vector. $C_j = 1 / \sum_{i=1}^m A_{ij}$ if $\sum_{i=1}^m A_{ij} > 0$, else $0$ [S2][S5, unofficial]. This normalizes the backprojected update by accumulated voxel sensitivity [S5, unofficial].

**Numbered Steps:**

1.  **Initialize:** Set the initial volume estimate $x^{(0)}$. Typically, this is a vector of zeros or a constant value [S2][S4, S5, unofficial]. For dynamic reconstructions, it may be initialized with the solution from the previous time step $t-1$ [S2].
2.  **Compute Preconditioners (Optional but Recommended):**
    *   Compute the row sum vector: $s_{row} = A \mathbf{1}_n$, where $\mathbf{1}_n$ is a vector of ones of size $n$ [S4, unofficial].
    *   Compute the column sum vector: $s_{col} = A^T \mathbf{1}_m$, where $\mathbf{1}_m$ is a vector of ones of size $m$ [S4, unofficial].
    *   Calculate $R$: $R_i = 1 / s_{row,i}$ for all $i$, clamping to a maximum of $1/\epsilon$ to prevent division by zero, where $\epsilon$ is a small constant (e.g., machine epsilon) [S4, unofficial].
    *   Calculate $C$: $C_j = 1 / s_{col,j}$ for all $j$, clamping to a maximum of $1/\epsilon$ [S4, unofficial].
    *   *Note:* If $A$ is not explicitly available as a matrix, these sums are computed via forward and backward projections of a ones vector [S4, S5, unofficial].
3.  **Iterate:** For $k = 0$ to $N_{iters} - 1$:
    a.  **Forward Projection:** Compute the estimated projections: $y_{est} = A x^{(k)}$ [S8, unofficial].
    b.  **Residual:** Compute the difference between measured and estimated projections: $r = y - y_{est}$ [S2][S8, unofficial].
    c.  **Scale Residual:** Apply row preconditioner: $r_{scaled} = R \odot r$ (element-wise multiplication) [S4, unofficial].
    d.  **Backprojection:** Compute the correction term: $c = A^T r_{scaled}$ [S4, unofficial].
    e.  **Scale Correction:** Apply column preconditioner: $c_{scaled} = C \odot c$ (element-wise multiplication) [S4, unofficial].
    f.  **Update:** Update the volume estimate: $x^{(k+1)} = x^{(k)} + \omega \cdot c_{scaled}$ [S2][S4, unofficial].
    g.  **Constraint (Optional):** If non-negativity is enforced, apply $x^{(k+1)} = \max(0, x^{(k+1)})$ [S5, unofficial]. If bounds are specified, clip $x^{(k+1)}$ to $[bounds_{min}, bounds_{max}]$ [S7, unofficial].

**Formulas:**

The standard SIRT update rule with preconditioning is [S2][S4, unofficial]:

$$ x_{k+1} = x_k + \omega C A^T R (b - A x_k) $$

Where:
*   $x_k$ is the image obtained at the $k$-th iteration [S2].
*   $b$ (or $y$) is the projection data [S2].
*   $A$ is the forward projection operator [S2].
*   $A^T$ is the backward projection operator [S2].
*   $R$ is a diagonal matrix (or vector) containing the inverse row sums of $A$, i.e., $r_{ii} = 1 / \sum_j a_{ij}$ [S2].
*   $C$ is a diagonal matrix (or vector) containing the inverse column sums of $A$, i.e., $c_{jj} = 1 / \sum_i a_{ij}$ [S2].
*   $\omega$ is the relaxation parameter [S1, S8, unofficial].

A more general form including weighting matrices $M$ and $T$ is [S1, unofficial]:

$$ x^{(k+1)} = x^{(k)} + \omega T F^T M (y - F x^{(k)}) $$

Where $M$ controls residuals along the line-of-sight and $T$ controls back-projection residuals [S1, unofficial]. For standard SIRT, $M$ and $T$ are often identity or related to the row/column sums [S1, unofficial].

An alternative formulation using incremental relaxation $\lambda^{(n)}$ is [S3, unofficial]:

$$ f_j^{(n+1)} = f_j^{(n)} + \lambda^{(n)} \frac{\sum_i R_{ij} P_i - \sum_i R_{ij} \sum_{j=1}^{N_e} R_{ij} f_j^{(n)}}{\sum_i R_{ij}} $$

Where $\lambda^{(n)} = v_1 + \frac{v_2}{n}$ with optimal adjustment parameters $v_1=1.5$ and $v_2=2$ [S3, unofficial].

**Parameters:**
*   **$\omega$ (Relaxation Parameter):** Controls the step size. Typical values range from $10^{-2}$ to $1$ [S1, S8, unofficial]. In some implementations, it is fixed at $1$ [S2], while others use a decaying schedule or fixed small values like $10^{-2}$ [S8, unofficial].
*   **$N_{iters}$ (Iterations):** Number of iterations. Typical values are 20 to 1000, depending on convergence needs and noise levels [S1, S4, S5, S8, unofficial]. SIRT often requires more iterations than ART [S3, unofficial].
*   **Bounds:** Optional lower and upper bounds for voxel values to enforce physical constraints (e.g., non-negativity) [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** When computing preconditioners $R$ and $C$, if a row or column sum is zero (e.g., a ray does not intersect any voxel, or a voxel is never intersected), division by zero occurs. Clamp the denominator to a small $\epsilon$ or set the corresponding $R_i$ or $C_j$ to 0 [S4, S5, unofficial].
*   **Semi-convergence:** Iterative approaches like SIRT often exhibit semi-convergence, where the error decreases initially but then increases due to noise amplification if too many iterations are performed [S1, unofficial]. Stop at the optimal iteration [S1, unofficial].
*   **Initialization:** Poor initialization can slow convergence. Initializing with zeros is standard, but using a prior reconstruction (e.g., FDK) or previous time step solution can improve results [S2].
*   **Multi-dataset Alignment:** If using multi-dataset SIRT, ensure input lists for projections and geometries are aligned in order and length [S7, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sirt(projections, forward_project, backward_project, vol_shape, num_iters, step_size=1.0, enforce_nonnegativity=False):
    """
    Perform Simultaneous Iterative Reconstruction Technique (SIRT).
    
    Args:
        projections (tensor): The measured projection data (sinogram).
        forward_project (function): Function to compute forward projection of a volume.
        backward_project (function): Function to compute backward projection of a residual.
        vol_shape (tuple): Shape of the output volume (e.g., (D, H, W)).
        num_iters (int): Number of iterations.
        step_size (float): Relaxation parameter omega.
        enforce_nonnegativity (bool): If True, clamp volume to >= 0 after each update.
        
    Returns:
        tensor: Reconstructed volume.
    """
    # Initialize volume to zeros
    volume = torch.zeros(vol_shape, device=projections.device)
    
    # Compute preconditioners R and C
    # R: inverse row sums of A (1 / sum of each ray's intersected voxel lengths)
    # C: inverse column sums of A (1 / sum of rays intersecting each voxel)
    
    # Create a ones vector of the same shape as the volume
    ones_vol = torch.ones(vol_shape, device=projections.device)
    
    # Forward project ones to get row sums (sum of weights for each ray)
    row_sums = forward_project(ones_vol)
    
    # Backward project ones to get column sums (sum of weights for each voxel)
    col_sums = backward_project(projections.zeros_like()) # Placeholder: need a ones vector for projections
    # Correct way:
    ones_proj = torch.ones(projections.shape, device=projections.device)
    col_sums = backward_project(ones_proj)
    
    # Compute R and C, handling division by zero
    epsilon = 1e-8
    R = 1.0 / torch.clamp(row_sums, min=epsilon)
    C = 1.0 / torch.clamp(col_sums, min=epsilon)
    
    # Iterative update
    for k in range(num_iters):
        # Forward projection
        sim_proj = forward_project(volume)
        
        # Compute residual
        residual = projections - sim_proj
        
        # Scale residual by R
        scaled_residual = R * residual
        
        # Backproject scaled residual
        correction = backward_project(scaled_residual)
        
        # Scale correction by C
        scaled_correction = C * correction
        
        # Update volume
        volume = volume + step_size * scaled_correction
        
        # Enforce non-negativity if required
        if enforce_nonnegativity:
            volume = torch.clamp(volume, min=0.0)
            
    return volume
```

## Subtopics

### [SART (Simultaneous Algebraic Reconstruction Technique)](3277-sart-simultaneous-algebraic-reconstruction-technique.md)
SART is an iterative algebraic reconstruction technique that solves the discrete linear system $Af = b$ arising from tomographic projection data by updating the volume estimate simultaneously for all rays in a subset of projections. It improves upon single-ray methods by normalizing the backprojection by the number of rays intersecting each voxel, which reduces streak artifacts and accelerates convergence. It is preferred over direct methods like FDK for limited projection scenarios and over Conjugate Gradient (CG) for sparse-view settings due to better convergence properties in matrix-free implementations.

### [SIRT with subsets and constraints](18246-sirt-with-subsets-and-constraints.md)
This method enhances the Simultaneous Iterative Reconstruction Technique (SIRT) by partitioning projection data into subsets to manage memory usage and applying hard bounds to voxel values to enforce physical constraints. It solves the problem of reconstructing volumes from large datasets that exceed available RAM while preventing non-physical values (e.g., negative attenuation). It differs from standard SIRT by processing data in chunks rather than all at once, and from SART by retaining SIRT's simultaneous update nature within each subset iteration rather than updating voxel-by-voxel per ray.

### Iterative Reconstruction (SIRT via Adjoint)
A classical Simultaneous Iterative Reconstruction Technique (SIRT) implementation using a custom backprojector, without autodiff [S8, unofficial]. It initializes the volume to zeros and iteratively computes the forward projection, residual error, backprojection of the residual, and volume update using a step size [S8, unofficial]. The step size is typically set to $10^{-2}$ [S8, unofficial].

## Operating characteristics

**Time and Memory Complexity:**
*   **Time Complexity:** One iteration of SIRT involves one forward projection and one backward projection. The cost is proportional to the number of voxels $n$ and the number of rays $m$. SIRT is computationally expensive; one iteration of SIRT corresponds to approximately $N$ iterations of ART, where $N$ is the number of projections [S3, unofficial].
*   **Memory Complexity:** Requires storing the volume $x$ ($O(n)$), the sinogram $y$ ($O(m)$), and optionally the preconditioners $R$ and $C$ ($O(m) + O(n)$). If the system matrix $A$ is stored explicitly, memory is $O(mn)$, which is prohibitive for large problems. Matrix-free implementations (using forward/backward projection functions) are preferred [S2][S4, unofficial].

**Measured Performance:**
*   Performance depends heavily on the hardware (CPU/GPU) and the efficiency of the forward/backward projection operators [S4, S6, unofficial].
*   Typical iteration counts range from 20 to 1000 [S1, S4, S5, S8, unofficial].
*   SIRT is robust to noise but may require more iterations than ART to converge [S3, unofficial].

**Scaling:**
*   SIRT scales well with the number of voxels and rays if matrix-free operations are used.
*   Subsets can be used to improve scalability for large datasets [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Robust to noise, handles ill-posed problems well, allows incorporation of prior knowledge (e.g., non-negativity) [S2], reduces streak artifacts compared to ART [S2].
*   **Limitations:** Computationally expensive, slow convergence compared to some direct methods for well-posed problems, sensitive to the choice of relaxation parameter and number of iterations [S1, S3, unofficial].

**When to Use:**
*   Use SIRT when dealing with noisy data, limited projection angles, or when prior knowledge (like non-negativity) needs to be enforced [S2][S5, unofficial].
*   Use when direct methods (like FDK) produce poor results due to artifacts [S2].

**When Not to Use:**
*   Avoid if computational speed is critical and data is well-posed with sufficient projections [S3, unofficial].
*   Avoid if the problem is highly ill-posed and SIRT fails to converge within a reasonable number of iterations [S1, unofficial].

## Background

SIRT was developed as an improvement over the Algebraic Reconstruction Technique (ART) to reduce sensitivity to errors in individual projections by updating all voxels simultaneously using all measurements [S3, unofficial]. It is based on the least-squares solution to the projection ray equation [S3, unofficial]. The method was popularized by Herman and Lent in 1976 [S3, unofficial]. It is widely used in tomographic applications, including medical imaging, materials science, and electron tomography [S1, unofficial][S2][S6, unofficial].

## Sources

[S1] Tomographic Reconstruction of Infrared Radiance from Axisymmetric Sprays in a Hot Environment Using Multi-Parameter Regularization, https://doi.org/10.21203/rs.3.rs-10907544/v1, fetched 2026-10-26 (unofficial)
[S2] Improved dynamic imaging of multiphase flow by constrained tomographic reconstruction., https://doi.org/10.1038/s41598-021-91776-1, fetched 2026-10-26
[S3] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S4] cicwi/tomosipo, https://github.com/cicwi/tomosipo, fetched 2026-10-26 (unofficial)
[S5] diffct: Differentiable CT Operators from Circular Orbits to Arbitrary Trajectories, https://doi.org/10.20944/preprints202605.1446.v2, fetched 2026-10-26 (unofficial)
[S6] Missing Wedge Inpainting and Joint Alignment in Electron Tomography through Implicit Neural Representations, https://arxiv.org/abs/2512.08113, fetched 2026-10-27 (unofficial)
[S7] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
[S8] ayush-chauhan-1202/physics-aware-ct-reconstruction, https://github.com/ayush-chauhan-1202/physics-aware-ct-reconstruction, fetched 2026-10-27 (unofficial)
[S9] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
