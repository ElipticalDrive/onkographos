# Algebraic Reconstruction Technique (ART)

Also called: Kaczmarz method, Méthodes de reconstruction algébrique, Row-action method

## Overview
Algebraic Reconstruction Technique (ART) is an iterative algebraic method for tomographic reconstruction that solves the linear system $P = Rf$ by sequentially projecting the current volume estimate onto hyperplanes defined by individual projection equations [S4, S5, unofficial]. It minimizes the quadratic norm of the difference between acquired projections and the projected reconstructed volume, avoiding explicit storage of the large projection matrix [S2]. Unlike [Simultaneous Algebraic Reconstruction Technique (SART)](10119-simultaneous-algebraic-reconstruction-technique-sart.md), which aggregates updates from a full projection image, ART processes one projection line at a time, making it a "row-action" method that is economical in computation time per iteration [S4, unofficial]. It is particularly useful in cases of data underdetermination where the number of measurements is limited [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Measured projection data $P$ (vector of dexel values), projection operator $R$ (implicit or explicit matrix where $R_{ij}$ is the contribution of voxel $j$ to projection ray $i$), relaxation parameter $\lambda$, convergence threshold $\epsilon$, and maximum iterations $N_{max}$ [S4, unofficial][S2].
- **Output:** Reconstructed volume vector $f$ [S4, unofficial].

**Data Structures:**
- $f$: Vector of voxel values, size $N_v$ (number of voxels). Initialized to zero or a prior estimate [S2][S4, unofficial].
- $P$: Vector of measured projections, size $N_p$ (number of rays/dexels) [S4, unofficial].
- $R$: Projection matrix, size $N_p \times N_v$. In practice, $R$ is not stored explicitly; instead, forward projection (computing $Rf$) and back-projection (computing $R^T \rho$) are computed on the fly using ray-tracing algorithms [S2][S4, unofficial].

**Numbered Steps:**
1. **Initialization:** Set iteration counter $n=0$. Initialize the volume estimate $f^{(0)}$ (e.g., $f^{(0)} = 0$) [S2][S4, unofficial].
2. **Permutation (Optional but Recommended):** Choose a permutation $\pi$ of the projection indices $\{1, \dots, N_p\}$ to order rays non-consecutively (e.g., by angle) to accelerate convergence [S2].
3. **Iteration Loop:** While the residual norm $\|\rho\| > \epsilon$ and $n < N_{max}$:
    a. **Ray Selection:** Select a single projection ray $i$. If using permutation, iterate $k$ from $1$ to $N_p$ and select ray index $idx = \pi(k)$ [S2]. If using cyclic order, select ray $i = (n \pmod{N_p}) + 1$ [S1, unofficial].
    b. **Forward Projection:** Compute the projected value of the current estimate $f^{(n)}$ along ray $i$. Let this be $\hat{p}_i = \sum_{j \in \text{voxels intersected by ray } i} R_{ij} f_j^{(n)}$ [S4, S1, unofficial].
    c. **Residual Calculation:** Compute the error (residual) for this ray: $\rho_i = P_i - \hat{p}_i$ [S2][S4, unofficial].
    d. **Update:** Update the voxel values intersected by ray $i$ using the ART update rule [S1, S4, unofficial]:
       $$ f_j^{(n+1)} = f_j^{(n)} + \lambda \frac{\rho_i}{\sum_{k \in \text{voxels intersected by ray } i} R_{ik}^2} R_{ij} $$
       for all voxels $j$ intersected by ray $i$. Here, $\lambda$ is the relaxation parameter [S4, unofficial].
    e. **Constraints (Optional):** Apply constraints such as positivity ($f_j = \max(f_j, 0)$) or smoothing to stabilize the solution [S2][S4, unofficial].
    f. **Increment:** Increment iteration counter $n \leftarrow n + 1$ [S2].
4. **Termination:** Return $f^{(n)}$ as the reconstructed volume [S2].

**Formulas:**
The core update rule for voxel $j$ when processing ray $i$ is [S1, S4, unofficial]:
$$ f_j^{(new)} = f_j^{(old)} + \lambda \frac{P_i - \sum_{k} R_{ik} f_k^{(old)}}{\sum_{k} R_{ik}^2} R_{ij} $$
where:
- $f_j^{(old)}$ is the current value of voxel $j$ [S4, unofficial].
- $P_i$ is the measured projection value for ray $i$ [S4, unofficial].
- $R_{ik}$ is the element of the projection matrix representing the contribution of voxel $k$ to ray $i$ [S4, unofficial].
- The denominator $\sum_{k} R_{ik}^2$ is the squared norm of the row of $R$ corresponding to ray $i$ (often denoted $\|r_i\|^2$) [S1, unofficial].
- $\lambda$ is the relaxation parameter, typically $0 < \lambda < 2$ [S4, unofficial]. When $\lambda = 1$, the method performs orthogonal projections onto the hyperplanes [S4, unofficial].

**Parameters:**
- **Relaxation parameter $\lambda$:** Controls the step size. Typical range $]0, 2[$. $\lambda=1$ is standard for orthogonal projection [S1, S4, unofficial]. Values $>1$ can accelerate convergence but risk instability [S1, unofficial].
- **Convergence threshold $\epsilon$:** Stops iterations when the residual norm falls below this value. Depends on noise levels [S2].
- **Number of iterations $N_{ART}$:** Generally, a few iterations are required for convergence, but more may be needed for high accuracy or noisy data [S2].

**Edge Cases and Pitfalls:**
- **Noise Instability:** ART converges to a least-squares solution and may not converge or may diverge in the presence of noise. Iterations should be stopped early (early stopping) to avoid solution deterioration [S1, S4, unofficial].
- **Ill-posedness:** The problem is ill-posed (Hadamard), meaning the solution does not depend continuously on the data, especially with noise [S4, unofficial]. Regularization (positivity, smoothing) is often necessary [S4, unofficial].
- **Ordering:** Convergence is faster when angles are not sampled consecutively but with large differences between successive angles. Using a permutation $\pi$ helps [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ART(P, num_voxels, num_rays, lambda_param=1.0, epsilon=1e-6, max_iter=100):
    # Initialize volume estimate to zero [S2][S4, unofficial]
    f = [0.0] * num_voxels
    # Optional permutation for angle ordering [S2]
    ray_order = list(range(num_rays)) # Cyclic order fallback [S1, unofficial]

    for n in range(max_iter):
        residual_norm_sq = 0.0
        for i in ray_order:
            # Forward projection: compute sum(R_ij * f_j) for voxels intersected by ray i [G]
            # Standard ray-tracing computes p_hat, row_weights, and voxel_indices for ray i
            p_hat = 0.0
            row_weights = []
            voxel_indices = []
            # (Implementation detail: iterate over voxels intersected by ray i, accumulate R_ij * f[j])
            
            # Residual calculation [S2][S4, unofficial]
            rho = P[i] - p_hat
            residual_norm_sq += rho ** 2
            
            # Compute row norm squared: sum(R_ij^2) [S1, unofficial]
            row_norm_sq = sum(w * w for w in row_weights)
            if row_norm_sq == 0:
                continue
                
            # Update intersected voxels [S1, S4, unofficial]
            update_factor = lambda_param * (rho / row_norm_sq)
            for idx, j in enumerate(voxel_indices):
                f[j] += update_factor * row_weights[idx]
                
        # Check convergence [S2]
        if residual_norm_sq < epsilon ** 2:
            break
            
        # Apply positivity constraint [S2][S4, unofficial]
        f = [max(val, 0.0) for val in f]
        
    return f
```

## Subtopics

### [Motion-Compensated Algebraic Reconstruction Technique](7422-motion-compensated-algebraic-reconstruction-technique.md)
Motion-Compensated Algebraic Reconstruction Technique (DynART) is an iterative algebraic reconstruction method designed to reconstruct deforming volumes from tomographic projection data acquired over time. It solves the problem of motion artifacts in dynamic tomography by jointly estimating the static reference volume and the time-dependent displacement field that describes the deformation. Unlike standard [Algebraic Reconstruction Technique (ART)](6944-algebraic-reconstruction-technique-art.md), which assumes a static object, DynART warps the current volume estimate according to a displacement field before projection and unwarps the correction term before updating the reference volume. This distinguishes it from siblings like [Simultaneous Algebraic Reconstruction Technique (SART)](10119-simultaneous-algebraic-reconstruction-technique-sart.md), which improves convergence speed but does not inherently handle motion, and [Direct Linear Inversion (ART)](8506-direct-linear-inversion-art.md), which solves the linear system directly without iterative correction [G].

### [Direct Linear Inversion (ART)](8506-direct-linear-inversion-art.md)
Direct Linear Inversion treats the discrete Radon transform as a linear matrix multiplication, solving for the original image by computing the pseudo-inverse of the projection matrix. Unlike iterative solvers such as [Simultaneous Algebraic Reconstruction Technique (SART)](10119-simultaneous-algebraic-reconstruction-technique-sart.md) which minimize residuals over multiple steps, this method computes the solution in a single matrix operation. It is distinguished by its computational simplicity for small images but suffers from high memory and time complexity, making it unsuitable for large-scale tomography.

### [Simultaneous Algebraic Reconstruction Technique (SART)](10119-simultaneous-algebraic-reconstruction-technique-sart.md)
SART is an iterative algebraic reconstruction technique for tomography that solves the linear system $Ax = p$ by aggregating updates from a full projection image (or subset of rays) and applying them simultaneously to the volume estimate. It serves as a semi-global compromise between the line-by-line update of ART and the global update of SIRT, offering faster convergence and better noise resilience than ART. Unlike ART, which processes one projection line per iteration, SART combines all projection lines from a single projection image, providing more stability against noise and faster computations.

## Operating characteristics
- **Time Complexity:** Each iteration involves one forward projection and one back-projection-like update for each ray. The cost per iteration is proportional to the number of rays $N_p$ times the average number of voxels per ray [S4, unofficial].
- **Memory Complexity:** ART is memory-efficient because it does not store the full projection matrix $R$ (size $N_p \times N_v$). It only stores the volume $f$ ($N_v$) and projections $P$ ($N_p$). The projection matrix is computed on-the-fly [S2][S4, unofficial].
- **Measured Performance:** ART converges rapidly for well-conditioned problems but can be slow for large-scale tomography compared to simultaneous methods like SIRT or SART [S4, unofficial]. It is popular for its ease of implementation and fast convergence [S4, unofficial].
- **Strengths:** Handles underdetermined systems, flexible (can incorporate constraints/regularization easily) [S1, unofficial][S2].
- **Limitations:** Sensitive to noise (requires early stopping or regularization), convergence can be slow for large datasets, order of ray processing affects convergence speed [S1, unofficial][S2][S4, unofficial].
- **When to use:** Limited data (few projections), or when incorporating complex constraints/regularization [S1, unofficial][S2].
- **When not to use:** Large-scale, noisy data where simultaneous methods (SIRT/SART) or direct methods (if small) are preferred for speed or stability [S4, unofficial].

## Background
ART was introduced by Gordon et al. in 1970 for 3D reconstruction from projections in electron microscopy and radiology [S4, S5, unofficial]. It is mathematically equivalent to the Kaczmarz method, developed by Stefan Kaczmarz in 1937 for solving linear systems [S4, unofficial]. Gabor Herman further developed and popularized the method in the 1970s, particularly in the context of tomography [S1, unofficial]. It is a foundational iterative reconstruction technique, forming the basis for more advanced methods like MART (Multiplicative ART) and SART [S1, S4, unofficial].

## Sources
[S1] Reconstruction Tomographique Mojette, https://theses.hal.science/tel-00426920v1, fetched 2026-10-26 (unofficial)
[S2] Dynamic Tomographic Reconstruction of Deforming Volumes, https://doi.org/10.3390/ma11081395, fetched 2026-10-26
[S3] Flexible algebraic technique for multiview reconstruction: incremental learning in reflective tomography, https://doi.org/10.1117/1.OE.58.10.103102, fetched 2026-10-26
[S4] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S5] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
