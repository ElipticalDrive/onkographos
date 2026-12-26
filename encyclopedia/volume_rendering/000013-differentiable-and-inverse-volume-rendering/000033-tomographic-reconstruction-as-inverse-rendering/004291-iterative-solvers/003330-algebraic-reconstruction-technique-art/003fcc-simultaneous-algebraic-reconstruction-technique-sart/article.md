# Simultaneous Algebraic Reconstruction Technique (SART)
Also called: SART (Simultaneous ART), Simultaneous ART

## Overview
SART is an iterative algebraic reconstruction technique for tomography that solves the linear system $Ax = p$ by aggregating updates from a full projection image (or subset of rays) and applying them simultaneously to the volume estimate [S4, S6, unofficial]. It serves as a semi-global compromise between the line-by-line update of ART and the global update of SIRT, offering faster convergence and better noise resilience than ART [S4, S5, unofficial]. Unlike ART, which processes one projection line per iteration, SART combines all projection lines from a single projection image, providing more stability against noise and faster computations [S4, unofficial].

## How it works
**Inputs and Outputs:**
- Input: System matrix $A \in \mathbb{R}^{m \times n}$, where $m$ is the number of rays (projections) and $n$ is the number of voxels; measured projection vector $p \in \mathbb{R}^m$ (sinogram); relaxation parameter $\alpha$ (typically $0 < \alpha < 2$, often $\alpha=1$) [S4, unofficial].
- Output: Reconstructed volume vector $x \in \mathbb{R}^n$ [S4, unofficial].

**Data Structures:**
- The system matrix $A$ is sparse and too large to store explicitly in memory for typical volumes (e.g., a $512^3$ volume with 360 1.5-megapixel projections requires ~280 GB for single-precision) [S4, unofficial]. The algorithm is "matrix-free," computing $a_{ij}$ on the fly via forward/backward projection kernels [S4, S6, unofficial].
- $a_{ij}$ defines the contribution of voxel $j$ to ray $i$ [S4, unofficial].
- $p_i$ is the measured projection value for ray $i$ [S4, unofficial].
- $x_j^{(t)}$ is the voxel value at iteration $t$ [S4, unofficial].

**Numbered Steps:**
1. Initialize the volume estimate: $x^{(0)} = 0$ [S4, unofficial].
2. Loop over iterations $t = 1$ to $T$ [S4, unofficial].
3. Loop over each projection image $S$ in the set of all projection images $\mathcal{S}_{all}$ [S4, unofficial].
4. **Forward Projection:** For each ray $i$ in the current subset $S$, compute the estimated projection:
   $$ \hat{p}_i^{(t)} = \sum_k a_{ik} x_k^{(t)} $$
   where the sum is over all voxels $k$ contributing to ray $i$ [S4, unofficial].
5. **Correction:** For each ray $i$ in the current subset $S$, compute the normalized correction factor:
   $$ c_i^{(t)} = \frac{p_i - \hat{p}_i^{(t)}}{\sum_k a_{ik}} $$
   The denominator is the sum of intersection weights of ray $i$ across all voxels (the L1-norm of the row $i$ of $A$) [S4, unofficial].
6. **Backprojection:** Update all voxels $j = 1 \dots n$ using the aggregated corrections from the current subset $S$:
   $$ x_j^{(t+1)} = x_j^{(t)} + \alpha \frac{\sum_{i \in \mathcal{S}} c_i^{(t)} a_{ij}}{\sum_{i \in \mathcal{S}} a_{ij}} $$
   The denominator is $\sum_{i \in \mathcal{S}} a_{ij}$, the sum of intersection weights of rays in subset $S$ passing through voxel $j$ [S4, unofficial].
7. End loop over iterations and return the reconstructed volume $x$ [S4, unofficial].

**Formulas:**
- Update equation: $x_j^{(t+1)} = x_j^{(t)} + \alpha \frac{\sum_{i \in \mathcal{S}} c_i^{(t)} a_{ij}}{\sum_{i \in \mathcal{S}} a_{ij}}$ [S4, unofficial].
- Normalized correction factor: $c_i^{(t)} = \frac{p_i - \hat{p}_i^{(t)}}{\sum_k a_{ik}}$ [S4, unofficial].
- Estimated projection: $\hat{p}_i^{(t)} = \sum_k a_{ik} x_k^{(t)}$ [S4, unofficial].

**Parameters:**
- $\alpha$: Relaxation parameter. Constraint: $0 < \alpha < 2$ [S4, unofficial]. Some sources define a generic $\lambda \le 1$ for similar algebraic methods [S3, unofficial].
- $T$: Iteration count. A good reconstruction is normally obtained in a single iteration [S6, unofficial].

**Edge Cases and Pitfalls:**
- **Memory:** The system matrix $A$ is too large to store explicitly. The implementation must be matrix-free [S4, unofficial].
- **Under-determined Systems:** For $m < n$, ART converges to a minimum norm solution. SART has no formal convergence proof for the general case, but is assumed to solve the same minimum norm problem as ART [S4, unofficial].
- **Model Inaccuracies:** Inaccuracies of the discrete forward projectors (deficiencies of the projection model defining $A$) translate directly to artifacts. These deficiencies do not lie in the null space of $A$ and cannot be compensated by typical regularization approaches without loss of resolution [S1, unofficial].
- **Noise vs. Sharpness:** Running extra iterations improves reconstruction of sharp, high-frequency features and reduces mean squared error at the expense of increased high-frequency noise [S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sart(p, ray_data, voxel_data, image_ray_indices, num_iterations=1, alpha=1.0):
    """
    Simultaneous Algebraic Reconstruction Technique.
    Args:
        p: Array of measured projection values (sinogram) of length m.
        ray_data: List of lists. ray_data[i] contains tuples (voxel_index, weight) for all voxels intersected by ray i.
        voxel_data: List of lists. voxel_data[j] contains tuples (ray_index, weight) for all rays intersecting voxel j.
        image_ray_indices: List of lists. Each inner list contains ray indices belonging to one projection image (subset S).
        num_iterations: Number of iterations T.
        alpha: Relaxation parameter.
    Returns:
        x: Reconstructed volume vector of length n.
    """
    n = len(voxel_data)
    x = [0.0] * n  # Initialize volume to zero [S4, unofficial]

    for t in range(1, num_iterations + 1):
        x_prev = x[:]  # Snapshot of volume at iteration t [S4, unofficial]

        for rays_in_image in image_ray_indices:
            # 1. Forward Projection: Compute estimated projection for each ray i in the subset
            p_hat = [sum(weight * x_prev[v] for v, weight in ray_data[i]) for i in rays_in_image]

            # 2. Correction: Compute normalized correction factor for each ray i
            c = [(p[i] - p_hat[idx]) / sum(weight for _, weight in ray_data[i]) for idx, i in enumerate(rays_in_image)]
            c_map = {i: c[idx] for idx, i in enumerate(rays_in_image)}

            # 3. Backprojection: Update all voxels j using aggregated corrections from the subset
            # Precompute column sums for voxels hit by rays in this image
            col_sums = [0.0] * n
            for j in range(n):
                col_sums[j] = sum(weight for i, weight in voxel_data[j] if i in rays_in_image)

            # Apply update simultaneously using x_prev
            for j in range(n):
                if col_sums[j] > 0:
                    weighted_backproj = sum(c_map[i] * weight for i, weight in voxel_data[j] if i in rays_in_image)
                    x[j] = x_prev[j] + alpha * (weighted_backproj / col_sums[j])

    return x
```

## Subtopics

### [SART Proximal Operator](10122-sart-proximal-operator.md)
Incorporates prior information and regularization into the SART framework by maintaining an auxiliary variable $y$ to handle the proximal term, allowing the solution of augmented systems with an initial volume estimate $u$.

## Operating characteristics
- **Time Complexity:** Each iteration involves one forward projection and one backprojection per projection image [S4, unofficial]. The cost is proportional to the number of rays and voxels intersected [S4, S6, unofficial].
- **Memory Complexity:** Matrix-free implementation requires storing only the volume $x$, the projections $p$, and temporary arrays for corrections [S4, unofficial]. No explicit storage of $A$ is needed [S4, unofficial].
- **Performance:** A good reconstruction is normally obtained in a single iteration [S6, unofficial]. On the Shepp-Logan phantom, SART achieved an RMS reconstruction error of 0.0329 in 1 iteration and 0.0214 in 2 iterations [S6, unofficial].
- **Strengths:** Faster convergence and better noise resilience than ART [S4, unofficial]. Amenable to parallelization using graphics hardware [S4, unofficial]. Intuitive geometric interpretation [S4, unofficial].
- **Limitations:** No formal convergence proof for the general case (assumed to solve minimum norm problem like ART) [S4, unofficial]. Sensitive to forward projector inaccuracies [S1, unofficial]. Extra iterations increase high-frequency noise [S6, unofficial].
- **When to use:** When faster convergence than ART is needed and noise resilience is important [S4, unofficial]. Suitable for matrix-free implementations on GPUs [S4, unofficial].
- **When not to use:** When strict convergence guarantees are required for under-determined systems (use ART or other methods with proofs) [S4, unofficial]. When the forward model has significant deficiencies that cannot be regularized [S1, unofficial].

## Background
SART is based on ART, an iterative method dating back to Kaczmarz in 1937 [S4, unofficial]. It was proposed by Andersen and Kak in 1984 [S3, unofficial]. It is widely used in tomography applications [S2, unofficial]. It is implemented in the Reconstruction ToolKit (RTK) and the ASTRA toolbox (though ASTRA lacks 3D SART support according to some texts) [S4, unofficial].

## Sources
[S1] High performance volume ray casting: A branchless generalized Joseph projector, https://arxiv.org/abs/1609.00958v2, fetched 2026-10-24 (unofficial)
[S2] Tomographic Reconstruction of Infrared Radiance from Axisymmetric Sprays in a Hot Environment Using Multi-Parameter Regularization, https://doi.org/10.21203/rs.3.rs-10907544/v1, fetched 2026-10-26 (unofficial)
[S3] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S4] Industrial Computed Tomography using Proximal Algorithm, https://doi.org/10.25781/kaust-th10i, fetched 2026-10-27 (unofficial)
[S5] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
[S6] plot_radon_transform.rst.txt, https://scikit-image.org/docs/stable/_sources/auto_examples/transform/plot_radon_transform.rst.txt, fetched 2026-10-30 (unofficial)
