# Ray-Ray Intersection

Also called: Least-squares ray intersection, Line-Line Intersection (3D), Ray vs. Ray Intersection

## Overview

Ray-Ray Intersection computes the point in 3D space that minimizes the squared distance to two given rays, handling cases where the rays do not intersect exactly due to noise, parallax, or calibration errors [S1, S3, unofficial]. Unlike analytic geometric intersection which requires exact coplanarity or returns null for skew lines, this method provides a robust least-squares solution [S3, unofficial]. It is primarily used in multi-view geometry and neural rendering pipelines to establish correspondences between rays cast from different camera viewpoints [S1, unofficial][S4].

## How it works

### Inputs and Outputs

**Inputs:**
*   Two rays, each defined by an origin point and a direction vector [S1, S3, unofficial].
    *   Ray 1: Origin $O_1$, Direction $D_1$ [S1, S3, unofficial].
    *   Ray 2: Origin $O_2$, Direction $D_2$ [S1, S3, unofficial].
*   In batched implementations:
    *   `origins`: Tensor of shape `(2, *batch_shape, 3)` containing $O_1$ and $O_2$ [S1, S3, unofficial].
    *   `directions`: Tensor of shape `(2, *batch_shape, 3)` containing $D_1$ and $D_2$ [S1, S3, unofficial].
    *   `eps`: Float threshold for parallel detection (default $10^{-5}$) [S1, S3, unofficial].
    *   `inf_val`: Float value for parallel ray results (default $10^{10}$) [S1, S3, unofficial].

**Outputs:**
*   `result`: Tensor of shape `(*batch_shape, 3)` containing the intersection point $P$ [S1, S3, unofficial].
*   If rays are parallel or the system is degenerate, `result` contains `inf_val` [S1, S3, unofficial].

### Data Structures

*   **Ray Representation**: A ray is represented by a 3D vector for origin $O \in \mathbb{R}^3$ and a 3D vector for direction $D \in \mathbb{R}^3$ [S3, unofficial].
*   **Projection Matrix**: For each ray $r$, a $3 \times 3$ matrix $N_r$ is computed as the outer product of the direction minus the identity matrix:
    $$ N_r = D_r D_r^T - I $$
    where $I$ is the $3 \times 3$ identity matrix [S3, unofficial].

### Steps

1.  **Broadcast and Stack**: Broadcast origins and directions to a common batch shape. Stack them into tensors `origins` and `directions` of shape `(2, *shape, 3)` [S1, S3, unofficial].
2.  **Parallel Detection**: Compute the dot product of the two direction vectors for each pair. Identify parallel rays where the dot product exceeds $1 - \epsilon$:
    $$ \text{parallel} = D_1 \cdot D_2 > 1 - \epsilon $$
    [S1, unofficial].
3.  **Filter Parallel Rays**: Create a mask for non-parallel rays. Filter `origins` and `directions` to process only non-parallel pairs [S1, unofficial].
4.  **Compute Projection Matrices**: For each ray $r \in \{0, 1\}$, compute $N_r$:
    $$ N_{r,b,i,j} = D_{r,b,i} D_{r,b,j} - \delta_{i,j} $$
    where $\delta_{i,j}$ is the Kronecker delta [S3, unofficial].
5.  **Construct Linear System**: The least-squares problem minimizes the squared distance to both rays, leading to the system $L P = R$:
    *   **Left-Hand Side (LHS)**: Sum the projection matrices over the two rays:
        $$ L = \sum_{r=0}^{1} N_r $$
        $$ L_{b,i,j} = \sum_{r=0}^{1} N_{r,b,i,j} $$ [S3, unofficial].
    *   **Right-Hand Side (RHS)**: Compute the sum of $N_r O_r$:
        $$ R = \sum_{r=0}^{1} N_r O_r $$
        $$ R_{b,i} = \sum_{r=0}^{1} \sum_{j=0}^{2} N_{r,b,i,j} O_{r,b,j} $$ [S3, unofficial].
6.  **Solve System**: Solve $L P = R$ for $P$ using a linear least-squares solver [S1, S3, unofficial].
7.  **Handle Parallel Rays**: Initialize the output tensor with `inf_val`. Assign the computed $P$ to indices where `parallel` is false [S1, S3, unofficial].
8.  **Return**: Return the result tensor [S1, S3, unofficial].

### Alternative Analytic Method (Cross-Product)

For single ray pairs, an analytic solution exists using cross products [S2, unofficial]. This method solves for parameter $a$ in the equation $P_1 + a V_1 = P_2 + b V_2$:

1.  Compute $V_1 = \text{line1P1} - \text{line1P2}$ and $V_2 = \text{line2P1} - \text{line2P2}$ [S2, unofficial].
2.  Compute $\alpha = V_1 \times V_2$ [S2, unofficial].
3.  Compute $\beta = (\text{line2P2} - \text{line1P2}) \times V_2$ [S2, unofficial].
4.  Compute $ans = \beta / \alpha$ (component-wise division) [S2, unofficial].
5.  Collect all non-NaN and non-Infinity components of $ans$ into `aVals` [S2, unofficial].
6.  If `aVals` has $>1$ elements, verify all are equal; if not, set `allowA = false` [S2, unofficial].
7.  If `allowA` is true and `aVals` is not empty, set $a = \text{aVals}[0]$ and return $\text{line1P2} + a V_1$. Otherwise return null [S2, unofficial].

### Pseudocode (Batched Least-Squares)

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def ray_ray_intersection_batch(origins, directions, eps=1e-5, inf_val=1e10):
    """
    Compute the least-squares intersection of two rays in batch.
    
    Args:
        origins: Tensor of shape (2, *batch_shape, 3). origins[0] is O1, origins[1] is O2.
        directions: Tensor of shape (2, *batch_shape, 3). directions[0] is D1, directions[1] is D2.
        eps: Threshold for parallel detection.
        inf_val: Value to return for parallel rays.
        
    Returns:
        result: Tensor of shape (*batch_shape, 3) with intersection points.
    """
    # 1. Detect parallel rays
    # Dot product between ray 0 and ray 1 directions: (*batch,)
    dot_prod = torch.einsum("r ... i, r ... i -> ...", directions[0], directions[1])
    parallel = dot_prod > (1.0 - eps)
    
    # 2. Compute Projection Matrices N_r = D_r D_r^T - I
    # Outer product: (2, *batch, 3, 3)
    N = torch.einsum("r ... i, r ... j -> r ... i j", directions, directions)
    # Subtract identity (broadcasts correctly to (2, *batch, 3, 3))
    N = N - torch.eye(3, dtype=origins.dtype, device=origins.device)
    
    # 3. Compute LHS = sum(N, dim=0) -> (*batch, 3, 3)
    L = torch.sum(N, dim=0)
    
    # 4. Compute RHS = sum(N @ O, dim=0) -> (*batch, 3)
    RHS_temp = torch.einsum("r ... i j, r ... j -> r ... i", N, origins)
    R = torch.sum(RHS_temp, dim=0)
    
    # 5. Solve L P = R for P using least squares
    # L is (*batch, 3, 3), R is (*batch, 3)
    P, _, _, _ = torch.linalg.lstsq(L, R.unsqueeze(-1)).solution.squeeze(-1)
    
    # 6. Initialize result with inf_val
    result = torch.full((*origins.shape[1:], 3), inf_val, dtype=origins.dtype, device=origins.device)
    
    # 7. Assign valid results to non-parallel indices
    result[~parallel] = P[~parallel]
    
    return result
```

### Parameters

*   `eps`: Float, default $10^{-5}$. Threshold for detecting parallel rays based on dot product proximity to 1 [S1, S3, unofficial].
*   `inf_val`: Float, default $10^{10}$. Value returned for parallel ray intersections [S1, S3, unofficial].

### Edge Cases and Pitfalls

*   **Parallel Rays**: If rays are parallel, the matrix $L$ becomes singular. The method detects this via dot product and returns `inf_val` or filters them out [S1, S3, unofficial].
*   **Precision**: Division by zero or inconsistent parameters in analytic methods are handled by filtering NaN/Infinity and checking component equality before computing the final point [S2, unofficial]. In least-squares, numerical stability is ensured by using `lstsq` [S1, unofficial].
*   **Degenerate Input**: If origins are identical and directions are identical, rays are coincident. The method may return any point on the ray or `inf` depending on implementation. Sources do not specify behavior for coincident rays explicitly, but parallel detection usually catches this [S1, S3, unofficial].

## Subtopics

### [Ray Casting and Intersection](17001-ray-casting-and-intersection.md)
Computes 3D ray origins and directions from 2D pixel coordinates and camera parameters, and finds the least-squares intersection point of two rays in 3D space. It extends [Ray-Ray Intersection](7624-ray-ray-intersection.md) by batching the computation over multiple pixel locations and handling the transformation from camera to world space. It minimizes the squared distance to both rays, making it robust to calibration errors or parallax when rays do not intersect exactly.

### Geometry Consistent Filter
A filter used in sparse feature matching to eliminate inaccurate correspondences by computing the minimal distance between two rays [S4]. True correspondences should converge at a single point (distance ~ 0) [S4].

*   **Definition**: Computes the minimal distance $d_{ray}$ between two rays. If $d_{ray} > \tau_{ray}$, the pair is discarded [S4].
*   **Formula**:
    $$ d_{ray} = \| O_1 - O_2 + m D_1 - n D_2 \|_2 $$
    where $m$ and $n$ are distances from origins to the closest points on the respective rays [S4].
*   **Solution for m and n**:
    The system of equations is:
    $$ \begin{cases} D_1 \cdot (P_1 - P_2) = 0 \\ D_2 \cdot (P_1 - P_2) = 0 \end{cases} $$
    where $P_1 = O_1 + m D_1$ and $P_2 = O_2 + n D_2$ [S4].
    Simplified:
    $$ \begin{cases} m(D_1 \cdot D_2) - n(D_1 \cdot D_2) = D_1 \cdot O_2 - D_1 \cdot O_1 \\ m(D_1 \cdot D_2) - n(D_2 \cdot D_2) = D_2 \cdot O_2 - D_2 \cdot O_1 \end{cases} $$
    Solution:
    $$ m = \frac{be + cf - cg - bd}{ab - c^2}, \quad n = \frac{ce + af - cd - ag}{ab - c^2} $$
    where $a = D_1 \cdot D_1$, $b = D_2 \cdot D_2$, $c = D_1 \cdot D_2$, $d = D_1 \cdot O_1$, $e = D_1 \cdot O_2$, $f = D_2 \cdot O_1$, $g = D_2 \cdot O_2$ [S4].

## Operating characteristics

*   **Time Complexity**: Not given in the sources [S1, S3, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, S3, unofficial].
*   **Performance**: Efficiently implemented using vectorized operations (e.g., `einsum`, `lstsq`) on GPUs [S1, S3, unofficial].
*   **Strengths**: Robust to noise and parallax; handles skew lines naturally; batchable [S1, S3, unofficial].
*   **Limitations**: Requires non-parallel rays for a unique solution [S1, S3, unofficial].
*   **When to Use**: Multi-view geometry, neural rendering, SLAM, where rays from different cameras do not intersect exactly [S1, unofficial][S4].

## Background

*   **Origin**: The least-squares ray intersection method is implemented in computer vision and graphics pipelines for multi-view geometry [S1, S3, unofficial].
*   **History**: The analytic solution for skew lines using cross products is a classical result in geometry [S2, unofficial]. The least-squares formulation is a natural extension for noisy data [S3, unofficial].
*   **Usage**: Used in NoPoSplat [S1, unofficial], VolSplat [S3, unofficial], and SGCNeRF [S4] for geometry regularization and feature matching.

## Sources

[S1] cvg/NoPoSplat, https://github.com/cvg/NoPoSplat, fetched 2026-10-27 (unofficial)
[S2] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
[S3] ziplab/VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S4] SGCNeRF: Few-Shot Neural Rendering via Sparse Geometric Consistency Guidance, https://doi.org/10.1109/tcsvt.2025.3610950, fetched 2026-10-30
