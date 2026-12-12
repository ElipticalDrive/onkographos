# Local Rotation Estimation via SVD

Also called: SVD-based Rotation Estimation

## Overview
Local Rotation Estimation via SVD is a technique used in dynamic neural radiance fields to correct view-dependent rendering artifacts caused by large rigid-body rotations during deformation [S1, unofficial]. It estimates the local rotation matrix for each point in a deformed point cloud by comparing its position to its original canonical position, borrowing the mathematical framework from As-Rigid-As-Possible (ARAP) mesh deformation [S1, unofficial]. Unlike methods that modify the radiance field's internal features or twist rays in complex ways, this method explicitly computes a rotation matrix per point and interpolates it to the query view direction to "bend" the ray, ensuring consistency between the deformed space and the canonical space representation [S1, unofficial]. It is distinct from [Local Volume Orientation Estimation](21639-local-volume-orientation-estimation.md), which uses a heuristic cross-product approach on nearest neighbors, by providing a more robust least-squares optimal rotation via SVD [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ points in the canonical space $\mathbf{P}_0 = \{\mathbf{x}_{0,i}\}_{i=1}^N$ and their corresponding deformed positions $\mathbf{P}_1 = \{\mathbf{x}_{1,i}\}_{i=1}^N$ obtained from a deformation field (e.g., an MLP predicting translation) [S1, unofficial]. A query view direction $\mathbf{v}$ and a query location $\mathbf{x}_q$ in the deformed space [G].
*   **Output:** A rotation matrix $\mathbf{R}_q \in \mathbb{R}^{3 \times 3}$ representing the local orientation at the query location, used to transform the view direction [G].

**Data Structures:**
*   **Point Cloud:** Each point $i$ stores its canonical coordinate $\mathbf{x}_{0,i} \in \mathbb{R}^3$ and deformed coordinate $\mathbf{x}_{1,i} \in \mathbb{R}^3$ [S1, unofficial].
*   **Rotation Matrix:** A $3 \times 3$ orthogonal matrix with determinant +1 [G].

**Steps:**
1.  **Compute Displacement Vectors:** For each point $i$, calculate the vector from the canonical position to the deformed position:
    $$ \mathbf{d}_i = \mathbf{x}_{1,i} - \mathbf{x}_{0,i} $$
    The ARAP formulation minimizes the difference between the rotated canonical vectors and the deformed vectors [G]. Let $\mathbf{u}_i = \mathbf{x}_{0,i}$ and $\mathbf{v}_i = \mathbf{x}_{1,i}$ [G]. The goal is to find $\mathbf{R}$ that minimizes $\sum_i \| \mathbf{R} \mathbf{u}_i - \mathbf{v}_i \|^2$ [G].
2.  **Construct Covariance Matrix:** For a local neighborhood $\mathcal{N}$ of size $k \ge 3$, compute the cross-covariance matrix $\mathbf{H}$:
    $$ \mathbf{H} = \sum_{i \in \mathcal{N}} \mathbf{u}_i \mathbf{v}_i^T $$
    The source cites ARAP, which uses local neighborhoods to ensure a well-posed problem [S1, unofficial].
3.  **Singular Value Decomposition:** Perform SVD on $\mathbf{H}$:
    $$ \mathbf{H} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T $$
    [G]
4.  **Compute Rotation Matrix:** Calculate the optimal rotation matrix $\mathbf{R}$:
    $$ \mathbf{R} = \mathbf{V} \mathbf{U}^T $$
    To ensure a proper rotation (determinant +1) and avoid reflection:
    $$ \mathbf{R} = \mathbf{V} \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & \det(\mathbf{V}\mathbf{U}^T) \end{bmatrix} \mathbf{U}^T $$
    [G] This correction handles the case where $\det(\mathbf{V}\mathbf{U}^T) = -1$.
5.  **Interpolate Rotation to Query:** For a query ray at location $\mathbf{x}_q$ in the deformed space, identify the $k$ nearest neighbors $\mathcal{N}_q$ from the pre-computed per-point rotations $\{\mathbf{R}_i\}$ [S1, unofficial]. Interpolate the rotation matrices using weighted quaternion averaging converted back to matrix form [G]. Let the interpolated rotation be $\mathbf{R}_q$ [G].
6.  **Ray Bending:** Transform the original view direction $\mathbf{v}$ in the deformed space by the inverse of the local rotation to align with the canonical space orientation:
    $$ \mathbf{v}_{canonical} = \mathbf{R}_q^{-1} \mathbf{v}_{deformed} = \mathbf{R}_q^T \mathbf{v}_{deformed} $$
    Use $\mathbf{v}_{canonical}$ to query the pre-trained static radiance field $\mathbf{V}_0$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_rotation_svd(points_canonical, points_deformed):
    """
    Computes local rotation matrix for a set of points using SVD.
    points_canonical: (k, 3) array of u vectors
    points_deformed: (k, 3) array of v vectors
    Returns: (3, 3) rotation matrix R
    """
    H = np.dot(points_canonical.T, points_deformed)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)
    return R

def rotation_matrix_to_quaternion(R):
    """Converts a 3x3 rotation matrix to a quaternion [w, x, y, z]."""
    trace = np.trace(R)
    if trace > 0:
        S = np.sqrt(trace + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    return np.array([w, x, y, z])

def quaternion_to_rotation_matrix(q):
    """Converts a quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ])

def interpolate_rotations(query_point, neighbor_points, neighbor_rotations, k=4):
    """
    Interpolates rotation matrices from neighbors to query point.
    Uses weighted quaternion averaging with sign correction.
    """
    dists = np.linalg.norm(neighbor_points - query_point, axis=1)
    idx = np.argsort(dists)[:k]
    
    quaternions = []
    weights = []
    
    for i in idx:
        dist = dists[i]
        w = 1.0 / (dist + 1e-6)
        weights.append(w)
        q = rotation_matrix_to_quaternion(neighbor_rotations[i])
        quaternions.append(q)
        
    weights = np.array(weights)
    weights /= np.sum(weights)
    
    result_q = quaternions[0]
    for i in range(1, len(quaternions)):
        if np.dot(result_q, quaternions[i]) < 0:
            quaternions[i] = -quaternions[i]
        result_q = result_q + weights[i] * quaternions[i]
        
    return quaternion_to_rotation_matrix(result_q / np.linalg.norm(result_q))

def ray_bending(query_ray_dir_deformed, rotation_matrix_q):
    """
    Transforms ray direction to canonical space.
    """
    return np.dot(rotation_matrix_q.T, query_ray_dir_deformed)
```

## Subtopics

### [ARAP Mesh Deformation](15866-arap-mesh-deformation.md)
ARAP Mesh Deformation is a technique for deforming a triangular mesh while preserving local rigidity, minimizing distortion energy by approximating local rotations. It solves the problem of transferring user-specified boundary edits to the interior of a mesh without excessive stretching or shearing. It differs from global rigid transformations by allowing local rotation estimation per vertex, and from linear blend skinning by avoiding skeletal dependencies, relying instead on mesh connectivity and cotangent weights[G].

### [Local Volume Orientation Estimation](21639-local-volume-orientation-estimation.md)
Local Volume Orientation Estimation is a heuristic method for computing the local rotation matrix of a point in a dynamic volume by analyzing its two nearest neighbors. It ensures that the estimated orientation transforms equivariantly with the input points. It differs from [Local Rotation Estimation via SVD](14864-local-rotation-estimation-via-svd.md) by using a direct geometric construction (cross products) rather than singular value decomposition, offering a computationally lighter alternative for establishing local coordinate frames [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G]. Standard SVD on a $3 \times 3$ matrix is $O(1)$, and interpolation scales with neighborhood size $k$ and search structure [G].
*   **Memory Complexity:** Not given in the sources [G]. Requires storing the rotation matrix (or quaternion) for each point/vertex, adding $O(N)$ memory overhead [G].
*   **Strengths:** Effectively handles large rigid rotations that cause view-dependent artifacts in static NeRFs [S1, unofficial]. Integrates easily with existing point-based or grid-based NeRF architectures by adding a ray-bending module [G].
*   **Limitations:** Requires a deformation field that provides accurate point correspondences [S1, unofficial]. The quality of rotation estimation depends on the neighborhood size and distribution; sparse neighborhoods may lead to noisy rotations [G]. Computationally more expensive than methods that do not account for rotation [G].
*   **When to use:** When rendering dynamic scenes with significant rigid-body motion (e.g., human animation) where view-dependent effects are prominent [S1, unofficial].
*   **When not to use:** For scenes with only small deformations or non-rigid deformations where rotation is not the dominant factor, or when computational resources are extremely limited [G].

## Background
The method was introduced in "Point-Based Radiance Fields for Controllable Human Motion Synthesis" by Zhang et al. (2023) [S1, unofficial]. It builds upon the ARAP (As-Rigid-As-Possible) mesh deformation technique [S1, unofficial], adapting its local rotation estimation strategy to point-based neural radiance fields. The core insight is that large rotations in the deformation field cause the pre-trained static radiance field (trained on canonical views) to be queried with incorrect view directions, leading to artifacts [S1, unofficial]. By estimating the local rotation and bending the ray, the method ensures the radiance field is queried as if it were in the canonical orientation [S1, unofficial].

## Sources
[S1] Point-Based Radiance Fields for Controllable Human Motion Synthesis, https://doi.org/10.48550/arXiv.2310.03375, fetched 2026-10-29 (unofficial)
