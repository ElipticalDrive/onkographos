# Rigid Parametric Alignment

Also called: Closed-form Rigid Alignment, Horn's Method, Horn's Method for Trajectory Alignment, Least-squares transformation estimation, Point set registration, Rigid Alignment via SVD, Rigid Body Registration via SVD

## Overview
Rigid Parametric Alignment estimates a 3D rigid transformation $T \in SE(3)$ from point correspondences by minimizing alignment error in a closed form using Singular Value Decomposition (SVD) [S2]. It solves the absolute orientation problem in a single deterministic step, distinguishing it from iterative registration methods that require repeated correspondence matching or gradient descent [G]. Unlike [Homography Parametric Alignment](8618-homography-parametric-alignment.md), which estimates a 2D projective transformation for planar distortions, this method operates in 3D Euclidean space to preserve metric distances and angles [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
- **Input:** Two trajectories (model and data) consisting of $N$ corresponding 3D points. Points are stored as 3D vectors packed into $3 \times N$ matrices where columns represent individual points [G].
- **Output:** A rotation matrix $R \in SO(3)$ and a translation vector $t \in \mathbb{R}^3$, forming the transformation $T = [R|t] \in SE(3)$ [S2].

**Data Structures:**
- Model and data matrices $X, Y \in \mathbb{R}^{3 \times N}$ containing coordinates as columns.
- Centroids $\bar{x}, \bar{y} \in \mathbb{R}^{3 \times 1}$.
- Covariance matrix $W \in \mathbb{R}^{3 \times 3}$.
- Correction matrix $S \in \mathbb{R}^{3 \times 3}$.

**Steps:**
1. **Centroid Calculation:** Compute the mean of each trajectory:
   $$ \bar{x} = \frac{1}{N} \sum_{i=1}^{N} x_i, \quad \bar{y} = \frac{1}{N} \sum_{i=1}^{N} y_i $$
2. **Centering:** Subtract centroids to obtain zero-centered coordinates:
   $$ X_c = X - \bar{x}, \quad Y_c = Y - \bar{y} $$
3. **Covariance Matrix:** Compute the $3 \times 3$ cross-covariance matrix by summing outer products of corresponding columns:
   $$ W = \sum_{i=1}^{N} X_c[:, i] Y_c[:, i]^T $$
4. **SVD:** Perform Singular Value Decomposition on the transpose of $W$:
   $$ U, \Sigma, V^T = \text{svd}(W^T) $$
   where $U, V \in \mathbb{R}^{3 \times 3}$ are orthogonal and $\Sigma$ contains singular values [S2].
5. **Reflection Correction:** Initialize a diagonal correction matrix $S = I_3$. If $\det(U) \cdot \det(V^T) < 0$, flip the sign of the last diagonal element to prevent reflection:
   $$ \text{if } \det(U) \cdot \det(V^T) < 0: \quad S_{2,2} = -1 $$
6. **Rotation Calculation:** Compute the optimal rotation:
   $$ R = U S V^T $$
   *(Note: Source [S2] derives $R = V U^T$ assuming SVD is applied directly to $W$ without transposition; both formulations yield equivalent results when the correction matrix is applied consistently.)*
7. **Translation Calculation:** Compute the optimal translation:
   $$ t = \bar{y} - R \bar{x} $$
8. **Transformation Construction:** Assemble the rigid transformation:
   $$ T = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix} \in SE(3) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def rigid_parametric_alignment(model, data):
    """
    Aligns model to data using closed-form SVD.
    
    Args:
        model: np.ndarray of shape (3, N)
        data: np.ndarray of shape (3, N)
        
    Returns:
        rot: np.ndarray of shape (3, 3), rotation matrix
        trans: np.ndarray of shape (3, 1), translation vector
    """
    # 1. Centroids
    mean_model = np.mean(model, axis=1, keepdims=True)
    mean_data = np.mean(data, axis=1, keepdims=True)
    
    # 2. Centering
    model_zc = model - mean_model
    data_zc = data - mean_data
    
    # 3. Covariance matrix W
    W = np.zeros((3, 3))
    for col in range(model.shape[1]):
        W += np.outer(model_zc[:, col], data_zc[:, col])
        
    # 4. SVD on transpose of W
    U, d, Vh = np.linalg.svd(W.T)
    
    # 5. Correction matrix S (initialized to identity)
    S = np.eye(3)
    
    # 6. Handle reflection
    if np.linalg.det(U) * np.linalg.det(Vh) < 0:
        S[2, 2] = -1
        
    # 7. Rotation
    rot = U @ S @ Vh
    
    # 8. Translation
    trans = mean_data - rot @ mean_model
    
    return rot, trans
```

**Parameters:**
- **Landmark Count:** A minimum of four non-coplanar 3D points is required to generate a solvable system of linear equations [S3, unofficial].
- **Hidden Units (Contextual):** In differentiable neural field implementations (e.g., L2G-NeRF), the rigid alignment warp is parameterized by a ReLU MLP with six 256-dimensional hidden units [S2]. This is an architectural choice for gradient-based optimization, not a parameter of the closed-form SVD solver itself [G].

**Edge Cases and Pitfalls:**
- **Reflection:** If point sets have different handedness, SVD may yield a rotation with determinant $-1$. The sign-flip correction enforces $R \in SO(3)$ [G].
- **Degenerate Configurations:** Collinear or coplanar point sets produce a rank-deficient covariance matrix, leading to ambiguous rotation solutions [G].
- **Precision:** Floating-point arithmetic can cause $R$ to drift from exact orthogonality. Re-orthogonalization via SVD of $R$ may be required for strict numerical stability [G].

## Subtopics

### [Homography Parametric Alignment](8618-homography-parametric-alignment.md)
Estimates a 2D projective transformation $T \in SL(3)$ from point correspondences by solving a homogeneous linear least squares problem via SVD. It is employed in camera-in-the-loop optimization to map captured camera coordinates to Spatial Light Modulator (SLM) pattern coordinates, ensuring the captured wavefront and SLM pattern reside in the same coordinate system. Unlike [Rigid Parametric Alignment](8609-rigid-parametric-alignment.md), which estimates a 3D rigid transformation in $SE(3)$, this method operates in 2D homogeneous space to handle planar or perspective distortions between the sensor and the display plane.

### [Iterative Closest Point (ICP)](10563-iterative-closest-point-icp.md)
A registration algorithm used to align two point sets, typically a reconstructed point cloud and a ground truth mesh, by finding an optimal rigid transformation. It builds on [Rigid Parametric Alignment](8609-rigid-parametric-alignment.md) by iteratively refining the transformation estimate through correspondence matching, rather than solving for a transformation from pre-established correspondences in a single step [G]. Unlike differentiable renderers which optimize pose via gradient descent on pixel errors, ICP operates directly in geometric space.

### [Coarse Camera Pose Estimation](15954-coarse-camera-pose-estimation.md)
An incremental registration method that estimates the initial extrinsic parameters (camera pose) for unposed target images relative to a registered reference image using a learned scene regressor. It solves the problem of initializing camera poses in neural radiance field training by converting predicted 3D points into 2D-3D correspondences and solving for the pose via Perspective-n-Point (PnP). It differs from [Iterative Closest Point (ICP)](10563-iterative-closest-point-icp.md) by relying on a neural scene representation to provide dense 3D structure rather than iterative point-to-point alignment, and from [Structure-from-Motion (SfM)](16341-structure-from-motion-sfm.md) by operating incrementally on a learned regressor rather than globally on feature matches.

### [N-Point Alignment Registration](17730-n-point-alignment-registration.md)
An automatic registration tool that aligns source and destination objects by finding a transformation that minimizes the error between corresponding landmarks. It solves the problem of registering volumetric objects when manual transformation is difficult, using a least-square approximation based on user-specified points. It differs from its parent [Rigid Parametric Alignment](8609-rigid-parametric-alignment.md) by relying on explicit landmark correspondences rather than closed-form SVD minimization of reprojection error, and from [Iterative Closest Point (ICP)](10563-iterative-closest-point-icp.md) by requiring manual point selection rather than automatic nearest-neighbor matching.

### [Geometric Moment Initialization](20995-geometric-moment-initialization.md)
Estimates the initial rigid transformation parameters (translation and rotation) for 3D volume registration by computing the center of gravity and principal axes of the source and target volumes. It solves the problem of poor convergence in mutual information (MI) optimization, where zero-initialization leads to a rugged error surface with many local extrema. It distinguishes itself from siblings like [Homography Parametric Alignment](8618-homography-parametric-alignment.md) and [Iterative Closest Point (ICP)](10563-iterative-closest-point-icp.md) by relying on global volume statistics rather than point correspondences or 2D projections, making it suitable for monomodal intra-subject registration where anatomical structures are rigid but displaced.

## Operating characteristics
- **Time Complexity:** $O(N)$ for centroid and covariance calculation, and $O(1)$ for the fixed-size $3 \times 3$ SVD [G]. Overall complexity is linear in the number of points $N$ [G].
- **Memory Complexity:** $O(N)$ to store the point sets and $O(1)$ for the covariance matrix [G].
- **Performance:** Provides an exact closed-form solution, making it extremely fast and deterministic [S1, unofficial][S2].
- **Strengths:** No initialization required; computationally efficient [G].
- **Limitations:** Requires known correspondences between points [G].
- **When to Use:** When correspondences are known and the transformation is strictly rigid (no scaling or shear) [G].
- **When Not to Use:** When correspondences are unknown (use ICP or feature matching); when the transformation includes scaling (use Sim(3) Alignment) [G].

## Background
Rigid Parametric Alignment is a fundamental building block in computer vision and robotics for pose estimation and registration [G]. In the context of neural rendering, it is used in methods like L2G-NeRF to align local neural fields to a global coordinate system [S2], and in SplaTAM for trajectory alignment [S1, unofficial].

## Sources
[S1] spla-tam/SplaTAM, https://github.com/spla-tam/SplaTAM, fetched 2026-10-27 (unofficial)
[S2] Local-to-Global Registration for Bundle-Adjusting Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00799, fetched 2026-10-29
[S3] Intuitive Slice-based Exploration of Volumetric Medical Data, https://doi.org/10.17488/rmib.40.3.3, fetched 2026-10-29 (unofficial)
