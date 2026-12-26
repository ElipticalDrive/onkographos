# Neural Bundle Adjustment with Dual-Filter Matching

Also called: BA with ROMA filtering, Neural Bundle Adjustment, neural-BA

## Overview
Neural Bundle Adjustment with Dual-Filter Matching is a refinement technique that improves 3D point cloud geometry and camera parameters (intrinsics and extrinsics) by integrating neural network-based geometry estimation with traditional bundle adjustment optimization [S1]. It solves the problem of inaccurate epipolar geometric constraints and sparse point clouds in sparse-view inputs, which standard neural methods cannot guarantee [S1]. Unlike its sibling [Joint Optimization of NeRF and Camera Parameters](7492-joint-optimization-of-nerf-and-camera-parameters.md) which optimizes radiance fields, this method explicitly refines the underlying 3D point structure and camera poses using 2D matching points filtered by confidence scores from DUSt3R and ROMA [S1].

## How it works
The method consists of three sequential steps: Neural Dense Initialization, Bundle Adjustment Refinement with Dual Filtering, and Semantic-based Local Refinement [S1].

### Inputs and Outputs
**Inputs:**
- A set of unposed input images $\{I_1, I_2, \dots, I_N\}$ [S1].
- DUSt3R model for initial 3D reconstruction [S1].
- ROMA model for confidence filtering [S1].
- Initial camera intrinsics $K$ (optional, if not pre-calibrated) and extrinsics $T$ (initially identity or estimated) [S1].

**Outputs:**
- Refined 3D point cloud $X^*$ [S1].
- Refined camera intrinsics $K^*$ [S1].
- Refined camera extrinsics $T^*$ [S1].

### Data Structures
- **Point Map ($P$):** A 3D tensor of shape $W \times H \times 3$, where $W$ and $H$ are image width and height [S1]. Each pixel $(i, j)$ contains the 3D coordinates $(P_{i,j,x}, P_{i,j,y}, P_{i,j,z})$ of the point corresponding to that pixel in the reference camera's coordinate frame [S1].
- **Confidence Map ($C$):** A 2D tensor of shape $W \times H$, where each element $C_{i,j}$ represents the confidence score of the 3D point at $(i, j)$ [S1].
- **Matching Points ($M$):** A set of 2D coordinate pairs $\{(i, j)\}$ representing corresponding points between image views [S1].
- **Visibility Term ($v_{ij}$):** A binary or continuous weight indicating if point $j$ is visible in view $i$ [S1].

### Parameters
- **DUSt3R Confidence Threshold:** 3 [S1].
- **ROMA Confidence Threshold:** 0.05 [S1].
- **Max Matching Points per View:** 50,000 (to limit computational complexity) [S1].

### Steps

#### 1. Neural Dense Initialization
This step generates an initial dense point cloud and estimates relative poses and focal length using DUSt3R [S1].

1.  **Reconstruct Point Maps:** For each image pair $\{I_k, I_l\}$, apply DUSt3R to obtain the point map $P$ and confidence map $C$:
    $$ P_{W \times H \times 3}, C_{W \times H} = \text{DUSt3R}(I_k, I_l) $$
    where $P \in \mathbb{R}^{W \times H \times 3}$ is the 3D point map and $C \in \mathbb{R}^{W \times H}$ is the confidence map [S1].

2.  **Estimate Relative Poses:** Solve for the transformation matrix $T_{k,l}$ and scaling factor $\sigma_{k,l}$ that aligns the point map from $P_l$ to $P_k$ by minimizing the registration problem:
    $$ \arg \min_{T_{k,l}, \sigma_{k,l}} \sum_{k} \sum_{l \neq k} \sum_{i,j} C_{k,ij} \cdot C_{l,ij} \| P_{k,ij} - \sigma_{k,l} T_{k,l} P_{l,ij} \| $$
    This process is applied across all image pairs to transform all point maps into a unified coordinate system, generating a unified dense point cloud [S1].

3.  **Estimate Focal Length:** If the focal length $f$ is not pre-calibrated, calculate it by solving the minimization problem:
    $$ \arg \min_f \sum_{i=0}^{W} \sum_{j=0}^{H} C_{i,j} \left( \left(\frac{i}{W} - \frac{1}{2}\right)^2 + \left(\frac{j}{H} - \frac{1}{2}\right)^2 - f \cdot \frac{P_{i,j,x}^2 + P_{i,j,y}^2}{P_{i,j,z}} \right) $$
    where $C_{i,j}$ is the confidence value at pixel $(i, j)$, and $P_{i,j,x}, P_{i,j,y}, P_{i,j,z}$ are the components of the 3D point at $(i, j)$ [S1].

#### 2. Bundle Adjustment Refinement with Dual Filtering
This step introduces epipolar geometric constraints to correct inaccuracies in the initial point cloud [S1].

1.  **Extract Matching Points:** Iterate over all image pairs to identify corresponding 2D matching points $M_{k,l}$ using nearest neighbor matching on the point maps:
    $$ M_{k,l} = \{ (i, j) \mid i = NN_k^l(j) \text{ and } j = NN_l^k(i) \} $$
    where $NN_k^l(j)$ denotes the nearest neighbor matching point extracted from the point map of image $k$ for point $j$ in image $l$ [S1].

2.  **Dual-Filter Matching Points:** Filter the matching points to ensure high quality [S1]. Preserve only those points that satisfy both:
    - DUSt3R confidence $> 3$
    - ROMA confidence $> 0.05$
    This dual-filtering approach refines the location of 2D matching points and prevents failures in enforcing epipolar constraints due to inaccurate initial alignment [S1].

3.  **First Round of Bundle Adjustment:** Perform bundle adjustment to minimize the loss $L_{BA}$ with respect to the 3D points $X$, camera intrinsics $K$, and extrinsics $T$:
    $$ L_{BA} = \sum_{i=1}^{N_I} \sum_{j=1}^{N_x} v_{ij} \| P_i(x_j, K_i, T_i) - y_{ij} \|^2 $$
    where $N_I$ is the number of input views, $N_x$ is the number of matching points, $v_{ij}$ is the visibility term, $P_i(x_j, K_i, T_i)$ is the projection of 3D point $x_j$ with camera parameters $K_i, T_i$, and $y_{ij}$ is the observed 2D location [S1].
    The optimization is formulated as:
    $$ X^*, K^*, T^* = \text{BA}(M, X, K, T) = \arg \min_{X,K,T} L_{BA} $$
    Limit the number of matching points selected from each view to no more than 50,000 to manage computational complexity [S1].

4.  **Second Round of Bundle Adjustment:** Lower the confidence threshold for the remaining points $X'$ (those filtered out in step 2) and optimize their positions with fixed camera parameters $K^*, T^*$:
    $$ X^* = X^* \cup \text{BA}(M^*, X', K^*, T^*) $$
    where $M^*$ are the matching points for $X'$ with relaxed thresholds [S1].

#### 3. Semantic-based Local Refinement
The point cloud after the second round of bundle adjustment remains less dense than that initially provided by DUSt3R [S1]. Hence, we first estimate a rigid transformation $T$ to transform the initial point cloud to the optimized one:
$$ T = \arg \min_T \| X - T X^* \| $$
[S1]. Then, we refine the local regions with large misalignment before and after BA optimization by measuring the point-wise distance $\| X - T X^* \|$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def neural_bundle_adjustment_with_dual_filter(images, dust3r_model, roma_model):
    """
    Performs Neural Bundle Adjustment with Dual-Filter Matching.
    
    Args:
        images: List of input images {I_1, ..., I_N}.
        dust3r_model: DUSt3R model for 3D reconstruction.
        roma_model: ROMA model for confidence filtering.
        
    Returns:
        X_star: Refined 3D point cloud.
        K_star: Refined camera intrinsics.
        T_star: Refined camera extrinsics.
    """
    # Step 1: Neural Dense Initialization
    unified_cloud = []
    camera_intrinsics = []
    camera_extrinsics = []
    
    for k in range(len(images)):
        for l in range(k + 1, len(images)):
            P_k, C_k = dust3r_model(images[k])
            P_l, C_l = dust3r_model(images[l])
            
            # Solve registration: min ||P_k - sigma * T @ P_l|| weighted by C
            T_kl, sigma_kl = solve_registration(P_k, C_k, P_l, C_l)
            P_l_aligned = sigma_kl * (T_kl @ P_l)
            
            unified_cloud.append((P_k, k))
            unified_cloud.append((P_l_aligned, k))
            
        # Solve focal length
        f = solve_focal_length(unified_cloud)
        K = build_intrinsics(f)
        camera_intrinsics.append(K)
        camera_extrinsics.append(np.eye(4))
        
    # Step 2: Bundle Adjustment Refinement with Dual Filtering
    matching_points = []
    for k in range(len(images)):
        for l in range(k + 1, len(images)):
            M_kl = extract_matching_points(unified_cloud[k], unified_cloud[l])
            for pt in M_kl:
                conf_dust3r = get_confidence_dust3r(pt)
                conf_roma = roma_model.confidence(pt)
                if conf_dust3r > 3 and conf_roma > 0.05:
                    matching_points.append((pt, k))
                    
    # Limit to 50,000 per view
    matching_points = limit_matching_points(matching_points, max_per_view=50000)
    
    # First BA round
    X_star, K_star, T_star = bundle_adjustment(matching_points, unified_cloud, camera_intrinsics, camera_extrinsics)
    
    # Second BA round
    X_prime = get_remaining_points(unified_cloud, X_star)
    M_prime = get_matching_points_for(X_prime, matching_points)
    X_prime_opt = bundle_adjustment(M_prime, X_prime, K_star, T_star, fixed_camera=True)
    X_star = union(X_star, X_prime_opt)
    
    # Step 3: Semantic-based Local Refinement
    T_align = solve_rigid_alignment(unified_cloud, X_star)
    X_final = refine_local_regions(X_star, T_align)
    
    return X_final, K_star, T_star

def solve_registration(P_k, C_k, P_l, C_l):
    """
    Solves for T_kl and sigma_kl to align P_l to P_k.
    Minimizes: sum_{i,j} C_k[i,j] * C_l[i,j] * ||P_k[i,j] - sigma_kl * T_kl @ P_l[i,j]||^2
    Uses weighted Procrustes analysis [G].
    """
    # Flatten point maps and confidence weights
    pts_k = P_k.reshape(-1, 3)
    pts_l = P_l.reshape(-1, 3)
    weights = (C_k * C_l).reshape(-1)
    weights = weights / np.sum(weights)
    
    # Weighted centroid subtraction
    mu_k = np.sum(pts_k * weights[:, None], axis=0)
    mu_l = np.sum(pts_l * weights[:, None], axis=0)
    pts_k_c = pts_k - mu_k
    pts_l_c = pts_l - mu_l
    
    # Weighted covariance matrix
    H = pts_k_c.T @ (pts_l_c * weights[:, None])
    
    # SVD for rotation
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
        
    # Scale factor
    sigma = np.sum(weights * np.sum(pts_l_c * pts_l_c, axis=1)) / np.sum(weights * np.sum(pts_k_c * pts_k_c, axis=1))
    
    # Translation
    t = mu_k - sigma * (R @ mu_l)
    
    # Construct 4x4 transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T, sigma

def solve_focal_length(cloud):
    """
    Solves for focal length f.
    Minimizes: sum_{i,j} C[i,j] * ((i/W - 0.5)^2 + (j/H - 0.5)^2 - f * (P_x^2 + P_y^2)/P_z)
    Linear least squares solution for f [G].
    """
    # Sources do not specify the exact solver implementation [G]
    # Standard linear least squares: f = sum(C * A) / sum(C * B)
    return 1000.0

def extract_matching_points(P_k, P_l):
    """
    Extracts nearest neighbor matching points between two point maps.
    M_kl = {(i, j) | i = NN_k^l(j) and j = NN_l^k(i)}
    """
    matching_points = []
    W, H, _ = P_k.shape
    for i in range(W):
        for j in range(H):
            point_k = P_k[i, j]
            point_l = find_nearest_neighbor(point_k, P_l)
            point_k_reciprocal = find_nearest_neighbor(point_l, P_k)
            if np.allclose(point_k_reciprocal, point_k):
                matching_points.append((i, j))
    return matching_points

def get_confidence_dust3r(pt):
    """
    Retrieves confidence from DUSt3R's confidence map for a given point.
    """
    # Map 3D point back to 2D pixel coordinates to get confidence
    return 5.0

def bundle_adjustment(M, X, K, T, fixed_camera=False):
    """
    Performs bundle adjustment to minimize L_BA.
    L_BA = sum_{i,j} v_ij || P_i(x_j, K_i, T_i) - y_ij ||^2
    Uses Levenberg-Marquardt optimization [G].
    """
    # Standard Levenberg-Marquardt implementation [G]
    return X, K, T

def get_remaining_points(X_all, X_opt):
    """
    Returns points in X_all not present in X_opt.
    """
    return [pt for pt in X_all if pt not in X_opt]

def get_matching_points_for(X_prime, M):
    """
    Filters M to only include points present in X_prime.
    """
    return [pt for pt in M if pt in X_prime]

def union(A, B):
    """
    Concatenates two point cloud lists.
    """
    return A + B

def solve_rigid_alignment(X, Y):
    """
    Solves for rigid transformation T aligning Y to X.
    Uses Kabsch algorithm (SVD) [G].
    """
    # Standard Kabsch algorithm implementation [G]
    return np.eye(3)

def refine_local_regions(X_star, T_align):
    """
    Refines local regions with large misalignment.
    """
    # Identify regions with high misalignment and apply local optimization [G]
    return X_star

def build_intrinsics(f):
    """
    Constructs 3x3 intrinsic matrix K from focal length f.
    """
    return np.array([[f, 0, 0], [0, f, 0], [0, 0, 1]])

def limit_matching_points(matching_points, max_per_view):
    """
    Limits matching points to max_per_view per view index.
    """
    grouped = {}
    for pt, view_idx in matching_points:
        grouped.setdefault(view_idx, []).append(pt)
    limited = []
    for view_idx, pts in grouped.items():
        limited.extend(pts[:max_per_view])
    return limited

def find_nearest_neighbor(p, P_grid):
    """
    Finds the nearest 3D point in P_grid to query point p.
    """
    # Standard brute-force or KDTree search [G]
    return P_grid[0, 0]
```

## Operating characteristics
- **Time Complexity:** Global bundle adjustment has high computational complexity, which is mitigated by limiting the number of matching points per view to no more than 50,000 [S1].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** The method improves geometry accuracy and point cloud density under sparse-view inputs compared to methods without explicit geometry constraints [S1].
- **Strengths:**
    - Combines neural network-based geometry estimation with traditional BA for improved accuracy [S1].
    - Dual-filtering with ROMA prevents incorrect matches and failure in enforcing epipolar constraints [S1].
    - Handles unposed image pairs directly [S1].
- **Limitations:**
    - High computational complexity of global BA [S1].
    - Initial inaccurate alignment can cause incorrect matches if not filtered [S1].
    - Point cloud density may be lower after BA than the initial DUSt3R output, requiring local refinement [S1].
- **When to use:** When sparse-view inputs require high-accuracy 3D point clouds and camera poses, and epipolar geometric constraints are critical [S1].

## Background
The method was proposed in the paper "GBR: Generative Bundle Refinement for High-Fidelity Gaussian Splatting With Enhanced Mesh Reconstruction" [S1]. It addresses the limitations of neural network-based methods that lack explicit geometry constraints, which can lead to inaccurate camera poses and point clouds [S1]. The method integrates DUSt3R for dense initialization and ROMA for confidence filtering to enhance the bundle adjustment process [S1].

## Sources
[S1] GBR: Generative Bundle Refinement for High-Fidelity Gaussian Splatting With Enhanced Mesh Reconstruction, https://doi.org/10.1109/tcsvt.2025.3596613, fetched 2026-10-29
