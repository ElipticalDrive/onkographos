# VDB-GPDF

Also called: GPDF with VDB, Online Gaussian Process Distance Field with VDB Structure, VDB-GPDF Framework, Volumetric Dynamic grid, Volumetric Dynamic grid that shares several characteristics with B+trees Gaussian Process Distance Field

## Overview
VDB-GPDF is an online incremental mapping framework that couples Gaussian Process (GP) distance fields with the OpenVDB data structure to enable fast, probabilistic queries of Euclidean distance, surface properties, and uncertainties for arbitrary points in large-scale environments [S1]. It solves the computational bottleneck of global GP regression by maintaining a temporary Local GP Signed Distance Field (L-GPDF) for local queries and fusing these results into a persistent Global GP Signed Distance Field (G-GPDF) [S1]. Unlike TSDF or occupancy fusion frameworks (e.g., VDBFusion, VDBblox) that require post-processing to approximate the Euclidean Signed Distance Field (ESDF), VDB-GPDF fuses directly on the ESDF using the L-GPDF, allowing direct querying of distance with uncertainty [S1].

## How it works
**Inputs:** Raw point cloud $C_i$ in sensor frame $C_i$ at time $i$; surface properties (e.g., color, intensity) associated with $C_i$; homogeneous transformation matrix $T_{C_i}$ from sensor to world frame $W$ [S1].
**Outputs:** Global VDB grid containing fused distance means $D^i$, fused distance variances $V^i$, fused surface property means $\hat{c}^i$, and fused surface property variances $\hat{w}^i$; active leaf nodes marked for meshing; zero-crossing points $P_S^{0,...,i}$ for G-GPDF generation [S1].

**Data Structures:**
1.  **OpenVDB Grid:** A hybrid structure splitting space into hash tables with hierarchical trees inside each table [S1]. It consists of four layers: root nodes, leaf nodes, and two levels of internal nodes [S1].
    *   **Leaf Node:** Contains $2^3 \times 2^3 \times 2^3$ voxels [S1].
    *   **First-Layer Internal Node:** Contains $2^4 \times 2^4 \times 2^4$ leaf nodes [S1].
    *   **Second-Layer Internal Node:** Contains $2^5 \times 2^5 \times 2^5$ first-layer internal nodes [S1].
    *   **Root Node:** Contains 4 second-layer internal nodes [S1].
    *   Access complexity is $O(1)$ on average [S1].
2.  **L-GPDF (Local):** A temporary latent model contained in a local VDB structure that enables queries at arbitrary testing points on the current field of view [S1]. Each leaf node maintains separate GPs for distance and surface properties [S1].
3.  **G-GPDF (Global):** A generative model efficiently produced via a global GPDF trained based on the estimated surface, enabling downstream applications to query accurate distance and gradients [S1].

**Parameters:**
*   **Length Scale ($l$):** Correlates 2 to 4 voxels [S1].
*   **Smooth Minimum Lambda ($\lambda$):** 100 [S1].
*   **Noise Variances:** $\sigma_o^2$ for latent field, $\sigma_c^2$ for surface properties [S1].
*   **Voxel Size:** $2^3 \times 2^3 \times 2^3$ voxels per leaf node [S1].

**Algorithm Steps:**

1.  **Projection and Voxelization:**
    Project raw point cloud $C_i$ to world frame $W$ using $T_{C_i}$ to obtain $P_i$ [S1]. Voxelize $P_i$ into voxels $Pv_i$ using a local hierarchical VDB, dividing $Pv_i$ into local clusters maintained by VDB leaf nodes [S1].

2.  **Local GP Modeling (L-GPDF Construction):**
    For each leaf node in the local VDB:
    *   Let $X$ be the centers of voxels in the leaf node (training points) [S1].
    *   Let $c$ be the surface properties at $X$ [S1].
    *   Model the latent occupancy field $o \sim GP(0, k(x, x'))$ [S1].
    *   Model surface properties $c \sim GP(0, k(x, x'))$ [S1].
    *   This forms the temporary L-GPDF [S1].

3.  **Testing Points Generation:**
    Perform a ray-cast operation from the current sensor origin to each voxel in $Pv_i$ to generate a set of voxels used as testing points $Pt_i$ to query the L-GPDF [S1].

4.  **Local Query:**
    For each testing point $x^* \in Pt_i$:
    *   Find the closest node in the L-GPDF [S1].
    *   Compute distance inference $\hat{d}_t(x^*)$, surface properties $\hat{c}_t(x^*)$, and uncertainty $\hat{v}_t(x^*)$ (and $\hat{w}_t(x^*)$ for surface) using the GP inference formulas below [S1].

5.  **Probabilistic Fusion:**
    Fuse the inferred values from the L-GPDF into the global VDB grid [S1]. Let $D^{i-1}(x^*)$ and $V^{i-1}(x^*)$ be the existing distance mean and variance in the global VDB at $x^*$ [S1].
    *   Update distance mean:
        $$ D^i(x^*) = \alpha \cdot \hat{d}_t(x^*) + \beta \cdot D^{i-1}(x^*) $$
    *   Update distance variance:
        $$ V^i(x^*) = \gamma $$
    *   Update surface properties similarly using $\hat{c}_t(x^*)$ and $\hat{w}_t(x^*)$ [S1].

    **Fusion Weights (Standard):**
    $$ \alpha = \frac{\hat{v}_t(x^*)}{V^{i-1}(x^*) + \hat{v}_t(x^*)}, \quad \beta = \frac{V^{i-1}(x^*)}{V^{i-1}(x^*) + \hat{v}_t(x^*)}, \quad \gamma = (V^{i-1}(x^*)^{-1} + \hat{v}_t(x^*)^{-1})^{-1} $$
    **Alternative Weights (Variance-based):**
    $$ \alpha = \frac{1 - \hat{v}_t(x^*)}{V^{i-1}(x^*) + 1 - \hat{v}_t(x^*)}, \quad \beta = \frac{V^{i-1}(x^*)}{V^{i-1}(x^*) + 1 - \hat{v}_t(x^*)}, \quad \gamma = V^{i-1}(x^*) + 1 - \hat{v}_t(x^*) $$
    Mark leaf nodes in the global VDB that participated in fusion as active [S1].

6.  **Mesh Reconstruction:**
    Apply the marching cubes algorithm on the active voxels in the fused global VDB ($P^{0,...,i}$) to update zero-crossing points $P_S^{0,...,i}$ and perform dense reconstruction [S1].

7.  **Global GP Modeling (G-GPDF Generation):**
    Model the global G-GPDF by training separate GPs for the zero-crossing points $P_S^{0,...,i}$ in each leaf node of the global VDB [S1]. This G-GPDF is available for downstream applications to query accurate distance and gradients [S1].

**GP Inference Formulas:**
*   **Latent Field Inference:**
    $$ \hat{o}(x^*) = k_{x^*X} (K_{XX} + \sigma_o^2 I)^{-1} 1 $$
    Where $k_{x^*X}$ is the kernel vector between test point $x^*$ and training points $X$, $K_{XX}$ is the kernel matrix of training points, $\sigma_o^2$ is noise variance, $I$ is identity matrix, and $1$ is a vector of ones [S1].
*   **Latent Field Uncertainty:**
    $$ \hat{u}(x^*) = k_{x^*x^*} + k_{x^*X} (K_{XX} + \sigma_o^2 I)^{-1} k_{Xx^*} $$
    Where $k_{x^*x^*}$ is the kernel value at $x^*$, and $k_{Xx^*}$ is the transpose of $k_{x^*X}$ [S1].
*   **Distance Field:**
    $$ \hat{d}(x^*) = -2l^2 \log (\hat{o}(x^*)) $$
    Where $l$ is the length scale [S1].
*   **Distance Uncertainty:**
    $$ \hat{v}(x^*) = \Lambda \hat{u}(x^*) \Lambda^\top, \quad \text{with } \Lambda = \frac{-l}{\sqrt{\hat{o}(x^*) - 2 \log (\hat{o}(x^*))}} $$
    [S1]
*   **Gradient Estimation:**
    $$ \nabla \hat{d}(x^*) = \nabla k_{x^*X} (K_{XX} + \sigma_o^2 I)^{-1} 1 $$
    Where $\nabla k_{x^*X}$ is the partial derivative of the kernel matrix with respect to $x$ [S1].
*   **Surface Properties Inference:**
    $$ \hat{c}_t(x^*) = k_{x^*X} (K_{XX} + \sigma_c^2 I)^{-1} c $$
    [S1]

**Global Consistency (Smooth Minimum):**
To handle discontinuities at leaf node boundaries without overlapping, use the smooth minimum function [S1]. Let $Q$ be the number of clustered GP nodes in the map [S1].
$$ \hat{d}(x^*) = \frac{\sum_{q=1}^Q \hat{d}_q(x^*) \exp(\lambda \hat{d}_q(x^*))}{\sum_{q=1}^Q \exp(\lambda \hat{d}_q(x^*))} $$
Where $\lambda = 100$ and $\hat{d}_q(x^*)$ is the distance inference from node $q$ [S1]. Gradients are averaged from the $Q$ nodes [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def squared_exponential_kernel(x1, x2, length_scale):
    """Compute SE kernel between vectors."""
    diff = x1 - x2
    return np.exp(-np.sum(diff**2) / (2 * length_scale**2))

def squared_exponential_kernel_matrix(X, length_scale):
    """Compute kernel matrix for training points X."""
    n = len(X)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            val = squared_exponential_kernel(X[i], X[j], length_scale)
            K[i, j] = val
            K[j, i] = val
    return K

def invert_matrix_safe(M, epsilon=1e-6):
    """Invert matrix with Tikhonov regularization."""
    return np.linalg.inv(M + epsilon * np.eye(M.shape[0]))

def voxelize_and_cluster(points, voxel_size=1.0):
    """Group points into leaf nodes by integer grid coordinates."""
    clusters = {}
    for p in points:
        key = tuple(np.floor(p / voxel_size).astype(int))
        if key not in clusters:
            clusters[key] = []
        clusters[key].append(p)
    return clusters

def get_voxel_centers(clusters):
    """Return centroid of each cluster."""
    centers = []
    for pts in clusters.values():
        centers.append(np.mean(pts, axis=0))
    return np.array(centers)

def ray_cast_to_voxels(sensor_origin, clusters, num_samples=10):
    """Generate testing points along rays from sensor origin to voxel centroids."""
    testing_points = []
    for pts in clusters.values():
        center = np.mean(pts, axis=0)
        direction = center - sensor_origin
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            continue
        norm_dir = direction / dist
        for t in np.linspace(0.1, dist, num_samples):
            testing_points.append(sensor_origin + t * norm_dir)
    return np.array(testing_points) if testing_points else np.empty((0, 3))

def find_closest_leaf(point, leaf_centers):
    """Return index of leaf node centroid closest to point."""
    dists = np.linalg.norm(leaf_centers - point, axis=1)
    return np.argmin(dists)

def marching_cubes(grid):
    """Extract zero-crossing isosurface from active voxels [G]."""
    # Standard marching cubes implementation [G]
    return np.array([]), np.array([]).reshape(0, 3)

class SimpleVDB:
    """Minimal OpenVDB-like grid for self-contained pseudocode."""
    def __init__(self):
        self.data = {}
        self.active_leaves = set()

    def get_mean(self, point):
        key = tuple(np.floor(point).astype(int))
        return self.data.get(key, {}).get('mean', 0.0)

    def get_var(self, point):
        key = tuple(np.floor(point).astype(int))
        return self.data.get(key, {}).get('var', 1.0)

    def set_mean(self, point, value):
        key = tuple(np.floor(point).astype(int))
        if key not in self.data:
            self.data[key] = {}
        self.data[key]['mean'] = value

    def set_var(self, point, value):
        key = tuple(np.floor(point).astype(int))
        if key not in self.data:
            self.data[key] = {}
        self.data[key]['var'] = value

    def mark_active(self, leaf_id):
        self.active_leaves.add(leaf_id)

    def get_active_leaves(self):
        return self.active_leaves

def vdb_gpdf_step(raw_points_sensor, properties_sensor, pose_sensor_to_world, global_vdb, voxel_size, length_scale, lambda_smooth):
    """
    One step of VDB-GPDF.
    raw_points_sensor: Nx3 array of points in sensor frame.
    properties_sensor: NxM array of surface properties (e.g., color, intensity).
    pose_sensor_to_world: 4x4 homogeneous transformation matrix.
    global_vdb: SimpleVDB instance.
    voxel_size: Float.
    length_scale: Float.
    lambda_smooth: Float (100).
    """
    # 1. Projection
    ones = np.ones((raw_points_sensor.shape[0], 1))
    points_h = np.hstack([raw_points_sensor, ones])
    points_world = (pose_sensor_to_world @ points_h.T).T[:, :3]

    # 2. Voxelization
    local_leaf_nodes = voxelize_and_cluster(points_world, voxel_size)
    leaf_centers = get_voxel_centers(local_leaf_nodes)

    # 3. Local GP Modeling
    l_gpdf_models = {}
    for leaf_id, voxels in local_leaf_nodes.items():
        X = np.array(voxels)
        c = properties_sensor[leaf_id]
        K_XX = squared_exponential_kernel_matrix(X, length_scale)
        K_inv = invert_matrix_safe(K_XX)
        l_gpdf_models[leaf_id] = {'X': X, 'K_inv': K_inv, 'c': c}

    # 4. Testing Points Generation
    sensor_origin = pose_sensor_to_world[:3, 3]
    testing_points = ray_cast_to_voxels(sensor_origin, local_leaf_nodes)

    # 5. Local Query and Fusion
    for x_star in testing_points:
        leaf_idx = find_closest_leaf(x_star, leaf_centers)
        leaf_id = tuple(np.floor(leaf_centers[leaf_idx]).astype(int))
        model = l_gpdf_models[leaf_id]
        X = model['X']
        K_inv = model['K_inv']

        k_xX = np.array([squared_exponential_kernel(x_star, x, length_scale) for x in X])
        ones_vec = np.ones(len(X))
        o_hat = k_xX @ K_inv @ ones_vec

        # Cap o_hat to prevent singularity in distance calculation
        o_hat = np.clip(o_hat, 1e-6, 1 - 1e-6)

        # Distance inference
        d_hat = -2 * length_scale**2 * np.log(o_hat)

        # Latent uncertainty
        k_xx = squared_exponential_kernel(x_star, x_star, length_scale)
        u_hat = k_xx + k_xX @ K_inv @ k_xX

        # Distance uncertainty
        denom = np.sqrt(o_hat - 2 * np.log(o_hat))
        Lambda = -length_scale / max(denom, 1e-6)
        v_hat = Lambda * u_hat * Lambda

        # Surface properties inference
        c_hat = k_xX @ K_inv @ model['c']

        # Fusion into Global VDB
        D_prev = global_vdb.get_mean(x_star)
        V_prev = global_vdb.get_var(x_star)

        # Standard weights
        alpha = v_hat / (V_prev + v_hat)
        beta = V_prev / (V_prev + v_hat)
        gamma = 1.0 / (1.0/V_prev + 1.0/v_hat)

        global_vdb.set_mean(x_star, alpha * d_hat + beta * D_prev)
        global_vdb.set_var(x_star, gamma)
        global_vdb.mark_active(leaf_id)

    # 6. Mesh Reconstruction
    zero_crossings, _ = marching_cubes(global_vdb)

    # 7. Global GP Modeling
    for leaf_id in global_vdb.get_active_leaves():
        # Train new GP for G-GPDF on zero_crossings in this leaf [G]
        pass

    return global_vdb, zero_crossings
```

## Operating characteristics
*   **Time Complexity:** Access complexity for GP clusters in OpenVDB is $O(1)$ on average [S1]. The method performs a ray-cast from the sensor origin to each voxel in the projected point cloud $Pv_i$ to generate testing points $Pt_i$, querying only voxels with previous surface measurements in the field of view [S1].
*   **Memory Complexity:** OpenVDB reduces CPU memory consumption by hierarchically allocating nodes, suitable for large-scale maps [S1].
*   **Performance:** Evaluated on CPU (Intel Core i5-1245U). Demonstrated superior efficiency and accuracy of the inferred distance field compared to state-of-the-art frameworks on large-scale datasets (Newer College, Mai City) [S1].
*   **Strengths:** Direct fusion on ESDF with uncertainty; handles dynamic changes implicitly; provides accurate distance, gradients, and surface properties; scalable to large indoor and outdoor scenes [S1].
*   **Limitations:** Distance uncertainty $\hat{v}(x^*)$ grows indefinitely away from the surface due to the non-linear reverting operation, though it remains valid close to the surface for fusion [S1]. Singularity in distance calculation if latent field $\hat{o}(x^*)$ is not capped [S1]. Discontinuities at leaf node boundaries handled by smooth minimum, which adds computational overhead for gradient averaging [S1].
*   **When to use:** Online incremental mapping of large-scale environments where accurate ESDF and surface properties are required for navigation, localization, and manipulation [S1].
*   **When not to use:** When GPU acceleration is required (implementation is CPU-only in the source) or when indefinite uncertainty growth away from the surface is unacceptable without post-processing [S1].

## Background
Implemented in C++ based on ROS1 with CPU only [S1]. Evaluated on Cow and Lady, Newer College, Mai City, and KITTI odometry 07 datasets [S1].

## Sources
[S1] VDB-GPDF: Online Gaussian Process Distance Field With VDB Structure, https://doi.org/10.1109/lra.2024.3505814, fetched 2026-10-26
