# Neural Adaptive Tomography (NeAT)
## Overview
Neural Adaptive Tomography (NeAT) is an adaptive, hierarchical neural rendering pipeline for multi-view inverse rendering, designed specifically for the tomographic reconstruction of semi-transparent volumometric scenes from X-ray images [S1]. It solves the problem of reconstructing 3D geometry from ill-posed geometric configurations (such as sparse views or limited angular coverage) by combining an adaptive explicit octree representation with neural features stored in leaf nodes [S1]. Unlike purely implicit representations or hybrid methods like ACORN, NeAT uses an adaptive explicit octree representation with neural features in leaf nodes, optimized via differentiable volume rendering, which yields superior reconstruction quality and significantly faster compute times for tomographic tasks where samples are widely scattered [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $M$ X-ray projection images $I_m(p)$ for $m=1 \dots M$, where $p$ denotes pixel coordinates. Initial estimates of camera poses (source and detector positions/orientations) and a reference image $I_0(p)$ representing the source intensity without the object [S1].
*   **Outputs:** A reconstructed 3D attenuation field $\mu(\mathbf{x})$, refined camera poses, and refined photometric parameters (reference image and per-view exposure multipliers) [S1].

**Data Structures:**
The scene is represented as a sparse octree [S1].
*   **Octree Nodes:** Each node has a spatial bounding box [S1].
*   **Leaf Nodes:** A leaf node is either empty or contains a uniform 3D grid of neural features [S1].
*   **Neural Features:** Each cell in the leaf node's grid stores a feature vector $\mathbf{f} \in \mathbb{R}^k$ (dimension $k$ is a hyperparameter, typically small) [S1].
*   **Decoder:** A small neural network (MLP) $\Phi$ that maps the feature vector to a scalar density value: $\mu = \Phi(\mathbf{f})$ [S1].
*   **Exact layouts and bit packing:** Not given in the sources [S1].

**Numbered Steps:**
1.  **Ray Generation:** For each pixel $p$ in each input image $m$, generate a ray $r_p(t) = \mathbf{o}_m + t \mathbf{d}_m$, where $\mathbf{o}_m$ is the X-ray source position and $\mathbf{d}_m$ is the direction towards the pixel center [S1].
2.  **Ray-Octree Intersection:** Compute the intersection interval $[t_n, t_f]$ of the ray with the scene bounding box. Traverse the octree to identify all leaf nodes intersected by the ray within this interval [S1].
3.  **Sampling:** Sample points along the ray within the intersected leaf nodes. For a point $\mathbf{x}$ inside a leaf node, query the neural features by trilinearly interpolating the feature vectors of the 8 surrounding grid cells in that leaf node to obtain $\mathbf{f}(\mathbf{x})$ [S1].
4.  **Decoding:** Pass the interpolated feature vector through the decoder network to obtain the local attenuation coefficient: $\mu(\mathbf{x}) = \Phi(\mathbf{f}(\mathbf{x}))$ [S1].
5.  **Integration (Volume Rendering):** Compute the estimated transmission for pixel $p$ in image $m$ using the discrete approximation of the Beer-Lambert law:
    $$ \tilde{I}_m(p) = I_0(p) \cdot E_m \cdot \exp \left( - \sum_{i=1}^{N_p} \mu(\mathbf{x}_i) \Delta t_i \right) $$
    where $I_0(p)$ is the spatially varying source intensity (reference image) [S1], $E_m$ is a per-view exposure multiplier representing different exposure times [S1], $\mathbf{x}_i$ are the sample points along the ray, $\Delta t_i$ is the step size at sample $i$, and $N_p$ is the number of samples along the ray [S1].
6.  **Loss Computation:** Calculate the total loss $L_{total}$ (see Formulas below) [S1].
7.  **Optimization:** Update the neural features in all leaf nodes, the decoder parameters $\Phi$, the octree structure, and the calibration parameters (poses, $I_0$, $E_m$) using gradient descent (e.g., Adam) [S1].
8.  **Octree Update:** Periodically during optimization, compute the volumetric error for each node and refine the octree structure (splitting high-error nodes, removing empty nodes) [S1].

**Formulas:**
*   **Image Formation Model:**
    $$ \hat{I}_m(p) = \hat{I}_0(p) \exp \left( - \int_{t_n}^{t_f} \mu(r_p(t)) dt \right) $$
    Approximated by the discrete sum in Step 5 [S1].
*   **Total Loss:**
    $$ L_{total} = \sum_{m=1}^{M} \sum_{p} || I_m(p) - \tilde{I}_m(p) ||^2 + \lambda_{tv} L_{tv} + \lambda_{bc} L_{bc} $$
    where $I_m(p)$ is the measured intensity, $\tilde{I}_m(p)$ is the estimated intensity, and $\lambda_{tv}, \lambda_{bc}$ are hyperparameters [S1].
*   **Total Variation (TV) Loss:**
    Computed on the feature vectors (preferred for speed and quality):
    $$ L_{tv} = \sum_{n \in \text{Leaves}} \sum_{\mathbf{x} \in \text{Grid}_n} \| \nabla \mathbf{f}(\mathbf{x}) \|_1 $$
    where $\nabla \mathbf{f}$ denotes the spatial gradient of the feature vector within the leaf node's uniform grid [S1].
    *(Alternative, slower variant on decoded densities: $L_{tv} = \sum_{n} \sum_{\mathbf{x}} \| \nabla \Phi(\mathbf{f}(\mathbf{x})) \|_1$)* [S1].
*   **Boundary Consistency (BC) Loss:**
    Minimizes feature discontinuity between neighboring octree nodes $n$ and $m$:
    $$ L_{bc} = \sum_{(n,m) \in N} \sum_{\mathbf{x} \in \Lambda_{bc}} | \mathbf{f}_n(\mathbf{x}) - \mathbf{f}_m(\mathbf{x}) | $$
    where $N$ is the set of neighboring node pairs, and $\Lambda_{bc}$ is the boundary surface between nodes $n$ and $m$ where features are duplicated [S1].
*   **Volumetric Error for Octree Update:**
    To determine which nodes to split or prune:
    $$ E(n) = \rho_{max}(n) \cdot \sum_{(p, t_n, t_f) \in \Omega_n} || I_m(p) - \tilde{I}_m(p) ||^2 $$
    where $\Omega_n$ is the set of all ray samples passing through node $n$, and $\rho_{max}(n) = \max_{\mathbf{x} \in \Omega_n} \mu(\mathbf{x})$ is the maximum density in node $n$ [S1].

**Parameters:**
*   $\lambda_{bc}$: Boundary Consistency strength. Typical value: $0.01$ [S1].
*   $\lambda_{tv}$: Total Variation strength. Typical value: $0.00002$ for sparse view problems, $0.00010$ for limited angle problems [S1].
*   Feature vector dimension $k$: Not given in the sources [S1].
*   Decoder network architecture: Not given in the sources (described as "small") [S1].

**Pitfalls and Edge Cases:**
*   **Block Artifacts:** Without the Boundary Consistency regularizer ($L_{bc}$), block-like artifacts appear at boundaries between neighboring octree nodes, especially when few images are used [S1].
*   **Reference Image Validity:** Adding or removing the object from the setup can disturb the validity of the reference image $I_0$, causing reconstruction artifacts [S1].
*   **Computational Cost:** While faster than purely implicit methods, tomographic reconstruction remains computationally intensive [S1].
*   **Sparse Views:** Underdetermined problems (sparse views) require careful tuning of $\lambda_{tv}$ to prevent overfitting and noise amplification [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def intersect_aabb(origin, direction, min_corner, max_corner):
    """Standard ray-AABB intersection. Returns (t_near, t_far) or None."""
    safe_dir = np.where(direction == 0, 1e-8, direction)
    t_min = (min_corner - origin) / safe_dir
    t_max = (max_corner - origin) / safe_dir
    t1 = np.minimum(t_min, t_max)
    t2 = np.maximum(t_min, t_max)
    t_near = np.max(t1)
    t_far = np.min(t2)
    if t_near > t_far or t_far < 0:
        return None
    return t_near, t_far

def trilinear_interpolate(grid, point):
    """Interpolate feature vector at point within a uniform 3D grid."""
    # Simplified for pseudocode; returns interpolated vector of shape (K,)
    return np.zeros(grid.shape[-1])

def compute_gradient(grid_features):
    """Computes L1 norm of spatial gradients on a 3D feature grid."""
    grad_x = np.abs(grid_features[1:, :, :, :] - grid_features[:-1, :, :, :])
    grad_y = np.abs(grid_features[:, 1:, :, :] - grid_features[:, :-1, :, :])
    grad_z = np.abs(grid_features[:, :, 1:, :] - grid_features[:, :, :-1, :])
    return np.sum(grad_x + grad_y + grad_z)

def neat_render(ray_origin, ray_direction, octree_nodes, decoder, reference_image, exposure_multiplier):
    t_near, t_far = intersect_aabb(ray_origin, ray_direction, octree_nodes.bbox_min, octree_nodes.bbox_max)
    if t_near is None:
        return 0.0

    optical_depth = 0.0
    leaf_nodes = [n for n in octree_nodes.leaves if intersect_aabb(ray_origin, ray_direction, n.bbox_min, n.bbox_max) is not None]

    for node in leaf_nodes:
        t_start, t_end = intersect_aabb(ray_origin, ray_direction, node.bbox_min, node.bbox_max)
        if t_start is None: continue

        num_samples = max(1, int((t_end - t_start) / node.step_size))
        for i in range(num_samples):
            t = t_start + (i + 0.5) * node.step_size
            point = ray_origin + t * ray_direction
            feature_vec = trilinear_interpolate(node.grid, point)
            density = decoder(feature_vec)
            optical_depth += density * node.step_size

    ref_intensity = reference_image.lookup(ray_origin, ray_direction)
    return ref_intensity * exposure_multiplier * np.exp(-optical_depth)

def compute_loss(measured_images, octree_nodes, decoder, reference_image, exposures, poses, lambda_tv, lambda_bc):
    total_loss = 0.0
    tv_loss = 0.0
    bc_loss = 0.0

    for m, (image, pose) in enumerate(zip(measured_images, poses)):
        for p in image.pixels:
            ray_origin = pose['origin']
            ray_direction = pose['direction']
            estimated = neat_render(ray_origin, ray_direction, octree_nodes, decoder, reference_image, exposures[m])
            total_loss += (image[p] - estimated) ** 2

    for node in octree_nodes.leaves:
        if not node.is_empty:
            tv_loss += compute_gradient(node.grid.features)

    for n1, n2 in octree_nodes.get_neighboring_leaf_pairs():
        boundary_points = n1.get_boundary_surface(n2)
        for x in boundary_points:
            f1 = trilinear_interpolate(n1.grid, x)
            f2 = trilinear_interpolate(n2.grid, x)
            bc_loss += np.sum(np.abs(f1 - f2))

    return total_loss + lambda_tv * tv_loss + lambda_bc * bc_loss

def update_octree(measured_images, octree_nodes, decoder, reference_image, exposures, poses):
    node_errors = {node: 0.0 for node in octree_nodes.leaves}

    for m, (image, pose) in enumerate(zip(measured_images, poses)):
        for p in image.pixels:
            ray_origin = pose['origin']
            ray_direction = pose['direction']
            leaf_nodes = [n for n in octree_nodes.leaves if intersect_aabb(ray_origin, ray_direction, n.bbox_min, n.bbox_max) is not None]
            full_estimated = neat_render(ray_origin, ray_direction, octree_nodes, decoder, reference_image, exposures[m])
            error = (image[p] - full_estimated) ** 2

            for node in leaf_nodes:
                node_errors[node] += error

    for node, error_sum in node_errors.items():
        rho_max = node.get_max_density()
        node.volumetric_error = rho_max * error_sum

    octree_nodes.refine(node_errors)
```

## Subtopics

### [Visual Error Tomography (VET)](19194-visual-error-tomography-vet.md)
VET identifies and fills geometrically deficient regions in 3D point clouds by lifting 2D rendering error maps into 3D space using tomography. It differs from NeAT by focusing on point cloud refinement rather than direct volumetric reconstruction from X-rays, and by using error maps to spawn points rather than optimizing neural features in an octree.

## Operating characteristics
*   **Time Complexity:** Significantly faster than purely implicit neural representations (like standard NeRF) and hybrid methods (like ACORN) in tomographic settings [S1]. The explicit octree allows efficient culling of empty space and targeted sampling [S1].
*   **Memory Complexity:** Depends on the octree depth and leaf grid resolution [S1]. Sparse representation keeps memory low for empty regions [S1].
*   **Measured Performance:** Demonstrated on X-ray CT data (e.g., pepper dataset), achieving improved reconstruction quality and volumetric PSNR compared to state-of-the-art tomographic methods [S1].
*   **Scaling:** Scales better with high-resolution datasets and full 3D cone beam data than previous neural inverse rendering frameworks [S1].
*   **Strengths:** Handles ill-posed configurations (sparse views, limited angles); performs simultaneous geometric and photometric self-calibration; avoids block artifacts with BC loss; fast convergence [S1].
*   **Limitations:** Requires careful tuning of regularization parameters ($\lambda_{tv}, \lambda_{bc}$); sensitive to initial calibration; computational cost still higher than traditional filtered backprojection for well-posed problems [S1].
*   **When to Use:** Tomographic reconstruction from sparse or limited-angle X-ray projections; scenarios requiring self-calibration of camera poses and illumination; semi-transparent volumetric scenes [S1].
*   **When Not to Use:** Well-posed tomography with dense angular coverage where traditional methods are faster and sufficient; opaque scenes where simpler implicit representations might suffice without the overhead of octree management [S1].

## Background
Neural Adaptive Tomography (NeAT) was introduced by Darius Rückert, Yuanhao Wang, Rui Li, Ramzi Idoughi, and Wolfgang Heidrich from KAUST and the University of Erlangen-Nuremberg [S1]. It was published in 2022 (arXiv:2202.02171) [S1]. The method is the first adaptive, hierarchical neural rendering pipeline specifically designed for multi-view inverse rendering in tomography [S1]. It builds on the principles of Neural Radiance Fields (NeRF) and implicit neural representations but adapts them for the scattered sample nature of tomographic data, contrasting with methods like ACORN that rely on ground truth volume data for cell updates [S1].

## Sources
[S1] NeAT: Neural Adaptive Tomography, https://doi.org/10.48550/arxiv.2202.02171, fetched 2026-10-26
