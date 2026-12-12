# Neural Adaptive Tomography (NeAT)


## Overview
Neural Adaptive Tomography (NeAT) is an adaptive, hierarchical neural rendering pipeline for multi-view inverse rendering, designed specifically for the tomographic reconstruction of semi-transparent volumometric scenes from X-ray images [S1]. It solves the problem of reconstructing 3D geometry from ill-posed geometric configurations (sparse views or limited angular coverage) by combining an adaptive explicit octree representation with neural features in leaf nodes [S1]. Unlike purely implicit representations or hybrid methods like ACORN, NeAT uses a purely explicit hierarchical structure optimized via differentiable volume rendering, achieving superior reconstruction quality and compute times for tomographic tasks where samples are widely scattered [S1].

## How it works
**Inputs:** A set of X-ray input images (projection images), initial camera poses (source/detector positions and orientations), and an initial reference image $I_0$ representing the illumination pattern without an object [S1].
**Outputs:** A reconstructed 3D volume represented as a sparse octree with neural features, along with self-calibrated geometric parameters (camera poses) and photometric parameters (reference image $I_0$, per-view exposure multipliers) [S1].

**Data Structures:**
1.  **Sparse Octree:** A hierarchical spatial partitioning of the 3D scene bounding box [S1].
    *   **Internal Nodes:** Define the hierarchy [S1].
    *   **Leaf Nodes:** Each leaf node contains a uniform grid of neural features [S1]. A leaf node can be "empty" (no features stored) or "active" (contains features) [S1].
    *   **Feature Vector:** Each cell in the leaf node's uniform grid stores a feature vector $f_n$ [S1].
2.  **Decoder Network:** A small neural network that maps a feature vector to a scalar density value $\mu$ [S1].
3.  **Photometric Calibration Parameters:**
    *   $I_0(p)$: A spatially varying reference image (same resolution as input images) [S1].
    *   $E_i$: A scalar per-view capture energy/exposure multiplier [S1].

**Numbered Steps:**

1.  **Ray Generation:** For each pixel $p$ in each input image $i$, generate a ray $r_p(t)$ originating from the X-ray source and passing through the pixel center on the detector plane [S1]. The ray is parameterized by $t$, with near bound $t_n$ and far bound $t_f$ defined by the scene bounding box [S1].
2.  **Ray-Octree Intersection:** Compute the intersection of ray $r_p$ with the sparse octree [S1]. Identify the sequence of leaf nodes traversed by the ray [S1].
3.  **Neural Volume Sampling:** For each segment of the ray within a leaf node $n$: Determine the position $x$ along the ray segment [S1]. Retrieve the feature vector $f_n$ from the leaf node's uniform grid at position $x$ using trilinear interpolation of the surrounding grid cells [S1].
4.  **Density Decoding:** Pass the interpolated feature vector $f_n$ through the decoder network $\Phi$ to obtain the attenuation coefficient (density) $\mu(x)$:
    $$ \mu(x) = \Phi(f_n) $$
    [S1]
5.  **Volume Rendering (Integration):** Compute the estimated ray integral (transmission) for pixel $p$ using the discrete approximation of the Beer-Lambert Law [S1]. The estimated ray integral $I'_p(p)$ is calculated as:
    $$ I'_p(p) = \exp \left( - \int_{t_n}^{t_f} \mu(r_p(t)) dt \right) $$
    [S1] The source defines the final pixel intensity model in Eq. 1, but the loss function in Eq. 6 compares $I'_p(p)$ (estimated ray integral) to measured intensity [S1].
6.  **Photometric Calibration:** Apply the photometric calibration module to produce the final estimated pixel intensity $\hat{I}(p)$:
    $$ \hat{I}(p) = E_i \cdot I_0(p) \cdot I'_p(p) $$
    where $I_0(p)$ is the reference image intensity at pixel $p$, and $E_i$ is the per-view exposure multiplier [S1].
7.  **Loss Computation:** Compute the total loss $L_{total}$ for the current batch of pixels:
    $$ L_{total} = \sum_p ||I(p) - I'_p(p)||^2 + \lambda_{tv} L_{tv} + \lambda_{bc} L_{bc} $$
    where $I(p)$ is the measured image intensity, and $\lambda_{tv}$ and $\lambda_{bc}$ are hyperparameters [S1].
8.  **Regularization:**
    *   **Total Variation (TV) Loss:** Compute $L_{tv}$ on the feature vectors (preferred for speed and quality):
        $$ L_{tv} = L^{(1)}_{tv} = \sum_n \|\nabla f_n\|_1 $$
        where the sum is over all leaf nodes $n$, and $\nabla f_n$ denotes the spatial gradient of the feature vectors within the node's grid [S1].
    *   **Boundary Consistency (BC) Loss:** Minimize feature error on the boundary surface $\Lambda_{bc}$ between neighboring octree nodes $n$ and $m$:
        $$ L_{bc} = \sum_{(n,m) \in N} \sum_{x \in \Lambda_{bc}} |f_n(x) - f_m(x)| $$
        where $N$ is the set of all pairs of neighboring nodes, and $x$ are points on the shared boundary [S1].
9.  **Optimization Update:** Update the neural features, decoder parameters, octree structure, and calibration parameters using gradient descent (e.g., Adam) based on the gradients of $L_{total}$ [S1].
10. **Octree Update (Adaptive Refinement):**
    *   Compute the volumetric error $E(n)$ for each node $n$:
        $$ E(n) = \rho_{max}(n) \cdot \sum_{(p,t_n,t_f) \in \Omega_n} ||I(p) - \tilde{I}(p)||^2 $$
        where $\Omega_n$ is the set of samples passing through node $n$, and $\rho_{max}(n)$ is the maximum density in node $n$ [S1].
    *   Solve a mixed-integer program (MIP) to determine the optimal octree structure (splitting nodes with high error, merging/emptying nodes with low error) [S1].
    *   Remove empty leaf nodes from the tree [S1].

**Parameters:**
*   $\lambda_{bc}$: Boundary Consistency regularizer strength. Typical value: 0.01 [S1].
*   $\lambda_{tv}$: Total Variation regularizer strength. Typical value: 0.00002 for sparse view problems, 0.00010 for limited angle problems [S1].

**Edge Cases and Pitfalls:**
*   **Block-like Artifacts:** If the Boundary Consistency regularizer ($L_{bc}$) is disabled, block-like artifacts appear at boundaries between neighboring octree nodes, especially with few images [S1].
*   **Reference Image Validity:** Adding or removing the object from the setup can disturb the validity of the reference image $I_0$, causing reconstruction artifacts [S1].
*   **Computing Time:** Existing neural inverse rendering frameworks suffer from long computing times [S1]. NeAT addresses this by using an explicit hierarchical representation, achieving superior reconstruction times compared to purely implicit or hybrid methods like ACORN [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def trilinear_interpolate(grid, pos, bounds):
    """Trilinear interpolation of feature vector from a uniform grid."""
    # Normalize position to grid coordinates [0, grid_size-1]
    grid_size = grid.shape[0]
    min_b, max_b = bounds[:3], bounds[3:]
    u = (pos[0] - min_b[0]) / (max_b[0] - min_b[0]) * (grid_size - 1)
    v = (pos[1] - min_b[1]) / (max_b[1] - min_b[1]) * (grid_size - 1)
    w = (pos[2] - min_b[2]) / (max_b[2] - min_b[2]) * (grid_size - 1)
    
    x0, y0, z0 = np.floor([u, v, w]).astype(int)
    x1, y1, z1 = np.ceil([u, v, w]).astype(int)
    x0, x1 = np.clip(x0, 0, grid_size-1), np.clip(x1, 0, grid_size-1)
    y0, y1 = np.clip(y0, 0, grid_size-1), np.clip(y1, 0, grid_size-1)
    z0, z1 = np.clip(z0, 0, grid_size-1), np.clip(z1, 0, grid_size-1)
    
    q00 = grid[x0, y0, z0] * (1 - u + x0) * (1 - v + y0) * (1 - w + z0)
    q10 = grid[x1, y0, z0] * (u - x0) * (1 - v + y0) * (1 - w + z0)
    q01 = grid[x0, y1, z0] * (1 - u + x0) * (v - y0) * (1 - w + z0)
    q11 = grid[x1, y1, z0] * (u - x0) * (v - y0) * (1 - w + z0)
    q001 = grid[x0, y0, z1] * (1 - u + x0) * (1 - v + y0) * (w - z0)
    q101 = grid[x1, y0, z1] * (u - x0) * (1 - v + y0) * (w - z0)
    q011 = grid[x0, y1, z1] * (1 - u + x0) * (v - y0) * (w - z0)
    q111 = grid[x1, y1, z1] * (u - x0) * (v - y0) * (w - z0)
    
    return q00 + q10 + q01 + q11 + q001 + q101 + q011 + q111

def decode_density(feature_vector, decoder_weights, decoder_bias):
    """Small decoder network mapping feature vector to density."""
    return np.dot(decoder_weights, feature_vector) + decoder_bias

def render_pixel(ray_origin, ray_direction, octree_nodes, decoder_weights, decoder_bias, 
                 reference_image, exposure_multiplier, pixel_coords, bounds):
    """Render a single pixel using differentiable volume rendering."""
    density_sum = 0.0
    for node in octree_nodes:
        t_start, t_end = node.intersect_segment(ray_origin, ray_direction)
        if t_end <= t_start:
            continue
        num_samples = 10
        step_size = (t_end - t_start) / num_samples
        for i in range(num_samples):
            t = t_start + (i + 0.5) * step_size
            position = ray_origin + ray_direction * t
            feature_vector = trilinear_interpolate(node.grid, position, node.bounds)
            density = decode_density(feature_vector, decoder_weights, decoder_bias)
            density_sum += density * step_size
            
    transmission = np.exp(-density_sum)
    I0 = reference_image[pixel_coords]
    estimated_intensity = exposure_multiplier * I0 * transmission
    return estimated_intensity

def compute_loss(measured_intensity, estimated_intensity, octree, lambda_tv, lambda_bc):
    """Compute total loss including MSE, TV, and BC regularizers."""
    mse_loss = np.mean((measured_intensity - estimated_intensity) ** 2)
    
    tv_loss = 0.0
    for node in octree.leaf_nodes:
        grad_f = np.gradient(node.grid, axis=(0, 1, 2))
        tv_loss += np.sum(np.abs(grad_f))
    tv_loss *= lambda_tv
    
    bc_loss = 0.0
    for n, m in octree.neighboring_pairs:
        boundary_features_n = n.grid.get_boundary_features()
        boundary_features_m = m.grid.get_boundary_features()
        bc_loss += np.sum(np.abs(boundary_features_n - boundary_features_m))
    bc_loss *= lambda_bc
    
    total_loss = mse_loss + tv_loss + bc_loss
    return total_loss

def update_octree(octree, measured_intensity, estimated_intensity, decoder_weights, decoder_bias):
    """Update octree structure based on volumetric error."""
    for node in octree.leaf_nodes:
        node_error = 0.0
        max_density = 0.0
        for ray_sample in node.samples:
            mse = (measured_intensity[ray_sample.pixel] - estimated_intensity[ray_sample.pixel]) ** 2
            node_error += mse
            density = decode_density(ray_sample.feature_vector, decoder_weights, decoder_bias)
            max_density = max(max_density, density)
        node.volumetric_error = max_density * node_error
        
    octree.solve_mip()
    octree.remove_empty_nodes()
```

## Subtopics

### [Visual Error Tomography (VET)](19194-visual-error-tomography-vet.md)
Visual Error Tomography (VET) is a technique for identifying and filling geometrically deficient regions in a 3D point cloud by lifting 2D rendering error maps into 3D space using computed tomography. It solves the problem of incomplete geometry in semi-transparent volumetric scenes by reconstructing a volumetric model of visual error and spawning new points in high-error regions, distinguishing itself from traditional point-growing methods by effectively handling large-scale holes and thin structures without generating unnecessary points.

## Operating characteristics
**Time and Memory Complexity:**
*   NeAT achieves reconstruction times far superior to existing neural inverse rendering methods, which suffer from very long computing times [S1].
*   The purely explicit hierarchical representation outperforms purely implicit and hybrid explicit-implicit representations (like ACORN) in compute time for tomographic settings [S1].
*   Memory usage is determined by the sparse octree structure, which adapts to the scene complexity, storing neural features only in leaf nodes that contain geometry [S1].

**Measured Performance:**
*   NeAT shows improved reconstruction quality compared to state-of-the-art tomographic reconstruction methods, while matching their performance [S1].
*   In tomographic settings with sparse views or limited angles, NeAT outperforms ACORN in both quality and compute time [S1].

**Strengths and Limitations:**
*   **Strengths:** Adaptive hierarchical representation, efficient differentiable rendering, self-calibration of geometry and photometry, handles ill-posed configurations (sparse/limited angle views) [S1].
*   **Limitations:** Requires careful tuning of regularization parameters ($\lambda_{tv}, \lambda_{bc}$) [S1]. Block-like artifacts can occur if BC is disabled [S1]. Reference image $I_0$ must be optimized to avoid artifacts from setup changes [S1].

**When to Use:**
*   Use NeAT for tomographic reconstruction of semi-transparent volumetric scenes from X-ray images, especially when the geometric configuration is ill-posed (sparse views or limited angular coverage) [S1].
*   Use when high reconstruction quality and fast compute times are required compared to purely implicit neural methods [S1].

**When Not to Use:**
*   Not suitable for opaque scenes where NeRF-like methods might be more appropriate, as NeAT is specifically tuned for tomographic reconstruction with widely scattered samples [S1].

## Background
Neural Adaptive Tomography (NeAT) was introduced by Darius Rückert, Yuanhao Wang, Rui Li, Ramzi Idoughi, and Wolfgang Heidrich from KAUST and the University of Erlangen-Nuremberg [S1]. It is the first adaptive, hierarchical neural rendering pipeline for multi-view inverse rendering, specifically designed for tomographic reconstruction [S1]. The method builds on the principles of neural radiance fields and implicit neural representations but adapts them for the tomographic setting by using an explicit octree structure with neural features in leaf nodes [S1]. It addresses the limitations of existing neural inverse rendering frameworks, which suffer from long computing times and are not well-suited for the scattered sample distribution in tomography [S1].

## Sources
[S1] NeAT: Neural Adaptive Tomography, https://doi.org/10.48550/arxiv.2202.02171, fetched 2026-10-26
