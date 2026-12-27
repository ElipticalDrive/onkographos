# Structured Neural Surface Representation

Also called: NeuOctree, Sparse Octree with Continuous Feature Field

## Overview
Structured Neural Surface Representation (NeuOctree) represents a 3D scene using a sparse octree of occupied leaf voxels, where each voxel stores eight corner features that form a continuous feature field via trilinear interpolation [S1, unofficial]. Unlike its parent method which stores explicit SDF and SH coefficients per node, NeuOctree uses a learnable decoder to predict surface attributes (position, normal, albedo) directly from this field, allowing the output to be consumed by a surface ray tracer without mesh extraction [S1, unofficial]. It distinguishes itself by enabling both per-object optimization and feedforward construction from point clouds, amortizing feature learning across objects [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
1. **Geometry:** A sparse octree structure containing only occupied leaf voxels [S1, unofficial].
2. **Features:** For each occupied voxel $v$, eight corner features $\{\mathbf{f}_{v,ijk}\}_{i,j,k \in \{0,1\}}$ [S1, unofficial].
3. **Ray:** A camera ray defined by origin and direction, traversing the octree [S1, unofficial].

**Outputs:**
1. **Surface Attributes:** For the first accepted ray-voxel intersection:
    * Position $\hat{\mathbf{p}}$ in world coordinates [S1, unofficial].
    * Normal $\mathbf{z}$ (normalized) [S1, unofficial].
    * Albedo $\mathbf{c} \in [0,1]^3$ [S1, unofficial].
    * Hit probability $h = \sigma(s_h)$ [S1, unofficial].
2. **Background:** If no candidate is accepted, return a background color/value [S1, unofficial].

### Data Structures
* **Octree:** Hierarchical structure. Only leaf nodes corresponding to occupied space are retained [S1, unofficial].
* **Voxel Feature Block:** A tensor of shape $(8, D)$, where $D$ is the feature dimension. Indices correspond to the 8 corners $(i,j,k) \in \{0,1\}^3$ [S1, unofficial].
* **Shared Vertex Features:** In the feedforward variant, features at geometric vertices shared by adjacent voxels are averaged to ensure continuity. In the per-object variant, unique vertex features are learned directly [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def trilinear_interpolation(features, q):
    """Interpolate feature from 8 corner features at local coordinate q in [0,1]^3."""
    w000 = (1 - q[0]) * (1 - q[1]) * (1 - q[2])
    w100 = q[0] * (1 - q[1]) * (1 - q[2])
    w010 = (1 - q[0]) * q[1] * (1 - q[2])
    w001 = (1 - q[0]) * (1 - q[1]) * q[2]
    w110 = q[0] * q[1] * (1 - q[2])
    w101 = q[0] * (1 - q[1]) * q[2]
    w011 = (1 - q[0]) * q[1] * q[2]
    w111 = q[0] * q[1] * q[2]
    weights = np.array([w000, w100, w010, w001, w110, w101, w011, w111])
    return np.dot(weights, features)

def decode_geometry_and_material(interpolated_feature, q, d, state):
    # [G] The sources do not provide the MLP architecture for G_theta and M_theta.
    # They are lightweight residual MLPs with shared weights across voxels and rays.
    # Inputs are concatenated and passed through the trained network.
    # (a, z, s_h) = G_theta(phi_v(q), q, d, state)
    # c = sigma(M_theta(phi_v(q), q, d, state))
    return a, z, s_h, c

def build_octree_from_points(point_cloud):
    """Constructs a sparse octree from a colored point cloud, retaining occupied leaf voxels."""
    # [G] The sources do not provide the octree construction algorithm.
    # Standard spatial indexing: voxelize points into a grid, build octree hierarchy, keep occupied leaves.
    octree = Octree()
    for point in point_cloud.points:
        voxel_idx = octree.insert(point.position)
        octree.set_color(voxel_idx, point.color)
        octree.set_offset(voxel_idx, point.position - octree.get_origin(voxel_idx))
        octree.set_norm_global(voxel_idx, point.position / np.linalg.norm(point.position))
    return octree

def octree_unet_forward(octree):
    """Processes sparse octree with octree convolutions, downsampling/upsampling, residual blocks, skip connections."""
    # [G] The sources do not provide the U-Net implementation details.
    # Standard sparse convolution network forward pass.
    features = {}
    for cell in octree.occupied_leaves:
        features[cell.id] = np.random.randn(8, 32) # Placeholder for network output shape
    return features

def average_shared_vertices(raw_slots, octree):
    """Averages feature slots that refer to the same geometric vertex across adjacent voxels."""
    # [G] The sources do not provide the vertex hashing/averaging implementation.
    # Hash each corner (voxel_idx, corner_index) to a global vertex ID.
    # Accumulate features per global ID, then average.
    vertex_features = {}
    for corner_idx in range(8):
        global_id = octree.get_global_vertex_id(corner_idx)
        if global_id not in vertex_features:
            vertex_features[global_id] = []
        vertex_features[global_id].append(raw_slots[corner_idx])
    averaged = np.zeros_like(raw_slots)
    for corner_idx in range(8):
        global_id = octree.get_global_vertex_id(corner_idx)
        averaged[corner_idx] = np.mean(vertex_features[global_id], axis=0)
    return averaged

def ray_box_intersection(ray_origin, ray_direction, voxel_origin, voxel_size):
    """Computes local entry and exit points for a ray intersecting an axis-aligned voxel."""
    inv_dir = 1.0 / ray_direction
    t_min = (voxel_origin - ray_origin) * inv_dir
    t_max = (voxel_origin + voxel_size - ray_origin) * inv_dir
    t1 = np.minimum(t_min, t_max)
    t2 = np.maximum(t_min, t_max)
    t_enter = np.max(t1)
    t_exit = np.min(t2)
    if t_enter > t_exit:
        return None, None
    p_in = ray_origin + t_enter * ray_direction
    p_out = ray_origin + t_exit * ray_direction
    return p_in, p_out

def render_ray(ray_origin, ray_direction, octree, voxel_features, threshold=0.5, max_refinement=3):
    """Render a single ray using NeuOctree traversal."""
    candidates = []
    for voxel_idx in octree.traverse(ray_origin, ray_direction):
        voxel_origin = octree.get_voxel_origin(voxel_idx)
        voxel_size = octree.get_voxel_size(voxel_idx)
        p_in, p_out = ray_box_intersection(ray_origin, ray_direction, voxel_origin, voxel_size)
        if p_in is None: continue
        p_in_local = (p_in - voxel_origin) / voxel_size
        p_out_local = (p_out - voxel_origin) / voxel_size
        candidates.append((voxel_idx, p_in_local, p_out_local))
        
    for voxel_idx, p_in_local, p_out_local in candidates:
        features = voxel_features[voxel_idx]
        d = p_out_local - p_in_local
        d_norm = np.linalg.norm(d)
        if d_norm == 0: continue
        d = d / d_norm
        
        q = p_in_local.copy()
        for _ in range(max_refinement):
            phi_v = trilinear_interpolation(features, q)
            a, z, s_h, c = decode_geometry_and_material(phi_v, q, d, state=None)
            h = 1.0 / (1.0 + np.exp(-s_h))
            
            if h > threshold:
                alpha = 1.0 / (1.0 + np.exp(-a[0]))
                p_hat_local = p_in_local + alpha * (p_out_local - p_in_local)
                voxel_origin = octree.get_voxel_origin(voxel_idx)
                voxel_size = octree.get_voxel_size(voxel_idx)
                p_hat_world = voxel_origin + p_hat_local * voxel_size
                return {"position": p_hat_world, "normal": z, "albedo": c, "hit_prob": h}
            
            q = np.clip((p_hat_local - p_in_local) / (p_out_local - p_in_local + 1e-8), 0.0, 1.0)
            
    return {"background": True}
```

### Steps and Formulas
1. **Octree Construction:** Construct an octree from the input point cloud. Retain only occupied leaf voxels [S1, unofficial].
2. **Feature Storage:** For each occupied voxel $v$, store eight corner features $\{\mathbf{f}_{v,ijk}\}_{i,j,k \in \{0,1\}}$ [S1, unofficial].
3. **Interpolation:** For a query at local coordinate $\mathbf{q} \in [0, 1]^3$, compute the interpolated feature $\phi_v(\mathbf{q})$:
    $$ \phi_v(\mathbf{q}) = \sum_{i,j,k \in \{0,1\}} w_{ijk}(\mathbf{q}) \mathbf{f}_{v,ijk} $$
    where $w_{ijk}$ are standard trilinear weights [S1, unofficial].
4. **Vertex Continuity:** Identify corner features shared by adjacent voxels as a single vertex feature [S1, unofficial].
    * **Per-object optimization:** Learn unique vertex features directly [S1, unofficial].
    * **Feedforward model:** Predict eight corner slots per voxel, then average slots referring to the same geometric vertex [S1, unofficial].
5. **Ray Query:** For a ray traversing voxel $v$, define local entry/exit points $\mathbf{p}_{\text{in}}, \mathbf{p}_{\text{out}}$ and local direction $\mathbf{d} = \text{norm}(\mathbf{p}_{\text{out}} - \mathbf{p}_{\text{in}})$ [S1, unofficial].
6. **Decoding:** Evaluate geometry branch $G_\theta$ and material branch $M_\theta$:
    $$ (\mathbf{a}, \mathbf{z}, s_h) = G_\theta(\phi_v(\mathbf{q}), \mathbf{q}, \mathbf{d}, \text{state}) $$
    $$ \mathbf{c} = \sigma(M_\theta(\phi_v(\mathbf{q}), \mathbf{q}, \mathbf{d}, \text{state})) $$
    where $\mathbf{a} \in \mathbb{R}^3$ parameterizes position, $\mathbf{z} \in \mathbb{R}^3$ is the normalized normal, $s_h$ is the hit logit, and $\sigma$ is the sigmoid function. The hit probability is $h = \sigma(s_h)$ and albedo is $\mathbf{c} \in [0,1]^3$ [S1, unofficial].
7. **Position Parameterization:**
    * **Segment-bounded variant:** The first component of $\sigma(\mathbf{a})$ gives $\alpha \in [0,1]$ [S1, unofficial].
        $$ \hat{\mathbf{p}} = \mathbf{p}_{\text{in}} + \alpha(\mathbf{p}_{\text{out}} - \mathbf{p}_{\text{in}}) $$
    * **Per-object geometry compression:** Uses ray-projection parameterization, projecting the predicted local point onto the current ray line. Restricted to the current segment if segment-bounded option is enabled [S1, unofficial].
8. **Octree Traversal:**
    * Enumerate intersections with occupied leaf voxels in front-to-back order [S1, unofficial].
    * For each candidate, evaluate the decoder [S1, unofficial].
    * Accept candidate if hit probability $h > \text{threshold}$ [S1, unofficial].
    * Select the first accepted candidate [S1, unofficial].
    * Convert local position to octree coordinates by adding voxel origin [S1, unofficial].
    * Return background if no candidate is accepted [S1, unofficial].
9. **Feedforward Construction:**
    * Build input octree from colored point cloud [S1, unofficial].
    * Attach point color, local point offset, normalized global coordinates to occupied cells [S1, unofficial].
    * Process with octree-based U-Net (Wang et al., 2017) using octree convolutions, downsampling/upsampling, residual blocks, skip connections [S1, unofficial].
    * Predict tensor with eight feature slots per occupied voxel [S1, unofficial].
    * Reshape and average shared slots to yield continuous field [S1, unofficial].
10. **Training Supervision:**
    * Unproject RGB-D images into camera rays [S1, unofficial].
    * For every occupied ray-voxel segment before the ground-truth surface, store hit label $m$, local intersection position, oriented normal, albedo [S1, unofficial].
    * Geometry terms are masked by ground-truth hit labels. In feedforward config, normalization is restricted to positive surface pairs [S1, unofficial].

### Loss Functions
The pointwise objective is:
$$ \mathcal{L}_{\text{PNCH}} = \mathcal{L}_p(\mathcal{P}) + \mathcal{L}_n(\mathcal{P}) + \lambda_h \mathcal{L}_{\text{hit}}(h, m) + \lambda_c \mathcal{L}_{\text{color}}(\mathbf{c}, \mathbf{c}^*; \mathcal{P}) $$
where:
* $\mathcal{L}_p, \mathcal{L}_n$ are position and normal reconstruction losses [S1, unofficial].
* $\mathcal{L}_{\text{hit}}$ is BCE (or class-balanced) [S1, unofficial].
* $\mathcal{L}_{\text{color}}$ is relative color reconstruction loss [S1, unofficial].
* $\mathcal{P}$ is positive surface pairs [S1, unofficial].
* $m$ is the hit label [S1, unofficial].

The total loss sums over recurrent stages $k$:
$$ \mathcal{L} = \sum_k w_k \left( \mathcal{L}_{\text{PNCH}}^{(k)} + \lambda_{\text{img}} \mathcal{L}_{\text{img}}^{(k)} + \lambda_{\text{topo}} \mathcal{L}_{\text{topo}}^{(k)} \right), \quad \sum_k w_k = 1 $$
where:
* $\mathcal{L}_{\text{img}}$ includes normal/albedo SSIM, smoothness, color constancy, detail-gradient, hit-topology regularizers [S1, unofficial].
* $\mathcal{L}_{\text{topo}}$ penalizes holes, floaters, boundary inconsistencies [S1, unofficial].
* Image terms are masked by valid surface pixels when configured [S1, unofficial].

### Parameters
* **Fourier Position Features:** Not used in reported configurations [S1, unofficial].
* **Threshold:** Hit probability threshold for accepting a candidate. Not given in the sources.
* **Loss Weights:** $\lambda_h, \lambda_c, \lambda_{\text{img}}, \lambda_{\text{topo}}, w_k$. Not given in the sources.

### Edge Cases and Pitfalls
* **Empty Segments:** In feedforward configuration, empty ray-voxel segments can dilute surface signal if not masked. Normalization is restricted to positive surface pairs [S1, unofficial].
* **Boundary Continuity:** If corner features are not shared/averaged correctly, interpolation will be discontinuous across voxel boundaries [S1, unofficial].
* **Ray-Local Parameterization:** The decoder predicts a surface intersection rather than a density level set. This requires careful handling of the segment-bounded constraint to ensure $\alpha \in [0,1]$ [S1, unofficial].

## Operating characteristics
* **Time Complexity:** Depends on octree traversal depth and number of occupied voxels intersected by rays. Adaptive refinement adds overhead but reduces samples needed per ray [S1, unofficial].
* **Memory Complexity:** Proportional to the number of occupied voxels and feature dimension. Sparse octree allows skipping empty space, reducing memory compared to dense grids [S1, unofficial].
* **Strengths:**
    * Direct surface output without mesh extraction [S1, unofficial].
    * Amortizable feature construction (feedforward) [S1, unofficial].
    * Continuous feature field ensures smooth interpolation [S1, unofficial].
    * Efficient traversal of empty space [S1, unofficial].
* **Limitations:**
    * Requires careful handling of vertex sharing for continuity [S1, unofficial].
    * Performance depends on octree construction quality [S1, unofficial].
    * Feedforward model requires training a U-Net, which may be complex to set up [S1, unofficial].
* **When to Use:** When high-quality surface rendering is needed without mesh extraction, or when amortizing feature learning across many objects is beneficial [S1, unofficial].
* **When Not to Use:** When explicit mesh geometry is required, or when memory constraints are extremely tight and sparse octree overhead is prohibitive [S1, unofficial].

## Background
* **Origin:** The method is described in "Neural Explicit Shape Representation" [S1, unofficial].
* **History:** It builds upon hierarchical and sparse grid representations, specifically extending octree-based implicit surface representations by using a continuous feature field and a ray-query decoder [S1, unofficial].
* **Usage:** Used for neural explicit shape representation, enabling feedforward construction from point clouds and per-object optimization [S1, unofficial].

## Sources
[S1] Neural Explicit Shape Representation, https://doi.org/10.48550/arxiv.2610.38441, fetched 2026-11-04 (unofficial)
