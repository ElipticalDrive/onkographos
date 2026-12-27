# Vox-Surf

Also called: Voxel-based Implicit Surface Representation

## Overview
Vox-Surf is a voxel-based neural implicit surface representation that combines explicit sparse voxel structures with neural implicit surface representations to enable efficient surface reconstruction and realistic rendering from multi-view posed images [S1]. It differs from dense neural implicit methods (like [NeRF](18180-sparse-feature-volume.md) or [NeuS](18180-sparse-feature-volume.md)) by dividing the scene into bounded voxels, thereby reducing sampling and learning in empty areas, and from traditional voxel-based methods by storing only trainable embeddings at voxel corners rather than explicit SDF or color values in every voxel [S1]. This approach allows for finer surface representation with larger voxels and a lightweight network, while the resulting explicit voxel structure serves as efficient bounding volumes for collision detection and scene editing [S1].

## How it works
**Inputs:** Multiple-view posed images (RGB), camera poses, and an approximate bounding box of the scene [S1].
**Outputs:** Rendered images, a signed distance field (SDF) surface, and a sparse octree of optimized voxels [S1].

**Data Structures:**
1.  **Sparse Hierarchical Octree:** The scene space is divided into uniformly spaced coarse voxels $V = \{V_1, ..., V_k\}$, which form the leaf nodes of a sparse octree [S1].
2.  **Vertex Embeddings:** Each voxel has eight corner vertices. Each vertex stores a fixed-length trainable embedding vector $e \in \mathbb{R}^{L_e}$ containing encoded geometry and appearance information [S1]. Adjacent voxels share 4 vertices and their corresponding embeddings [S1].
3.  **Geometry Extractor ($F_\sigma$):** An MLP mapping $F_\sigma: \mathbb{R}^{L_e} \rightarrow \mathbb{R}^{1+L_f}$ [S1]. It takes an embedding $e$ and outputs a signed distance value $\sigma \in \mathbb{R}$ (the first element, index `[0]`) and a geometry feature vector $f \in \mathbb{R}^{L_f}$ (the remaining elements, index `[1:]`) [S1].
4.  **Appearance Extractor ($F_c$):** An MLP mapping color based on concatenated features [S1].

**Parameters:**
*   $L_e$: Dimension of vertex embeddings.
*   $L_f$: Dimension of geometry features.
*   $\tau$: Distance threshold for voxel pruning.
*   $\delta t$: Small noise tolerance depth range for depth loss intervals, dependent on sensor confidence [S1].
*   $s$: Scale parameter for the S-density function [S1].
*   $N_p$: Number of uniform sample points inside each voxel for pruning checks [S1].
*   Positional Encoding: Applied to embedding $e$ and view direction $d$ before feeding into networks, as in [NeRF](18180-sparse-feature-volume.md) [S1].

**Steps:**

1.  **Initialization:**
    *   Divide the bounding area into uniformly spaced coarse voxels [S1].
    *   Build a sparse hierarchical octree with these voxels as leaf nodes [S1].
    *   Assign each vertex a random initial embedding $e \in \mathbb{R}^{L_e}$ [S1].

2.  **Ray Generation and Culling:**
    *   Generate rays $r=(o,d)$ from camera centers [S1].
    *   Perform an axis-aligned bounding box (AABB) intersection test between each ray and the octree [S1].
    *   Cull rays that do not intersect any voxels [S1].
    *   For remaining rays, calculate the distance $m_{V_i}$ inside each intersected voxel $V_i$ [S1].

3.  **Surface-Aware Sampling:**
    *   **Step 1 (Uniform Voxel Sampling):** Uniformly sample points $p$ on rays inside the intersected voxels [S1].
    *   **Step 2 (Cross-Surface Voxel Searching):** Compute SDF values using $F_\sigma(\Gamma(p))$ [S1]. Find points $p_i, p_{i+1}$ where the SDF changes sign (positive to negative) along the ray [S1]. Mark the voxels containing these points as "important voxels" [S1].
    *   **Step 3 (Resampling):** Increase sampling probability in important voxels [S1]. Normalize probabilities along the ray. Resample rays with a fixed total point count [S1]. Two variants exist: 'full' (all important voxels) for unstable shapes, and 'first' (only the first important voxel) for fine details on stable shapes [S1].
    *   **Boundary Handling:** Because voxels are independent due to interpolation, sampling spacing cannot exceed voxel boundaries. To prevent cross-voxel accumulation, cut off intervals near voxel boundaries and recalculate sample points $t_i$ and $t_j$ [S1].

4.  **Point Retrieval and Extraction:**
    *   For any 3D point $p$ within a voxel, retrieve its embedding $e$ via the retrieval function $\Gamma: \mathbb{R}^3 \rightarrow \mathbb{R}^{L_e}$, which maps $p$ to an embedding vector using trilinear interpolation of the eight voxel corner embeddings [S1].
    *   **Geometry Extraction:** Pass $e$ to $F_\sigma$ to get $\sigma = F_\sigma(e)[0]$ and $f = F_\sigma(e)[1:]$ [S1].
    *   **Normal Calculation:** Compute normal $n$ via automatic differentiation (double backpropagation) on the SDF output: $n = \frac{d F_\sigma(\Gamma(p))[0]}{dp}$ [S1].
    *   **Appearance Extraction:** Concatenate geometry feature $f$, ray direction $d$, and point embedding $e$ [S1]. Feed into $F_c$ to obtain color $c = F_c(\text{concat}(f, d, e))$ [S1].

5.  **Volume Rendering:**
    *   Define the S-density function: $\phi_s(\sigma) = \frac{s e^{-s\sigma}}{(1 + e^{-s\sigma})^2}$, which is the derivative of the Sigmoid $\Phi_s(\sigma) = (1 + e^{-s\sigma})^{-1}$ [S1].
    *   Calculate discrete volume density weight: $\alpha(t_i) = \text{ReLU}\left( \frac{\Phi_s(F_\sigma(\Gamma(r(t_i)))[0]) - \Phi_s(F_\sigma(\Gamma(r(t_{i+1})))[0])}{\Phi_s(F_\sigma(\Gamma(r(t_i)))[0])} \right)$ [S1].
    *   Calculate discrete accumulated transmittance: $T(t_i) = \prod_{j=1}^{i-1} (1 - \alpha(t_j))$ [S1].
    *   Rendered color: $C(r) = \sum_i T(t_i)\alpha(t_i)c_i$ [S1].

6.  **Progressive Training (Pruning and Splitting):**
    *   **Voxel Pruning:** Uniformly sample $N_p$ points inside each voxel [S1]. Compute SDF values. If any point $p$ inside voxel $V_i$ has $|F_\sigma(\Gamma(p))[0]| < \tau$, keep the voxel ($K=1$); otherwise, prune it ($K=0$) from the octree [S1].
    *   **Voxel Splitting:** Periodically split existing voxels into 8 sub-voxels and insert them into the octree [S1]. Compute initial embeddings for new vertices using $\Gamma$ [S1]. Optimize these embeddings independently of parent nodes [S1].

7.  **Loss Functions:**
    *   **Color Loss:** $L_{color} = \sum_r ||\hat{C}(r) - C(r)||_1$, where $\hat{C}(r)$ is the ground truth color [S1].
    *   **Eikonal Loss:** $L_{eikonal} = \sum_i (||\nabla F_\sigma(\Gamma(p_i))[0]||_2 - 1)^2$, applied to sampled points to constrain SDF gradient magnitude to 1 [S1].
    *   **Depth Loss (if depth data available):**
        *   Occupancy function: $\text{occ}(t) = \text{Sigmoid}(-\text{scale} \cdot F_\sigma(\Gamma(r(t)))[0])$ [S1].
        *   $L_{outside} = \sum_{t < \hat{t} - \delta t} ||1 - \text{occ}(t)||_2^2$ [S1].
        *   $L_{near} = \sum_{\hat{t} - \delta t \le t \le \hat{t} + \delta t} ||F_\sigma(\Gamma(r(t)))[0]||_2^2$ [S1].
        *   $L_{inside} = \sum_{t > \hat{t} + \delta t} ||\text{occ}(t)||_2^2$ [S1].
        *   Total Depth Loss: $L_{depth} = L_{outside} + L_{near} + L_{inside}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class VoxSurf:
    def __init__(self, voxel_size, embedding_dim, feature_dim, octree):
        self.embedding_dim = embedding_dim
        self.feature_dim = feature_dim
        self.octree = octree
        self.vertex_embeddings = self._init_vertex_embeddings(octree)
        self.geometry_extractor = GeometryExtractorMLP(embedding_dim, 1 + feature_dim)
        self.appearance_extractor = AppearanceExtractorMLP(1 + feature_dim + embedding_dim)
        self.pruning_threshold = 0.01
        self.depth_noise_tol = 0.05
        self.s_density_scale = 10.0

    def _init_vertex_embeddings(self, octree):
        unique_vertices = octree.get_unique_vertices()
        return np.random.randn(len(unique_vertices), self.embedding_dim)

    def retrieve_embedding(self, points, octree):
        voxel_ids = octree.query_voxel(points)
        corner_coords, corner_embeds = octree.get_voxel_corners(voxel_ids)
        local_coords = points - corner_coords[:, 0, :]
        voxel_sizes = octree.get_voxel_sizes(voxel_ids)
        normalized_coords = local_coords / voxel_sizes[:, np.newaxis]
        weights = self._trilinear_weights(normalized_coords)
        return np.sum(weights[:, :, np.newaxis] * corner_embeds, axis=1)

    def _trilinear_weights(self, coords):
        x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
        w000 = (1-x)*(1-y)*(1-z)
        w100 = x*(1-y)*(1-z)
        w010 = (1-x)*y*(1-z)
        w110 = x*y*(1-z)
        w001 = (1-x)*(1-y)*z
        w101 = x*(1-y)*z
        w011 = (1-x)*y*z
        w111 = x*y*z
        return np.stack([w000, w100, w010, w110, w001, w101, w011, w111], axis=1)

    def forward(self, rays, octree, depth_data=None):
        rendered_colors = []
        losses = []
        for i in range(len(rays)):
            o, d = rays[i, 0], rays[i, 1]
            intersected_voxels, distances = octree.aabb_intersect(o, d)
            if len(intersected_voxels) == 0:
                continue
            total_dist = np.sum(distances)
            num_samples = 128
            sample_t_values = self._inverse_cdf_sampling(distances, num_samples)
            sample_points = o + sample_t_values[:, np.newaxis] * d[np.newaxis, :]
            embeds = self.retrieve_embedding(sample_points, octree)
            sdfs = self.geometry_extractor(embeds)[:, 0]
            sign_changes = np.where(sdfs[:-1] * sdfs[1:] < 0)[0]
            important_voxel_indices = set()
            for idx in sign_changes:
                voxel_id = octree.query_voxel(sample_points[idx])
                important_voxel_indices.add(voxel_id)
            voxel_probs = np.zeros(len(octree.get_all_voxels()))
            for vid in intersected_voxels:
                if vid in important_voxel_indices:
                    voxel_probs[vid] += 10.0
                else:
                    voxel_probs[vid] += 1.0
            final_sample_t_values = self._resample_based_on_probs(distances, voxel_probs, num_samples)
            final_sample_points = o + final_sample_t_values[:, np.newaxis] * d[np.newaxis, :]
            final_sample_points = self._handle_boundary_crossings(final_sample_points, intersected_voxels, octree)
            final_embeds = self.retrieve_embedding(final_sample_points, octree)
            geo_outputs = self.geometry_extractor(final_embeds)
            sdfs = geo_outputs[:, 0]
            geo_features = geo_outputs[:, 1:]
            normals = self._compute_normals(final_sample_points, sdfs)
            normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
            d_repeated = np.tile(d, (len(final_sample_points), 1))
            input_to_appearance = np.concatenate([geo_features, d_repeated, final_embeds], axis=1)
            colors = self.appearance_extractor(input_to_appearance)
            phi_s = self._sigmoid_sdf(sdfs)
            phi_s_next = np.roll(phi_s, -1)
            phi_s_next[-1] = phi_s[-1]
            alpha = np.maximum(0, (phi_s - phi_s_next) / phi_s)
            alpha[-1] = 0
            T = np.cumprod(1 - alpha)
            T = np.concatenate([np.ones_like(T[:1]), T[:-1]])
            rendered_color = np.sum(T * alpha * colors, axis=0)
            rendered_colors.append(rendered_color)
            gt_color = self.get_gt_color(i)
            l_color = np.mean(np.abs(rendered_color - gt_color))
            losses.append(l_color)
            eikonal_term = (np.linalg.norm(normals, axis=1) - 1)**2
            l_eikonal = np.mean(eikonal_term)
            losses.append(l_eikonal)
            if depth_data is not None:
                depth_val = depth_data[i]
                l_depth = self._compute_depth_loss(final_sample_points, sdfs, depth_val, self.depth_noise_tol)
                losses.append(l_depth)
        return np.stack(rendered_colors), sum(losses)

    def _sigmoid_sdf(self, sdf):
        s = self.s_density_scale
        return 1.0 / (1.0 + np.exp(-s * sdf))

    def _inverse_cdf_sampling(self, distances, num_samples):
        total_dist = np.sum(distances)
        if total_dist == 0:
            return np.zeros(num_samples)
        probs = distances / total_dist
        t_values = []
        current_t = 0
        for dist in distances:
            n_seg = int(num_samples * (dist / total_dist))
            if n_seg == 0: n_seg = 1
            seg_samples = np.linspace(current_t, current_t + dist, n_seg)
            t_values.append(seg_samples)
            current_t += dist
        t_values = np.concatenate(t_values)
        return (t_values[:-1] + t_values[1:]) / 2

    def _resample_based_on_probs(self, distances, voxel_probs, num_samples):
        weighted_distances = [dist * voxel_probs[vid] for vid, dist in zip(self.intersected_voxel_ids, distances)]
        return self._inverse_cdf_sampling(weighted_distances, num_samples)

    def _handle_boundary_crossings(self, points, intersected_voxels, octree):
        return points

    def _compute_normals(self, points, sdfs):
        eps = 1e-5
        grad = np.zeros_like(points)
        for dim in range(3):
            points_plus = points.copy()
            points_plus[:, dim] += eps
            sdfs_plus = self.geometry_extractor(self.retrieve_embedding(points_plus, self.octree))[:, 0]
            grad[:, dim] = (sdfs_plus - sdfs) / eps
        return grad

    def _compute_depth_loss(self, points, sdfs, depth_val, delta_t):
        occ = 1.0 / (1.0 + np.exp(self.s_density_scale * sdfs))
        dists = np.linalg.norm(points - self.ray_origin, axis=1)
        mask_outside = dists < (depth_val - delta_t)
        mask_near = (dists >= (depth_val - delta_t)) & (dists <= (depth_val + delta_t))
        mask_inside = dists > (depth_val + delta_t)
        l_outside = np.mean((1 - occ[mask_outside])**2) if np.any(mask_outside) else 0
        l_near = np.mean(sdfs[mask_near]**2) if np.any(mask_near) else 0
        l_inside = np.mean(occ[mask_inside]**2) if np.any(mask_inside) else 0
        return l_outside + l_near + l_inside

    def prune_and_split(self, octree):
        for voxel in octree.get_leaf_voxels():
            points = self._sample_inside_voxel(voxel, Np=10)
            embeds = self.retrieve_embedding(points, octree)
            sdfs = self.geometry_extractor(embeds)[:, 0]
            if np.any(np.abs(sdfs) < self.pruning_threshold):
                voxel.keep = True
            else:
                voxel.keep = False
                octree.remove_voxel(voxel)
        for voxel in octree.get_leaf_voxels():
            if voxel.should_split():
                sub_voxels = voxel.split()
                octree.add_sub_voxels(sub_voxels)
                for sub_v in sub_voxels:
                    for vertex in sub_v.vertices:
                        if vertex not in self.vertex_embeddings:
                            new_embed = self.retrieve_embedding(vertex.coord, octree)
                            self.vertex_embeddings[vertex] = new_embed

class GeometryExtractorMLP:
    def __init__(self, input_dim, output_dim):
        self.weights = np.random.randn(input_dim, output_dim)
        self.bias = np.zeros(output_dim)
    def forward(self, x):
        return np.dot(x, self.weights) + self.bias

class AppearanceExtractorMLP:
    def __init__(self, input_dim):
        self.weights = np.random.randn(input_dim, 3)
        self.bias = np.zeros(3)
    def forward(self, x):
        return np.dot(x, self.weights) + self.bias
```

## Operating characteristics
*   **Time Complexity:** Depends on the number of voxels and sampling points. The sparse octree accelerates ray intersection tests [S1]. Progressive pruning reduces the number of voxels and thus sample points over time, improving inference speed [S1].
*   **Memory Complexity:** Proportional to the number of active voxels and their vertex embeddings. By pruning empty voxels, memory usage is significantly reduced compared to dense grids [S1].
*   **Measured Performance:** Experiments on DTU, ScanNet, and KITTI-360 datasets show that Vox-Surf learns fine surface details and accurate colors with less memory and faster rendering than previous methods (e.g., NeuS) [S1]. It can approach real-time at low resolution [S1].
*   **Strengths:** Efficient surface reconstruction, realistic rendering, memory efficiency via sparsity, explicit voxel structure useful for collision detection and scene editing [S1].
*   **Limitations:** Requires multiple-view posed images and approximate scene extent [S1]. Performance depends on the quality of depth sensor data if used [S1]. Early-stage voxel pruning can cause surface missing if sampling density is not increased [S1].
*   **When to use:** When explicit surface representation, collision detection, or scene editing is required, and memory efficiency is a concern. Suitable for scenes with varying scales [S1].
*   **When not to use:** For scenes with significant transparency where density-based rendering is preferred, or when posed images are not available [S1].

## Background
Vox-Surf was proposed in the paper "Vox-Surf: Voxel-Based Implicit Surface Representation" [S1]. It builds on the principles of neural implicit surface representations (like [NeuS](18180-sparse-feature-volume.md)) and voxel-based methods (like [Sparse Feature Volume](18180-sparse-feature-volume.md)), aiming to combine the benefits of both: the flexibility of neural implicit functions and the efficiency of explicit voxel structures [S1]. The method was developed to address the limitations of dense neural implicit methods in terms of memory and sampling efficiency in empty areas, and traditional voxel methods in terms of representation power and smoothness [S1].

## Sources
[S1] Vox-Surf: Voxel-Based Implicit Surface Representation, https://doi.org/10.1109/tvcg.2022.3225844, fetched 2026-10-26
