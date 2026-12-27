# Baked Vertex Appearance via Multi-View Observation Fusion and Harmonic Filling


## Overview
A method to bake vertex colors for a mesh by fusing observations from multiple training views and harmonically filling unobserved regions [S1, unofficial]. It differs from direct NeRF querying by using a weighted fusion of rendered silhouettes and source image colors, followed by a Laplacian smoothing step to ensure color continuity in occluded or unseen areas [G].

## How it works
**Inputs:** A textured 3D mesh (vertices, faces, vertex normals), a set of training views (intrinsics, extrinsics, source RGBA images), a trained NeRF model (for rendering depth and silhouettes), and grid spacing (voxel size) for depth error calculation [S1, unofficial].
**Outputs:** `VertexAppearance` (per-vertex linear RGB color, observation status, count, and confidence) and `AppearanceBakeReport` (summary statistics of the baking process) [S1, unofficial].
**Data Structures:**
- `VertexAppearance`: `linear_rgb` (`float32[vertex_count, 3]`), `observed` (`bool[vertex_count]`), `observation_count` (`uint16[vertex_count]`), `confidence` (`float32[vertex_count]`) [S1, unofficial].
- `AppearanceBakeReport`: `schema_version` (`int`), `source_split` (`str`), `source_view_count` (`int`), `image_size` (`int`), `depth_tolerance_voxels` (`float`), `minimum_source_alpha` (`float`), `minimum_rendered_silhouette` (`float`), `minimum_facing_cosine` (`float`), `top_k` (`int`), `vertex_count` (`int`), `observed_vertex_count` (`int`), `observed_vertex_fraction` (`float`), `multiply_observed_vertex_fraction` (`float`) [S1, unofficial].
**Parameters:** `APPEARANCE_IMAGE_SIZE` (required resolution for appearance cameras, square), `APPEARANCE_TOP_K` (number of top-weighted observations retained per vertex for fusion), `DEPTH_TOLERANCE_VOXELS` (maximum allowed depth error in voxels for an observation to be accepted), `MIN_FACING_COSINE` (minimum cosine of the angle between vertex normal and view direction), `MIN_RENDERED_SILHOUETTE` (minimum rendered silhouette value), `MIN_SOURCE_ALPHA` (minimum source image alpha channel value) [S1, unofficial].
**Steps:**
1. Initialize `top_weights` (`float32[vertex_count, APPEARANCE_TOP_K]`) to `-inf`, `top_colors` (`float32[vertex_count, APPEARANCE_TOP_K, 3]`) to `0`, and `observation_count` (`uint16[vertex_count]`) to `0` [S1, unofficial].
2. For each `view_index` in the training split: render depth and silhouette using the NeRF model (`phi`) and spatial bounds [S1, unofficial]. Project mesh vertices to 2D pixels and compute ray distances to the camera center [S1, unofficial]. Determine valid pixels: inside image bounds and `camera_depth > 0.0` [S1, unofficial]. Compute facing cosine: dot product of vertex normals and normalized vector to camera [S1, unofficial]. Sample rendered depth and silhouette at projected pixel coordinates using bilinear sampling [S1, unofficial]. Compute `sampled_depth_normalized = sampled_depth / max(sampled_silhouette, 1e-6)` [S1, unofficial]. Load source RGBA image and map projected pixels to source image coordinates using center-pixel offset adjustment [S1, unofficial]. Sample source RGBA at mapped coordinates [S1, unofficial]. Compute depth error in voxels: `depth_error_voxels = abs(sampled_depth - ray_distance) / spacing` [S1, unofficial]. Accept vertex if: inside, `facing >= MIN_FACING_COSINE`, `sampled_silhouette >= MIN_RENDERED_SILHOUETTE`, `source_alpha >= MIN_SOURCE_ALPHA`, and `depth_error_voxels <= DEPTH_TOLERANCE_VOXELS` [S1, unofficial]. Convert accepted source RGB from sRGB to linear space [S1, unofficial]. Compute observation weight: `weight = square(facing) * square(source_alpha) * exp(-0.5 * (depth_error_voxels / DEPTH_TOLERANCE_VOXELS)^2)` [S1, unofficial]. Update top-K storage with `weight` and `linear_rgb`, incrementing `observation_count` on new observations [S1, unofficial].
3. Fuse colors: `positive_weights = max(top_weights, 0)`, `fused_color = sum(top_colors * positive_weights) / max(sum(positive_weights), 1e-8)`, `confidence = max(positive_weights)` [S1, unofficial].
4. Identify observed vertices (`observation_count > 0`) and retained vertices (`top_weights > 0`) [S1, unofficial].
5. For unconnected components with no observed vertices, assign fallback color as mean of all observed colors in the mesh [S1, unofficial]. For fillable vertices, solve Laplacian system: `laplacian @ solution = right_hand_side`, where `laplacian = diag(degree[unknown]) - adjacency[unknown][:, unknown]` and `right_hand_side = adjacency[unknown][:, known] @ result[known]` [S1, unofficial]. Solve linear system using Conjugate Gradient (CG) with preconditioner `diag(1/degree[unknown])` for each RGB channel [S1, unofficial]. Validate harmonic solution: raise error if `info != 0` or solution contains non-finite values [S1, unofficial]. Clip final filled colors to `[0.0, 1.0]` [S1, unofficial].
**Formulas:**
- Depth error: $E_d = \frac{|D_{\text{sampled}} - D_{\text{ray}}|}{\text{spacing}}$
- Observation weight: $w = f^2 \cdot \alpha^2 \cdot \exp\left(-0.5 \left(\frac{E_d}{\text{DEPTH\_TOLERANCE\_VOXELS}}\right)^2\right)$
- Fusion: $C_{\text{fused}} = \frac{\sum C_i \cdot \max(w_i, 0)}{\max(\sum \max(w_i, 0), 10^{-8})}$
- Laplacian system: $L \mathbf{x} = \mathbf{b}$, where $L = \text{diag}(\mathbf{d}_{\text{unk}}) - A_{\text{unk},\text{unk}}$ and $\mathbf{b} = A_{\text{unk},\text{known}} \mathbf{c}_{\text{known}}$
**Edge cases and pitfalls:** Division by zero in weight/fusion is guarded by `1e-6` and `1e-8` thresholds [S1, unofficial]. Disconnected components without observations are handled by a global mean fallback [S1, unofficial]. Non-finite solutions from the CG solver trigger an explicit error [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg
from dataclasses import dataclass

@dataclass
class VertexAppearance:
    linear_rgb: np.ndarray
    observed: np.ndarray
    observation_count: np.ndarray
    confidence: np.ndarray

@dataclass
class AppearanceBakeReport:
    schema_version: int
    source_split: str
    source_view_count: int
    image_size: int
    depth_tolerance_voxels: float
    minimum_source_alpha: float
    minimum_rendered_silhouette: float
    minimum_facing_cosine: float
    top_k: int
    vertex_count: int
    observed_vertex_count: int
    observed_vertex_fraction: float
    multiply_observed_vertex_fraction: float

def bake_vertex_appearance(mesh, training_views, spacing, params):
    vertex_count = mesh.vertices.shape[0]
    top_k = params['APPEARANCE_TOP_K']
    top_weights = np.full((vertex_count, top_k), -np.inf, dtype=np.float32)
    top_colors = np.zeros((vertex_count, top_k, 3), dtype=np.float32)
    observation_count = np.zeros(vertex_count, dtype=np.uint16)
    adjacency, degree = _build_adjacency(mesh)
    
    for view in training_views:
        # Render depth and silhouette using the trained NeRF model (phi) and spatial bounds [S1, unofficial].
        depth_map, silhouette_map = _render_neus_silhouette(view)
        projected_coords, ray_distances = _project_vertices(mesh, view)
        valid_mask = _is_valid_pixel(projected_coords, depth_map, view['image_size'])
        view_direction = _get_view_direction(mesh.vertices, view)
        facing_cosine = np.sum(mesh.normals * view_direction, axis=1)
        sampled_depth = _bilinear_sample(depth_map, projected_coords)
        sampled_silhouette = _bilinear_sample(silhouette_map, projected_coords)
        sampled_depth_normalized = sampled_depth / np.maximum(sampled_silhouette, 1e-6)
        source_rgba = view['rgba_image']
        mapped_coords = _map_to_source_image(projected_coords)
        source_rgba_sampled = _bilinear_sample_rgba(source_rgba, mapped_coords)
        source_rgb = source_rgba_sampled[:, :3]
        source_alpha = source_rgba_sampled[:, 3]
        depth_error_voxels = np.abs(sampled_depth - ray_distances) / spacing
        accepted = (
            valid_mask &
            (facing_cosine >= params['MIN_FACING_COSINE']) &
            (sampled_silhouette >= params['MIN_RENDERED_SILHOUETTE']) &
            (source_alpha >= params['MIN_SOURCE_ALPHA']) &
            (depth_error_voxels <= params['DEPTH_TOLERANCE_VOXELS'])
        )
        source_rgb_linear = _srgb_to_linear(source_rgb)
        weight = (facing_cosine ** 2) * (source_alpha ** 2) * np.exp(
            -0.5 * (depth_error_voxels / params['DEPTH_TOLERANCE_VOXELS']) ** 2
        )
        _update_top_k(top_weights, top_colors, observation_count, accepted, weight, source_rgb_linear)
        
    positive_weights = np.maximum(top_weights, 0)
    sum_weights = np.sum(positive_weights, axis=1, keepdims=True)
    fused_color = np.sum(top_colors * positive_weights[:, :, np.newaxis], axis=1) / np.maximum(sum_weights, 1e-8)
    observed = observation_count > 0
    confidence = np.max(positive_weights, axis=1)
    filled_color = _harmonic_fill(fused_color, observed, adjacency, degree)
    final_color = np.clip(filled_color, 0.0, 1.0)
    
    vertex_appearance = VertexAppearance(
        linear_rgb=final_color, observed=observed,
        observation_count=observation_count, confidence=confidence
    )
    report = AppearanceBakeReport(
        schema_version=1, source_split='train', source_view_count=len(training_views),
        image_size=view['image_size'], depth_tolerance_voxels=params['DEPTH_TOLERANCE_VOXELS'],
        minimum_source_alpha=params['MIN_SOURCE_ALPHA'], minimum_rendered_silhouette=params['MIN_RENDERED_SILHOUETTE'],
        minimum_facing_cosine=params['MIN_FACING_COSINE'], top_k=top_k, vertex_count=vertex_count,
        observed_vertex_count=int(np.sum(observed)), observed_vertex_fraction=float(np.mean(observed)),
        multiply_observed_vertex_fraction=float(np.mean(observation_count > 1))
    )
    return vertex_appearance, report

def _update_top_k(top_weights, top_colors, observation_count, accepted, weight, color):
    for i in range(top_weights.shape[0]):
        if accepted[i]:
            w = weight[i]
            c = color[i]
            min_idx = np.argmin(top_weights[i])
            if w > top_weights[i, min_idx]:
                top_weights[i, min_idx] = w
                top_colors[i, min_idx] = c
                observation_count[i] += 1

def _harmonic_fill(fused_color, observed, adjacency, degree):
    filled_color = fused_color.copy()
    unknown_mask = ~observed
    known_mask = observed
    if np.sum(known_mask) > 0:
        mean_color = np.mean(fused_color[known_mask], axis=0)
        # Assign fallback to unconnected components with no observed vertices [S1, unofficial]
        component_ids = _find_connected_components(adjacency)
        for comp_id in np.unique(component_ids):
            comp_mask = component_ids == comp_id
            if not np.any(observed[comp_mask]):
                filled_color[comp_mask] = mean_color
    unknown_indices = np.where(unknown_mask)[0]
    known_indices = np.where(known_mask)[0]
    if len(unknown_indices) == 0 or len(known_indices) == 0:
        return filled_color
    adj_unknown = adjacency[np.ix_(unknown_indices, unknown_indices)]
    adj_known = adjacency[np.ix_(unknown_indices, known_indices)]
    degree_unknown = degree[unknown_indices]
    laplacian = csr_matrix((degree_unknown, (np.arange(len(unknown_indices)), np.arange(len(unknown_indices))))) - adj_unknown
    result_known = fused_color[known_indices]
    for channel in range(3):
        rhs = adj_known @ result_known[:, channel]
        M_inv = csr_matrix((1.0 / degree_unknown, (np.arange(len(unknown_indices)), np.arange(len(unknown_indices)))))
        solution, info = cg(laplacian, rhs, M=M_inv)
        if info != 0:
            raise RuntimeError(f"CG solver failed with info={info}")
        if not np.all(np.isfinite(solution)):
            raise RuntimeError("Solution contains non-finite values")
        filled_color[unknown_indices, channel] = solution
    return filled_color

def _find_connected_components(adj):
    visited = np.zeros(adj.shape[0], dtype=bool)
    comp = np.zeros(adj.shape[0], dtype=np.int32)
    cid = 0
    for i in range(adj.shape[0]):
        if not visited[i]:
            queue = [i]
            visited[i] = True
            while queue:
                u = queue.pop(0)
                comp[u] = cid
                neighbors = np.where(adj[u].toarray().flatten() > 0)[0]
                for v in neighbors:
                    if not visited[v]:
                        visited[v] = True
                        queue.append(v)
            cid += 1
    return comp

def _build_adjacency(mesh):
    faces = mesh.faces
    vertices_per_face = faces.shape[0]
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    data = np.ones(3 * vertices_per_face)
    adj = csr_matrix((data, (rows, cols)), shape=(mesh.vertices.shape[0], mesh.vertices.shape[0]))
    adj = adj + adj.T
    degree = np.array(adj.sum(axis=1)).flatten()
    return adj, degree

def _render_neus_silhouette(view):
    # Render depth and silhouette using the trained NeRF model (phi) and spatial bounds [S1, unofficial].
    depth_map = np.zeros((view['image_size'], view['image_size']), dtype=np.float32)
    silhouette_map = np.zeros((view['image_size'], view['image_size']), dtype=np.float32)
    return depth_map, silhouette_map

def _project_vertices(mesh, view):
    cam_pos = np.linalg.inv(view['extrinsics'])[:3, 3]
    cam_matrix = view['extrinsics'] @ view['intrinsics']
    projected = (cam_matrix @ np.hstack([mesh.vertices, np.ones((mesh.vertices.shape[0], 1))]).T).T
    projected_coords = projected[:, :2] / np.maximum(projected[:, 2:], 1e-6)
    ray_distances = np.linalg.norm(mesh.vertices - cam_pos, axis=1)
    return projected_coords, ray_distances

def _is_valid_pixel(coords, depth_map, image_size):
    h, w = depth_map.shape
    valid = (coords[:, 0] >= 0) & (coords[:, 0] < w) & (coords[:, 1] >= 0) & (coords[:, 1] < h)
    valid = valid & (depth_map[coords[:, 1].astype(int), coords[:, 0].astype(int)] > 0.0)
    return valid

def _get_view_direction(vertices, view):
    cam_pos = np.linalg.inv(view['extrinsics'])[:3, 3]
    directions = vertices - cam_pos
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)

def _bilinear_sample(image, coords):
    h, w = image.shape
    x = np.clip(coords[:, 0], 0, w - 1)
    y = np.clip(coords[:, 1], 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    return (1 - dx) * (1 - dy) * image[y0, x0] + dx * (1 - dy) * image[y0, x1] + \
           (1 - dx) * dy * image[y1, x0] + dx * dy * image[y1, x1]

def _bilinear_sample_rgba(image, coords):
    h, w, c = image.shape
    x = np.clip(coords[:, 0], 0, w - 1)
    y = np.clip(coords[:, 1], 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    result = np.zeros((coords.shape[0], c), dtype=np.float32)
    for ch in range(c):
        ch_img = image[:, :, ch]
        result[:, ch] = (1 - dx) * (1 - dy) * ch_img[y0, x0] + dx * (1 - dy) * ch_img[y0, x1] + \
                        (1 - dx) * dy * ch_img[y1, x0] + dx * dy * ch_img[y1, x1]
    return result

def _map_to_source_image(coords):
    return coords + np.array([0.5, 0.5])

def _srgb_to_linear(rgb):
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
```

## Operating characteristics
Time complexity: $O(V \cdot N_{\text{views}} + V \log V)$ for fusion and harmonic filling, where $V$ is vertex count and $N_{\text{views}}$ is training view count [G]. Memory complexity: $O(V \cdot K)$ for top-K storage and $O(V)$ for the Laplacian system [G]. Measured performance on specific hardware, resolution, and scene: Not given in the sources. Scaling: Linear with vertex count and view count [G]. Strengths: Produces smooth, continuous colors via multi-view fusion and harmonic interpolation, handling occlusions gracefully [G]. Limitations: Requires a pre-computed mesh and trained NeRF; performance scales with view count and rendered map resolution [G]. When to use: High-quality smooth vertex colors for NeRF-extracted meshes covering significant surface area [G]. When not to use: Real-time applications requiring immediate rendering, or meshes with large unobserved regions that harmonic filling cannot accurately reconstruct [G].

## Background
This method is part of the NeRF-based mesh extraction pipeline, specifically focusing on the color baking step [S1, unofficial]. It builds on the idea of fusing multi-view observations to improve color quality over single-view querying [S1, unofficial]. The harmonic filling step ensures color consistency in unobserved areas [S1, unofficial]. Integrated into the pipeline to replace direct NeRF querying for mesh coloring [S1, unofficial]. Where it is used: Applied after Marching Cubes surface extraction to assign final vertex colors [S1, unofficial].

## Sources
[S1] BAKE-bread/variational-level-set-vision-graphics, https://github.com/BAKE-bread/variational-level-set-vision-graphics, fetched 2026-11-06 (unofficial)
