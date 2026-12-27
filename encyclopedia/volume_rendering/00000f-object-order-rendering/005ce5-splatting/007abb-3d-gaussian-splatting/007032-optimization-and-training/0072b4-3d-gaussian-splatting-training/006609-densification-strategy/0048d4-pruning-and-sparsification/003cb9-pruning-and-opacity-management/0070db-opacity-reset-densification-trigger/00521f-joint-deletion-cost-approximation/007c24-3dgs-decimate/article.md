# 3DGS Decimate

Also called: 3D Gaussian Splatting Decimation, 3DGS Decimation (Radius-based Spatial Thinning), Gaussian Splats Decimation, Radius-based spatial thinning

## Overview
3DGS Decimate is a radius-based spatial thinning and merging algorithm for 3D Gaussian Splatting (3DGS) scenes that reduces the number of Gaussian primitives while preserving visual quality [S1, unofficial]. It differs from simple distance-based merging by enforcing similarity constraints on color and orientation, and from uniform decimation by protecting high-importance Gaussians from merging [S1, unofficial]. It avoids numerically unstable covariance decomposition or KL-divergence computations by using weighted aggregation with spatial constraints [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3DGS scene represented as a PLY file containing $N$ Gaussians. Each Gaussian has position $\mathbf{x} \in \mathbb{R}^3$, DC color features $\mathbf{f}_{dc} \in \mathbb{R}^3$, spherical harmonics coefficients $\mathbf{f}_{rest} \in \mathbb{R}^{3K}$ (where $K$ is the SH degree), opacity logit $\alpha_{logit} \in \mathbb{R}$, log-scale $\mathbf{s}_{log} \in \mathbb{R}^3$, and rotation quaternion $\mathbf{q} \in \mathbb{R}^4$ (wxyz) [S1, unofficial].
- Output: A reduced set of $N'$ Gaussians ($N' \le N$) in the same PLY format [S1, unofficial].

**Data Structures:**
- **Spatial Hash Grid:** A dictionary mapping 3D integer cell coordinates $(c_x, c_y, c_z)$ to lists of Gaussian indices. Cell size equals the merge radius $r$ [S1, unofficial].
- **Importance Array:** A vector of size $N$ storing importance scores [S1, unofficial].
- **Processed Mask:** A boolean array of size $N$ tracking merged Gaussians [S1, unofficial].

**Parameters:**
- $r$: Merge radius. Default: 0.01. Typical ranges: 0.005–0.01 (single object), 0.02–0.1 (room), 0.1–0.4 (outdoor) [S1, unofficial].
- $k$: Scale bound factor. Default: 2.0 [S1, unofficial].
- $s_{thresh}$: Similarity threshold. Default: 0.5 [S1, unofficial].
- $m$: Max merge count. Default: 8 [S1, unofficial].
- $p$: Protect top percent. Default: 10.0 [S1, unofficial].
- $r_{auto\_factor}$: Auto-radius multiplier. Default: 2.0 [S1, unofficial].

**Steps:**

1. **Load and Convert Data:**
   - Read PLY fields [S1, unofficial].
   - Convert opacity from logit to linear: $\alpha = \sigma(\text{clip}(\alpha_{logit}, -80, 80)) = \frac{1}{1 + e^{-\text{clip}(\alpha_{logit}, -80, 80)}}$ [S1, unofficial].
   - Convert scales from log to linear: $\mathbf{s} = \exp(\mathbf{s}_{log})$ [S1, unofficial].
   - Normalize rotations: $\mathbf{q} \leftarrow \mathbf{q} / (\|\mathbf{q}\| + \epsilon)$ [S1, unofficial].

2. **Estimate Radius (if auto):**
   - Sample up to 1000 points from positions [S1, unofficial].
   - For each sample, find nearest neighbor distance in the full point cloud using chunked computation [S1, unofficial].
   - Compute median of these distances [S1, unofficial].
   - Set $r = \text{median} \times r_{auto\_factor}$ [S1, unofficial].

3. **Compute Importance:**
   - Calculate importance for each Gaussian: $I_i = \alpha_i \cdot \sqrt[3]{s_{i,0} s_{i,1} s_{i,2}}$ [S1, unofficial].

4. **Identify Protected Set:**
   - Sort indices by $I_i$ descending [S1, unofficial].
   - Mark the top $p\%$ of Gaussians as protected [S1, unofficial].

5. **Build Spatial Hash Grid:**
   - For each Gaussian $i$, compute cell index: $c_{i,j} = \lfloor x_{i,j} / r \rfloor$ for $j \in \{x,y,z\}$ [S1, unofficial].
   - Insert $i$ into `grid[c_i]` [S1, unofficial].

6. **Iterate and Merge:**
   - Initialize `processed` array to False [S1, unofficial].
   - For each Gaussian $i$ in importance-sorted order:
     - If $i$ is protected or `processed[i]`, continue [S1, unofficial].
     - Query neighbors within radius $r$ by searching the $3 \times 3 \times 3$ neighboring cells in the hash grid [S1, unofficial].
     - Filter neighbors: keep only those $j$ where `!processed[j]` and $j$ is not protected [S1, unofficial].
     - Compute similarity between $i$ and each neighbor $j$:
       - Color similarity: $S_c(i,j) = e^{-2 \|\mathbf{f}_{dc,i} - \mathbf{f}_{dc,j}\|}$ [S1, unofficial].
       - Rotation similarity: $S_r(i,j) = |\mathbf{q}_i \cdot \mathbf{q}_j|$ [S1, unofficial].
       - Overall similarity: $S(i,j) = 0.7 S_c(i,j) + 0.3 S_r(i,j)$ [S1, unofficial].
     - Filter neighbors: keep only those with $S(i,j) \ge s_{thresh}$ [S1, unofficial].
     - Sort similar neighbors by $S(i,j)$ descending [S1, unofficial].
     - Limit to $m-1$ neighbors (excluding $i$) [S1, unofficial].
     - If no similar neighbors:
       - Append $i$'s data to output lists [S1, unofficial].
       - Mark `processed[i] = True` [S1, unofficial].
     - If similar neighbors exist:
       - Form merge group $G = \{i\} \cup \{\text{similar neighbors}\}$ [S1, unofficial].
       - Extract parameters for all $k \in G$: $\mathbf{x}_k, \mathbf{f}_{dc,k}, \mathbf{f}_{rest,k}, \alpha_k, \mathbf{s}_k, \mathbf{q}_k$ [S1, unofficial].
       - Set weights: $w_k = \alpha_k$, clamped to minimum 0.01 [S1, unofficial].
       - Merge Position: $\mathbf{x}_{new} = \frac{\sum_{k \in G} w_k \mathbf{x}_k}{\sum_{k \in G} w_k}$ [S1, unofficial].
       - Merge Features: $\mathbf{f}_{new} = \frac{\sum_{k \in G} w_k \mathbf{f}_k}{\sum_{k \in G} w_k}$ (apply to $\mathbf{f}_{dc}$ and $\mathbf{f}_{rest}$; if $\mathbf{f}_{rest}$ is empty, use $i$'s $\mathbf{f}_{rest}$) [S1, unofficial].
       - Merge Opacity: $\alpha_{new} = 1 - \prod_{k \in G} (1 - \alpha_k)$ [S1, unofficial]. Clamp $\alpha_{new}$ to $[0, 1]$ [S1, unofficial].
       - Merge Scale:
         - Position variance: $\sigma^2_{pos} = \frac{\sum_{k \in G} w_k (\mathbf{x}_k - \mathbf{x}_{new})^2}{\sum_{k \in G} w_k}$ [S1, unofficial].
         - Scale variance: $\sigma^2_{scale} = \frac{\sum_{k \in G} w_k \mathbf{s}_k^2}{\sum_{k \in G} w_k}$ [S1, unofficial].
         - Total variance: $\sigma^2_{new} = \sigma^2_{pos} + \sigma^2_{scale}$ [S1, unofficial].
         - Merged scale: $\mathbf{s}_{new} = \sqrt{\sigma^2_{new}}$ [S1, unofficial].
         - Upper bound: $\mathbf{s}_{bound} = k \cdot \frac{\sum_{k \in G} w_k \mathbf{s}_k}{\sum_{k \in G} w_k}$ [S1, unofficial].
         - Final scale: $\mathbf{s}_{new} = \min(\mathbf{s}_{new}, \mathbf{s}_{bound})$ [S1, unofficial].
       - Merge Rotation:
         - Align quaternions to hemisphere of $\mathbf{q}_{ref} = \mathbf{q}_i$: if $\mathbf{q}_k \cdot \mathbf{q}_{ref} < 0$, flip $\mathbf{q}_k \leftarrow -\mathbf{q}_k$ [S1, unofficial].
         - Weighted average: $\mathbf{q}_{avg} = \frac{\sum_{k \in G} w_k \mathbf{q}_k}{\sum_{k \in G} w_k}$ [S1, unofficial].
         - Normalize: $\mathbf{q}_{new} = \mathbf{q}_{avg} / (\|\mathbf{q}_{avg}\| + \epsilon)$ [S1, unofficial].
       - Append merged data to output lists [S1, unofficial].
       - Mark all $k \in G$ as `processed` [S1, unofficial].

7. **Save Output:**
   - Convert linear opacity back to logit: $\alpha_{logit} = \ln(\frac{\alpha}{1 - \alpha + \epsilon})$ [S1, unofficial].
   - Convert linear scales back to log: $\mathbf{s}_{log} = \ln(\mathbf{s} + \epsilon)$ [S1, unofficial].
   - Write PLY with fields: x, y, z, nx, ny, nz (zeros), f_dc_0-2, f_rest_0-N, opacity (logit), scale_0-2 (log), rot_0-3 (quaternion) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from collections import defaultdict

def load_ply(path):
    # Implementation details omitted for brevity; see source [S1, unofficial]
    # Returns dict with positions, f_dc, f_rest, opacity_logit, scales_log, rotations
    pass

def save_ply(path, data):
    # Implementation details omitted for brevity; see source [S1, unofficial]
    pass

def estimate_auto_radius(positions, sample_size=1000, multiplier=2.0):
    n = len(positions)
    sample_idx = np.random.choice(n, min(sample_size, n), replace=False)
    sample = positions[sample_idx]
    min_dists = []
    chunk_size = 10000
    for i, p in enumerate(sample):
        min_dist = np.inf
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk = positions[start:end]
            dists = np.sqrt(np.sum((chunk - p) ** 2, axis=1))
            if start <= sample_idx[i] < end:
                dists[sample_idx[i] - start] = np.inf
            chunk_min = np.min(dists)
            if chunk_min < min_dist:
                min_dist = chunk_min
        min_dists.append(min_dist)
    median_dist = np.median(min_dists)
    return median_dist * multiplier

def compute_importance(opacity, scales):
    scale_factor = np.cbrt(scales[:, 0] * scales[:, 1] * scales[:, 2])
    return opacity * scale_factor

def merge_positions(positions, weights):
    w_sum = np.sum(weights)
    return np.sum(positions * weights[:, np.newaxis], axis=0) / w_sum

def merge_features(features, weights):
    w_sum = np.sum(weights)
    return np.sum(features * weights[:, np.newaxis], axis=0) / w_sum

def merge_opacity(opacities):
    return 1.0 - np.prod(1.0 - opacities)

def merge_scales(positions, scales, weights, merged_pos, scale_bound_factor=2.0):
    w_sum = np.sum(weights)
    diff = positions - merged_pos
    pos_variance = np.sum(weights[:, np.newaxis] * (diff ** 2), axis=0) / w_sum
    scale_variance = np.sum(weights[:, np.newaxis] * (scales ** 2), axis=0) / w_sum
    total_variance = pos_variance + scale_variance
    merged_scale = np.sqrt(total_variance)
    weighted_avg_scale = np.sum(weights[:, np.newaxis] * scales, axis=0) / w_sum
    upper_bound = scale_bound_factor * weighted_avg_scale
    return np.minimum(merged_scale, upper_bound)

def merge_rotations(rotations, weights):
    q_ref = rotations[0]
    aligned = []
    for q in rotations:
        if np.dot(q, q_ref) < 0:
            aligned.append(-q)
        else:
            aligned.append(q)
    aligned = np.array(aligned)
    w_sum = np.sum(weights)
    q_avg = np.sum(aligned * weights[:, np.newaxis], axis=0) / w_sum
    return q_avg / (np.linalg.norm(q_avg) + 1e-8)

def color_similarity(c1, c2):
    return np.exp(-2.0 * np.linalg.norm(c1 - c2))

def rotation_similarity(q1, q2):
    return abs(np.dot(q1, q2))

def compute_similarity(idx, neighbor_idx, f_dc, rotations):
    c_sim = color_similarity(f_dc[idx], f_dc[neighbor_idx])
    r_sim = rotation_similarity(rotations[idx], rotations[neighbor_idx])
    return 0.7 * c_sim + 0.3 * r_sim

def decimate_gaussians(data, radius, scale_bound_factor=2.0, similarity_threshold=0.5, max_merge_count=8, protect_top_percent=10.0, verbose=False):
    positions = data['positions']
    f_dc = data['f_dc']
    f_rest = data['f_rest']
    opacity_logit = data['opacity_logit']
    scales_log = data['scales_log']
    rotations = data['rotations']
    
    # Convert to linear
    opacity = np.clip(opacity_logit, -80, 80)
    opacity = 1.0 / (1.0 + np.exp(-opacity))
    scales = np.exp(scales_log)
    rotations = rotations / (np.linalg.norm(rotations, axis=1, keepdims=True) + 1e-8)
    
    n = len(positions)
    
    # Importance and Protection
    importance = compute_importance(opacity, scales)
    sorted_indices = np.argsort(-importance)
    protected_set = set(sorted_indices[:int(n * protect_top_percent / 100.0)])
    
    # Hash Grid
    grid = defaultdict(list)
    cell_indices = np.floor(positions / radius).astype(int)
    for i, cell in enumerate(cell_indices):
        grid[tuple(cell)].append(i)
    
    processed = np.zeros(n, dtype=bool)
    out_positions = []
    out_f_dc = []
    out_f_rest = []
    out_opacity = []
    out_scales = []
    out_rotations = []
    
    for i in sorted_indices:
        if i in protected_set or processed[i]:
            continue
        
        # Query neighbors
        center_cell = cell_indices[i]
        center_pos = positions[i]
        radius_sq = radius * radius
        neighbors = []
        
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    cell_key = (center_cell[0] + dx, center_cell[1] + dy, center_cell[2] + dz)
                    for idx in grid.get(cell_key, []):
                        if idx != i and not processed[idx] and idx not in protected_set:
                            diff = positions[idx] - center_pos
                            if np.dot(diff, diff) <= radius_sq:
                                neighbors.append(idx)
        
        # Similarity Filter
        similar_neighbors = []
        for j in neighbors:
            sim = compute_similarity(i, j, f_dc, rotations)
            if sim >= similarity_threshold:
                similar_neighbors.append((j, sim))
        
        similar_neighbors.sort(key=lambda x: x[1], reverse=True)
        similar_neighbors = similar_neighbors[:max_merge_count - 1]
        
        if not similar_neighbors:
            out_positions.append(positions[i])
            out_f_dc.append(f_dc[i])
            out_f_rest.append(f_rest[i] if f_rest.size > 0 else np.array([]))
            out_opacity.append(opacity[i])
            out_scales.append(scales[i])
            out_rotations.append(rotations[i])
            processed[i] = True
        else:
            group_indices = [i] + [j for j, _ in similar_neighbors]
            group_positions = positions[group_indices]
            group_f_dc = f_dc[group_indices]
            group_f_rest = f_rest[group_indices]
            group_opacity = opacity[group_indices]
            group_scales = scales[group_indices]
            group_rotations = rotations[group_indices]
            
            weights = group_opacity.copy()
            weights = np.maximum(weights, 0.01)
            
            new_pos = merge_positions(group_positions, weights)
            new_f_dc = merge_features(group_f_dc, weights)
            new_f_rest = merge_features(group_f_rest, weights) if group_f_rest.size > 0 else group_f_rest[0]
            new_opacity = merge_opacity(group_opacity)
            new_opacity = np.clip(new_opacity, 0.0, 1.0)
            new_scales = merge_scales(group_positions, group_scales, weights, new_pos, scale_bound_factor)
            new_rotation = merge_rotations(group_rotations, weights)
            
            out_positions.append(new_pos)
            out_f_dc.append(new_f_dc)
            out_f_rest.append(new_f_rest)
            out_opacity.append(new_opacity)
            out_scales.append(new_scales)
            out_rotations.append(new_rotation)
            
            for idx in group_indices:
                processed[idx] = True
                
    result = {
        'positions': np.array(out_positions, dtype=np.float32),
        'f_dc': np.array(out_f_dc, dtype=np.float32),
        'f_rest': np.array(out_f_rest, dtype=np.float32),
        'opacity': np.array(out_opacity, dtype=np.float32),
        'scales': np.array(out_scales, dtype=np.float32),
        'rotations': np.array(out_rotations, dtype=np.float32),
    }
    return result
```

## Operating characteristics
- **Time Complexity:** $O(N \log N)$ due to sorting and hash grid construction/queries [S1, unofficial].
- **Space Complexity:** $O(N)$ for storing Gaussians and the hash grid [S1, unofficial].
- **Performance:** Tested on datasets up to 5 million Gaussians. Example: Reduced 2,999,931 Gaussians to 1,979,463 (34.0% reduction) in 108.94 seconds [S1, unofficial].
- **Strengths:** Fast, suitable for million-scale datasets; preserves visual quality via similarity filtering and importance protection; numerically stable [S1, unofficial].
- **Limitations:** Merging may cause blurring if radius is too large or similarity threshold too low; scale inflation is prevented but not eliminated entirely [S1, unofficial].
- **Usage:** Storage compression, web viewer preprocessing, LOD generation, fitting large scenes into GPU memory [S1, unofficial].

## Background
3DGS Decimate is an unofficial Python implementation of radius-based spatial thinning for 3D Gaussian Splatting [S1, unofficial]. It was developed to address the need for reducing the large number of Gaussians generated by 3DGS training, which can exceed hundreds of thousands or millions, making storage and rendering inefficient [S1, unofficial]. The method builds on the principles of weighted merging and spatial hashing [S1, unofficial].

## Sources
[S1] Plinth-it/3DGS-Decimate, https://github.com/Plinth-it/3DGS-Decimate, fetched 2026-11-08 (unofficial)
