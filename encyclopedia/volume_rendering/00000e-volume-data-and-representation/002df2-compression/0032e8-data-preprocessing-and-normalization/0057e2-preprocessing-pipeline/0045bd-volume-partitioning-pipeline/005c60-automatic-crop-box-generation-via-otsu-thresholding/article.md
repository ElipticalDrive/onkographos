# Automatic Crop Box Generation via Otsu Thresholding

Also called: Automatic trim, Object box from coarse level, Otsu Thresholding, Otsu's Method

## Overview
This method automatically computes a tight bounding box for a 3D volume by thresholding a downsampled (coarse) level using Otsu's method, identifying connected components, and projecting the result to the target resolution [S2, unofficial]. It solves the problem of manually placing crop boxes by providing a reproducible, data-driven alternative that significantly reduces voxel count and export size [S2, unofficial]. It sets itself apart from sibling methods like [K-Means Spatial-Intensity Partitioning](11588-k-means-spatial-intensity-partitioning.md) by focusing on global intensity separation rather than spatial clustering, and from [Greedy Axis-Aligned Spatial Partitioning](11589-greedy-axis-aligned-spatial-partitioning.md) by relying on intensity-based segmentation rather than geometric splitting [G].

## How it works
**Inputs:**
- Volume data at a selected coarse level (e.g., level 2) [S2, unofficial].
- A spatial transform defining the rotation/translation from the coarse level's frame to the output frame [S2, unofficial].
- `target_spacing`: The physical spacing of the target (level 0) resolution, used to compute the padding distance [S2, unofficial].
- `coarse_spacing`: The physical size of a coarse voxel, used to compute the safety margin [S2, unofficial].
- `min_piece_size`: A threshold for filtering connected components; the sources describe keeping the largest piece or filtering by minimum physical size as an open point [S2, unofficial].
- `pad_voxels`: 10 [S2, unofficial].
- `safety_margin_voxels`: 1 (coarse level) [S2, unofficial].

**Outputs:**
- A 3D axis-aligned bounding box `(final_min, final_max)` in the target output frame coordinates [S2, unofficial].
- Metadata recording the threshold used and the transform applied [S2, unofficial].

**Data Structures:**
- `CoarseVolume`: 3D array of intensity values at the coarse level resolution.
- `BinaryMask`: Boolean array of same shape as `CoarseVolume`, where `True` if `value > threshold`.
- `ConnectedComponents`: Label map where each voxel is assigned an integer ID corresponding to its connected component.
- `BoundingBox`: Tuple `(min_x, min_y, min_z, max_x, max_y, max_z)` in the output frame coordinates.

**Steps:**
1. **Select Coarse Level:** Choose a downsampled level (e.g., level 2) to reduce computational cost [S2, unofficial].
2. **Compute Threshold:** Apply Otsu's method to the coarse level data to find the optimal threshold $T$ that maximizes intra-class variance [S1, unofficial][S2, unofficial].
3. **Threshold:** Create a binary mask $M$ where $M[i,j,k] = 1$ if `CoarseVolume[i,j,k] > T`, else $0$ [S2, unofficial].
4. **Connected Components:** Identify connected components (pieces) in $M$ using 6-connectivity [S2, unofficial].
5. **Filter Small Pieces:** Discard components with voxel count below `min_piece_size` to exclude noise or dust [S2, unofficial].
6. **Rotate Voxels:** For each voxel in the kept components, apply the transform to get its position $p_{out}$ in the target frame [S2, unofficial].
7. **Compute Bounds:** Find the minimum and maximum coordinates across all rotated voxels:
   $$ min_x = \min(p_{out}.x), \quad max_x = \max(p_{out}.x) $$
   $$ min_y = \min(p_{out}.y), \quad max_y = \max(p_{out}.y) $$
   $$ min_z = \min(p_{out}.z), \quad max_z = \max(p_{out}.z) $$ [S2, unofficial].
8. **Add Margins:** Add one rotated coarse voxel's physical size as a safety margin, then add a 10-voxel pad at the target spacing on all six sides [S2, unofficial].
   $$ final\_min = min - 10 \cdot target\_spacing - coarse\_spacing $$
   $$ final\_max = max + 10 \cdot target\_spacing + coarse\_spacing $$
   where the operations are applied per dimension [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_crop_box(coarse_volume, transform, target_spacing, coarse_spacing, min_piece_size):
    # Step 1: Compute Otsu threshold
    threshold = compute_otsu_threshold(coarse_volume)
    
    # Step 2: Binary mask
    H, W, D = len(coarse_volume), len(coarse_volume[0]), len(coarse_volume[0][0])
    binary_mask = [[[coarse_volume[i][j][k] > threshold for k in range(D)] for j in range(W)] for i in range(H)]
    
    # Step 3: Connected components (6-connectivity)
    labeled_mask = find_connected_components(binary_mask)
    label_counts = count_labels(labeled_mask)
    
    # Step 4: Filter small pieces
    # Note: Sources describe keeping the largest piece or filtering by minimum physical size as an open point [S2, unofficial].
    valid_labels = {label for label, count in label_counts.items() if count >= min_piece_size}
    
    # Step 5: Rotate voxels and compute bounds
    min_coords = [float('inf')] * 3
    max_coords = [float('-inf')] * 3
    
    for i in range(H):
        for j in range(W):
            for k in range(D):
                if labeled_mask[i][j][k] in valid_labels:
                    coarse_pos = [i * coarse_spacing, j * coarse_spacing, k * coarse_spacing]
                    output_pos = transform(coarse_pos)
                    for d in range(3):
                        if output_pos[d] < min_coords[d]: min_coords[d] = output_pos[d]
                        if output_pos[d] > max_coords[d]: max_coords[d] = output_pos[d]
                        
    # Step 6: Add margins
    pad_size = 10 * target_spacing
    final_min = [min_coords[d] - pad_size - coarse_spacing for d in range(3)]
    final_max = [max_coords[d] + pad_size + coarse_spacing for d in range(3)]
    
    return final_min, final_max

def compute_otsu_threshold(volume):
    hist = [0] * 65536
    for row in volume:
        for col in row:
            for v in col:
                hist[v] += 1
    total = sum(hist)
    sum_all = sum(v * c for v, c in enumerate(hist))
    w0, w1, m0, m1, max_var, best_t = 0, 0, 0, 0, 0, 0
    for t in range(65536):
        w0 += hist[t]; w1 = total - w0
        if w1 == 0: break
        m0 = sum(v * c for v, c in enumerate(hist[:t+1])) / w0
        m1 = (sum_all - sum(v * c for v, c in enumerate(hist[:t+1]))) / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if var > max_var: max_var = var; best_t = t
    return best_t

def find_connected_components(mask):
    H, W, D = len(mask), len(mask[0]), len(mask[0][0])
    labels = [[[0]*D for _ in range(W)] for _ in range(H)]
    label_id = 0
    for i in range(H):
        for j in range(W):
            for k in range(D):
                if mask[i][j][k] and not labels[i][j][k]:
                    label_id += 1
                    queue = [(i, j, k)]
                    labels[i][j][k] = label_id
                    while queue:
                        ci, cj, ck = queue.pop(0)
                        for di, dj, dk in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
                            ni, nj, nk = ci+di, cj+dj, ck+dk
                            if 0 <= ni < H and 0 <= nj < W and 0 <= nk < D and mask[ni][nj][nk] and not labels[ni][nj][nk]:
                                labels[ni][nj][nk] = label_id
                                queue.append((ni, nj, nk))
    return labels

def count_labels(mask):
    counts = {}
    for row in mask:
        for col in row:
            for val in col:
                counts[val] = counts.get(val, 0) + 1
    return counts
```

**Parameters:**
- `coarse_level`: Typically level 2 [S2, unofficial].
- `min_piece_size`: Not given in the sources; the implementation keeps the largest piece or filters by minimum physical size [S2, unofficial].
- `pad_voxels`: 10 [S2, unofficial].
- `safety_margin_voxels`: 1 (coarse level) [S2, unofficial].

**Edge Cases:**
- **Dust/Noise:** Small pieces (dust specks) can cause the box to expand significantly if not filtered [S2, unofficial].
- **Low Thresholds:** Very low thresholds may include external holders or artifacts [S2, unofficial].
- **Loose Pieces:** Detached objects (e.g., a loose tooth) may fall outside the main box; the method should report these rather than silently dropping them [S2, unofficial].

## Subtopics

### [Chunked Otsu Thresholding](17130-chunked-otsu-thresholding.md)
A memory-efficient implementation of Otsu's method for large volumes, processing data in chunks to avoid high memory peaks. It sets itself apart by avoiding full-volume copies, making it suitable for very large datasets. Choose it when memory is constrained [G].

## Operating characteristics
- **Time Complexity:** Dominated by Otsu's histogram calculation and connected components on the coarse level [G].
- **Memory Complexity:** Proportional to the coarse level size [G].
- **Performance:** On a dry skull at level 2 (24.5 µm, ~90 MB download size), the process took 12 seconds on an M3 Pro [S2, unofficial].
- **Voxel Reduction:** The automatic box had 43% fewer voxels than a hand-placed box (11.4 G vs 20.0 G) [S2, unofficial].
- **Strengths:** Reproducible, reduces data size, excludes external artifacts if threshold is correct [S2, unofficial].
- **Limitations:** Sensitive to threshold choice; may include holders if threshold is too low; requires piece filtering to avoid noise [S2, unofficial].
- **When to Use:** When a tight, data-driven crop is needed without manual intervention [G].
- **When Not to Use:** When the object has low contrast or is mixed with similar-intensity artifacts [G].

## Background
This method is part of a preprocessing pipeline for volume data, specifically for exporting large volumes efficiently [S2, unofficial]. It was developed as an alternative to hand-placed boxes to automate the cropping process [S2, unofficial].

## Sources
[S1] LINGO: Latent Initialization and Gradient Optimization for Sparse-view X-ray Novel View Synthesis and CT Reconstruction with 3D Gaussian Splatting, https://arxiv.org/abs/2609.22849, fetched 2026-10-27 (unofficial)
[S2] Reorient + crop at full resolution: block-wise resampling, interpolation choice, output bit depth, https://github.com/muratmaga/omezarr-converter/issues/1, fetched 2026-10-27 (unofficial)
