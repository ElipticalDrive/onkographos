# Greedy Axis-Aligned Spatial Partitioning
## Overview
Greedy Axis-Aligned Spatial Partitioning creates a disjoint spatial partition of the volume into axis-aligned bounding boxes using a greedy heuristic that minimizes bounding box volume [S1, unofficial]. It differs from sibling methods like [K-Means Spatial-Intensity Partitioning](11588-k-means-spatial-intensity-partitioning.md) by relying on geometric volume reduction rather than intensity clustering, and from [Automatic Crop Box Generation via Otsu Thresholding](17117-automatic-crop-box-generation-via-otsu-thresholding.md) by producing multiple disjoint sub-volumes rather than a single global crop [G].

## How it works
**Inputs:**
- `volume`: 3D array of voxel values.
- `components`: Target number of partitions (default 8) [S1, unofficial].

**Outputs:**
- List of AABBs defining the partition.
- Label mask for each leaf box.

**Data Structures:**
- `AABB`: Object or tuple with fields `min` (3D int array) and `max` (3D int array).
- `leaves`: List of `AABB` objects.

**Helper Functions:**
- `tight(min, max)`: Returns `None` if the box contains no non-zero voxels; otherwise returns the `AABB` [S1, unofficial].
- `size(box)`: Volume of the box, calculated as $\prod_{i=0}^{2} (\text{box.max}[i] - \text{box.min}[i] + 1)$ [S1, unofficial].
- `surface(box)`: Surface area of the box, calculated as $2 \sum_{i<j} (\text{box.max}[i] - \text{box.min}[i])(\text{box.max}[j] - \text{box.min}[j])$ [S1, unofficial].

**Steps:**
1. Compute tight bounding box for the root volume: `root = tight(np.zeros(3, dtype=int), np.array(volume.shape))` [S1, unofficial]. If `root` is `None`, return empty labels [S1, unofficial].
2. Initialize `leaves = [root]` [S1, unofficial].
3. While `len(leaves) < components`:
    a. Initialize `best_split = None` and `best_score = None` [G].
    b. For each `box` in `leaves`:
        i. For each `axis` in $\{0, 1, 2\}$:
            1. Calculate `length = box.max[axis] - box.min[axis] + 1` [S1, unofficial].
            2. Define candidate offsets at 25%, 50%, and 75% of `length`, rounded to integers [S1, unofficial].
            3. For each `offset`:
                - Split `box` into `left` and `right` children along `axis` at `offset` [S1, unofficial].
                - Compute `tight_left = tight(left.min, left.max)` and `tight_right = tight(right.min, right.max)` [S1, unofficial].
                - If both `tight_left` and `tight_right` are not `None`:
                    - Calculate score:
                      $$ \text{score} = (\text{size}(\text{box}) - \text{size}(\text{left}) - \text{size}(\text{right}), \text{size}(\text{box}) - \max(\text{size}(\text{left}), \text{size}(\text{right})), -\text{surface}(\text{left}) - \text{surface}(\text{right})) $$
                    - If `best_score is None` or `score > best_score`, update `best_split` to `(box, axis, offset, left, right)` and `best_score` to `score` [S1, unofficial].
    c. If `best_split` is not `None`:
        - Replace `best_split.box` in `leaves` with `best_split.left` and `best_split.right` [S1, unofficial].
    d. Else:
        - Break loop (cannot split further).
4. Assign labels: For each leaf (identifier starting at 1), set mask to identifier where `volume > 0` within the leaf's bounding box [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def tight(volume, min_coord, max_coord):
    """Return tight AABB if volume has non-zero voxels in range, else None."""
    sub_vol = volume[min_coord[0]:max_coord[0]+1, 
                     min_coord[1]:max_coord[1]+1, 
                     min_coord[2]:max_coord[2]+1]
    if np.any(sub_vol > 0):
        return {'min': min_coord.copy(), 'max': max_coord.copy()}
    return None

def box_size(box):
    return np.prod([box['max'][i] - box['min'][i] + 1 for i in range(3)])

def box_surface(box):
    dx = box['max'][0] - box['min'][0] + 1
    dy = box['max'][1] - box['min'][1] + 1
    dz = box['max'][2] - box['min'][2] + 1
    return 2 * (dx * dy + dy * dz + dz * dx)

def greedy_partition(volume, components=8):
    shape = np.array(volume.shape)
    root_min = np.zeros(3, dtype=int)
    root_max = shape - 1
    
    root = tight(volume, root_min, root_max)
    if root is None:
        return []
    
    leaves = [root]
    
    while len(leaves) < components:
        best_split = None
        best_score = None
        
        for box in leaves:
            for axis in range(3):
                length = box['max'][axis] - box['min'][axis] + 1
                # Offsets at 25%, 50%, 75% rounded to int
                offsets = [round(length * 0.25), round(length * 0.50), round(length * 0.75)]
                
                for offset in offsets:
                    # Ensure valid split (non-empty children)
                    if offset <= 0 or offset >= length:
                        continue
                    
                    # Define children bounds
                    left_max = box['max'].copy()
                    left_max[axis] = box['min'][axis] + offset - 1
                    right_min = box['min'].copy()
                    right_min[axis] = box['min'][axis] + offset
                    
                    left = {'min': box['min'].copy(), 'max': left_max}
                    right = {'min': right_min, 'max': box['max'].copy()}
                    
                    tight_left = tight(volume, left['min'], left['max'])
                    tight_right = tight(volume, right['min'], right['max'])
                    
                    if tight_left is not None and tight_right is not None:
                        s_box = box_size(box)
                        s_left = box_size(tight_left)
                        s_right = box_size(tight_right)
                        surf_left = box_surface(tight_left)
                        surf_right = box_surface(tight_right)
                        
                        score = (
                            s_box - s_left - s_right,
                            s_box - max(s_left, s_right),
                            -surf_left - surf_right
                        )
                        
                        if best_score is None or score > best_score:
                            best_score = score
                            best_split = (box, axis, offset, tight_left, tight_right)
        
        if best_split is None:
            break
                
        parent_box, _, _, left, right = best_split
        leaves.remove(parent_box)
        leaves.append(left)
        leaves.append(right)
        
    return leaves
```

**Parameters:**
- `components`: Target number of partitions. Default 8 [S1, unofficial].

**Edge Cases and Pitfalls:**
- If the volume is empty, the root tight box is `None`, and the function returns empty labels [S1, unofficial].
- Boundary conditions for offsets must ensure `left` and `right` are non-empty [S1, unofficial].
- Precision issues may arise if voxel values are very close to zero; the threshold `volume > 0` is used [S1, unofficial].

## Subtopics

### [Block Trimming and Texture Block Merging](11856-block-trimming-and-texture-block-merging.md)
Block Trimming and Texture Block Merging is a preprocessing pipeline that reduces texture memory I/O and resampling overhead for large volume datasets by discarding empty space and packing remaining data into hardware-friendly chunks. It differs from sibling partitioning methods like [Median-Cut](13179-median-cut.md) or [Division Heuristics Refinements](18019-division-heuristics-refinements.md) by explicitly optimizing for texture cache residency through irregular block merging, rather than solely minimizing spatial partition volume.

### [Median-Cut](13179-median-cut.md)
Median-Cut is a method to build a spatial hierarchy bottom-up by choosing the direction and position of splits carefully. It differs from standard median-cut color quantization by applying the split logic to spatial bounding boxes rather than color histograms, and it specifically employs the Surface Area Heuristic (SAH) to optimize the split position and direction, distinguishing it from simple geometric median splits. It builds on [Greedy Axis-Aligned Spatial Partitioning](11589-greedy-axis-aligned-spatial-partitioning.md) [G].

### [Division Heuristics Refinements](18019-division-heuristics-refinements.md)
Division Heuristics Refinements are minor algorithmic optimizations applied to spatial partitioning to improve load-balancing accuracy during volume data subdivision. These refinements address approximation errors inherent in linear division schemes by introducing binary search for cut location, recursive load recalculation, and multi-array workload tracking.

## Operating characteristics
**Time Complexity:** Not given in the sources [G].
**Memory Complexity:** Not given in the sources [G].
**Measured Performance:** Not given in the sources [G].
**Scaling:** Not given in the sources [G].
**Strengths and Limitations:** It minimizes bounding box volume, which is efficient for sparse data [S1, unofficial]. However, it is a greedy heuristic and may not find the globally optimal partition [G].
**When to Use:** When a disjoint spatial partition with minimal bounding box volume is required [G].
**When Not to Use:** When intensity-based clustering is more important than spatial compactness [G].

## Background
Not given in the sources.

## Sources
[S1] Winson-L/VolumeSegmenter, https://github.com/Winson-L/VolumeSegmenter, fetched 2026-10-27 (unofficial)
[S2] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S3] ECNR: Efficient Compressive Neural Representation of Time-Varying Volumetric Datasets, https://doi.org/10.1109/pacificvis60374.2024.00017, fetched 2026-10-26
[S4] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
