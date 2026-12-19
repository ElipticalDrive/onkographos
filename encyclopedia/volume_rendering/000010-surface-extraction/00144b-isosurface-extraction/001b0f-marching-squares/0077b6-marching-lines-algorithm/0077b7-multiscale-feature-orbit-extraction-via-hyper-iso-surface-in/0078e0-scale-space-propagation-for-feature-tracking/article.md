# Scale-Space Propagation for Feature Tracking

Also called: Coarse-to-fine propagation, Fine-to-coarse propagation, Queue-based level processing

## Overview
A technique to track feature curves across scales by processing only 16-cells topologically connected to previously processed cells, using two queues to manage current and next scale levels [S1, unofficial]. It builds on [Multiscale Feature Orbit Extraction via Hyper-iso-surface Intersection](23825-multiscale-feature-orbit-extraction-via-hyper-iso-surface-in.md) by propagating hyper-iso-surface intersections across adjacent 3D scale levels [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A multiscale image sequence $I(x, y, z, \sigma)$ [S1, unofficial].
- Output: Tracked feature curves across scales [S1, unofficial].

**Data Structures:**
- `actQueue`: Queue of 16-cell origins for the current scale level being processed [S1, unofficial].
- `nextQueue`: Queue of 16-cell origins for the next scale level to be processed [S1, unofficial].
- Each 16-cell is identified by its "standard origin" (the voxel with minimum coordinates in the cell) [S1, unofficial].

**Parameters:**
- Scale levels defined by $\sigma_i = \varepsilon \tau^i$, where $\varepsilon = 1.0$ and $\tau = \sqrt{2}$ [S1, unofficial].
- $i$ ranges from $1$ to $N$ (number of scales) [S1, unofficial].

**Steps:**
1. **Initialization:** Perform extensive computation at the starting scales (finest or coarsest) [S1, unofficial]. For each 16-cell, if a hyper-cycle contains a cycle in face-cube 7, store the standard origin of the adjacent 16-cell into `nextQueue` [S1, unofficial].
2. **Iteration Level-by-Level:** Set `actQueue` = `nextQueue`, `nextQueue` = empty [S1, unofficial]. While `actQueue` is not empty: pop element, calculate hyper-cycles in the corresponding 16-cell [S1, unofficial].
3. If a cycle is found in face-cubes 1-6, store the standard origin of the adjacent 16-cell into `actQueue` (if not already stored) [S1, unofficial].
4. If a cycle is found in face-cube 7, store the standard origin of the adjacent 16-cell into `nextQueue` [S1, unofficial].
5. After processing all elements in `actQueue`, move to the next scale level and repeat [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scale_space_propagation(image_multiscale, start_scale_idx, end_scale_idx, direction='coarse-to-fine'):
    # image_multiscale: list of 3D images at different scales
    # start_scale_idx, end_scale_idx: indices of the starting and ending scales
    # direction: 'coarse-to-fine' or 'fine-to-coarse'
    
    scale_indices = range(start_scale_idx, end_scale_idx + 1) if direction == 'coarse-to-fine' else range(start_scale_idx, end_scale_idx - 1, -1)
    
    act_queue = []
    next_queue = []
    processed_set = set()  # [G] Standard BFS guard to avoid reprocessing stored cells
    
    for scale_idx in scale_indices:
        current_scale_image = image_multiscale[scale_idx]
        
        if scale_idx == start_scale_idx:
            # Extensive computation at the starting scale
            for cell_origin in get_all_16_cell_origins(current_scale_image):
                hyper_cycles = calculate_hyper_cycles(cell_origin, current_scale_image)
                if has_cycle_in_face_cube(hyper_cycles, 7):
                    adjacent_cell = get_adjacent_16_cell(cell_origin, face_cube=7)
                    if adjacent_cell not in processed_set:
                        next_queue.append(adjacent_cell)
                        processed_set.add(adjacent_cell)
        else:
            act_queue = next_queue
            next_queue = []
            processed_set = set()
        
        while act_queue:
            cell_origin = act_queue.pop(0)
            hyper_cycles = calculate_hyper_cycles(cell_origin, current_scale_image)
            
            for face_cube in range(1, 7):
                if has_cycle_in_face_cube(hyper_cycles, face_cube):
                    adjacent_cell = get_adjacent_16_cell(cell_origin, face_cube=face_cube)
                    if adjacent_cell not in processed_set and adjacent_cell not in act_queue:
                        act_queue.append(adjacent_cell)
                        processed_set.add(adjacent_cell)
            
            if has_cycle_in_face_cube(hyper_cycles, 7):
                adjacent_cell = get_adjacent_16_cell(cell_origin, face_cube=7)
                if adjacent_cell not in processed_set:
                    next_queue.append(adjacent_cell)
                    processed_set.add(adjacent_cell)
    
    return next_queue

def get_all_16_cell_origins(image):
    # [G] Standard grid traversal returning all 16-cell origins in the 3D image
    return [(x, y, z) for x in range(0, image.shape[0]-1, 2) for y in range(0, image.shape[1]-1, 2) for z in range(0, image.shape[2]-1, 2)]

def calculate_hyper_cycles(cell_origin, image):
    # [G] Computes hyper-cycles by intersecting the multiscale image with the hyper-iso-surface
    # Implementation relies on the parent article's 4D->3D reduction via look-up tables
    pass

def has_cycle_in_face_cube(hyper_cycles, face_cube):
    # [G] Checks if the hyper-cycles contain a cycle in the specified face-cube (1-7)
    pass

def get_adjacent_16_cell(cell_origin, face_cube):
    # [G] Returns the standard origin of the neighboring 16-cell sharing the given face-cube
    offsets = {1: (1,0,0), 2: (-1,0,0), 3: (0,1,0), 4: (0,-1,0), 5: (0,0,1), 6: (0,0,-1), 7: (0,0,0)}
    return tuple(o + d for o, d in zip(cell_origin, offsets[face_cube]))
```

**Edge Cases and Pitfalls:**
- Topology changes between consecutive scales may require re-processing; cycles in face-cubes 1-6 trigger re-processing in the current level (`actQueue`), while face-cube 7 triggers propagation to the next level (`nextQueue`) [S1, unofficial].
- Tracking only maxima may result in holes in the reconstructed surface because maxima/minima can merge or switch roles when $|k_1| \approx |k_2|$ [S1, unofficial].
- To avoid holes, follow both extrema (maintaining correct topology) and select maxima post-extraction, or allow holes only if minima or catastrophe points corresponding to merging are detected [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Proportional to the number of 16-cells processed across all scales [S1, unofficial].
- **Memory Complexity:** Proportional to the size of two adjacent 3D scale levels plus the queues [S1, unofficial]. The 4D image is not stored in memory; only two 3D levels are processed at a time [S1, unofficial].
- **Strengths:** Efficiently tracks features across scales by leveraging connectivity; handles topological changes; reduces memory footprint by processing only two 3D levels at a time [S1, unofficial].
- **Limitations:** May produce holes if only maxima are tracked; requires careful handling of topology changes; choice of propagation direction affects results [S1, unofficial].
- **When to Use:** Coarse-to-fine propagation is preferred for practical applications as it eliminates unstable features; fine-to-coarse is better for theoretical analysis [S1, unofficial].

## Background
Originating from work on iso-surface extraction in n-D applied to tracking feature curves across scale, this method addresses the challenge of analyzing 4D hyper-iso-surfaces in multiscale images [S1, unofficial]. It was developed to overcome the high computation time and memory requirements of direct 4D extraction by reducing the problem to a series of 3D calculations [S1, unofficial]. The method is particularly useful in computer vision and image analysis for tracking features like curvature extrema across different scales of an image [S1, unofficial].

## Sources
[S1] Iso-surface Extraction in n-D applied to Tracking Feature Curves across Scale, https://inria.hal.science/inria-00615083v1, fetched 2026-10-27 (unofficial)
