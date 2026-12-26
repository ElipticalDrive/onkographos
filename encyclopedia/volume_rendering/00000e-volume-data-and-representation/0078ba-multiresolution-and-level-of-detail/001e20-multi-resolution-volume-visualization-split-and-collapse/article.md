# Multi-Resolution Volume Visualization (Split-and-Collapse)

Also called: Split-and-Collapse

## Overview
Multi-Resolution Volume Visualization (Split-and-Collapse) is an interactive rendering method that dynamically adjusts the spatial resolution of different volume regions to fit within available hardware memory constraints [S1, unofficial]. It solves the problem of rendering large volumetric datasets interactively by applying a greedy algorithm that selects between refinement (split) and reduction (collapse) operations based on an error metric [S1, unofficial]. Unlike static level-of-detail approaches, it continuously updates the multi-resolution representation frame-to-frame to accommodate changes in viewpoint, region of interest, or transfer function [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A high-resolution volumetric dataset, hardware memory constraints (e.g., GPU memory capacity), and a current view state including camera position, region of interest, and transfer function [S1, unofficial].
*   **Output:** A multi-resolution representation of the volume, rendered as an image using either GPU-based ray casting or viewport-aligned planes with pre-integrated classification [S1, unofficial].

**Data Structures:**
The volume is partitioned into subvolumes or bricks, each tracking a resolution level [S1, unofficial]. The structure supports out-of-core techniques compatible with the memory page demands of the algorithm [S1, unofficial].

**Algorithm Steps:**
1.  **Error Measurement:** Calculate an error metric for each volume area that quantifies the approximation quality at the current resolution [S1, unofficial].
2.  **Greedy Selection:** Use a greedy algorithm to select the next refinement or reduction operation [S1, unofficial]. The selection is based on which operation provides the greatest improvement in multi-resolution approximation relative to the error metric, while respecting hardware memory constraints [S1, unofficial].
3.  **Operation Execution:** Apply the selected split or collapse operation to the chosen brick [S1, unofficial].
4.  **Optimization Verification:** An optimal polynomial algorithm can be used to compute the multi-resolution representation with minimum error, primarily to verify that the greedy algorithm's results are near-optimal [S1, unofficial].
5.  **Rendering:** Render the current multi-resolution representation [S1, unofficial]. Acceleration techniques include empty space skipping, early ray termination, and adaptive sampling [S1, unofficial]. Ray segments are adjusted appropriately at subvolume or brick boundaries [S1, unofficial].

**Formulas and Parameters:**
*   The specific mathematical definition of the error metric is not provided in the sources [S1, unofficial].
*   The specific polynomial algorithm for the optimal solution is not detailed in the sources [S1, unofficial].
*   Resolution is selected based on available memory, and parameters can be defined in object space or image space [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def split_and_collapse_render(volume_data, memory_limit, view_state):
    # Initialize bricks from volume data
    bricks = []
    for region in volume_data.partition_into_bricks():
        bricks.append({'region': region, 'resolution': 1.0, 'data': volume_data.sample(region, 1.0)})

    while True:
        # 1. Calculate error metric for each brick
        errors = []
        for brick in bricks:
            # Error metric definition not provided in sources [S1, unofficial]
            errors.append(brick['resolution']) # Placeholder for actual metric

        # 2. Greedy selection based on error improvement and memory budget
        current_memory = sum(b['resolution'] ** 3 for b in bricks)
        available_memory = memory_limit - current_memory
        best_op = None
        best_gain = -1.0

        for i, brick in enumerate(bricks):
            # Try split (refinement)
            if available_memory >= brick['resolution'] ** 3:
                gain_split = 1.0 / (brick['resolution'] * 2) # Standard improvement heuristic [G]
                if gain_split > best_gain:
                    best_gain = gain_split
                    best_op = ('split', i)
            # Try collapse (reduction)
            if brick['resolution'] > 0.125: # Minimum LOD threshold [G]
                gain_collapse = brick['resolution'] * 2 # Standard improvement heuristic [G]
                if gain_collapse > best_gain:
                    best_gain = gain_collapse
                    best_op = ('collapse', i)

        if best_op is not None:
            op_type, idx = best_op
            if op_type == 'split':
                bricks[idx]['resolution'] *= 2
                bricks[idx]['data'] = volume_data.upsample(bricks[idx]['region'], bricks[idx]['resolution'])
            else:
                bricks[idx]['resolution'] /= 2
                bricks[idx]['data'] = volume_data.downsample(bricks[idx]['region'], bricks[idx]['resolution'])

        # 3. Render current representation
        image = render_bricks(bricks, view_state)
        # Apply acceleration: empty space skipping, early ray termination, adaptive sampling
        # Adjust ray segments at brick boundaries
        # Blend adjacent LOD bricks to reduce artifacts [S1, unofficial]
        display_image(image)

        # 4. Update view state
        view_state = get_user_input_or_default_view()
    return bricks
```

**Edge Cases and Pitfalls:**
*   **Memory Bandwidth:** Limited bandwidth between main memory and GPU may prevent satisfying the required resolution across all volume areas during interaction [S1, unofficial].
*   **LOD Artifacts:** Artifacts may appear between bricks with different levels of detail in GPU ray casting [S1, unofficial]. A technique based on weighted blending of adjacent LOD bricks is used to reduce these artifacts [S1, unofficial].

## Subtopics

### Greedy vs. Optimal Selection
The method uses a greedy algorithm for real-time performance but validates it against a polynomial optimal algorithm [S1, unofficial].

### Rendering Backends
Supports both GPU-based ray casting and viewport-aligned planes with pre-integrated classification [S1, unofficial].

### Pre-integration Optimization
Reduces 3D pre-integration table construction time by reusing integrals from 2D pre-integration tables [S1, unofficial].

## Operating characteristics
*   **Complexity:** The algorithm complexity does not depend on the volume size, making it suitable for large volumes [S1, unofficial].
*   **Performance:** Enables interactive frame rates by dynamically adjusting resolution to fit memory constraints [S1, unofficial].
*   **Limitations:** Performance is bounded by memory bandwidth between main memory and GPU [S1, unofficial]. Artifacts can occur at LOD boundaries if not properly blended [S1, unofficial].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method was presented in the context of interactive high-performance volume rendering, specifically addressing the challenges of limited memory bandwidth and the need for dynamic resolution adjustment [S1, unofficial]. It is part of a broader effort to optimize volume rendering on modern graphics hardware using out-of-core techniques and multi-resolution representations [S1, unofficial].

## Sources
[S1] The Perspective Shear-Warp Algorithm in a Virtual Environment., https://www.researchgate.net/publication/220943822_The_Perspective_Shear-Warp_Algorithm_in_a_Virtual_Environment, fetched 2026-10-29 (unofficial)
