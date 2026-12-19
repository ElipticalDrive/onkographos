# Ray-Profile Peeling

Also called: Feature Peeling, Feature-centric volume visualization, Malik et al. method

## Overview
Ray-Profile Peeling (also called Feature Peeling) is a view-dependent volume rendering technique that segments volumetric data into peelable layers by analyzing scalar value transitions along viewing rays, rather than accumulated opacity [S1, unofficial]. It solves the problem of interactive exploration of dense datasets (such as MRI or CT) without requiring manual transfer function specification, allowing users to browse underlying structures by peeling away surface features [S1, unofficial]. Unlike opacity peeling, which defines layers based on accumulated opacity thresholds and may split objects of interest among several layers, Ray-Profile Peeling identifies feature boundaries (valleys in the ray profile) to split rays at possible feature transition points [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset $V$, a camera position, and a viewing direction defining a grid of rays [S1, unofficial].
*   **Parameters:**
    *   `slope_threshold`: A user-specified threshold value used to determine if a transition point is valid based on the slope to the subsequent local maximum [S1, unofficial].
    *   `peeling_threshold`: A threshold for the importance value $I_{p_{xy}}$ to determine if a layer is significant enough to be peeled [S1, unofficial].
    *   Filter width: A low-pass filter kernel size (e.g., width 5 median filter) [S1, unofficial].
*   **Output:** A set of transition depths for each ray, defining the boundaries of feature layers [S1, unofficial].

**Data Structures:**
The algorithm processes each ray independently to find transition points [S1, unofficial]. For a single ray, the core data structure is the **Ray Profile**, a 1D array of scalar values sampled along the ray [S1, unofficial].

**Steps:**
1.  **Ray Casting and Profiling:** Cast view-dependent rays through the volumetric dataset to generate a ray profile based on scalar values encountered [S1, unofficial].
2.  **High-Frequency Noise Removal:** Apply a low-pass filter to the ray profile to smooth it and remove noise-induced transition points [S1, unofficial]. The reference implementation uses a median low-pass filter of width five [S1, unofficial]. Let the filtered profile be $P$.
3.  **Local Extrema Detection:** Scan the filtered profile $P$ to identify local minima and local maxima [S1, unofficial]. A **local minimum** is detected when the slope becomes positive after being non-positive [S1, unofficial]. A **local maximum** is detected when the slope becomes negative after a local minimum was found [S1, unofficial].
4.  **Slope Validation (Low-Frequency Noise Removal):** For each detected local minimum (candidate transition point), calculate the slope to the immediately following local maximum [S1, unofficial]. If the slope is less than `slope_threshold`, discard the local minimum as a false transition point caused by low-frequency noise and continue the search from the local maximum onward [S1, unofficial].
5.  **Importance Calculation:** If the slope exceeds `slope_threshold`, the local minimum is a valid transition point [S1, unofficial]. Calculate its importance value $I_{p_{xy}}$ based on its depth relative to the average depth of its 3x3 neighborhood in the ray grid [S1, unofficial]. If $I_{p_{xy}} > \text{peeling\_threshold}$, the transition point is accepted as a layer boundary [S1, unofficial].
6.  **Layer Generation:** The accepted transition points define the depths where rays are split [S1, unofficial]. These depths form irregular feature layers [S1, unofficial]. To avoid non-smooth layer boundaries caused by independent per-ray transition detection, neighboring ray transition points are smoothed or connected to form continuous layer surfaces [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_profile_peeling(volume, ray_grid, slope_threshold, peeling_threshold):
    """
    volume: 3D array of scalar values
    ray_grid: 2D list of ray objects, indexed by [x][y]
    slope_threshold: float, minimum slope to accept a transition
    peeling_threshold: float, minimum importance value to accept a layer
    """
    layers = []
    
    for ray in ray_grid:
        # Step 1 & 2: Sample and Filter
        raw_profile = [volume.sample(ray.position_at(i)) for i in range(ray.length)]
        filtered_profile = low_pass_filter(raw_profile, width=5)
        
        transition_points = []
        local_min_found = False
        local_min_pos = -1
        local_min_val = 0.0
        
        i = 0
        while i < len(filtered_profile) - 1:
            cur_val = filtered_profile[i]
            next_val = filtered_profile[i + 1]
            slope = next_val - cur_val
            
            # Step 3: Detect Local Minimum
            if slope > 0 and not local_min_found:
                local_min_found = True
                local_min_pos = i
                local_min_val = cur_val
            
            # Step 3: Detect Local Maximum
            elif slope < 0 and local_min_found:
                local_max_val = next_val
                
                # Step 4: Slope Validation
                val_slope = local_max_val - local_min_val
                
                if val_slope > slope_threshold:
                    # Step 5: Importance Calculation
                    importance = calculate_importance(ray, local_min_pos, ray_grid)
                    
                    if importance > peeling_threshold:
                        transition_points.append(local_min_pos)
                    
                    local_min_found = False
                    local_min_pos = -1
                    local_min_val = 0.0
                else:
                    # Discard min, continue search from local max
                    local_min_found = False
                    local_min_pos = -1
                    local_min_val = 0.0
                
                i += 1
            else:
                i += 1
        
        layers.append(transition_points)
        
    return layers

def calculate_importance(current_ray, depth, ray_grid):
    """
    Calculates importance based on depth relative to 3x3 neighborhood.
    """
    current_depth = depth
    neighbor_depths = []
    
    # Get depths of neighbors in 3x3 grid
    for neighbor_ray in get_3x3_neighbors(current_ray, ray_grid):
        if neighbor_ray.has_transition_points():
            # Use the first transition point depth as a proxy for neighborhood depth
            neighbor_depths.append(neighbor_ray.transition_points[0])
    
    if not neighbor_depths:
        return 0.0
        
    avg_neighbor_depth = sum(neighbor_depths) / len(neighbor_depths)
    importance = abs(current_depth - avg_neighbor_depth)
    return importance

def get_3x3_neighbors(ray, ray_grid):
    """
    Returns the 8 neighboring rays in the 3x3 grid centered on the given ray.
    Assumes ray_grid is a 2D list of rays indexed by [x][y].
    [G] Standard grid neighbor lookup.
    """
    neighbors = []
    x, y = ray.grid_index
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < len(ray_grid) and 0 <= ny < len(ray_grid[0]):
                neighbors.append(ray_grid[nx][ny])
    return neighbors

def low_pass_filter(data, width):
    """
    Simple median filter implementation.
    """
    n = len(data)
    half_w = width // 2
    filtered = []
    for i in range(n):
        start = max(0, i - half_w)
        end = min(n, i + half_w + 1)
        window = sorted(data[start:end])
        filtered.append(window[len(window)//2])
    return filtered
```

**Edge Cases and Pitfalls:**
*   **Noise:** High-frequency noise creates spurious local minima. The low-pass filter is critical. Low-frequency noise creates false transitions with shallow slopes, handled by `slope_threshold` [S1, unofficial].
*   **Boundary Conditions:** Rays hitting the volume boundary must be handled to avoid out-of-bounds sampling [G].
*   **Non-smooth Layers:** Independent per-ray detection can lead to jagged layer boundaries. The method notes that transition points are generated without neighbor input initially, but smoothing or connection is implied to create smooth layers [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and samples per ray, $O(N \cdot L)$, where $N$ is the number of rays and $L$ is the number of samples [S1, unofficial]. The filtering and derivative calculations are constant time per sample [S1, unofficial].
*   **Memory Complexity:** $O(N \cdot L)$ to store the ray profiles, or $O(N)$ if processed on-the-fly [S1, unofficial].
*   **Performance:** Allows real-time control of the level of peeling, making it interactive [S1, unofficial].
*   **Strengths:** No transfer function specification required; handles MRI/CT data well with denoising; keeps features intact [S1, unofficial].
*   **Limitations:** Relies on scalar value transitions; may fail in homogeneous regions with no clear features; sensitive to noise without proper filtering [S1, unofficial].
*   **Comparison:** Unlike opacity peeling, it splits rays at feature transition points rather than opacity thresholds, avoiding splitting objects of interest among several layers [S1, unofficial]. Unlike WYSIWYP, it searches for features in the raw data rather than the visible rendering profile [S2].

## Background
The technique is described in a dissertation on feature-centric volume visualization [S1, unofficial]. It was developed to address the limitations of opacity peeling (Rezk-Salama and Kolb) and to provide an interactive, transfer-function-free method for exploring medical datasets like MRI and CT [S1, unofficial]. The method is compared with opacity peeling and WYSIWYP [S1, unofficial][S2].

## Sources
[S1] Feature Centric Volume Visualization, https://doi.org/10.2312/diss.20098222, fetched 2026-10-26 (unofficial)
[S2] WYSIWYP: What You See Is What You Pick, https://doi.org/10.1109/tvcg.2012.292, fetched 2026-11-05
