# Hero-like 4-Connectivity (H4T)


## Overview
Hero-like 4-Connectivity (H4T) is a ray-grid traversal algorithm that guarantees strict 4-connectivity by explicitly resolving axis-ordering ambiguities at cell boundaries [S1, unofficial]. It distinguishes itself from [Coherent Grid Traversal](2987-coherent-grid-traversal.md) and its sibling [Hierarchical Planes 4-Connectivity (HP4T)](3444-hierarchical-planes-4-connectivity-hp4t.md) by using a stable sort on plane intersection parameters to deterministically break ties, ensuring that diagonal jumps between cells are never taken [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (non-zero), grid bounds, and voxel size [G].
*   **Output:** A sequence of visited voxel coordinates $(x, y, z)$ and their corresponding entry distances $t$ [G].

**Data Structures:**
*   **Plane Events:** A list of intersection events. Each event contains $t$ (distance to the next grid plane boundary) and $axis$ (integer identifier: $0$ for $x$-axis, $1$ for $y$-axis) [S1, unofficial].
*   **Current Position:** Integer voxel coordinates $(x, y, z)$ [S1, unofficial]. The method may produce fractional grid positions during intermediate calculations, which must be floored before reading the grid data [S1, unofficial].

**Steps:**
1.  **Initialize Starting Cell:** Perform a 2x2 cell test to identify the candidate cells the ray passes through and select the correct entry cell [S1, unofficial].
2.  **Compute Plane Distances:** Calculate the $t$-values where the ray intersects the next $x$, $y$, and $z$ grid planes [G].
3.  **Associate Axis Identifiers:** For each candidate plane intersection, associate the $t$-value with an axis number: $0$ for $x$-axis planes and $1$ for $y$-axis planes [S1, unofficial].
4.  **Stable Sorting:** Sort the plane events using a stable sorting algorithm. The primary sort key is the $axis$ identifier (ascending), and the secondary sort key is the $t$-value (ascending) [S1, unofficial].
    *   **Rationale:** This preserves the axis order for equal $t$-values. If an $x$-plane and a $y$-plane are tied (i.e., the ray hits a corner or edge exactly), the $x$-plane is chosen first. This deterministic tie-breaking ensures 4-connectivity is preserved by preventing diagonal jumps between cells [S1, unofficial].
5.  **Traverse:** Iterate through the sorted events. Update the current voxel position based on the axis of the processed event. Floor the resulting position before reading the grid data [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def h4t_traverse(ray_origin, ray_direction, grid_min_vox, grid_max_vox, voxel_size):
    # 1. Initialize starting cell using a 2x2 cell test
    current_pos = find_start_cell(ray_origin, grid_min_vox, grid_max_vox, voxel_size)
    
    # 2. Compute initial distances to next grid planes and step deltas
    t_x = compute_t_plane(ray_origin, ray_direction, 0, current_pos, voxel_size)
    t_y = compute_t_plane(ray_origin, ray_direction, 1, current_pos, voxel_size)
    t_z = compute_t_plane(ray_origin, ray_direction, 2, current_pos, voxel_size)
    
    step_x = voxel_size / ray_direction[0] if ray_direction[0] != 0 else float('inf')
    step_y = voxel_size / ray_direction[1] if ray_direction[1] != 0 else float('inf')
    step_z = voxel_size / ray_direction[2] if ray_direction[2] != 0 else float('inf')
    
    visited = []
    
    while is_inside_grid(current_pos, grid_min_vox, grid_max_vox):
        visited.append(current_pos)
        
        # 3. Associate t-values with axis identifiers
        events = [
            {'t': t_x, 'axis': 0},
            {'t': t_y, 'axis': 1},
            {'t': t_z, 'axis': 2}
        ]
        
        # 4. Stable sort: primary key axis (asc), secondary key t (asc)
        # Python's sort is stable. Sorting by (axis, t) ensures axis priority for ties.
        events.sort(key=lambda e: (e['axis'], e['t']))
        
        # 5. Process the earliest event
        event = events[0]
        if event['axis'] == 0:
            current_pos[0] += 1 if ray_direction[0] > 0 else -1
            t_x += step_x
        elif event['axis'] == 1:
            current_pos[1] += 1 if ray_direction[1] > 0 else -1
            t_y += step_y
        elif event['axis'] == 2:
            current_pos[2] += 1 if ray_direction[2] > 0 else -1
            t_z += step_z
            
    return visited

def find_start_cell(ray_origin, grid_min_vox, grid_max_vox, voxel_size):
    # 2x2 cell test: checks the 4 surrounding cells in the x-y plane to find the correct entry cell
    base_x = floor(ray_origin[0] / voxel_size)
    base_y = floor(ray_origin[1] / voxel_size)
    base_z = floor(ray_origin[2] / voxel_size)
    
    for dx in (0, 1):
        for dy in (0, 1):
            cell = (base_x + dx, base_y + dy, base_z)
            if is_inside_grid(cell, grid_min_vox, grid_max_vox):
                cell_min = (cell[0] * voxel_size, cell[1] * voxel_size, cell[2] * voxel_size)
                cell_max = ((cell[0] + 1) * voxel_size, (cell[1] + 1) * voxel_size, (cell[2] + 1) * voxel_size)
                if (cell_min[0] <= ray_origin[0] < cell_max[0] and
                    cell_min[1] <= ray_origin[1] < cell_max[1] and
                    cell_min[2] <= ray_origin[2] < cell_max[2]):
                    return cell
    return (base_x, base_y, base_z)

def compute_t_plane(origin, direction, axis, current_voxel, voxel_size):
    # Computes t to the next grid plane in the given axis direction
    if direction[axis] == 0:
        return float('inf')
    voxel_coord = current_voxel[axis] * voxel_size
    plane_coord = voxel_coord + voxel_size if direction[axis] > 0 else voxel_coord
    return (plane_coord - origin[axis]) / direction[axis]

def is_inside_grid(pos, grid_min_vox, grid_max_vox):
    return (grid_min_vox[0] <= pos[0] <= grid_max_vox[0] and
            grid_min_vox[1] <= pos[1] <= grid_max_vox[1] and
            grid_min_vox[2] <= pos[2] <= grid_max_vox[2])
```

**Edge Cases and Pitfalls:**
*   **Ties:** The core mechanism relies on the stable sort to break ties between axes. If the sort is not stable or the axis priority is not enforced, diagonal jumps may occur, violating 4-connectivity [S1, unofficial].
*   **Fractional Positions:** The method may produce fractional grid positions during intermediate calculations. These must be floored before accessing the grid data [S1, unofficial].
*   **Code Complexity:** The implementation is significantly more complex than simpler traversal methods, requiring careful handling of the sorting logic and plane updates [S1, unofficial].

## Subtopics

### [Hierarchical Planes 4-Connectivity (HP4T)](3444-hierarchical-planes-4-connectivity-hp4t.md)
A hierarchical variant for SVOs that also enforces 4-connectivity but uses clamping logic on non-hit axes to avoid surface normal ambiguities.

## Operating characteristics
*   **Correctness:** H4T achieved 100% correctness for both position and normal in randomized testing (100,000,000 cases) and specific test cases (2,883,496 cases) [S1, unofficial].
*   **Comparison:** It is more accurate than HP4T and HP8T, which achieved 99.99% correctness in randomized tests and lower in specific cases [S1, unofficial].
*   **Complexity:** The method is described as complex, with the C code spanning multiple pages, suggesting higher implementation and potentially runtime overhead compared to simpler coherent traversal methods [S1, unofficial].
*   **Performance:** Specific performance metrics (time/memory) are not provided in the sources.

## Background
H4T was developed as part of a project investigating hierarchical ray traversal algorithms [S1, unofficial]. The method's correctness was discovered late in the project, leading to its exclusion from the published C code due to length constraints [S1, unofficial]. A custom C testing program compiled with GCC was used to evaluate correctness and performance [S1, unofficial].

## Sources
[S1] versal algorithm for ray tracing Hur man gör en hierarkisk ..., https://kth.diva-portal.org/smash/get/diva2:2069409/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
