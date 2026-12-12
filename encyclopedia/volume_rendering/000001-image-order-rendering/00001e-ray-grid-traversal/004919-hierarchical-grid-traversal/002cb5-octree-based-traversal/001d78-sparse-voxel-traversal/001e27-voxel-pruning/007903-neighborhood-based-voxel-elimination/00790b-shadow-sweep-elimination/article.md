# Shadow Sweep Elimination

Also called: Cell Removal, Direction-dependent voxel removal, Relevance Detection, View-Dependent Cell Removal for MIP, View-point dependent elimination

## Overview
Shadow Sweep Elimination is a view-dependent preprocessing technique that identifies and removes voxels that do not contribute to the Maximum Intensity Projection (MIP) for a specific set of viewing directions [S1, unofficial]. It solves the problem of redundant computation in MIP rendering by subdividing the viewing domain into disjoint clusters to minimize voxel dependencies, allowing for aggressive removal of hidden voxels [S1, unofficial]. Unlike parent methods that consider all neighbors regardless of view direction, Shadow Sweep Elimination exploits the geometric constraints of specific viewing clusters to reduce the number of neighbors checked from 6 to 3 per cell, achieving higher removal rates at the cost of storing multiple redundant datasets [S1, unofficial].

## How it works
The method operates in two main phases: preprocessing to identify relevant voxels for specific view-sets, and storage/optimization for rendering [S1, unofficial].

### Inputs and Outputs
*   **Input:** A 3D volume dataset with scalar values $d(V)$ for each voxel/cell [S1, unofficial].
*   **Output:** A set of `RenderList` structures, one for each of the 12 unique view-sets (clusters), containing only the voxels identified as potentially contributing to the MIP for that direction [S1, unofficial].

### Data Structures
The output is stored in a `RenderList` structure [S1, unofficial]:
*   **Structure:** An array of entries sorted by descending $C_{max}$ [S1, unofficial].
*   **Entry Layout:** Each entry is a 32-bit value containing reference coordinates $(x, y, z) = (\min(x_i), \min(y_i), \min(z_i))$ representing the eight vertices of the cell [S1, unofficial].
*   **Sorting Key:** The primary sort key is $C_{max}$ (the maximum value within the cell) [S1, unofficial]. Secondary sub-sorting within identical $C_{max}$ values is performed by descending $C_{min}$ [S1, unofficial].
*   **Storage Efficiency:** $C_{max}$ is stored as the key attribute at `RenderListEntry` [S1, unofficial].

### Algorithm Steps

#### 1. View-Set Decomposition
The viewing domain is decomposed into 24 clusters of viewing directions, where each cluster corresponds to a quarter-face of the directional cube [S1, unofficial]. Due to the symmetry of MIP (a MIP from direction $\vec{d}$ produces the same image as from $-\vec{d}$), only 12 of these 24 clusters need to be processed [S1, unofficial]. For any viewing direction within a cluster, a cell's relevance depends on at most 3 direct face-connected neighbors, compared to 6 in viewpoint-independent methods [S1, unofficial].

#### 2. Two-Pass Sweep for Each View-Set
For each of the 12 view-sets, a two-pass procedure is applied to propagate lower-bound estimations of ray maxima and identify irrelevant cells [S1, unofficial].

**Pass 1: Shadowed Voxel Sweep**
This pass processes cells in a spatially consecutive order (advancing front) corresponding to the direction of the viewing rays [S1, unofficial].
1.  Initialize a front containing the smallest maximum values for rays entering each voxel directly ahead of the front [S1, unofficial].
2.  For each voxel $V$ in the sweep order:
    *   Calculate the lowest possible value of a ray arriving at $V$, denoted $arr_V$ [S1, unofficial]:
        $$ arr_V = \min(min_1, min_2) $$
        where $min_1 = d(V_1)$ and $min_2 = d(V_2)$ are the values of voxels $V_1, V_2$ directly ahead of $V$ in the ray path [S1, unofficial].
    *   Determine if $V$ is irrelevant. A cell $C$ does not contribute if:
        $$ \forall i \mid (C_{max} \leq D_{imin}) $$
        where $D_i$ are the face-connected neighbors of $C$ and $D_{imin}$ is the minimum value of neighbor $D_i$ [S1, unofficial].
    *   In the context of the sweep, using lower-bound estimations $m$ from preceding cells:
        *   For Cluster 1 in 2D, rays enter through edges $\overline{v_1 v_4}$ or $\overline{v_4 v_3}$ [S1, unofficial]. Cell $C$ is irrelevant if:
            $$ m_{1,4} \geq \max(v_2, v_3) \quad \text{AND} \quad m_{3,4} \geq \max(v_1, v_2) $$
            where $m_{1,4}$ and $m_{3,4}$ are lower-bound estimations from preceding cells $D$ and $E$ [S1, unofficial].
    *   If $V$ is not removed, compute the value of rays after passing $V$:
        $$ \text{ray\_val}_{out} = \max(arr_V, d(V)) $$
    *   Propagate lower-bound estimations for rays leaving the cell to subsequent voxels [S1, unofficial]. For Cluster 1:
        *   Rays entering through $\overline{v_1v_4}$ leaving through $\overline{v_1v_2}$:
            $$ m_{1,2} = \max(\min(v_1, v_2), m_{1,4}) $$
        *   Rays entering through $\overline{v_1v_4}$ or $\overline{v_3v_4}$ leaving through $\overline{v_2v_3}$:
            $$ m_{2,3} = \max(\min(v_2, v_3), \min(m_{1,4}, m_{3,4})) $$
        [S1, unofficial].

**Pass 2: Leading Voxel Sweep**
This pass performs a scan opposite to the direction of viewing rays (inverted volume scan order) [S1, unofficial].
1.  Remove low-valued voxels in front of voxels containing unremoved local maxima [S1, unofficial].
2.  The removal logic is identical to Pass 1 but with inverted ray orientation [S1, unofficial].
3.  **Crucial Constraint:** Voxels removed in Pass 1 have no influence on ray maxima during this second sweep [S1, unofficial]. This prevents mutual elimination of cells and avoids holes in the volume [S1, unofficial].

#### 3. Tolerance Application
A user-specified removal tolerance (typical value: 1%) can be applied to remove cells that violate the exact irrelevance criteria by a small margin, compensating for noise [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shadow_sweep_elimination(volume, view_sets):
    """
    volume: 3D array of voxel values d(V)
    view_sets: dict mapping view_set_id to view_set_config
    view_set_config contains: ray_direction, entering_faces, leaving_faces, dimension, id
    Returns: dict mapping view_set_id to RenderList
    """
    render_lists = {}
    
    for vs_id, vs in view_sets.items():
        relevant_cells = []
        # Front stores lower-bound estimations for rays entering each cell's faces
        front = {face: float('inf') for face in vs.entering_faces}
        
        # Pass 1: Shadowed Voxel Sweep
        for cell in volume.cells_in_order(vs.ray_direction):
            # Get lower-bound estimations from preceding cells for entering faces
            m_in = {}
            for face in vs.entering_faces:
                if face in front:
                    m_in[face] = front[face]
                else:
                    m_in[face] = min(cell.vertex_values[face])
            
            # Check irrelevance
            is_irrelevant = False
            if vs.id == 1 and vs.dimension == 2:
                # Cluster 1 2D condition: m_{1,4} >= max(v2, v3) AND m_{3,4} >= max(v1, v2)
                if m_in.get('v1v4', float('inf')) >= max(cell.v2, cell.v3) and \
                   m_in.get('v3v4', float('inf')) >= max(cell.v1, cell.v2):
                    is_irrelevant = True
            else:
                # General condition: C_max <= min(D_i_min) for all face-connected neighbors
                if cell.C_max <= min(m_in.values()):
                    is_irrelevant = True
            
            if not is_irrelevant:
                relevant_cells.append(cell)
                # Compute ray value after passing cell
                arr_V = min(m_in.values()) if m_in else cell.d_value
                ray_out = max(arr_V, cell.d_value)
                
                # Propagate lower-bound estimations to subsequent cells
                for face in vs.leaving_faces:
                    if face == 'v1v2':
                        front[face] = max(min(cell.v1, cell.v2), m_in.get('v1v4', float('inf')))
                    elif face == 'v2v3':
                        front[face] = max(min(cell.v2, cell.v3), min(m_in.get('v1v4', float('inf')), m_in.get('v3v4', float('inf'))))
                    else:
                        front[face] = ray_out # Fallback for 3D/general cases
        
        # Pass 2: Leading Voxel Sweep
        active_cells = set(relevant_cells)
        front_2 = {face: float('inf') for face in vs.entering_faces_inverted}
        
        for cell in volume.cells_in_order(vs.ray_direction_inverted):
            if cell not in active_cells:
                continue # Removed in Pass 1, does not influence Pass 2
            
            m_in_2 = {}
            for face in vs.entering_faces_inverted:
                m_in_2[face] = front_2.get(face, min(cell.vertex_values[face]))
            
            # Check irrelevance in inverted direction (same logic as Pass 1)
            is_irrelevant_2 = False
            if cell.C_max <= min(m_in_2.values()):
                is_irrelevant_2 = True
            
            if is_irrelevant_2:
                active_cells.remove(cell)
            else:
                arr_V_2 = min(m_in_2.values()) if m_in_2 else cell.d_value
                ray_out_2 = max(arr_V_2, cell.d_value)
                for face in vs.leaving_faces_inverted:
                    front_2[face] = ray_out_2
        
        # Final RenderList construction
        final_cells = list(active_cells)
        final_cells.sort(key=lambda c: (c.C_max, c.C_min), reverse=True)
        render_list = []
        for cell in final_cells:
            entry = {
                'coords': (min(v.x for v in cell.vertices), min(v.y for v in cell.vertices), min(v.z for v in cell.vertices)),
                'C_max': cell.C_max,
                'C_min': cell.C_min
            }
            render_list.append(entry)
        render_lists[vs_id] = render_list
        
    return render_lists
```

### Parameters
*   **Removal Tolerance:** A user-specified factor (typical value: 1%) allowing removal of cells that violate exact criteria by a small margin to compensate for noise [S1, unofficial].

### Edge Cases and Pitfalls
*   **Mutual Elimination:** If cells removed in the first sweep were considered in the second sweep, it would result in mutual elimination of cells and lead to holes in the volume [S1, unofficial].
*   **Precision:** The method relies on exact comparisons ($C_{max} \leq D_{imin}$) [S1, unofficial]. Noise can cause valid cells to be incorrectly removed if tolerance is not applied [S1, unofficial].
*   **Boundary Conditions:** The advancing front must be correctly initialized at the volume boundaries for each view-set [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Sorting cells by $C_{max}$ and $C_{min}$ can be done using fast histogram-based sorting with complexity $O(N)$ [S1, unofficial]. The sweep itself is linear with respect to the number of voxels per view-set [S1, unofficial].
*   **Memory Complexity:** Direction-dependent preprocessing removes about three quarters of all voxels for each view-set [S1, unofficial]. For 24 view-sets, approximately one quarter of the original data is stored per set, resulting in 12 times the original memory cost [S1, unofficial]. With 1% tolerance, on average only about 30% of all cells remain as possibly contributing for a single view-set [S1, unofficial].
*   **Performance:** On a PII/450 PC, for a $256^2 \times 124$ volume, direction-dependent optimization removed 70% of voxels in 120 seconds [S1, unofficial]. Rendering speed-ups of 10–20 compared to other optimized high-quality MIP approaches are gained by this storage scheme [S1, unofficial].
*   **Strengths:** High removal rate for specific viewing directions; enables progressive refinement and early stopping for windowed rendering due to sorting by $C_{max}$ [S1, unofficial].
*   **Limitations:** High memory overhead due to redundant storage (12x original size); preprocessing time is significant [S1, unofficial].
*   **When to Use:** When sufficient memory is available and rendering is performed for a limited set of viewing directions or when interactive performance for specific views is critical [S1, unofficial].
*   **When Not to Use:** When memory is constrained or when viewing directions are arbitrary and not aligned with the precomputed clusters [S1, unofficial].

## Background
Shadow Sweep Elimination was introduced as an extension of neighborhood-based voxel elimination to handle view-dependent redundancy more efficiently [S1, unofficial]. It addresses the limitation of viewpoint-independent methods, which leave many voxels in the volume that only contribute to MIP for narrow ranges of viewing directions [S1, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
