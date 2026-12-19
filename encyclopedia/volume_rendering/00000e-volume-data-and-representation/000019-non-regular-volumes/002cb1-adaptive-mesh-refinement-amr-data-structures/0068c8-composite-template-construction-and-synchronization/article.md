# Composite Template Construction and Synchronization

Also called: Composite Template Construction & Synchronization, Composite Template Method, Composite Template Construction

## Overview
Composite Template Construction and Synchronization is a two-step preprocessing method for compositing and synchronizing Adaptive Mesh Refinement (AMR) data from a series of timesteps to enable query-driven visualization on a common grid hierarchy [S1]. It solves the problem of temporal disparities in spatial refinement, where the disparity of cell refinement between grid hierarchies at a fixed spatial location across timesteps prevents the simultaneous evaluation of data necessary for many visualization algorithms [S1]. Unlike temporally sequential methods that render individual timesteps as an animation, this method presents important features from multiple timesteps in a single, meaningful image (multitemporal visualization) [S1]. It differs from independent grid treatment or physical combination by preserving the greatest refinement from each timestep and providing a consistent basis for mapping across timesteps [S1].

## How it works
The method consists of two distinct phases: Composite Template Construction and Grid Synchronization [S1].

### Inputs and Outputs
**Inputs:**
*   A subset of selected timesteps from a time-varying AMR dataset [S1].
*   Each timestep consists of a unique grid hierarchy, consisting of multiple levels of cell refinement [S1].
*   Grid cells are properly nested, meaning cells at level $l$ do not abut cells at level $l-2$ or lower without intermediate levels [S1].
*   Refinement ratio $r$ (typically $r=2$) [S1].

**Outputs:**
*   A **Composite Template**: A unified reference grid structure that preserves the highest level of refinement from each timestep utilized in its construction [S1].
*   **Synchronized Timesteps**: Each original timestep’s grid hierarchy mapped to the composite template, enabling multitemporal query-driven visualization [S1].

### Data Structures
The composite template is an AMR grid hierarchy [S1]. It maintains the same structural properties as the input hierarchies:
*   **Levels:** Integer levels $l$ from $0$ to $l_{max}$ [S1].
*   **Cells:** Grid cells at each level, properly nested [S1].
*   **Values:** Cell-centered scalar values associated with each cell [S1].

### Step 1: Composite Template Construction
This step generates a unified grid template from the AMR grid hierarchies of the selected timesteps [S1]. The process is refinement-level ordered [S1].

1.  Identify the maximum refinement level $l_{max}$ present across all selected timesteps [S1].
2.  **Initialize** the composite template as empty [G].
3.  **Iterate** downwards from level $l = l_{max}$ to $l = 0$ [S1]:
    a. For each timestep in the selected subset:
        i. Identify all grid cells at level $l$ [S1].
        ii. For each cell, check if a higher-resolution grid cell (at level $> l$) has already been placed in the same spatial position in the composite template [S1].
        iii. **Condition:** Add the cell to the composite template **if and only if** no higher-resolution grid cell has already been placed at that spatial position [S1].
4.  The resulting template preserves the greatest refinement from each timestep [S1].

### Step 2: Grid Synchronization
This step aligns variable information from each timestep’s grid hierarchy to the composite template [S1].

1.  For each timestep in the selected subset:
    a. **Identify** grid cells from the original timestep hierarchy that map to regions of greater refinement in the composite template [S1]. Specifically, identify cells that are coarser than the corresponding cells in the composite template [S1].
    b. **Regrid:** Iteratively divide the original grid cell into a nested group of increasingly refined cells [S1].
        i. The iterative refinement proceeds until the created grid cells are identical in refinement and hierarchical ordering to the group of nested grid cells in the composite template [S1].
    c. **Propagate Values:** Propagate the cell-centered value of the original grid cell to the centers of the newly created grid cells [S1].
2.  After synchronization, every grid cell from any AMR grid hierarchy used to construct the composite template can be mapped to a grid cell of equivalent refinement in the template [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_composite_template(timesteps):
    """
    timesteps: list of lists of lists of dicts.
               timesteps[t][l][c] contains {'pos': (x,y,z), 'level': l, 'value': v}
    Returns: dict mapping spatial positions to the finest cell placed there.
    """
    template = {}
    l_max = 0
    for ts in timesteps:
        for level_cells in ts:
            for cell in level_cells:
                if cell['level'] > l_max:
                    l_max = cell['level']
    for l in range(l_max, -1, -1):
        for ts in timesteps:
            if l < len(ts):
                for cell in ts[l]:
                    pos = cell['pos']
                    if pos not in template:
                        template[pos] = cell
    return template

def synchronize_timestep(timestep, composite_template):
    """
    Returns a list of synchronized cells matching the composite template's structure.
    """
    synchronized = []
    for level_cells in timestep:
        for cell in level_cells:
            pos = cell['pos']
            if pos not in composite_template:
                continue
            target_cell = composite_template[pos]
            if cell['level'] == target_cell['level']:
                synchronized.append({'pos': pos, 'level': cell['level'], 'value': cell['value']})
            else:
                new_cells = regrid_cell(cell, target_cell['level'])
                synchronized.extend(new_cells)
    return synchronized

def regrid_cell(cell, target_level, r=2):
    """
    Recursively subdivides a cell until it reaches target_level.
    Assumes 3D space and refinement ratio r.
    """
    if cell['level'] == target_level:
        return [cell]
    children = []
    for dx in range(r):
        for dy in range(r):
            for dz in range(r):
                child = {
                    'pos': (cell['pos'][0] + dx / r, cell['pos'][1] + dy / r, cell['pos'][2] + dz / r),
                    'level': cell['level'] + 1,
                    'value': cell['value']
                }
                children.extend(regrid_cell(child, target_level, r))
    return children
```

### Parameters
*   **Refinement Ratio ($r$):** Typically $r=2$ [S1].
*   **Selected Timesteps:** The subset of timesteps used to build the template [S1]. The choice of timesteps affects storage costs [S1].

### Edge Cases and Pitfalls
*   **Storage Costs:** A large number of compositing steps may cause the template to represent the entire domain at the finest refinement level [S1]. While the template itself is not the expensive factor with respect to storage, the synchronization of AMR timesteps with this fully refined template increases storage costs significantly [S1].
*   **Disparity of Refinement:** The method resolves disparities in cell refinement between grid hierarchies at a fixed spatial location across timesteps [S1]. If disparities are not resolved, simultaneous evaluation of data for many visualization algorithms is prevented [S1].
*   **Nested Property:** The method assumes properly nested grids, where cells at level $l$ do not abut cells at level $l-2$ or lower [S1].

## Operating characteristics
*   **Memory Complexity:** The memory usage is dominated by the composite template and the synchronized timesteps [S1]. In the worst-case scenario, where the composite template represents the entire domain at the finest refinement level, storage costs for synchronization are high [S1].
*   **Performance:** By synchronizing all timesteps to a common AMR template, query processing work can be moved to the GPU, greatly accelerating the performance of query-driven visualization (QDV) analysis [S1].
*   **Strengths:** Preserves the greatest refinement from each timestep, ensuring high-fidelity data is used [S1]. Provides a consistent basis for mapping across timesteps [S1]. Enables multitemporal visualization in a single image [S1].
*   **Limitations:** Potential for high storage costs if many timesteps with disparate refinement patterns are synchronized [S1]. The method is a preprocessing step, adding overhead before visualization [S1].

## Background
The method was developed by Luke J. Gosink, John C. Anderson, and Kenneth I. Joy at the Institute for Data Analysis and Visualization (IDAV) at the University of California, Davis [S1]. It was presented in a paper titled "Query-Driven Visualization of Time-Varying Adaptive Mesh Refinement Data," published in IEEE Transactions on Visualization and Computer Graphics (TVCG) in August 2008, posted online on 19 October 2008 [S1]. The work addresses challenges in visualizing time-varying AMR data using query-driven visualization (QDV) approaches, which allow users to process ad-hoc queries over large-scale datasets [S1]. The method integrates with a GPU-based query engine called the Bin-Hash index [S1].

## Sources
[S1] Query-Driven Visualization of Time-Varying Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc897115/?q=amr volume rendering, fetched 2026-10-28
