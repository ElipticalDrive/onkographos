# AMR Grid Hierarchy & Time-stepping

Also called: AMR time-stepping algorithm, Nested AMR hierarchy

## Overview
This method defines the structural organization and temporal evolution of Adaptive Mesh Refinement (AMR) data, where the domain is partitioned into a nested hierarchy of successively refined axis-aligned grids [S1]. It solves the problem of managing multi-resolution data consistency and temporal synchronization, ensuring that finer grids advance at appropriate rates relative to coarser grids while maintaining physical accuracy through data synchronization [S1]. It sets itself apart from sibling methods by explicitly defining the recursive time-stepping logic and the "proper nesting" topological constraint that governs how grids of different refinement levels interact, whereas siblings like [Octree-based hierarchical structures](19897-octree-based-hierarchical-structures.md) focus on spatial indexing and [Interpolation and reconstruction methods](17874-interpolation-and-reconstruction-methods.md) focus on value estimation [G].

## How it works

### Inputs and Outputs
**Inputs:**
*   Initial coarsest grid hierarchy at $t=0$ [S1].
*   Refinement ratio $r$ (typically a power of two) [S1].
*   Maximum refinement level $l_{max}$ (user-set) [S1].
*   Convergence/stability criteria (e.g., based on vorticity or density gradients) [S1].

**Outputs:**
*   Updated grid hierarchy $G_{l,k}$ at time $t + \Delta t$ [S1].
*   Synchronized data values across levels [S1].

### Data Structures
The hierarchy consists of grids identified by $G_{l,k}$, where $l$ is the refinement level and $k$ is a unique grid ID at that level [S1]. A continuous set of grids at level $l$ is denoted $G_{l,k \to k+n}$ [S1]. Each grid contains cells with spatial dimensions $\Delta x_l, \Delta y_l, \Delta z_l$ and temporal step $\Delta t_l$ [S1].

### Formulas
Spatial refinement between level $l$ and $l+1$ is defined by:
$$ \Delta x_{l+1} = \frac{1}{r} \Delta x_l, \quad \Delta y_{l+1} = \frac{1}{r} \Delta y_l, \quad \Delta z_{l+1} = \frac{1}{r} \Delta z_l $$
where $r$ is the number of level $l+1$ cells fitting into one level $l$ cell per axis [S1].

Temporal refinement is defined by:
$$ \Delta t_{l+1} = \frac{\Delta t_l}{r} $$
[S1].

### Parameters
*   $r$: Refinement ratio. Typically a power of two for coding simplicity, though it may vary between successive levels (e.g., $r=2$ between $l$ and $l+1$, $r=4$ between $l+1$ and $l+2$) [S1].
*   $l_{max}$: Maximum refinement level [S1].

### Numbered Steps
The time-stepping algorithm is recursive [S1]. To advance the hierarchy from level $l$ to $l_{max}$:

1.  **Advance Level $l$:** Advance grid cells at level $l$ by one timestep $\Delta t_l$. Calculate data values. Assess cells for additional refinement using convergence criteria. Generate new cells at level $l+1$ where needed [S1].
2.  **Advance Level $l+1$:** Advance grid cells at level $l+1$ by $r$ timesteps using $\Delta t_{l+1}$. At each step, calculate data values. Assess for refinement; generate cells at level $l+2$ if $l+1 < l_{max}$ [S1].
3.  **Synchronize:** Synchronize data back up to grid cells at level $l$. This propagates accuracy from higher resolution data to lower levels, correcting/adjusting lower-level data with higher-resolution information [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def advance_amr_level(l, max_level, r, dt_l, convergence_criteria):
    # Step 1: Advance grid cells at level l by one timestep. Calculate data values. Assess cells for additional refinement via convergence criteria. Generate new cells at level l+1 where needed.
    for grid in grids_at_level(l):
        for cell in grid.cells:
            cell.advance(dt_l)
            cell.compute_data()
            if convergence_criteria(cell) and l < max_level:
                # Generate new cells at level l+1 [G]
                grid.refine(cell)

    # Step 2: Advance grid cells at level l+1 by r times using dt_{l+1}. At each step, calculate data values. Assess for refinement; generate cells at level l+2 if l+1 < l_max.
    if l + 1 <= max_level:
        dt_l_plus_1 = dt_l / r
        for _ in range(r):
            for grid in grids_at_level(l + 1):
                for cell in grid.cells:
                    cell.advance(dt_l_plus_1)
                    cell.compute_data()
                    if l + 1 < max_level and convergence_criteria(cell):
                        # Generate new cells at level l+2 [G]
                        grid.refine(cell)

        # Step 3: Synchronize data back up to grid cells at level l.
        # Propagate accuracy from higher resolution data to lower levels [S1]
        for coarse_grid in grids_at_level(l):
            for coarse_cell in coarse_grid.cells:
                fine_cells = [fc for fg in grids_at_level(l + 1) for fc in fg.cells if fc.overlaps(coarse_cell)]
                if fine_cells:
                    # Adopt finest grid available / average for synchronization [G]
                    coarse_cell.data = sum(fc.data for fc in fine_cells) / len(fine_cells)

    # Recurse to next level
    if l + 1 <= max_level:
        advance_amr_level(l + 1, max_level, r, dt_l_plus_1, convergence_criteria)
```

### Edge Cases and Pitfalls
*   **Multiple Grid Coverage:** A spatial location may be covered by multiple grids across levels (e.g., $G_{2,a}$ also covered by $G_{1,b}$ and $G_{0,c}$) [S1]. Visualization methods must handle this by adopting the finest grid available at any location to ensure accuracy [S1].
*   **Proper Nesting Constraint:** Grid cells of level $l$ cannot abut cells other than levels $l$, $l+1$, or $l-1$. Violations break the hierarchy assumptions [S1].
*   **Initial Refinement:** The initial refinement process at $t=0$ is iterative, repeating testing and refining until convergence criteria are met or $l_{max}$ is reached [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm performs recursive advancement and synchronization across levels [S1]. Not given in the sources. [S1]
*   **Memory Complexity:** Memory usage depends on the number of active grids and cells. Not given in the sources. [S1]
*   **Strengths:** Provides a framework for multi-resolution simulation data, ensuring temporal consistency and spatial accuracy through proper nesting and synchronization [S1].
*   **Limitations:** The proper nesting constraint restricts grid adjacency. Synchronization requires handling overlapping grids [S1].
*   **When to use:** Not given in the sources. [S1]

## Background
The method is based on the AMR grid hierarchy outlined by Berger and Colella [S1]. It is used in query-driven visualization of time-varying AMR data [S1].

## Sources
[S1] Query-Driven Visualization of Time-Varying Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc897115/?q=amr volume rendering, fetched 2026-10-28
