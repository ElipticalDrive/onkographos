# Two-Level Grid Ray Traversal

Also called: Modified DDA Traversal

## Overview
Two-Level Grid Ray Traversal is a ray-grid traversal algorithm designed for two-level hierarchical grid structures, modifying the standard Digital Differential Analyzer (DDA) algorithm to step through top-level cells and then treat each top cell as a uniform grid for leaf traversal [S1, unofficial]. It sets itself apart from uniform grid traversal by handling hierarchical data structures while maintaining SIMD-friendly coherence, and from other hierarchical methods by reusing decision variables between levels to minimize computational overhead [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of rays $R_o$, where all rays originate within a given top-level grid cell $o$ [S1, unofficial]. A two-level grid structure consisting of a top-level grid and leaf grids associated with each top-level cell [S1, unofficial].
*   **Output:** The sequence of top-level and leaf-level cells visited by each ray during traversal [S1, unofficial].

**Data Structures**
The algorithm operates on a two-level grid structure [S1, unofficial]. The top level is treated as a uniform grid [S1, unofficial]. Each top-level cell contains a reference to a leaf grid, which is also treated as a uniform grid during traversal [S1, unofficial]. The specific layout of the leaf grids is defined by the construction method, but the traversal logic assumes they behave as uniform grids during the leaf phase [S2, unofficial].

**Numbered Steps**
1.  **Top-Level Traversal:** Step through the top level of the two-level grid structure using the standard DDA algorithm, identical to traversing a uniform grid [S1, unofficial].
2.  **Leaf Initialization:** Upon entering a top-level cell, treat that cell as the origin for a new uniform grid traversal [S1, unofficial]. Reuse decision variables from the top-level traversal to spare computations when initializing the decision variables for the leaf level [S1, unofficial].
3.  **Leaf Traversal:** Advance through the leaf cells within the current top-level cell using the same DDA algorithm used for the top level [S1, unofficial].
4.  **Iteration:** Repeat steps 2 and 3 for each subsequent top-level cell entered by the rays [S1, unofficial].

**Formulas**
The algorithm relies on the coherence property of DDA traversal [S1, unofficial]. Let $R_o$ be a set of rays, all of which have origin (not necessarily the same) in a given grid cell $o$ [S1, unofficial].
*   **Statement:** If a cell $c$ is intersected by any ray $r \in R_o$ and is the $n$-th cell along $r$ counted from the origin, then $c$ will be the $n$-th cell along any ray $r^* \in R_o$ that intersects $c$ [S1, unofficial].
*   **Proof Basis:** Let $o$ be the 0-th cell along the rays in the set [S1, unofficial]. For each cell $c$, it holds that it is at distance $(x, y, z)$ from $o$, where $x, y$ and $z$ are integers denoting the distance (in number of cells) along the coordinate axis with the same name [S1, unofficial]. During traversal, rays advance with exactly one neighbor cell at a time, and the two cells share a side [S1, unofficial]. This means that $c$ will be traversed at $x+y+z = n$-th step of the traversal algorithm for any ray with origin in $o$ if at all [S1, unofficial].

**Parameters**
*   **Grid Density:** A single grid density is determined using the Surface Area Cost Model to work well with the traversal implementation for all test scenes [S1, unofficial].
*   **Typical Values:** Not given in the sources.

**Edge Cases and Pitfalls**
*   **Code Divergence:** Code divergence occurs only when rays disagree on which level of structure they need to traverse (i.e., whether to stay in the current leaf grid or move to a new top-level cell) [S1, unofficial]. Otherwise, the algorithm is SIMD-friendly [S1, unofficial].
*   **Memory Access:** A cell along the traversal path, if loaded, will be loaded exactly once from memory [S1, unofficial]. This property transfers to the two-level grid structure when traversing the top level and when rays agree on the first leaf cell when they traverse the leaves [S1, unofficial].
*   **Triangle Intersection:** Coherence in computations is lost during the ray-triangle intersection stage as soon as some rays traverse a full cell while others pass through an empty one, due to parallelization by assigning different rays to each thread [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_two_level_grid(rays, top_grid, leaf_grids):
    # Initialize top-level DDA state for all rays [G]
    top_state = []
    for ray in rays:
        cell = tuple(int(ray.origin[i] / top_grid.cell_size[i]) for i in range(3))
        t_max = [(top_grid.cell_size[i] - (ray.origin[i] % top_grid.cell_size[i])) / ray.dir[i] if ray.dir[i] != 0 else float('inf') for i in range(3)]
        t_delta = [top_grid.cell_size[i] / abs(ray.dir[i]) if ray.dir[i] != 0 else float('inf') for i in range(3)]
        step = [1 if ray.dir[i] > 0 else -1 for i in range(3)]
        top_state.append({'cell': cell, 't_max': t_max, 't_delta': t_delta, 'step': step, 'ray': ray})

    while any(not r.terminated for r in rays):
        transitioning = []
        for s in top_state:
            if s['ray'].terminated:
                transitioning.append(False)
                continue
            axis = min(range(3), key=lambda d: s['t_max'][d])
            transitioning.append(s['t_max'][axis] <= s['ray'].t_max)

        if any(transitioning):
            for i, s in enumerate(top_state):
                if transitioning[i]:
                    axis = min(range(3), key=lambda d: s['t_max'][d])
                    s['cell'] = tuple(s['cell'][d] + s['step'][d] for d in range(3))
                    s['t_max'][axis] += s['t_delta'][axis]
                    # Initialize leaf DDA state, reusing t_delta and step from top level [S1, unofficial]
                    leaf_cell = s['cell']
                    leaf_grid = leaf_grids[leaf_cell]
                    leaf_t_delta = s['t_delta']
                    leaf_step = s['step']
                    leaf_t_max = [0.0, 0.0, 0.0]
                    # Advance leaf DDA to first leaf boundary
                    for _ in range(3):
                        axis = min(range(3), key=lambda d: leaf_t_max[d])
                        leaf_t_max[axis] += leaf_t_delta[axis]
                    s['leaf_state'] = {'cell': leaf_cell, 't_max': leaf_t_max, 't_delta': leaf_t_delta, 'step': leaf_step, 'grid': leaf_grid}

        for i, s in enumerate(top_state):
            if s['ray'].terminated or 'leaf_state' not in s:
                continue
            leaf = s['leaf_state']
            axis = min(range(3), key=lambda d: leaf['t_max'][d])
            leaf['cell'] = tuple(leaf['cell'][d] + leaf['step'][d] for d in range(3))
            leaf['t_max'][axis] += leaf['t_delta'][axis]
            # Process leaf cell data [S1, unofficial]
```

## Operating characteristics
*   **Time Complexity:** The traversal is described as "very inexpensive" [S1, unofficial]. The complexity is similar to uniform grid traversal, with the added cost of handling the two-level structure, which is mitigated by reusing decision variables [S1, unofficial].
*   **Memory Complexity:** Memory access is optimized such that a traversed cell is loaded exactly once from memory [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** The algorithm favors coherent rays [S1, unofficial]. Performance degrades if rays are incoherent, leading to code divergence when rays disagree on which level of structure they need to traverse [S1, unofficial].
*   **Strengths:** SIMD (or SIMT) friendly due to lack of code divergence except when rays disagree on level transitions [S1, unofficial]. Efficient memory access as cells are loaded exactly once [S1, unofficial]. Reuse of decision variables reduces computational overhead [S1, unofficial].
*   **Limitations:** Code divergence when rays disagree on level transitions [S1, unofficial]. Loss of coherence during ray-triangle intersection if rays traverse different cell types (full vs. empty) [S1, unofficial].
*   **When to use:** When rendering with two-level hierarchical grids on GPUs, especially with coherent rays [S1, unofficial].
*   **When not to use:** When rays are highly incoherent, causing frequent disagreements on which structural level to traverse, which induces code divergence [S1, unofficial].

## Background
*   **Origin:** The algorithm is a modification of the DDA traversal algorithm by Amanatides and Woo [AW87] [S1, unofficial].
*   **History:** It was developed for use with two-level grids for ray tracing on GPUs [S1, unofficial]. The authors note that they used the Surface Area Cost Model to determine grid density [S1, unofficial].
*   **Usage:** Used in GPU-based ray tracing systems employing two-level hierarchical grids [S1, unofficial].

## Sources
[S1] Two-Level Grids for Ray Tracing on GPUs, https://webhome.cs.uvic.ca/~blob/downloads/tyler/paper1227_final.pdf, fetched 2026-10-25 (unofficial)
[S2] Two-Level Grids for Ray Tracing on GPUs, https://studylib.net/doc/18458638/two-level-grids-for-ray-tracing-on-gpus, fetched 2026-10-25 (unofficial)
[S3] Two-Level Grids for Ray Tracing on GPUs, https://www.readkong.com/page/two-level-grids-for-ray-tracing-on-gpus-8829848, fetched 2026-10-25 (unofficial)
