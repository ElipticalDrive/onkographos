# Robust Grid Traversal


## Overview
Robust Grid Traversal is a modification to standard grid traversal that prevents numerical robustness errors by retaining the closest intersection parameter even if it falls outside the currently visited cell, terminating only when the cell's maximum ray parameter exceeds this retained value [S1]. Unlike traditional methods that discard intersections outside the current cell and require scene-dependent epsilon tests, this approach avoids premature rejection of valid candidates [S1].

## How it works
**Inputs and Outputs:**
- **Input:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), uniform grid structure mapping cells to primitive lists, and cell size $\Delta$ [G].
- **Output:** The closest intersection point $\mathbf{p}$ and its parameter $t_{hit}$, or null if no intersection is found [G].

**Data Structures:**
- **Ray State:**
  - $t_{min}$: Current cell entry parameter [G].
  - $t_{max}$: Current cell exit parameter [G].
  - $t_{hit}$: Parameter of the closest valid intersection found so far, initialized to $\infty$ [G].
- **Grid:** Uniform grid with cell-to-primitive mapping [G].

**Algorithm Steps:**
1. **Initialization:** Compute the initial $t_{min}$ and $t_{max}$ for the first cell entered by the ray. Set $t_{hit} = \infty$ [G].
2. **Traversal Loop:** While $t_{min} < t_{hit}$:
   a. **Process Cell:** For each primitive in the current cell, compute the intersection parameter $t_{prim}$ [G].
   b. **Update Hit:** If $t_{prim} < t_{hit}$, update $t_{hit} = t_{prim}$ [G].
   c. **Advance Ray:** Compute the next cell boundaries. Update $t_{min}$ and $t_{max}$ for the next cell [G].
   d. **Check Termination:** If $t_{max} \ge t_{hit}$, terminate and return the intersection corresponding to $t_{hit}$ [S1].
3. **Return:** If the loop completes without finding an intersection, return null [G].

**Key Modification:**
The critical distinction from standard DDA is the termination condition and the handling of intersection candidates [S1]. In standard DDA, an intersection computed for a primitive in cell $C_i$ is often discarded if its parameter $t$ is not within the spatial bounds of $C_i$ (i.e., $t < t_{min}^{C_i}$ or $t > t_{max}^{C_i}$) [S1]. Robust Grid Traversal retains $t_{hit}$ regardless of whether it falls within the current cell's spatial bounds [S1]. The traversal continues until the ray's exit parameter from the current cell ($t_{max}$) exceeds the closest hit found so far ($t_{hit}$) [S1]. This ensures that even if precision errors place a valid intersection slightly outside the current cell's computed bounds, it is not discarded prematurely [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def robust_grid_traversal(ray_origin, ray_direction, grid, cell_size):
    # [G] Standard DDA initialization
    t_hit = float('inf')
    cell = [int(ray_origin[i] / cell_size) for i in range(3)]
    step = [1 if ray_direction[i] > 0 else -1 for i in range(3)]
    t_delta = [cell_size / abs(ray_direction[i]) if ray_direction[i] != 0 else float('inf') for i in range(3)]
    t_max_axis = [float('inf')] * 3
    for i in range(3):
        if ray_direction[i] != 0:
            t_max_axis[i] = ((cell[i] + (1 if ray_direction[i] > 0 else 0)) * cell_size - ray_origin[i]) / ray_direction[i]
        else:
            t_max_axis[i] = float('inf')
    t_min = 0.0

    while t_min < t_hit:
        # [G] Standard primitive intersection test
        for prim in grid.get_primitives(cell):
            t_prim = intersect(ray_origin, ray_direction, prim) # [G] Standard primitive intersection test
            if t_prim is not None and t_prim < t_hit:
                t_hit = t_prim

        t_min = min(t_max_axis)
        idx = t_max_axis.index(t_min)
        t_max_axis[idx] += t_delta[idx]
        cell[idx] += step[idx]

        if t_min >= t_hit:
            break

    if t_hit == float('inf'):
        return None
    return ray_origin + t_hit * ray_direction
```

**Parameters:**
- No specific epsilon parameters are required, as the method avoids scene-dependent epsilon tests [S1].

**Edge Cases and Pitfalls:**
- **Precision Errors:** Standard DDA may reject intersections on grid bounding boxes or implied planes if they fall outside the current cell due to numerical errors [S1]. This method mitigates that by keeping the closest intersection parameter even if it falls outside the current cell [S1].
- **Termination:** The loop must terminate when $t_{max} \ge t_{hit}$ to avoid infinite loops or unnecessary traversal [S1].

## Subtopics

### [Cell-Local Ray Traversal](19343-cell-local-ray-traversal.md)
Cell-Local Ray Traversal is a ray-grid traversal method that computes cell-exit points and traversal distances using a normalized coordinate system local to each cell, preventing numerical drift and angle errors that accumulate when using global or canvas coordinates. It sets itself apart from Uniform Grid Traversal and Robust Grid Traversal by decoupling the precision of the intersection calculation from the global scale of the scene, allowing accurate traversal even with low-precision floating-point formats on mobile hardware.

## Operating characteristics
- **Time Complexity:** Same as standard DDA, $O(N)$ where $N$ is the number of cells traversed, plus intersection tests for primitives in visited cells [G].
- **Memory Complexity:** Same as standard DDA [G].
- **Strengths:** Eliminates the need for scene-dependent epsilon tests, which are hard to choose correctly [S1]. Prevents missed intersections due to numerical robustness errors [S1].
- **Limitations:** Requires storing and comparing $t_{hit}$ against $t_{max}$, but this is minimal overhead [G].
- **When to Use:** When standard DDA misses intersections due to precision errors [S1].

## Background
Robust Grid Traversal was introduced to address numerical robustness issues in grid-based ray tracing [S1]. While traditional methods like those by Cleary and Wyvill [CW88] are susceptible to these errors, Robust Grid Traversal provides a simple modification to existing methods [S1]. It is used by some researchers in the field [PH04], although many sources still discard intersections [Shi00, Suf07] [S1]. The method is particularly relevant in contexts where numerical stability is paramount [S1].

## Sources
[S1] Compact, Fast and Robust Grids for Ray Tracing, https://doi.org/10.1111/j.1467-8659.2008.01262.x, fetched 2026-10-24
