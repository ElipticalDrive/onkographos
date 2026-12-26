# Octree AMR Model Setup

Also called: AMR Decision Function Setup, Adaptive Octree Model Setup

## Overview
Octree AMR Model Setup configures a volume rendering or radiative transfer model to use an adaptive octree grid structure instead of a regular Cartesian grid, allowing for higher resolution in regions of interest while coarsening elsewhere [S1]. It differs from regular grid models by introducing a stochastic decision function that determines cell refinement based on local physical properties [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   `x`, `y`, `z`: NumPy ndarrays of cell center coordinates [S1]. These are passed separately to model functions to simplify calling them during grid building when refinement criteria depend on physical structure [S1].
    *   `dx`, `dy`, `dz`: Cell sizes [S1].
    *   `model`: An object providing methods to query physical properties (e.g., `getGasDensity`) [S1].
    *   `ppar`: A dictionary containing model parameters, including `threshold` and `nsample` [S1].
    *   `grid`: An optional existing `radmc3dOctree` or `radmc3dGrid` instance to avoid re-reading the spatial grid from file [S1].
*   **Outputs:**
    *   A boolean array indicating which cells should be refined (`True`) and which should not (`False`) [S1].
    *   A configured model structure ready for data reading and visualization [S1].

**Data Structures**
*   **Decision Function Signature:** The decision function must adhere to a fixed signature:
    ```python
    def decisionFunction(x=None, y=None, z=None, dx=None, dy=None, dz=None, model=None, ppar=None, **kwargs):
    ```
    Any extra keyword arguments (like `nsample` and `threshold`) are passed via `**kwargs` [S1].
*   **Model Function Signature:** For octree AMR compatible models, model functions (e.g., `getGasDensity`) accept three additional arguments compared to regular grids:
    ```python
    def func(x=None, y=None, z=None, grid=None, ppar=None):
    ```
    The `x`, `y`, `z` arrays contain cell center coordinates [S1].

**Numbered Steps**
1.  **Define Refinement Criteria:** Implement a decision function that receives cell centers and sizes [S1]. The function samples physical properties (e.g., gas density $\rho$) at random points within each cell [S1].
2.  **Sample Density:** For each cell, generate random offsets within the cell boundaries [S1]. The offsets are calculated as:
    $$ \text{offset} = (\text{random\_sample} - 0.5) \times \text{cell\_size} \times 4.0 $$
    where `random_sample` is a uniform random number in $[0, 1)$ [S1].
3.  **Evaluate Refinement Condition:** Calculate the relative density variation for each cell using the samples $\rho_i$:
    $$ \frac{\max{\rho_{\rm i}} - \min{\rho_\rm{i}}}{\max{\rho_{\rm i}}} > \text{threshold} $$
    If the condition is met, the cell is marked for refinement [S1].
4.  **Limit Refinement Depth:** Apply a maximum refinement level limit (`levelMaxLimit`) to prevent excessive depth [S1].
5.  **Read Data:** Use `analyze.readData` with `octree=True` [S1]. To optimize performance, pass an existing grid instance via the `grid` argument to avoid slow file-based tree traversal [S1].
6.  **Visualize:** Use `plotSlice2D` with `interpolateOctree` (nearest neighbor) to display 2D slices [S1]. Use `showgrid=True` and `gridalpha=0.1` to display cell boundaries [S1].

**Formulas**
*   **Refinement Condition:**
    $$ \frac{\max{\rho_{\rm i}} - \min{\rho_\rm{i}}}{\max{\rho_{\rm i}}} > \text{threshold} $$
    where $\rho_{\rm i}$ are gas density samples at random points within the cell [S1].
*   **Random Offset:**
    $$ \text{offset} = (\text{random\_sample} - 0.5) \times \text{cell\_size} \times 4.0 $$
    This ensures sampling points are distributed within the cell volume [S1].

**Parameters**
*   `nsample`: Number of random locations within the cell used to estimate density structure. Default example value: 30 [S1].
*   `threshold`: Lower limit for the relative density variation above which a cell is refined. Default example value: 0.9 [S1].
*   `levelMaxLimit`: Parameter to limit the maximum depth of the grid (highest refinement level). Can be set in `problem_params.inp` or as a keyword argument [S1].
*   `nproc`: Number of parallel processes used for interpolation in `plotSlice2D`. Example value: 3 [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def decisionFunction(x=None, y=None, z=None, dx=None, dy=None, dz=None, model=None, ppar=None, **kwargs):
    ncell = x.shape[0]
    nsample = kwargs['nsample']
    threshold = ppar['threshold']
    
    rho = np.zeros([ncell, nsample], dtype=np.float64)
    
    for isample in range(nsample):
        xoffset = (np.random.random_sample(ncell) - 0.5) * dx * 4.0
        yoffset = (np.random.random_sample(ncell) - 0.5) * dy * 4.0
        zoffset = (np.random.random_sample(ncell) - 0.5) * dz * 4.0
        rho[:, isample] = model.getGasDensity(x + xoffset, y + yoffset, z + zoffset, ppar=ppar)
    
    rho_max = rho.max(axis=1)
    rho_min = rho.min(axis=1)
    jj = ((rho_max - rho_min) / rho_max > threshold)
    
    decision = np.zeros(ncell, dtype=bool)
    if True in jj:
        decision[jj] = True
        
    return decision
```

**Edge Cases and Pitfalls**
*   **Stochasticity:** The refinement decision is stochastic because it uses random offsets [S1]. This causes the grid structure to change slightly between runs [S1].
*   **Reproducibility:** To ensure reproducible grid structures, use a fixed seed for the random number generator in the decision function and increase `nsample` [S1].
*   **Performance:** Reading the spatial grid from file is slow because it follows the tree node-by-node [S1]. Passing an existing grid instance to `readData` avoids this [S1].
*   **Visualization:** Simple 2D plotting cannot display irregularly spaced octree data directly [S1]. Use `plotSlice2D` with `interpolateOctree` for nearest-neighbor interpolation to a regular grid [S1].

## Subtopics

### Adaptive Octree Construction with 2:1 Balance and Surface Propagation
Not given in the sources. [S1]

### Octree-based AMR Data Splitting
Not given in the sources. [S1]

## Operating characteristics
*   **Time Complexity:** Grid building using array operations is significantly faster than reading the grid from file node-by-node [S1]. However, increasing `nsample` slows down the model setup as more density queries are performed [S1].
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Measured Performance:** Reading the spatial grid from file is slower than reading the density file or creating the grid in memory [S1]. Using `nproc=3` for interpolation in `plotSlice2D` provides parallel speedup [S1].
*   **Strengths:** Allows high resolution in regions with sharp density transitions (e.g., disk edges, gaps) while coarsening elsewhere [S1].
*   **Limitations:** Stochastic nature leads to non-reproducible grids unless seeded; higher `nsample` increases setup time [S1].
*   **When to Use:** When the physical structure (e.g., density gradients) dictates the need for adaptive resolution [S1].
*   **When Not to Use:** When reproducible grid structures are critical without the overhead of fixed seeds and high `nsample`, or when the scene lacks significant density variations requiring refinement [S1].

## Background
Octree AMR models were introduced in radmc3dPy to support adaptive mesh refinement for radiative transfer simulations [S1]. The method was introduced in radmc3dPy, with version 0.29 supporting both legacy grid-based and new coordinate-based (x, y, z) model function signatures to simplify refinement criteria integration [S1].

## Sources
[S1] Octree AMR models — radmc3dPy 0.30.2 documentation, https://www.ita.uni-heidelberg.de/~dullemond/software/radmc-3d/manual_rmcpy/tutorial_octree_models.html, fetched 2026-10-30
