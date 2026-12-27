# Incremental Voxel Training
## Overview
Incremental Voxel Training is a training strategy that suppresses the optimization of peripheral voxels in early training stages to prevent overfitting and degenerate solutions (holes/floaters) in sparse input scenarios [S1]. It solves the problem of degenerate solutions caused by peripheral voxels near the camera planes acquiring high density values too early, which blocks the optimization of inner geometry [S1]. It sets itself apart from pure implicit methods by maintaining an explicit grid for final quality, and from static bounding approaches by dynamically expanding the trainable region to prevent early overfitting [S1].

## How it works
**Inputs and Outputs:**
- Input: Voxel grid $V \in \mathbb{R}^{C \times N_x \times N_y \times N_z}$ representing the radiance field, where $C$ is the feature dimension and $N_x, N_y, N_z$ are grid dimensions [S1].
- Input: Current training iteration $i$ [S1].
- Input: Maximum iteration steps for the increment process $M$ [S1].
- Input: Initial bounding box ratios $P_{min\_init}, P_{max\_init} \in [0, 1]^3$ [S1].
- Output: A logical condition determining which voxels are updated during the gradient step [S1].

**Data Structures:**
- The voxel grid $V$ is a dense tensor [S1].
- Optimization is restricted to a subset of indices defined by the expanding bounding box $B$, whose corner points are $P_{min}, P_{max} \in \mathbb{R}^3$ [S1].

**Parameters:**
- $M$: Pre-defined max iteration steps. Default value: 256 [S1].
- $P_{min\_init}$: Initial ratio for the minimum corner. Bounded inward-facing scenes: $(0.2, 0.2, 0.2)$ [S1]. Forward-facing scenes: $(0, 0, 0.995)$ [S1].
- $P_{max\_init}$: Initial ratio for the maximum corner. Bounded inward-facing scenes: $(0.8, 0.8, 0.8)$ [S1]. Forward-facing scenes: $(1, 1, 1)$ [S1].

**Algorithm:**
1. Calculate the expansion ratio $r(i)$ based on the current iteration $i$ and maximum iterations $M$:
   $$ r(i) = \min\left(\frac{i}{M}, 1\right) $$
   [S1]

2. Compute the current bounding box corners $P_{min}$ and $P_{max}$ in grid coordinates:
   $$ P_{min} = (P_{min\_init} \times (1 - r(i))) \odot (N_x, N_y, N_z) $$
   $$ P_{max} = (P_{max\_init} \times (1 - r(i)) + r(i)) \odot (N_x, N_y, N_z) $$
   where $\odot$ denotes element-wise multiplication [S1].

3. Define the set of valid voxel indices $\mathcal{I}_{valid}$ such that for a voxel at index $(x, y, z)$:
   $$ P_{min}[x] \le x < P_{max}[x] $$
   $$ P_{min}[y] \le y < P_{max}[y] $$
   $$ P_{min}[z] \le z < P_{max}[z] $$
   [S1]

4. During the gradient update step for the radiance field, only update the parameters of voxels where the index $(x, y, z) \in \mathcal{I}_{valid}$ [S1]. Voxels outside this box are frozen [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_trainable_mask(Nx, Ny, Nz, i, M, P_min_init, P_max_init):
    r_i = min(i / M, 1.0)
    P_min = [P_min_init[0] * (1.0 - r_i) * Nx,
             P_min_init[1] * (1.0 - r_i) * Ny,
             P_min_init[2] * (1.0 - r_i) * Nz]
    P_max = [P_max_init[0] * (1.0 - r_i) * Nx + r_i * Nx,
             P_max_init[1] * (1.0 - r_i) * Ny + r_i * Ny,
             P_max_init[2] * (1.0 - r_i) * Nz + r_i * Nz]
    mask = []
    for x in range(Nx):
        row = []
        for y in range(Ny):
            col = []
            for z in range(Nz):
                valid = (P_min[0] <= x < P_max[0]) and \
                        (P_min[1] <= y < P_max[1]) and \
                        (P_min[2] <= z < P_max[2])
                col.append(valid)
            row.append(col)
        mask.append(row)
    return mask
```
[G] The pseudocode uses a half-open interval `[P_min, P_max)` for discrete voxel indices to match the continuous-to-discrete mapping implied by the formula.

**Edge Cases and Pitfalls:**
- **Sparse Inputs:** Without this method, peripheral voxels close to the camera near planes acquire high density values at the initial stage, hindering the optimization of inner voxels [S1].

## Subtopics

### [Hybrid Regularization and Training Strategy](17808-hybrid-regularization-and-training-strategy.md)
A two-stage optimization method that uses an implicit neural network for initialization before switching to explicit grid optimization, mitigating overfitting in explicit feature grids. It sets itself apart from pure explicit regularization by using an intermediate implicit phase to provide a powerful initialization, and from pure implicit methods by discarding the network to allow direct grid optimization for higher final quality. Choose it when sparse inputs cause deterministic integration to overfit at specific voxels, leading to degenerate solutions like floaters or holes.

## Operating characteristics
- **Performance:** Prevents degenerate solutions (holes/floaters) in sparse input scenarios, leading to better rendering quality at novel views [S1].
- **Limitations:** Requires setting $M$ and initial ratios based on scene type (inward vs. forward-facing) [S1].
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]

## Background
Incremental Voxel Training was introduced in the paper "VGOS: Voxel Grid Optimization for View Synthesis from Sparse Inputs" (IJCAI-23) [S1]. It addresses limitations in previous voxel-based methods like DVGO, which suffered from overfitting to input views in sparse scenarios [S1].

## Sources
[S1] VGOS: Voxel Grid Optimization for View Synthesis from Sparse Inputs, https://doi.org/10.24963/ijcai.2023/157, fetched 2026-10-26
