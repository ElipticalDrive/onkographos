# Flood Fill for Minkowski Sum Boundary Identification

## Overview
This method identifies the outer boundary of a Minkowski sum by propagating a "filled" state from the exterior into the interior volume, stopping when blocked by the object's boundary [S1]. It builds on [Slice Filling with BFS Propagation](1909-slice-filling-with-bfs-propagation.md) by using a global iterative flood fill rather than slice-local propagation to determine which voxels are outside the Minkowski sum [S1]. Unlike Lien's method [S1], which handles internal holes and generates exact boundary representations, this approach is approximate but significantly faster [S1].
## How it works
**Inputs and Outputs:**
- $T_o$: Input/output 3D texture representing the current state of the flood fill [S1]. Value 1 indicates a voxel is filled (exterior), 0 indicates empty (interior) [S1].
- $T_b$: Input 3D texture representing the boundary of the Minkowski sum object [S1]. Value 1 indicates a boundary voxel, 0 otherwise [S1].
- Output: The updated $T_o$ containing the identified outer boundary voxels [S1].
**Data Structures:**
- $T_o$, $T_b$, $T_{new}$, $T_{mask}$: 3D textures of size $N_x \times N_y \times N_z$ [S1].
**Algorithm Steps:**
1. Initialize $T_o$ by subtracting the intersection with the target boundary: $T_o \leftarrow T_o - (T_o \cap T_b)$ [S1]. This ensures boundary voxels are not marked as filled exterior [S1].
2. Create $T_{new}$ and $T_{mask}$; clear all voxels of $T_{mask}$ to 0 [S1].
3. Identify initial candidates: For all voxels $(i, j, k)$, if at least one neighbor has value 1 in $T_o$, set $T_{mask}(i, j, k) = 1$ [S1].
4. Repeat the following loop until convergence:
    a. Clear all voxels of $T_{new}$ to 0 [S1].
    b. For all voxels $(i, j, k)$ satisfying $T_{mask}(i, j, k) = 1$: if $T_o(i, j, k) = 0$ and $T_b(i, j, k) = 0$, then set $T_o(i, j, k) = 1$ and $T_{new}(i, j, k) = 1$ [S1].
    c. Clear all voxels of $T_{mask}$ to 0 [S1].
    d. Identify next candidates: For all voxels $(i, j, k)$, if at least one neighbor has value 1 in $T_{new}$, set $T_{mask}(i, j, k) = 1$ [S1].
    e. Check termination: If $\forall (i, j, k), T_{new}(i, j, k) = 0$, exit loop [S1].
5. Delete $T_{new}$ and $T_{mask}$; return $T_o$ [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def flood_fill(T_o, T_b, Nx, Ny, Nz):
    # Step 1: Initialize To by removing boundary intersection
    for k in range(Nz):
        for j in range(Ny):
            for i in range(Nx):
                if T_o[k][j][i] == 1 and T_b[k][j][i] == 1:
                    T_o[k][j][i] = 0
    # Step 2: Create Tnew and Tmask, clear Tmask
    T_new = [[[0] * Nx for _ in range(Ny)] for _ in range(Nz)]
    T_mask = [[[0] * Nx for _ in range(Ny)] for _ in range(Nz)]
    # Step 3: Initialize Tmask based on neighbors in To
    for k in range(Nz):
        for j in range(Ny):
            for i in range(Nx):
                has_filled_neighbor = False
                for di, dj, dk in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
                    ni, nj, nk = i + di, j + dj, k + dk
                    if 0 <= ni < Nx and 0 <= nj < Ny and 0 <= nk < Nz:
                        if T_o[nk][nj][ni] == 1:
                            has_filled_neighbor = True
                            break
                if has_filled_neighbor:
                    T_mask[k][j][i] = 1
    # Step 4: Repeat loop
    while True:
        # Clear Tnew
        for k in range(Nz):
            for j in range(Ny):
                for i in range(Nx):
                    T_new[k][j][i] = 0
        # Propagate fill
        for k in range(Nz):
            for j in range(Ny):
                for i in range(Nx):
                    if T_mask[k][j][i] == 1:
                        if T_o[k][j][i] == 0 and T_b[k][j][i] == 0:
                            T_o[k][j][i] = 1
                            T_new[k][j][i] = 1
        # Clear Tmask
        for k in range(Nz):
            for j in range(Ny):
                for i in range(Nx):
                    T_mask[k][j][i] = 0
        # Identify next candidates from Tnew
        for k in range(Nz):
            for j in range(Ny):
                for i in range(Nx):
                    has_new_neighbor = False
                    for di, dj, dk in [(-1,0,0), (1,0,0), (0,-1,0), (0,1,0), (0,0,-1), (0,0,1)]:
                        ni, nj, nk = i + di, j + dj, k + dk
                        if 0 <= ni < Nx and 0 <= nj < Ny and 0 <= nk < Nz:
                            if T_new[nk][nj][ni] == 1:
                                has_new_neighbor = True
                                break
                    if has_new_neighbor:
                        T_mask[k][j][i] = 1
        # Termination check
        all_zero = True
        for k in range(Nz):
            for j in range(Ny):
                for i in range(Nx):
                    if T_new[k][j][i] != 0:
                        all_zero = False
                        break
                if not all_zero:
                    break
            if not all_zero:
                break
        if all_zero:
            break
    # Step 5: Cleanup and return
    del T_new
    del T_mask
    return T_o
```
**Parameters:**
- Resolution: Typically $512^3$ or $1024^3$ [S1].
**Edge Cases and Pitfalls:**
- Performance is determined by shape complexity; if a large portion of the boundary surface is "invisible" along all orthogonal directions from outside, the flood fill takes more time due to deeper propagation [S1].
- The method is approximate and does not handle internal holes as accurately as Lien's method [S1].
## Subtopics

### Surface Voxelization from Outer Boundary
A post-processing step to compute the correct surface voxelization by identifying primitive voxels adjacent to the identified outer voxels [S1]. A primitive voxel in $T_b$ is part of the final outer boundary surface if it has at least one outer voxel (from $T_o$) as a neighbor [S1].

## Operating characteristics
- Time Complexity: Determined by shape complexity and volumetric resolution [S1]. For a resolution of $512^3$, it usually takes less than one second for most models [S1]. For a resolution of $1024^3$, the time ranges from a few to tens of seconds, depending on the number of iterations required [S1].
- Memory Complexity: Requires storage for $T_o$, $T_b$, $T_{new}$, and $T_{mask}$, all of size $N_x \times N_y \times N_z$ [S1].
- Performance: The algorithm runs completely on the GPU and is at least one order of magnitude faster than Lien's method [S1].
- Strengths: Fast execution, simple implementation, suitable for high-resolution approximations [S1].
- Limitations: Approximate result; does not handle internal holes as well as exact methods; performance degrades with complex shapes having large "invisible" boundary surfaces [S1].
## Background
The method was proposed in a GPU-based voxelization approach to 3D Minkowski sum computation [S1]. It is used in applications including geometric modeling (e.g., offsetting and sweeping), mathematical morphological operations, assembly/disassembly, motion planning, and penetration depth computation [S1]. The authors compared their approach with Lien's method, noting that while Lien's method handles internal holes and generates exact boundary representations, this voxelization approach is faster and achieves relatively high accuracy at $1024^3$ resolution [S1].
## Sources
[S1] A GPU-based voxelization approach to 3D Minkowski sum computation, https://doi.org/10.1145/1839778.1839783, fetched 2026-11-05
