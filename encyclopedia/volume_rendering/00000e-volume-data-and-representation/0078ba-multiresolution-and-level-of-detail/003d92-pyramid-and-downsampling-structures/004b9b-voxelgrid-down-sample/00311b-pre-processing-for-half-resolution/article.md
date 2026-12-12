# Pre-processing for Half Resolution
Also called: Half-resolution volume construction

## Overview
This method constructs a half-resolution volumetric representation from a full-resolution input by combining subsampling with a hole-filling heuristic to prevent information loss [S1]. Unlike direct subsampling, which discards intermediate data and causes significant quality degradation, this approach inserts voxels at specific half-resolution coordinates and replaces transparent entries with median values from their full-resolution neighbors [S1]. It serves as a pre-processing step for multiresolution volume rendering, ensuring that the coarser representation maintains structural integrity and avoids occlusion artifacts when used for view synthesis [S1].

## How it works
**Inputs:**
- Full-resolution volume $V_{\text{full}}$ of dimensions $H \times W \times Z$ [S1].
- Voxels are classified as either "transparent" (empty/background) or "not transparent" (occupied/object) [S1].

**Outputs:**
- Pre-processed half-resolution volume $V_{\text{half}}$ of dimensions $\lceil H/2 \rceil \times \lceil W/2 \rceil \times \lceil Z/2 \rceil$ [S1].

**Data Structures:**
- $V_{\text{full}}$: 3D array storing voxel values at full resolution [S1].
- $V_{\text{half}}$: 3D array initialized with transparent voxels [S1].

**Steps:**

1. **Subsampling:**
   Iterate over indices $\hat{i}, \hat{j}, \hat{k}$ such that $1 \le 2\hat{i} - 1 \le H$, $1 \le 2\hat{j} - 1 \le W$, and $1 \le 2\hat{k} - 1 \le Z$, where $\hat{i}, \hat{j}, \hat{k} \in \{1, 2, 3, \dots\}$ [S1].
   For each triplet $(\hat{i}, \hat{j}, \hat{k})$, map the position in $V_{\text{half}}$ at index $(\hat{i}, \hat{j}, \hat{k})$ to the position in $V_{\text{full}}$ at $(2\hat{i} - 1, 2\hat{j} - 1, 2\hat{k} - 1)$ [S1].
   Copy the voxel value from $V_{\text{full}}[2\hat{i} - 1, 2\hat{j} - 1, 2\hat{k} - 1]$ to $V_{\text{half}}[\hat{i}, \hat{j}, \hat{k}]$ [S1].

2. **Hole Filling (Median Replacement):**
   Iterate through every position $(\hat{i}, \hat{j}, \hat{k})$ in $V_{\text{half}}$ [S1].
   If $V_{\text{half}}[\hat{i}, \hat{j}, \hat{k}]$ is transparent, check the eight adjacent voxels in the full-resolution volume $V_{\text{full}}$ [S1].
   The eight adjacent neighbors in $V_{\text{full}}$ correspond to the coordinates $(2\hat{i} - 1 + \delta_x, 2\hat{j} - 1 + \delta_y, 2\hat{k} - 1 + \delta_z)$ where $\delta_x, \delta_y, \delta_z \in \{-1, 1\}$ [S1].
   If any of these eight adjacent full-resolution voxels is not transparent, replace the transparent half-resolution voxel with the median of the existing voxel values at those eight adjacent positions [S1].

3. **Boundary Removal:**
   Remove any new voxels in $V_{\text{half}}$ that correspond to positions outside the original volume bounds of $V_{\text{full}}$ [S1].
   This ensures that the inserted voxels do not occlude or affect any point of the original full-resolution volume [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_half_resolution(V_full, H, W, Z):
    # Initialize half-resolution volume with transparent voxels (0)
    H_half = (H + 1) // 2
    W_half = (W + 1) // 2
    Z_half = (Z + 1) // 2
    V_half = [[[0] * Z_half for _ in range(W_half)] for _ in range(H_half)]

    # Step 1: Subsampling
    for i in range(H_half):
        for j in range(W_half):
            for k in range(Z_half):
                x = 2 * i
                y = 2 * j
                z = 2 * k
                if 0 <= x < H and 0 <= y < W and 0 <= z < Z:
                    V_half[i][j][k] = V_full[x][y][z]
                else:
                    V_half[i][j][k] = 0

    # Step 2: Hole Filling
    for i in range(H_half):
        for j in range(W_half):
            for k in range(Z_half):
                if V_half[i][j][k] == 0:
                    neighbors = []
                    for dx in (-1, 1):
                        for dy in (-1, 1):
                            for dz in (-1, 1):
                                nx = 2 * i + dx
                                ny = 2 * j + dy
                                nz = 2 * k + dz
                                if 0 <= nx < H and 0 <= ny < W and 0 <= nz < Z:
                                    neighbors.append(V_full[nx][ny][nz])
                    if neighbors:
                        neighbors.sort()
                        mid = len(neighbors) // 2
                        if len(neighbors) % 2 == 0:
                            V_half[i][j][k] = (neighbors[mid - 1] + neighbors[mid]) / 2
                        else:
                            V_half[i][j][k] = neighbors[mid]

    # Step 3: Boundary Removal
    for i in range(H_half):
        for j in range(W_half):
            for k in range(Z_half):
                x = 2 * i
                y = 2 * j
                z = 2 * k
                if not (0 <= x < H and 0 <= y < W and 0 <= z < Z):
                    V_half[i][j][k] = 0

    return V_half
```

**Parameters:**
- Subsampling stride: 2 [S1].
- Neighbor selection: Eight adjacent voxels in the full-resolution volume [S1].
- Replacement value: Median of the existing voxel values at the eight adjacent positions [S1].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Voxels near the edge of the volume may have fewer than eight valid neighbors. The algorithm must check bounds before accessing $V_{\text{full}}$ [S1].
- **Occlusion:** The removal step ensures that inserted voxels do not occlude original points [S1].

## Subtopics

### [Frequency-Domain Downsampling](6578-frequency-domain-downsampling.md)
Frequency-Domain Downsampling reduces high-resolution volumetric data to a low-resolution counterpart by transforming the data into the frequency domain, applying a low-pass filter, and transforming back to the spatial domain. It is a non-parametric, training-free module designed to serve as a pre-processing step for subsequent implicit neural representations or super-resolution tasks.

## Operating characteristics
- **Performance:** The pre-processed half-resolution volume achieves a PSNR of 32.08 dB for full-resolution reconstruction [S1].
- **Comparison:** This is significantly higher than direct subsampling (22.75 dB), linear interpolation (27.44 dB), and nearest interpolation (26.03 dB) [S1].
- **Strengths:** Reduces data size while maintaining quality; avoids information loss from direct subsampling; eliminates holes in synthesized views [S1].

## Background
This method was introduced in the context of color volumetric compression for realistic view synthesis applications [S1]. It addresses the problem of information loss when reducing the resolution of volumetric data for efficient transmission or rendering [S1]. The approach is part of a broader strategy to create multiresolution representations that can be decoded and rendered at different scales [S1].

## Sources
[S1] Colour volumetric compression for realistic view synthesis applications, https://doi.org/10.1007/s11042-010-0484-4, fetched 2026-10-26
