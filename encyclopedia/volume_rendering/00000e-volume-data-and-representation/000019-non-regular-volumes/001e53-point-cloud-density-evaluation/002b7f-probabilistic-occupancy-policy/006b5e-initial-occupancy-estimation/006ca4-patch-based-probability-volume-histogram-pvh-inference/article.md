# Patch-based Probability Volume Histogram (PVH) Inference

Also called: Volume Patch Processing

## Overview
Patch-based Probability Volume Histogram (PVH) Inference computes the overall likelihood of occupancy for each voxel in a 3D volume by aggregating probabilities from multiple camera views using a sigmoid-like function, thereby creating a refined Probability Volume Histogram (PVH) [S1]. It sets itself apart from sibling methods by processing the volume as a series of densely sampled 3D patches through a Convolutional Neural Network (CNN) to enhance occupancy estimates, particularly when input data is sparse or noisy [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of camera views $C$, where each view $c$ provides a probability $p(VL_i|c)$ that voxel $i$ is occupied [S1].
*   **Output:** A refined Probability Volume Histogram (PVH) representing the overall likelihood of occupancy $p(VL_i)$ for all voxels in the volume [S1].

**Data Structures:**
*   **Volume ($VL$):** A 3D grid of voxels. The full capture volume is typically set to $z \in \mathbb{R}^{256 \times 256 \times 256}$ [S1].
*   **Patch ($VL_{patch}$):** A sub-volume of size $n \times n \times n$, where $n \in \{16, 32, 64\}$ [S1].
*   **Probability Map:** For each voxel $i$ and view $c$, a scalar probability $p(VL_i|c) \in [0, 1]$ [S1].

**Steps:**
1.  **Compute Initial Probabilities:** For each voxel $i$ and each camera view $c$, compute the probability $p(VL_i|c)$ that the voxel is part of the performer [S1]. This is derived from the 2D image data $x(VL_i), y(VL_i)$ using a background model $BG$ [S1]:
    $$ p(VL_i|c) = BG(x(VL_i), y(VL_i)) $$
    The 3D coordinates of the voxel $v_i$ are transformed into the camera coordinate system using the camera center $COP_c$ and rotation matrix $R_c$ [S1]:
    $$ v_i = COP_c - R_c^{-1} V_i $$
    (Note: The source notation $v_i^{x,y,z}$ refers to the transformed coordinates used in $BG$) [S1].
2.  **Aggregate Probabilities:** Compute the overall likelihood of occupancy $p(VL_i)$ for each voxel by aggregating probabilities from all $C$ views using a sigmoid-based aggregation [S1]:
    $$ p(VL_i) = \frac{1}{C} \sum_{c=1}^{C} \frac{1}{1 + e^{p(VL_i|c)}} $$
3.  **Patch Extraction:** Limit the extent of the volume $VL$ to a sub-volume (3D 'patch') of size $n \times n \times n$ [S1]. Densely sample patches to cover the entire capture volume [S1]. The sampling step (overlap) can be every 8, 16, or 32 voxels [S1].
4.  **CNN Processing:** Process each patch independently through a function $F$ (a CNN, specifically an autoencoder) at both training and inference time [S1]. This allows tractable processing of large volumes without excessively large receptive fields [S1].
5.  **Reconstruction:** Aggregate the processed patches back into the full volume [S1].
6.  **Efficiency Optimization:** Ignore any patches where the sum of probabilities $\sum p(VL_i) = 0$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def pvh_inference(volume_dims, camera_views, patch_size, step_size):
    D, H, W = volume_dims
    C = len(camera_views)
    refined_pv = [[[0.0 for _ in range(W)] for _ in range(H)] for _ in range(D)]
    count_pv = [[[0 for _ in range(W)] for _ in range(H)] for _ in range(D)]
    
    # [G] background_model is a standard function evaluating voxel occupancy probability from 2D coordinates
    def background_model(x, y):
        return 0.5  # Placeholder for standard background probability evaluation
        
    # Step 1: Compute initial probabilities per view
    initial_pv = [[[[0.0 for _ in range(C)] for _ in range(W)] for _ in range(H)] for _ in range(D)]
    for c_idx in range(C):
        cam = camera_views[c_idx]
        # [G] Standard 3x3 matrix inversion for R_inv
        R_inv = [[0.0]*3 for _ in range(3)]
        for k in range(3):
            for m in range(3):
                R_inv[k][m] = cam.R_inv[k][m]
        for z in range(D):
            for y in range(H):
                for x in range(W):
                    voxel_3d = [x, y, z]
                    # Transform voxel to camera coordinates per [S1]
                    # v_i = COP_c - R_c^{-1} V_i
                    v_cam = [cam.COP[k] - sum(R_inv[k][m] * voxel_3d[m] for m in range(3)) for k in range(3)]
                    x_proj = v_cam[0]
                    y_proj = v_cam[1]
                    initial_pv[z][y][x][c_idx] = background_model(x_proj, y_proj)

    # Step 2: Aggregate probabilities across views
    pv_input = [[[0.0 for _ in range(W)] for _ in range(H)] for _ in range(D)]
    for z in range(D):
        for y in range(H):
            for x in range(W):
                sum_val = sum(1.0 / (1.0 + math.exp(initial_pv[z][y][x][c_idx])) for c_idx in range(C))
                pv_input[z][y][x] = sum_val / C

    # Steps 3-5: Patch extraction, CNN processing, and reconstruction
    # Densely sample patches to cover the volume
    for z in range(0, D - patch_size + 1, step_size):
        for y in range(0, H - patch_size + 1, step_size):
            for x in range(0, W - patch_size + 1, step_size):
                patch = [[[pv_input[z+dz][y+dy][x+dx] for dx in range(patch_size)] for dy in range(patch_size)] for dz in range(patch_size)]
                # Step 6: Efficiency optimization
                patch_sum = sum(patch[dz][dy][dx] for dz in range(patch_size) for dy in range(patch_size) for dx in range(patch_size))
                if patch_sum == 0:
                    continue
                # [G] cnn_model represents the trained autoencoder F processing the patch
                refined_patch = cnn_model(patch)
                for dz in range(patch_size):
                    for dy in range(patch_size):
                        for dx in range(patch_size):
                            refined_pv[z+dz][y+dy][x+dx] += refined_patch[dz][dy][dx]
                            count_pv[z+dz][y+dy][x+dx] += 1

    # Aggregate overlapping patches
    for z in range(D):
        for y in range(H):
            for x in range(W):
                if count_pv[z][y][x] > 0:
                    refined_pv[z][y][x] /= count_pv[z][y][x]
                else:
                    refined_pv[z][y][x] = 0.0
    return refined_pv
```

**Parameters:**
*   **Patch Size ($n$):** The receptive field size of the CNN. Varied across $n \in \{16, 32, 64\}$ [S1]. $n=64$ is a degenerate case where the entire volume is scaled and passed through the CNN, acting as a global filter [S1].
*   **Overlap Step:** Patches are sampled with varying degrees of overlap: every 8, 16, or 32 voxels [S1].

**Edge Cases and Pitfalls:**
*   **Degenerate Patch Size:** $n=64$ is described as a degenerate case where the entire volume is scaled and passed through the CNN [S1].
*   **Zero Sum Patches:** Patches with $\sum p(VL_i) = 0$ should be ignored for efficiency [S1].
*   **Precision:** The source does not specify floating-point precision. Standard float32 is assumed [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On the TotalCapture dataset, MSE reduction is around 4 times for 2 camera views and halving for 4 camera views compared to the input PVH prior to enhancement [S1]. MSE is more than halved (up to 34% lower) using the refined PVH for a reduced number of views [S1]. On the Human3.6M dataset, the MSE of the input PVH with $C=2$ against the ground truth $C=4$ PVH is $17.4 \times 10^{-3}$, reduced to $12.3 \times 10^{-3}$ after CNN enhancement [S1].
*   **Strengths:** Enables high-quality reconstruction from minimal camera viewpoints (e.g., 2 cameras approximating 8 cameras) [S1]. Reduces phantom volumes and false extremities [S1].
*   **Limitations:** Requires a trained CNN and dense sampling, though patch-based processing keeps receptive fields tractable [S1].
*   **When to use:** When input volume data is sparse, noisy, or from a limited number of camera views, and high-fidelity mesh reconstruction is required [S1].
*   **When not to use:** Not given in the sources.

## Background
*   **Origin:** The method was introduced in "Volumetric Performance Capture from Minimal Camera Viewpoints" [S1].
*   **History:** It builds on prior work in image super-resolution and de-noising, adapting patch-based CNN processing to 3D volumes [S1].
*   **Usage:** Used in volumetric performance capture to generate "4D" (moving 3D) performances from minimal camera setups, converting the refined PVH to a mesh using marching cubes [S1].

## Sources
[S1] Volumetric Performance Capture from Minimal Camera Viewpoints, https://link.springer.com/chapter/10.1007/978-3-030-01252-6_35, fetched 2026-10-26
