# LLO-based Ray-casting

Also called: LLO ray-casting, Linear Level Octree ray-casting

## Overview
LLO-based ray-casting is a volume rendering technique that accelerates image-order rendering by utilizing a Linear Level Octree (LLO) spatial data structure to skip empty space and facilitate early ray termination [S1]. It differs from brute-force ray-casting by replacing uniform voxel traversal with hierarchical octree traversal to achieve significant speedup [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset (voxel grid), camera parameters (origin and direction per pixel), and a homogeneous threshold for LLO generation [S1].
*   **Output:** A 2D rendered image at the specified resolution [S1].

**Data Structures:**
The core data structure is the Linear Level Octree (LLO), a hierarchical representation where each node represents an octant (a sub-volume) [S1]. Nodes are stored in a linear array [S1]. Each octant is classified as empty, opaque, or semi-transparent based on voxel values within it [S1]. Exact bit-packing and field layouts are Not given in the sources [S1].

**Numbered Steps:**
1. Generate the LLO by recursively subdividing the volume into octants and classifying each based on a homogeneous threshold [S1].
2. For each pixel, compute the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
3. Traverse the LLO along the ray: if an octant is empty, skip it and advance the ray parameter $t$ to the octant's exit boundary [S1].
4. If the octant is opaque or semi-transparent, sample voxels within it using front-to-back compositing [G].
5. Accumulate color and opacity; if accumulated opacity reaches 1.0, apply early ray termination and stop processing the ray [S1].
6. Perform boundary checks during compositing to ensure integrated sample values do not exceed permitted maximums [S1].

**Formulas:**
*   Ray parameterization: $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the ray origin, $\mathbf{d}$ is the normalized direction vector, and $t$ is the distance along the ray [G].
*   Front-to-back compositing: $C_{\text{out}} = C_{\text{in}} + c \cdot \alpha \cdot (1 - \alpha_{\text{in}})$, where $C_{\text{out}}$ is the output color, $C_{\text{in}}$ is the accumulated color, $c$ is the sample color, $\alpha$ is the sample opacity, and $\alpha_{\text{in}}$ is the accumulated opacity [G].

**Parameters:**
*   **Homogeneous Threshold:** 10, used to classify voxels during LLO generation [S1].
*   **Resolution:** $256 \times 256$ pixels in the cited implementation [S1].

**Edge Cases and Pitfalls:**
*   **Noise:** Noisy blocks in the volume data prevent the LLO from encoding large empty spaces, significantly reducing performance; filtering noise improves speedup by allowing larger empty octants [S1].
*   **Semi-transparent Data:** Datasets with scattered non-transparent voxels (e.g., brain vessels) result in smaller octants and lower speedup compared to opaque data with clustered non-transparent voxels [S1].
*   **Boundary Checks:** Integrated sample values may exceed permitted maximums, requiring explicit boundary checks during compositing [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def llo_ray_casting(volume_data, camera, llo_structure, threshold=10):
    """
    Renders a volume using LLO-based ray-casting.
    Args:
        volume_data: 3D array of voxel values.
        camera: Object with get_ray(x, y) returning (origin, direction).
        llo_structure: Linear array of octree nodes.
        threshold: Homogeneous threshold for LLO generation [S1].
    Returns:
        2D image array.
    """
    height, width = camera.image_dimensions
    image = [[0.0, 0.0, 0.0] for _ in range(height)]
    voxel_size = 1.0  # [G] Assumes unit spacing
    max_val = 255.0  # [G] Permitted maximum for boundary check

    for y in range(height):
        for x in range(width):
            o, d = camera.get_ray(x, y)
            len_d = (d[0]**2 + d[1]**2 + d[2]**2)**0.5
            d = (d[0]/len_d, d[1]/len_d, d[2]/len_d)

            # DDA initialization
            t_max = [0.0, 0.0, 0.0]
            t_delta = [0.0, 0.0, 0.0]
            idx = [0, 0, 0]
            step_dir = [0, 0, 0]

            for i in range(3):
                idx[i] = int(o[i] / voxel_size)
                step_dir[i] = 1 if d[i] > 0 else -1
                t_delta[i] = voxel_size / abs(d[i]) if d[i] != 0 else float('inf')
                t_max[i] = (idx[i] * voxel_size + (voxel_size if d[i] > 0 else 0) - o[i]) / d[i] if d[i] != 0 else float('inf')

            t_entry, t_exit = 0.0, 100.0  # [G] Assumes volume bounds
            t = t_entry
            acc_color = [0.0, 0.0, 0.0]
            acc_alpha = 0.0

            while t < t_exit and acc_alpha < 1.0:
                # [G] LLO traversal would check node type here and skip empty octants.
                # Standard DDA advances to the nearest boundary.
                min_t_idx = 0
                if t_max[1] < t_max[min_t_idx]: min_t_idx = 1
                if t_max[2] < t_max[min_t_idx]: min_t_idx = 2

                t = t_max[min_t_idx]
                idx[min_t_idx] += step_dir[min_t_idx]
                t_max[min_t_idx] += t_delta[min_t_idx]

                if not (0 <= idx[0] < volume_data.shape[0] and
                        0 <= idx[1] < volume_data.shape[1] and
                        0 <= idx[2] < volume_data.shape[2]):
                    continue

                val = volume_data[idx[0]][idx[1]][idx[2]]

                # Boundary check for integrated sample value [S1]
                if val > max_val:
                    val = max_val

                alpha = min(val / 255.0, 1.0)  # [G] Simple opacity mapping
                color = [val / 255.0, val / 255.0, val / 255.0]  # [G] Grayscale transfer

                contrib = alpha * (1.0 - acc_alpha)
                acc_color[0] += color[0] * contrib
                acc_color[1] += color[1] * contrib
                acc_color[2] += color[2] * contrib
                acc_alpha += contrib

            image[y][x] = acc_color
    return image
```

## Operating characteristics
**Time and Memory Complexity:**
*   The method achieves an average speedup of 3.8x compared to brute-force ray-casting [S1].
*   Performance is dataset-dependent. Speedups ranged from 2.9x to 4.9x in the cited study [S1].
*   Memory usage is determined by the size of the LLO structure, which is generally smaller than the full voxel grid if significant empty space is encoded [S1].

**Measured Performance:**
*   **Hardware:** PC with 1.4GHz Pentium III CPU and 512MB RAM [S1].
*   **Datasets:**
    *   Brain Vasculature (128x128x128): 3.2x speedup [S1].
    *   CT Head-Face (256x256x113): 2.9x speedup [S1].
    *   CT Head-Skull (256x256x113): 4.9x speedup [S1].
    *   MR Brain (256x256x109): 4.2x speedup [S1].

**Strengths and Limitations:**
*   **Strengths:** Significant speedup with comparable image quality to brute-force ray-casting. Effective for datasets with opaque surfaces and large empty octants [S1].
*   **Limitations:** Performance degrades with semi-transparent data and scattered non-transparent voxels. Noise in the data can negatively impact performance [S1].

**When to Use:**
*   Use for volume rendering where significant empty space exists and early ray termination is effective [S1].
*   Suitable for medical imaging datasets (CT, MRI) with opaque structures [S1].

**When Not to Use:**
*   Avoid for datasets with high noise levels unless pre-filtered [S1].
*   Less effective for highly semi-transparent datasets with scattered features [S1].

## Background
**Origin:**
The method was introduced in the paper "Shear-Warp Volume Rendering Algorithms Using Linear Level Octree for PC-Based Medical Simulation" [S1].

**History and Development:**
The technique was developed to accelerate volume rendering on PC-based systems for medical simulation [S1]. The cited implementation notes that the shear-warp algorithm was under implementation at the time of publication [S1].

**Usage:**
Primarily used in medical imaging for rendering CT, MRI, and rotational angiography datasets [S1].

## Sources
[S1] Shear-Warp Volume Rendering Algorithms Using Linear Level Octree for PC-Based Medical Simulation, https://doi.org/10.1007/3-540-45787-9_76, fetched 2026-10-26
