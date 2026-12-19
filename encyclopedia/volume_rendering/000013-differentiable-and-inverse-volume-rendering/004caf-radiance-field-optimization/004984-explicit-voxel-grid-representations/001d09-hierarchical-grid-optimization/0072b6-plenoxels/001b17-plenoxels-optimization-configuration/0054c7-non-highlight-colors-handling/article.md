# Non-highlight colors handling

Also called: Low-frequency view-dependent function, Per-voxel environment map

## Overview
This method addresses the shape-radiance ambiguity in view-dependent radiance fields by distinguishing surface points from arbitrary volume points using a low-frequency approximation of outgoing radiance [S1, unofficial]. Unlike standard Plenoxels which may struggle with complex view-dependent lighting that lacks clear Lambertian components, this technique assigns a small per-voxel environment map to capture low-frequency view dependence, thereby improving geometry reconstruction [S1, unofficial]. It sets itself apart by integrating a Cauchy loss weighted by the error of this low-frequency approximation into the optimization framework [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A hierarchical voxel grid where each voxel has an associated density $\sigma$, and camera poses/colors for ray marching [S1, unofficial].
*   **Outputs:** A buffer of weights $w$ (one float per voxel) representing the error cost, which is used to modulate the Cauchy loss during optimization [S1, unofficial].

**Data Structures:**
*   **Per-voxel Environment Map:** Each voxel stores a small environment map of size $8 \times 4$ pixels representing a low-frequency view-dependent function [S1, unofficial].
*   **Weight Buffer:** A buffer storing one float per voxel, containing the pre-computed error cost $w$ [S1, unofficial].

**Parameters:**
*   $\lambda_c$: Controls the overall loss magnitude. Value is $0.05$ for artificial scenes and $0.01$ for real scenes [S1, unofficial].
*   $\lambda_n$: Controls the weight of the cost function in the Cauchy loss. Value is $10$ for both artificial and real scenes [S1, unofficial].

**Steps:**
1.  **Population of View-Dependent Function:** For each voxel, populate its $8 \times 4$ environment map by iterating over all cameras [S1, unofficial]. Project the voxel to the camera, trace visibility, map to spherical coordinates $(\theta, \phi)$, and accumulate the projected color weighted by visibility into the environment map bin [S1, unofficial]. Sum the total visibility [S1, unofficial].
2.  **Normalization:** Normalize the environment map by dividing each bin by the total visibility sum $T_{sum}$ over all spherical coordinates $\theta \in [0, \pi]$ and $\phi \in [-\pi, \pi]$ [S1, unofficial].
3.  **Error Calculation:** Calculate the error $E$ for the voxel by comparing the reference color in each camera with the color predicted by the environment map for the corresponding direction, weighted by visibility [S1, unofficial].
4.  **Weight Storage:** Store the resulting error cost $w$ (derived from $E$) in a buffer [S1, unofficial]. This step is executed once at the beginning of each hierarchical level, except the first [S1, unofficial].
5.  **Loss Evaluation:** In each optimization iteration, evaluate the Cauchy loss using the pre-computed weights $w$ from the buffer [S1, unofficial].

**Formulas:**
The error $E$ for a voxel is calculated as [S1, unofficial]:
$$ E = \sum_{k} \frac{1}{X} \sum_{i} T_k (c_i - p_i)^2 $$
where:
*   $k$ indexes the cameras.
*   $i$ indexes the color channels.
*   $X$ is a normalization factor [S1, unofficial].
*   $T_k$ is the visibility to camera $k$ [S1, unofficial].
*   $c_i$ is the reference color in camera $k$ for channel $i$ [S1, unofficial].
*   $p_i$ is the predicted color from the environment map for the corresponding direction and channel $i$ [S1, unofficial].

The weight $w$ is derived from this error $E$ [S1, unofficial].

The Cauchy loss $L_c$ is defined as [S1, unofficial]:
$$ L_c = \lambda_c \sum_{i} \log(1 + \lambda_n w \sigma_i^2) $$
where:
*   $\sigma_i$ is the density for voxel $i$ [S1, unofficial].
*   $w$ is the error cost from the environment map evaluation [S1, unofficial].
*   $\lambda_c$ and $\lambda_n$ are the parameters defined above [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_voxel_to_camera(voxel_pos, camera):
    return voxel_pos - camera.position

def trace_visibility(voxel_pos, camera):
    # [G] Standard ray-marching visibility computation
    return 1.0

def map_to_spherical_coordinates(direction):
    norm = math.sqrt(sum(d**2 for d in direction))
    if norm == 0:
        return 0.0, 0.0
    theta = math.acos(max(-1.0, min(1.0, direction[2] / norm)))
    phi = math.atan2(direction[1], direction[0])
    return theta, phi

def populate_voxel_env_map(voxel_pos, cameras, env_rows=8, env_cols=4):
    env_map = [[0.0] * env_cols for _ in range(env_rows)]
    T_sum = 0.0
    for camera in cameras:
        dir_vec = project_voxel_to_camera(voxel_pos, camera)
        T = trace_visibility(voxel_pos, camera)
        theta, phi = map_to_spherical_coordinates(dir_vec)
        row = int(math.floor(theta / math.pi * (env_rows - 1)))
        col = int(math.floor((phi + math.pi) / (2 * math.pi) * (env_cols - 1)))
        row = max(0, min(env_rows - 1, row))
        col = max(0, min(env_cols - 1, col))
        env_map[row][col] += T * camera.color
        T_sum += T
    if T_sum > 0:
        for r in range(env_rows):
            for c in range(env_cols):
                env_map[r][c] /= T_sum
    return env_map, T_sum

def calculate_error(env_map, cameras, voxel_pos, env_rows=8, env_cols=4):
    error_sum = 0.0
    for camera in cameras:
        dir_vec = project_voxel_to_camera(voxel_pos, camera)
        T_k = trace_visibility(voxel_pos, camera)
        c_i = camera.color
        theta, phi = map_to_spherical_coordinates(dir_vec)
        row = int(math.floor(theta / math.pi * (env_rows - 1)))
        col = int(math.floor((phi + math.pi) / (2 * math.pi) * (env_cols - 1)))
        row = max(0, min(env_rows - 1, row))
        col = max(0, min(env_cols - 1, col))
        p_i = env_map[row][col]
        error_sum += T_k * sum((c - p) ** 2 for c, p in zip(c_i, p_i))
    return error_sum

def compute_cauchy_loss(voxel_densities, weights, lambda_c, lambda_n):
    loss = 0.0
    for sigma_i, w in zip(voxel_densities, weights):
        loss += math.log(1 + lambda_n * w * sigma_i ** 2)
    return lambda_c * loss
```

**Edge Cases and Pitfalls:**
*   **Empty Space:** The method is often combined with auxiliary terms to skip empty space using hierarchical formulation to ease computational impact [S1, unofficial].
*   **Spherical Mapping:** The mapping from 3D direction to 2D environment map indices must be consistent between population and evaluation steps [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The population step is executed once per hierarchical level (except the first) for all voxels and cameras [S1, unofficial]. This involves ray marching and spherical mapping for each voxel-camera pair [S1, unofficial]. The loss evaluation is per iteration and per voxel [S1, unofficial].
*   **Memory Complexity:** Each voxel stores an $8 \times 4$ environment map (32 floats, assuming RGB or similar) plus the weight buffer (1 float per voxel) [S1, unofficial]. This adds memory overhead compared to standard Plenoxels [S1, unofficial].
*   **Performance:** The method was tested on artificial and real scenes (Tanks and Temples) using a Nvidia GTX 1080 [S1, unofficial]. Reconstruction times were compared to baseline PERF, showing the computational impact of the additional steps [S1, unofficial].
*   **Strengths:** Improves geometry reconstruction by distinguishing surface points from volume points, especially for view-dependent lighting without clear Lambertian components [S1, unofficial].
*   **Limitations:** Adds computational overhead due to the population step and storage of environment maps per voxel [S1, unofficial].

## Background
This technique was introduced in the paper "Addressing the Shape-Radiance Ambiguity in View-Dependent Radiance Fields" [S1, unofficial]. It builds upon the Plenoxels framework and SnerG by adding a low-frequency view-dependent function per voxel to handle non-highlight colors [S1, unofficial]. The method aims to improve 3D reconstruction quality by leveraging the fact that a low-resolution function approximating outgoing radiance is more likely to correspond to a surface point than an arbitrary volume point [S1, unofficial].

## Sources
[S1] Addressing the Shape-Radiance Ambiguity in View-Dependent Radiance Fields, https://doi.org/10.48550/arxiv.2203.01553, fetched 2026-10-29 (unofficial)
