# Implicit Volumetric Rendering for RNR-Map

Also called: GSN-style rendering, RNR-Map rendering

## Overview
Implicit Volumetric Rendering for RNR-Map is a technique used in the RNR-Map decoder to compute pixel colors by integrating occupancy and appearance along rays, modified from GSN to render individual pixels efficiently without upsampling [S1]. It adapts the GSN rendering pipeline to compute specific pixel values for navigation tasks rather than generating full-resolution images [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Query pose $\mathbf{p}$ (camera position and orientation) [S1]. Camera intrinsics [S1]. RNR-Map $m$, a tensor of size $128 \times 128 \times 32$ [S1]. Ray $\mathbf{r}$ defined by pixel coordinates $(h, w)$ [S1].
*   **Outputs:** Rendered color $c(\mathbf{r}, m)$ for the ray [S1].

**Data Structures:**
*   **RNR-Map ($m$):** A 3D tensor with dimensions $128 \times 128 \times 32$ [S1].
    *   Spatial dimensions ($128 \times 128$) represent a $32\text{m} \times 32\text{m}$ area [S1].
    *   Each grid cell represents a physical region of $25\text{cm} \times 25\text{cm}$ [S1].
    *   The depth dimension (32) is the feature dimension $D=32$ [S1].
*   **Latent Code ($q$):** A feature vector of dimension $D=32$ retrieved from $m$ via bilinear interpolation [S1].

**Steps:**
1.  **Ray Definition:** Given query pose $\mathbf{p}$ and camera intrinsics, determine the 3D position corresponding to pixel $(h, w)$ [S1]. Define a ray $\mathbf{r}(u)$ passing through this pixel, where $u$ is the distance from the camera center along the ray [S1].
2.  **Sampling:** Sample 3D points along the ray segment $[u_n, u_f]$ (near and far clipping planes) [S1].
3.  **Feature Retrieval:** For each sampled 3D point, calculate its position in the RNR-Map coordinate system [S1]. Retrieve the corresponding latent feature $q$ from the map $m$ using bilinear interpolation, as map positions have continuous values [S1].
4.  **Local Coordinate Transformation:** Compute the local pose $\mathbf{p}'$ (relative pose in a grid) for the sampled point [S1]. Determine the view direction $\mathbf{d}$ [S1].
5.  **Decoding:** Pass $\mathbf{p}'$, $\mathbf{d}$, and $q$ into the decoder network [S1].
    *   The latent code $q$ modulates a linear layer [S1].
    *   The decoder outputs occupancy $\sigma$ and appearance $\mathbf{a} \in \mathbb{R}^3$ for the sampled point [S1].
6.  **Integration:** Calculate the rendered color $c(\mathbf{r}, m)$ by integrating the product of transmittance, occupancy, and appearance along the ray [S1].

**Formulas:**
The rendered color is computed as [S1]:
$$
c(\mathbf{r},m) = \int_{u_n}^{u_f} Tr(u) \sigma(\mathbf{r}(u),q)\mathbf{a}(\mathbf{r}(u), \mathbf{d}, q) du
$$
where transmittance $Tr(u)$ is defined as [S1]:
$$
Tr(u) = \mathrm{exp} \left( -\int_{u_n}^{u} \sigma(\mathbf{r}(u'), q) du' \right)
$$
Here, $\mathbf{r}$ is the ray, $m$ is the map, $u$ is the distance along the ray, $u_n$ and $u_f$ are near and far clipping planes, $\sigma$ is occupancy, and $\mathbf{a}$ is appearance [S1].

**Parameters:**
*   Image resolution: $128 \times 128$ pixels [S1].
*   RNR-Map tensor size: $128 \times 128 \times 32$ [S1].
*   Grid cell physical size: $25\text{cm} \times 25\text{cm}$ [S1].

**Pitfalls:**
*   Unobserved regions are rendered as empty space [S1].
*   Small objects and texture details are often ignored [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_rnr_map(ray_origin, ray_direction, rnr_map, u_near, u_far, num_samples, cell_size=0.25, map_origin=(0.0, 0.0, 0.0)):
    """
    Renders a single ray using the RNR-Map implicit volumetric rendering method.
    
    Args:
        ray_origin: list of 3 floats, camera center.
        ray_direction: list of 3 floats, viewing direction for pixel (h, w).
        rnr_map: list of lists of lists, shape (128, 128, 32).
        u_near: float, near clipping plane distance.
        u_far: float, far clipping plane distance.
        num_samples: int, number of discrete integration steps.
        cell_size: float, physical size of one grid cell in meters (default 0.25).
        map_origin: tuple of 3 floats, world coordinate of map origin (default 0,0,0).
        
    Returns:
        color: list of 3 floats, rendered color.
    """
    u_step = (u_far - u_near) / num_samples
    accumulated_sigma_integral = 0.0
    color_accum = [0.0, 0.0, 0.0]

    for i in range(num_samples):
        u = u_near + i * u_step
        point_3d = [ray_origin[k] + ray_direction[k] * u for k in range(3)]

        # Map coordinates
        map_x = (point_3d[0] - map_origin[0]) / cell_size
        map_y = (point_3d[1] - map_origin[1]) / cell_size
        map_z = 0.0

        # Bilinear interpolation for q from rnr_map (shape: 128, 128, 32)
        x0, y0 = int(map_x), int(map_y)
        x1, y1 = min(x0 + 1, 127), min(y0 + 1, 127)
        fx, fy = map_x - x0, map_y - y0
        v00 = rnr_map[x0][y0]
        v01 = rnr_map[x0][y1]
        v10 = rnr_map[x1][y0]
        v11 = rnr_map[x1][y1]
        q = [(1-fx)*(1-fy)*v00[k] + (1-fx)*fy*v01[k] + fx*(1-fy)*v10[k] + fx*fy*v11[k] for k in range(32)]

        # Local pose p' (relative position within grid cell) and view direction d
        p_prime = [point_3d[k] % cell_size for k in range(3)]
        d = ray_direction

        # Decode occupancy and appearance
        # q modulates a linear layer to produce sigma and appearance [G]
        input_vec = p_prime + d
        weight = q
        bias = [q[k] * 0.1 for k in range(32)]
        output = [weight[k] * input_vec[k] + bias[k] for k in range(3)]
        sigma = 1.0 / (1.0 + math.exp(-output[0]))
        appearance = [math.tanh(output[k]) for k in range(1, 4)]

        # Integrate using Riemann sum approximation of the continuous formula
        transmittance = math.exp(-accumulated_sigma_integral)
        color_accum[0] += transmittance * sigma * appearance[0] * u_step
        color_accum[1] += transmittance * sigma * appearance[1] * u_step
        color_accum[2] += transmittance * sigma * appearance[2] * u_step
        accumulated_sigma_integral += sigma * u_step

    return color_accum
```

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples along the ray and the cost of the decoder network [S1].
*   **Memory Complexity:** The RNR-Map tensor size is $128 \times 128 \times 32$ [S1].
*   **Measured Performance:** The method is used in image-goal navigation tasks [S1]. It can reconstruct images from unseen environments and arbitrary scenes [S1].
*   **Strengths:** Efficient calculation for a small subset of pixels; can embed and reconstruct images from arbitrary scenes; sufficient for accurate camera pose inference [S1].
*   **Limitations:** Unobserved regions are rendered as empty space; small objects and texture details are often ignored; image quality is not state-of-the-art [S1].
*   **When to use:** Image-based localization and navigation tasks where efficient rendering of specific pixels is needed [S1].
*   **When not to use:** When high-fidelity full-image synthesis is required, as the method prioritizes efficiency for navigation and ignores small details [S1].

## Background
The method was introduced in the paper "Renderable Neural Radiance Map for Visual Navigation" [S1]. It is based on the Global Scene Network (GSN) [S1]. The RNR-Map is used for image-based localization, where it is convolved with a target RNR-Map to infer camera pose [S1]. The technique allows for the reconstruction of images from arbitrary scenes and novel views [S1].

## Sources
[S1] Renderable Neural Radiance Map for Visual Navigation, https://doi.org/10.1109/cvpr52729.2023.00878, fetched 2026-10-26
