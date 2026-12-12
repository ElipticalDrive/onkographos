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
    *   The depth dimension (32) is the feature dimension $D$ [S1].
*   **Latent Code ($q$):** A vector of size $D=32$ retrieved from $m$ via bilinear interpolation [S1].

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
def render_rnr_map(ray_origin, ray_direction, rnr_map, u_near, u_far, num_samples):
    """
    Renders a single ray using the RNR-Map implicit volumetric rendering method.
    
    Args:
        ray_origin: 3D vector, camera center.
        ray_direction: 3D vector, viewing direction for pixel (h, w).
        rnr_map: Tensor of shape (128, 128, 32).
        u_near: float, near clipping plane distance.
        u_far: float, far clipping plane distance.
        num_samples: int, number of discrete integration steps.
        
    Returns:
        color: 3D vector, rendered color.
    """
    # 1. Define ray segment and step size
    u_step = (u_far - u_near) / num_samples
    accumulated_sigma_integral = 0.0
    color_accum = [0.0, 0.0, 0.0]

    for i in range(num_samples):
        # 2. Calculate 3D point on ray at current u
        u = u_near + i * u_step
        point_3d = ray_origin + ray_direction * u

        # 3. Calculate map position and retrieve latent code q
        # Map coordinates are derived from world position relative to map origin
        map_x = (point_3d.x - map_origin.x) / cell_size
        map_y = (point_3d.y - map_origin.y) / cell_size
        map_z = 0.0 # 2D grid with feature depth

        # Bilinear interpolation for q from rnr_map (shape: 128, 128, 32)
        q = bilinear_interpolate_3d(rnr_map, map_x, map_y, map_z)

        # 4. Compute local pose p' and view direction d
        # Local pose is relative position within the grid cell
        p_prime = point_3d % cell_size
        d = ray_direction

        # 5. Decode occupancy and appearance
        # q modulates a linear layer to produce sigma and appearance
        sigma, appearance = apply_modulation_linear_layer(q, p_prime, d)

        # 6. Integrate using the continuous formula approximation
        # Tr(u) = exp(-integral_{u_near}^{u} sigma du)
        transmittance = exp(-accumulated_sigma_integral)

        # Add contribution: c(r) = integral Tr(u) * sigma * a du
        color_accum[0] += transmittance * sigma * appearance[0] * u_step
        color_accum[1] += transmittance * sigma * appearance[1] * u_step
        color_accum[2] += transmittance * sigma * appearance[2] * u_step

        # Update accumulated integral for next sample
        accumulated_sigma_integral += sigma * u_step

    return color_accum

def bilinear_interpolate_3d(tensor, x, y, z):
    # Standard bilinear interpolation on spatial dimensions, returning feature vector
    x0, y0 = floor(x), floor(y)
    x1, y1 = x0 + 1, y0 + 1
    fx, fy = x - x0, y - y0
    v00 = tensor[x0, y0, :]
    v01 = tensor[x0, y1, :]
    v10 = tensor[x1, y0, :]
    v11 = tensor[x1, y1, :]
    w00 = (1 - fx) * (1 - fy)
    w01 = (1 - fx) * fy
    w10 = fx * (1 - fy)
    w11 = fx * fy
    return w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11

def apply_modulation_linear_layer(q, p_prime, d):
    # q modulates a linear layer to output occupancy sigma and appearance a
    # Simplified implementation of the modulation mechanism [G]
    weight = q.reshape(-1, 1)
    bias = q.reshape(-1, 1) * 0.1
    input_vec = concatenate(p_prime, d)
    output = weight * input_vec + bias
    sigma = sigmoid(output[0])
    appearance = tanh(output[1:4])
    return sigma, appearance
```
*Note: The exact decoder architecture follows GSN [S1]. The pseudocode implements the modulation linear layer described in the source [S1].*

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples along the ray and the cost of the decoder network [S1].
*   **Memory Complexity:** The RNR-Map tensor size is $128 \times 128 \times 32$ [S1].
*   **Measured Performance:** The method is used in image-goal navigation tasks [S1]. It can reconstruct images from unseen environments and arbitrary scenes [S1].
*   **Strengths:** Efficient calculation for a small subset of pixels; can embed and reconstruct images from arbitrary scenes; sufficient for accurate camera pose inference [S1].
*   **Limitations:** Unobserved regions are rendered as empty space; small objects and texture details are often ignored; image quality is not state-of-the-art [S1].
*   **When to use:** Image-based localization and navigation tasks where efficient rendering of specific pixels is needed [S1].
*   **When not to use:** When high-fidelity full-image synthesis is required [S1].

## Background
The method was introduced in the paper "Renderable Neural Radiance Map for Visual Navigation" [S1]. It is based on the Global Scene Network (GSN) [S1]. The RNR-Map is used for image-based localization, where it is convolved with a target RNR-Map to infer camera pose [S1]. The technique allows for the reconstruction of images from arbitrary scenes and novel views [S1].

## Sources
[S1] Renderable Neural Radiance Map for Visual Navigation, https://doi.org/10.1109/cvpr52729.2023.00878, fetched 2026-10-26
