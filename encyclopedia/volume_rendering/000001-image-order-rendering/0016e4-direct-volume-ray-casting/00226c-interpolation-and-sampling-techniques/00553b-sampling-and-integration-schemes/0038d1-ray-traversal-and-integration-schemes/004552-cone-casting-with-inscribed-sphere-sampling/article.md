# Cone Casting with Inscribed Sphere Sampling

Also called: Cone casting, MipNeRF Cone Sampling, Tri-MipRF Cone Casting

## Overview
Cone Casting with Inscribed Sphere Sampling is a volume rendering technique that formulates a pixel as a disc on the image plane and emits a cone from the camera's projection center to sample 3D features, thereby avoiding the aliasing artifacts inherent in distance-agnostic ray casting [S1]. Unlike standard ray casting which treats a pixel as an infinitesimal line, this method samples the cone using a set of spheres inscribed within it, allowing for adaptive, area-aware sampling that handles thin structures and multi-scale synthesis more effectively than point-based or Gaussian-based cone sampling [S1]. It sets itself apart from its sibling [Cone Discrete Sampling](23305-cone-discrete-sampling.md) by relying on geometric inscribed spheres rather than explicit frustum discretization, and from [Local Implicit Ray Function (LIRF) Rendering](19676-local-implicit-ray-function-lirf-rendering.md) by using discrete sphere sampling rather than a continuous implicit function over the frustum volume [S1].

## How it works
**Inputs:**
*   Camera parameters: projection center $o$, focal length $f$, pixel width $\Delta x$ and height $\Delta y$ in world coordinates [S1].
*   Scene representation: Tri-Mip encoding (three 2D mipmaps $M_{XY}, M_{YZ}, M_{XZ}$) and a tiny MLP with weights $\Theta$ [S1].
*   Bounding volume: Axis-Aligned Bounding Box (AABB) of the 3D space [S1].
*   Optimization structure: Binary occupancy grid marking empty vs. non-empty space [S1].

**Outputs:**
*   Final pixel color $C$ [S1].

**Data Structures:**
*   **Tri-Mip Encoding:** Three 2D texture maps (mipmaps) storing pre-filtered 3D features. Each map corresponds to a projection plane (XY, YZ, XZ) [S1].
*   **Tiny MLP:** A shallow neural network mapping feature vectors and view directions to density and color [S1].
*   **Binary Occupancy Grid:** A coarse 3D grid where each cell indicates if the region is empty (skip sampling) or occupied (perform sampling) [S1].

**Parameters:**
*   $t_n, t_f$: Near and far clipping plane distances along the ray direction [S1].
*   $N$: Number of sampling spheres per cone [S1].
*   $\text{base\_radius}$: A base radius parameter used in the sphere radius calculation [S1].

**Steps:**

1.  **Pixel Disc Formulation:**
    Calculate the radius $\tilde{r}$ of the pixel disc on the image plane using the pixel dimensions in world coordinates:
    $$ \tilde{r} = \Delta x \cdot \Delta y / \pi $$
    [S1]

2.  **Cone Emission:**
    Emit a cone $C$ from the camera projection center $o$ through the pixel disc [S1].
    *   Calculate the ray direction $d$ from the optical center $o$ to the pixel center $p_o$:
        $$ d = p_o - o $$
        [S1]
    *   The central axis of the cone is parameterized as:
        $$ a(t) = o + t \cdot \frac{d}{\|d\|_2} $$
        where $t$ is the distance [S1].

3.  **Sampling Distance Determination:**
    Determine a set of sampling distances $t_i$ [S1]. These distances are uniformly sampled between the camera's near plane $t_n$ and far plane $t_f$, or between the intersections of the cone's central axis with the AABB of the 3D space [S1].

4.  **Sphere Sampling (Inscribed Spheres):**
    For each distance $t_i$, define a sphere $S_i$ with center $x_i$ and radius $r_i$ inscribed within the cone [S1].
    *   **Center:** The center lies on the central axis:
        $$ x_i = o + t_i \cdot \frac{d}{\|d\|_2} $$
        [S1]
    *   **Radius:** The radius $r_i$ is calculated to ensure the sphere is inscribed in the cone. The formula provided in the source is:
        $$ r_i = \frac{\|x_i - o\|_2 \cdot f \cdot \text{base\_radius}}{\|d\|_2 \cdot \sqrt{\left(\sqrt{\|d\|_2^2 - f^2} - \text{base\_radius}\right)^2 + f^2}} $$
        [S1]

5.  **Featurization (Tri-Mip Encoding):**
    For each sphere $S_i(x_i, r_i)$, extract a feature vector $f_i$ by orthogonally projecting the sphere onto the three Tri-Mip planes (XY, YZ, XZ) and sampling the corresponding mipmaps based on the sphere's occupied area [S1].
    *   Project the sphere's center and radius onto each plane [S1].
    *   Sample the corresponding mipmap at the projected location [S1].
    *   The sampling level (mipmap index) is determined by the sphere's occupied area on the plane, ensuring isotropic pre-filtering [S1].
    *   Concatenate or combine the features from the three planes to form the feature vector $f_i$ [S1].

6.  **Density and Color Prediction:**
    Feed the feature vector $f_i$ and the view direction $d$ into the tiny MLP to predict the density $\tau_i$ and color $c_i$ for the sphere:
    $$ [\tau_i, c_i] = \text{MLP}(f_i, d; \Theta) $$
    [S1]

7.  **Volume Rendering Integration:**
    Integrate the density and color of the sampled spheres using volume rendering to produce the final pixel color $C$ [S1].
    *   Calculate the transmittance $T_i$ and the contribution of each sphere [S1].
    *   The integration approximates the volume rendering integral via numerical quadrature:
        $$ C = \sum_{i} T_i \left(1 - \exp(-\tau_i (t_{i+1} - t_i))\right) c_i $$
        $$ T_i = \exp\left(-\sum_{k < i} \tau_k (t_{k+1} - t_k)\right) $$
        where $t_{i+1} - t_i$ is the distance between consecutive sampling spheres [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The radius calculation involves square roots and differences of squared norms. Ensure numerical stability when $t$ is small or when the cone angle is very narrow [G].
*   **Empty Space:** Use the binary occupancy grid to skip sampling in empty regions. If the grid is not available, the method defaults to uniform sampling, which is computationally expensive [S1].
*   **Mipmap Level Selection:** The choice of mipmap level for featurization is critical. If the sphere's projected area is too small, high-frequency aliasing may occur if the wrong mipmap level is selected. The source states that the Tri-Mip encoding models pre-filtered features, so the mipmap level should correspond to the sphere's area to maintain anti-aliasing [S1].
*   **Cone Geometry:** The formula for sphere radius assumes a specific relationship between the focal length, base radius, and cone geometry. Deviations from this model (e.g., non-pinhole cameras) require adaptation of the radius formula [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cone_casting_with_inscribed_spheres(
    camera_o, # 3D vector: camera origin
    pixel_center_po, # 3D vector: pixel center in world coords
    pixel_width_dx, # float: pixel width in world coords
    pixel_height_dy, # float: pixel height in world coords
    focal_length_f, # float: focal length
    base_radius, # float: base radius parameter
    tri_mip_maps, # List of 3 mipmap structures: [M_xy, M_yz, M_xz]
    mlp_model, # Function: MLP(f, d) -> (tau, c)
    t_near, # float: near plane distance
    t_far, # float: far plane distance
    num_samples, # int: number of spheres to sample
    occupancy_grid # Optional function: is_occupied(point) -> bool
):
    # 1. Pixel Disc Formulation
    pixel_radius = pixel_width_dx * pixel_height_dy / math.pi

    # 2. Cone Emission
    ray_dir = (pixel_center_po[0] - camera_o[0],
               pixel_center_po[1] - camera_o[1],
               pixel_center_po[2] - camera_o[2])
    ray_dir_norm = math.sqrt(ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)
    ray_dir_unit = (ray_dir[0]/ray_dir_norm, ray_dir[1]/ray_dir_norm, ray_dir[2]/ray_dir_norm)

    # 3. Sampling Distance Determination
    step = (t_far - t_near) / max(1, num_samples - 1)
    t_values = [t_near + i * step for i in range(num_samples)]

    # 4. Sphere Sampling and 7. Integration
    total_color = (0.0, 0.0, 0.0)
    transmittance = 1.0

    for i in range(num_samples):
        t_i = t_values[i]
        t_next = t_values[i+1] if i < num_samples - 1 else t_far

        # Sphere Center
        center = (camera_o[0] + t_i * ray_dir_unit[0],
                  camera_o[1] + t_i * ray_dir_unit[1],
                  camera_o[2] + t_i * ray_dir_unit[2])

        # Check occupancy (optional optimization)
        if occupancy_grid and not occupancy_grid.is_occupied(center):
            continue

        # Sphere Radius Calculation
        # ||x - o|| is exactly t_i since t_i is distance along unit ray
        dist_from_origin = t_i
        inner_sqrt_arg = ray_dir_norm**2 - focal_length_f**2
        if inner_sqrt_arg < 0:
            inner_sqrt_arg = 0.0
        inner_sqrt = math.sqrt(inner_sqrt_arg)
        denominator_term = (inner_sqrt - base_radius)**2 + focal_length_f**2
        denominator = ray_dir_norm * math.sqrt(denominator_term)

        if denominator == 0:
            radius = 0.0
        else:
            radius = (dist_from_origin * focal_length_f * base_radius) / denominator

        # 5. Featurization
        # Project sphere onto XY, YZ, XZ planes and sample Tri-Mip
        # Mipmap level selection based on projected area [G]
        def sample_mipmap(mipmap, x, y, r):
            # Standard mipmap level selection based on footprint area
            level = max(0, math.log2(max(1.0, r * 2.0)))
            return mipmap.sample(x, y, level)

        f_xy = sample_mipmap(tri_mip_maps[0], center[0], center[1], radius)
        f_yz = sample_mipmap(tri_mip_maps[1], center[1], center[2], radius)
        f_xz = sample_mipmap(tri_mip_maps[2], center[0], center[2], radius)

        # Combine features (e.g., concatenate)
        feature_vector = f_xy + f_yz + f_xz

        # 6. Density and Color Prediction
        tau, color = mlp_model(feature_vector, ray_dir_unit)

        # 7. Volume Rendering Integration
        dt = t_next - t_i
        optical_depth = tau * dt
        alpha = 1.0 - math.exp(-optical_depth)
        contribution = transmittance * alpha * color
        total_color = (total_color[0] + contribution[0],
                       total_color[1] + contribution[1],
                       total_color[2] + contribution[2])
        transmittance *= math.exp(-optical_depth)

        if transmittance < 1e-4:
            break

    return total_color
```

## Subtopics

### [Local Implicit Ray Function (LIRF) Rendering](19676-local-implicit-ray-function-lirf-rendering.md)
LIRF represents feature aggregation within a ray conical frustum as a continuous implicit function, enabling arbitrary supersampling. It differs from Cone Casting with Inscribed Sphere Sampling by using a continuous function over the frustum volume rather than discrete inscribed spheres.

### [Cone Discrete Sampling](23305-cone-discrete-sampling.md)
This method alleviates aliasing by defining a ray as a cone and integrating features within a series of conical frustums using vertex-based blending. It differs from Cone Casting with Inscribed Sphere Sampling by explicitly discretizing the cone into frustums and using learnable decay weights, rather than inscribed spheres.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of sampling spheres $N$ per pixel. The use of a binary occupancy grid allows skipping empty regions, reducing the effective number of samples. The Tri-Mip encoding is efficient as it uses 2D mipmaps, but sampling multiple planes per sphere adds overhead compared to point-based methods [S1].
*   **Memory Complexity:** Dominated by the storage of the three Tri-Mip maps. The MLP is shallow and compact. The occupancy grid adds minimal overhead [S1].
*   **Performance:** The method is designed for efficient anti-aliased rendering. It converges faster than full 3D volume representations due to the compact 2D Tri-Mip encoding. It avoids the high cost of super-sampling multiple rays per pixel [S1].
*   **Strengths:** Produces anti-aliased high-fidelity renderings, handles thin structures well, and is computationally efficient due to the compact representation and occupancy grid [S1].
*   **Limitations:** Relies on the accuracy of the Tri-Mip encoding and the sphere radius formula. The isotropic pre-filtering assumption may not hold for all scene geometries. The method is specific to the Tri-MipRF framework [S1].
*   **When to use:** When anti-aliasing is critical and computational efficiency is desired, particularly for scenes with thin structures or varying scales [G].
*   **When not to use:** When the scene representation is not based on Tri-Mip encoding or when the camera model does not fit the geometric assumptions of the sphere radius formula [G].

## Background
Cone Casting with Inscribed Sphere Sampling was introduced in the Tri-MipRF paper (2023) by Peng et al. [S1]. It was developed to address the aliasing artifacts in Neural Radiance Fields (NeRF) caused by treating pixels as points [S1]. Unlike MipNeRF, which uses multivariate Gaussians for cone sampling, Tri-MipRF uses inscribed spheres to align with the isotropic pre-filtering of its Tri-Mip encoding [S1]. The method builds on the idea of area sampling in computer graphics and adapts it to neural rendering using a compact 2D representation [S1].

## Sources
[S1] Tri-MipRF: Tri-Mip Representation for Efficient Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01811, fetched 2026-10-26
