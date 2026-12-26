# Global Scene Generator (GSN)


## Overview
Global Scene Generator (GSN) is a generative model that synthesizes unconstrained 3D scenes by decomposing the environment into local regions conditioned by a global latent code [S1]. It solves the scalability problem of single radiance field networks, which fail to capture complex, densely populated scenes, by using a global generator to produce a 2D grid of local latent codes [S1]. Unlike dictionary-based memory models that limit unseen viewpoints, GSN learns a scene prior that allows for extrapolation beyond given observations [S1].

## How it works
GSN consists of two main components: a global generator $g$ and a locally conditioned radiance field $f$ [S1]. The global generator maps a global latent code to a 2D grid of local latent codes, which acts as a "floorplan" for the scene [S1]. The radiance field uses these local codes to condition its output, allowing different parts of the scene to be represented by specialized sub-networks [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Global latent code $z \sim p_z$ [S1].
    *   Camera pose $T = [R, t] \in SE(3)$ sampled from an empirical distribution $p_T$ [S1].
    *   Camera intrinsics $K \in \mathbb{R}^{3 \times 3}$ [S1].
*   **Outputs:**
    *   Rendered image $\hat{X} \in \mathbb{R}^{3 \times w \times h}$ [S1].

### Data Structures
*   **Local Latent Grid ($W$):** A 2D grid of local latent codes produced by the global generator.
    *   Layout: $W \in \mathbb{R}^{c \times s \times s}$, where $c$ is the latent dimension and $s \times s$ is the spatial resolution of the grid [S1].
    *   Concept: Represents a latent scene "floorplan" [S1].
*   **Radiance Field Input:**
    *   Local point $p_0$: The query point $p$ transformed into the local coordinate system of the active latent code [S1].
    *   Direction $d$: The viewing direction [S1].
    *   Concatenated Input: $[p_0, d] \in \mathbb{R}^5$ after positional encoding of $p_0$ [S1].
    *   Modulation Code: $w_{ij} \in \mathbb{R}^c$, sampled from $W$ [S1].

### Steps
1.  **Global Generation:** Sample $z \sim p_z$ and feed it to the global generator $g$ (implemented using StyleGAN2 architecture) to produce the local latent grid $W \in \mathbb{R}^{c \times s \times s}$ [S1].
2.  **Grid Index Determination:** For a 3D point $p$ in the global coordinate system, determine its projection on the $zx$-plane (assuming the $y$-axis points up) to find discrete grid indices $(i, j)$ [S1].
3.  **Local Code Sampling:** Sample the local latent code $w_{ij} \in \mathbb{R}^c$ from grid $W$ at indices $(i, j)$ using bi-linear sampling [S1].
4.  **Local Coordinate Transformation:** Transform the global point $p$ into a local point $p_0$ relative to the local coordinate system associated with $w_{ij}$ [S1]. This decomposition prevents the radiance field from relying on absolute coordinates, enabling spatial sharing of latent codes [S1].
5.  **Positional Encoding:** Apply positional encoding to $p_0$ and concatenate with the direction $d$ to form the input vector $[p_0, d] \in \mathbb{R}^5$ [S1].
6.  **Radiance Field Evaluation:** Evaluate the locally conditioned radiance field $f$ with inputs $[p_0, d]$ and modulation by $w_{ij}$. The architecture uses CIPS-style modulation where $w_{ij}$ modulates linear layers [S1]. The output is occupancy $\sigma \in [0, \infty)$ and appearance $a \in \mathbb{R}^3$ [S1].
7.  **Volumetric Rendering:** Render the image by evaluating $f$ along rays $\mathbf{r}$ defined by camera pose $T$ and intrinsics $K$. The color $c \in \mathbb{R}^3$ for each ray is obtained by approximating the integral:
    $$
    \hat{C}(\mathbf{r}) = \int_{u_n}^{u_f} T_{\mathbf{r}}(u) \sigma(\mathbf{r}(u), w_{ij}) a(\mathbf{r}(u), d, w_{ij}) \, du
    $$
    where the transmittance is:
    $$
    T_{\mathbf{r}}(u) = \exp \left( - \int_{u_n}^{u} \sigma(\mathbf{r}(u'), w_{ij}) \, du' \right)
    $$
    In practice, this is computed as a discrete sum over uniformly sampled points along the ray [S1].
8.  **Refinement:** Upsample the rendered feature map using a small convolutional refinement network to achieve the final output resolution $\hat{X}$ [S1].

### Parameters
*   **Camera Pose $T$:** Extrinsic parameters $[R, t] \in SE(3)$ controlling viewpoint [S1].
*   **Camera Intrinsics $K$:** Intrinsic parameters $\in \mathbb{R}^{3 \times 3}$ controlling field of view [S1].
*   **Latent Dimension $c$:** Dimension of the local latent codes [S1].
*   **Grid Size $s$:** Spatial resolution of the latent grid $W$ [S1].

### Edge Cases and Pitfalls
*   **Invalid Camera Locations:** Sampling camera poses inside walls or solid objects is a risk. GSN handles this by performing stochastic weighted sampling over a set of candidate poses from an empirical distribution $p_T$. The weights are derived from the occupancy $\sigma$ predicted by the generator at those locations, normalized via softmin to produce a multinomial distribution [S1].
*   **Coordinate System Dependency:** Simply learning a grid of local latent codes is insufficient if the radiance field relies on absolute global coordinates. The scene must be decomposed into local coordinate systems for each $w_{ij}$ to ensure spatial sharing and generalization [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def global_generator(z, stylegan2_model):
    """
    Maps global latent code z to local latent grid W.
    Uses StyleGAN2 architecture.
    """
    # Implementation details of StyleGAN2 mapping and synthesis
    # Input: z ~ pz
    # Output: W in R^(c x s x s)
    W = stylegan2_model(z)
    return W

def bilinear_sample(W, i, j):
    """
    Samples local latent code w_ij from grid W at indices (i, j).
    """
    # Bi-linear interpolation of W at (i, j)
    w_ij = interpolate_bilinear(W, i, j)
    return w_ij

def transform_to_local(p, i, j):
    """
    Transforms global point p to local point p0 relative to the local
    coordinate system of w_ij.
    """
    # Decompose global coordinate system into local systems
    # p0 = T_local(i,j) * p
    p0 = apply_local_transform(p, i, j)
    return p0

def positional_encoding(p0, num_frequencies=10):
    """
    Applies positional encoding to p0.
    """
    # Standard NeRF positional encoding
    pe = np.zeros(2 * num_frequencies + 3)
    # ... implementation of sin/cos encoding ...
    return pe

def radiance_field(p0_pe, d, w_ij):
    """
    Evaluates locally conditioned radiance field f.
    Input: [p0_pe, d] in R^5, modulation w_ij in R^c
    Output: sigma (occupancy), a (appearance)
    """
    # CIPS-style modulation: w_ij modulates linear layers
    input_vec = np.concatenate([p0_pe, d])
    sigma, a = f_network(input_vec, w_ij)
    return sigma, a

def render_ray(ray_origin, ray_direction, W, camera_pose, camera_intrinsics):
    """
    Renders a single ray using volumetric rendering.
    """
    # 1. Determine grid indices (i, j) from ray direction/origin projection
    # Assuming y-axis up, project onto zx-plane
    # Calculate (i, j) based on camera pose T and intrinsics K
    i, j = get_grid_indices(ray_origin, ray_direction, W.shape, camera_pose, camera_intrinsics)
    
    # 2. Sample local latent code
    w_ij = bilinear_sample(W, i, j)
    
    # 3. Sample points along ray
    # Uniformly sample N points along the ray within bounds
    points = sample_points_along_ray(ray_origin, ray_direction, N)
    
    sigma_sum = 0.0
    color = np.zeros(3)
    T = 1.0
    
    for point in points:
        # 4. Transform to local coordinates
        p0 = transform_to_local(point, i, j)
        
        # 5. Positional Encoding
        p0_pe = positional_encoding(p0)
        
        # 6. Evaluate Radiance Field
        sigma, a = radiance_field(p0_pe, ray_direction, w_ij)
        
        # 7. Volume Rendering Step
        delta = distance_to_next_point(point)
        alpha = 1.0 - np.exp(-sigma * delta)
        
        color += T * alpha * a
        T *= (1.0 - alpha)
        
        if T < 1e-4:
            break
            
    return color

def render_image(W, camera_poses, camera_intrinsics, image_shape):
    """
    Renders a full image.
    """
    # 1. Generate W from global latent code z
    z = sample_latent()
    W = global_generator(z)
    
    # 2. Sample valid camera pose T
    T = sample_valid_pose(camera_poses, W)
    
    # 3. Render each pixel
    image = np.zeros(image_shape)
    for y in range(image_shape[1]):
        for x in range(image_shape[2]):
            ray = generate_ray(x, y, T, camera_intrinsics)
            color = render_ray(ray.origin, ray.direction, W, T, camera_intrinsics)
            image[:, y, x] = color
            
    # 4. Refinement
    refined_image = convolutional_refinement_network(image)
    return refined_image

def sample_valid_pose(candidate_poses, W):
    """
    Stochastic weighted sampling to avoid invalid locations (e.g., inside walls).
    """
    # Query generator at each candidate location to get occupancy
    occupancies = []
    for pose in candidate_poses:
        # Sample a point in the scene for this pose to estimate occupancy
        # Or use the generator's predicted occupancy at the camera location
        sigma = query_occupancy(pose, W)
        occupancies.append(sigma)
        
    # Normalize with softmin to produce sampling weights
    weights = softmax(np.array(occupancies))
    
    # Multinomial sampling
    idx = np.random.choice(len(candidate_poses), p=weights)
    return candidate_poses[idx]
```

## Operating characteristics
*   **Complexity:** The method uses a 2D grid for computational efficiency, though it can be extended to a 3D grid [S1]. The global generator uses StyleGAN2, which is computationally intensive but efficient for generating the latent floorplan [S1].
*   **Strengths:**
    *   Scales to large, densely populated scenes better than single radiance field networks [S1].
    *   Allows for explicit control over viewpoint and field of view via camera pose and intrinsics [S1].
    *   Learned scene prior enables extrapolation beyond given observations, unlike dictionary-based memory models [S1].
*   **Limitations:**
    *   Requires sampling camera poses from a distribution, which is challenging for realistic scenes with freely moving cameras [S1].
    *   The 2D grid assumption (zx-plane projection) may not capture vertical structures as naturally as a 3D grid, although the framework supports 3D extension [S1].
*   **When to use:** When generating unconstrained, complex scenes with high detail that do not fit well into a single global radiance field representation [S1].

## Background
GSN was introduced in the paper "Unconstrained Scene Generation with Locally Conditioned Radiance Fields" [S1]. It builds upon the concept of locally conditioned radiance fields [34] and StyleGAN2 [25]. The method addresses the limitations of previous generative models like GRAF [49] and $\pi$-GAN [3], which use 1D global latent codes that do not scale well to large scenes [S1]. It also contrasts with dictionary-based memory models that rely on stored observations and limit unseen viewpoints [S1].

## Sources
[S1] Unconstrained Scene Generation with Locally Conditioned Radiance Fields, https://doi.org/10.1109/iccv48922.2021.01404, fetched 2026-10-26
