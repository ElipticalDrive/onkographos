# SDF-based Neural Volume Rendering with PBR

Also called: Neural volume rendering based on PBR and neural implicit surfaces, SDF-NeRF with PBR

## Overview
This method integrates Signed Distance Function (SDF) representations for geometry with Physically Based Rendering (PBR) material models to achieve smoother geometric structures and accurate specular reflections, overcoming the coarse detail and foggy artifacts inherent in standard NeRF [S1]. Unlike sibling methods such as Ref-NeRF, which replaces view-dependent radiance with reflected radiance interpolation, or NeRFReN, which uses an additional MLP for speculars, this approach uses the SDF for precise geometry and normal estimation, and PBR for physically interpretable material response [S1].

## How it works
**Inputs:** Camera poses and pixel information (images) [S1].
**Outputs:** Rendered image colors $C(r)$ [S1].

**Data Structures:**
1.  **Spatial MLP:** An $N$-layer multilayer perceptron [S1].
    *   **Input:** Positional encoded 3D coordinates $\mathbf{x}$ [S1].
    *   **Output:** Intermediate latent vector [S1].
    *   **Derived Outputs:**
        *   Signed Distance Function value $f(\mathbf{x})$ [S1].
        *   Diffuse color $C_d$ [S1].
        *   Surface normal $\mathbf{n}$ via gradient of $f$ [S1].
2.  **Directional MLP:** A multilayer perceptron used to compute the prefiltering texture in the split sum approximation [S1].
3.  **BRDF LUT:** A precomputed lookup table indexed by $\cos\theta$ and roughness $\rho$, containing two channels (R and G) corresponding to the split sum approximation terms [S1].

**Parameters:**
*   $\alpha$: Learnable parameter controlling the transition between volume and surface density [S1]. Large $\alpha$ implies a surface with low transmittance (e.g., metal); $\alpha \to 0$ implies a homogeneous medium (e.g., fog) [S1].
*   $\beta$: Scale parameter for the Laplace distribution [S1]. In the referenced implementation (VolSDF), it is fixed as $\alpha^{-1}$ [S1].
*   $\rho$: Surface roughness parameter used in the PBR model [S1].
*   $F_0$: Reflectance at a perpendicular angle (Fresnel reflectance) [S1].
*   $\lambda$: Weight for the SDF loss term [S1].

**Numbered Steps:**

1.  **Ray Generation:** For each pixel, generate a ray defined by $x = o + td$, where $o$ is the camera origin, $d$ is the direction, and $t$ is incrementally adjusted to sample points along the ray path [S1].
2.  **Positional Encoding:** Apply one round of positional encoding (PE) to the sampled 3D points $\mathbf{x}$ [S1].
3.  **Spatial Feature Extraction:** Feed the encoded points into the Spatial MLP with $N$ layers to generate perspective-independent intermediate values [S1].
4.  **SDF and Density Calculation:**
    *   The SDF value $f(\mathbf{x})$ is obtained from the spatial MLP [S1]. The SDF is defined for a subset $\Omega$ of a metric space $X$ with metric $d$ as [S1]:
        $$f(x) = \begin{cases} d(\partial\Omega), & \text{if } x \in \Omega \\ -d(\partial\Omega), & \text{if } x \in \Omega^c \end{cases}$$
        where $\partial\Omega$ is the boundary, and $d(\partial\Omega) := \inf_{y \in \partial\Omega} d(x, y)$ [S1].
    *   The volume density $\tau(x)$ (denoted as $\sigma_i$ in the rendering equation) is derived from the SDF using the cumulative distribution function $\Psi_\beta$ of a zero-mean Laplace distribution with scale parameter $\beta > 0$ [S1]:
        $$\tau(x) = \alpha \Psi_\beta(f(x))$$
    *   The surface normal $\mathbf{n}$ is derived from the SDF gradient [S1]:
        $$\text{Normal}(x) = \nabla f(x)$$
5.  **Diffuse Color Retrieval:** The diffuse color $C_d$ is obtained directly from the spatial MLP output [S1]. It simulates irradiance with low angular correlation, representing subsurface scattering or air impurities [S1].
6.  **Specular Color Calculation (PBR):**
    *   The specular reflection is modeled using the Cook-Torrance specular BRDF model [S1]:
        $$f_{cook-torrance} = \frac{DFG}{4(\omega_0 \cdot n)(\omega_i \cdot n)}$$
        where $D$ is the normal distribution function, $G$ is the geometry function, and $F$ is the Fresnel equation [S1].
    *   To mitigate complexity, the split sum approximation is employed, separating the integration into a prefiltering texture part and a BRDF LUT part [S1]:
        $$L_0(p, \omega_0) \approx \int_{\Omega} L_i(p, \omega_i) \, d\omega_i * \int_{\Omega} f_r(p, \omega_i, \omega_0) \cos \theta d\omega_i$$
    *   The right side (BRDF integration) is approximated using the precomputed BRDF LUT for $\cos\theta$ and roughness [S1]:
        $$\int_{\Omega} f_r \dots \approx F_0 * f(\cos\theta, \rho, \text{brdfLUT}.r) + f(\cos\theta, \rho, \text{brdfLUT}.g)$$
    *   The prefiltering term $f_{prefilteredColor}$ is calculated based on roughness $\rho$, position $p$, and incident direction $\omega_i$ (where $\omega_i = 2 (\omega_o \cdot n) n - \omega_o$) [S1].
    *   The specular term $C_s$ is calculated as [S1]:
        $$C_s = f_{prefilteredColor} * (F_0 * A + B)$$
        where $A$ and $B$ correspond to the LUT outputs [S1].
7.  **Composite Color:** The final color value at the sample point is the sum of diffuse and specular components [S1]:
        $$C = C_d + C_s$$
8.  **Volume Rendering:** The discrete volume rendering equation is applied to compute the final pixel color $C(r)$ [S1]:
        $$C(r) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) c_i$$
        where $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$, $\sigma_i$ is the volume density at sample point $i$, $\delta_i$ is the distance between sample point $i$ and $i+1$, and $c_i$ is the color at sample point $i$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

# Constants
# beta is fixed as alpha^-1 in VolSDF implementation [S1]
# brdf_lut is a precomputed 2D array indexed by [cos_theta, roughness] with channels R, G [S1]

def positional_encoding(x, num_frequencies=10):
    """Standard positional encoding for NeRF [G]."""
    freq_bands = 2.0 ** np.linspace(0, num_frequencies - 1, num_frequencies)
    x_expanded = np.expand_dims(x, axis=-1) * freq_bands
    return np.concatenate([np.sin(x_expanded), np.cos(x_expanded)], axis=-1)

def laplace_cdf(x, beta):
    """Cumulative distribution function of zero-mean Laplace distribution [G]."""
    return 0.5 * (1 + np.sign(x) * (1 - np.exp(-np.abs(x) / beta)))

def spatial_mlp_forward(x_encoded):
    """
    Forward pass of the Spatial MLP [S1].
    Returns: sdf_val, diffuse_color
    """
    # Source [S1] states MLP outputs intermediate values from which SDF, normal, density, and diffuse color are derived.
    # [G] Standard implementation uses linear heads for SDF and diffuse color.
    latent = np.tanh(x_encoded @ np.random.randn(x_encoded.shape[1], 256))
    sdf_val = latent @ np.random.randn(256, 1)
    diffuse_color = latent @ np.random.randn(256, 3)
    return sdf_val, diffuse_color

def compute_normal(sdf_fn, x, epsilon=1e-4):
    """Compute surface normal from SDF gradient using finite differences [G]."""
    dx = np.array([epsilon, 0, 0])
    dy = np.array([0, epsilon, 0])
    dz = np.array([0, 0, epsilon])
    grad_x = (sdf_fn(x + dx) - sdf_fn(x - dx)) / (2 * epsilon)
    grad_y = (sdf_fn(x + dy) - sdf_fn(x - dy)) / (2 * epsilon)
    grad_z = (sdf_fn(x + dz) - sdf_fn(x - dz)) / (2 * epsilon)
    normal = np.array([grad_x, grad_y, grad_z])
    return normal / np.linalg.norm(normal)

def compute_density(sdf_val, alpha, beta):
    """Compute volume density from SDF [S1]."""
    return alpha * laplace_cdf(sdf_val, beta)

def directional_mlp_forward(view_dir, normal, roughness):
    """
    Forward pass of the Directional MLP for prefiltering [S1].
    [G] Standard implementation takes view_dir, normal, roughness and outputs prefiltered color.
    """
    # Placeholder for actual network weights
    input_vec = np.concatenate([view_dir, normal, [roughness]])
    latent = np.tanh(input_vec @ np.random.randn(input_vec.shape[0], 128))
    return latent @ np.random.randn(128, 3)

def generate_ray_from_pose(pose, x, y, img_width, img_height, fov=60.0):
    """Generate camera ray from pixel coordinates and pose [G]."""
    # Standard pinhole camera projection
    fx = img_width / (2 * np.tan(np.radians(fov / 2)))
    fy = img_height / (2 * np.tan(np.radians(fov / 2)))
    u = x - img_width / 2
    v = y - img_height / 2
    ray_dir = np.array([u / fx, v / fy, -1.0])
    ray_dir = ray_dir / np.linalg.norm(ray_dir)
    ray_o = pose[:3, 3]
    return ray_o, ray_dir

def compute_specular(p, normal, view_dir, roughness, F0, brdf_lut):
    """
    Compute specular color using Split Sum Approximation [S1].
    """
    cos_theta = np.dot(view_dir, normal)
    # Prefiltered color calculation via directional MLP [S1]
    prefiltered_color = directional_mlp_forward(view_dir, normal, roughness)
    # BRDF LUT lookup [S1]
    # Clamp indices to valid range
    idx_cos = int(np.clip((cos_theta + 1) / 2 * (brdf_lut.shape[0] - 1), 0, brdf_lut.shape[0] - 1))
    idx_rough = int(np.clip(roughness * (brdf_lut.shape[1] - 1), 0, brdf_lut.shape[1] - 1))
    lut_r = brdf_lut[idx_cos, idx_rough, 0]
    lut_g = brdf_lut[idx_cos, idx_rough, 1]
    brdf_term = F0 * lut_r + lut_g
    # Final specular term [S1]
    Cs = prefiltered_color * brdf_term
    return Cs

def volume_render(ray_o, ray_d, sdf_fn, spatial_mlp, alpha, beta, brdf_lut, F0, roughness, num_samples=128):
    """
    Render a single ray using SDF-based Neural Volume Rendering with PBR [S1].
    """
    # 1. Sample points along ray [S1]
    t_values = np.linspace(0, 1, num_samples)
    points = ray_o + t_values[:, None] * ray_d
    
    # 2. Positional Encoding [S1]
    points_encoded = positional_encoding(points)
    
    # 3. Spatial MLP Forward [S1]
    sdf_vals, diffuse_colors = spatial_mlp_forward(points_encoded)
    
    # 4. Compute Density and Normal
    densities = compute_density(sdf_vals, alpha, beta)
    normals = np.zeros_like(points)
    for i in range(num_samples):
        normals[i] = compute_normal(sdf_fn, points[i])
    
    # 5. Compute Colors [S1]
    colors = np.zeros_like(points)
    for i in range(num_samples):
        Cd = diffuse_colors[i]
        Cs = compute_specular(points[i], normals[i], -ray_d, roughness, F0, brdf_lut)
        colors[i] = Cd + Cs
        
    # 6. Volume Rendering Equation [S1]
    # C(r) = sum(T_i * (1 - exp(-sigma_i * delta_i)) * c_i)
    # T_i = exp(-sum_{j=1}^{i-1} sigma_j * delta_j)
    
    delta_t = np.diff(t_values)
    delta_t = np.append(delta_t, 0) # Pad to match number of samples
    
    sigma = densities
    c = colors
    
    # Compute transmittance
    alpha_i = 1 - np.exp(-sigma * delta_t)
    
    # T_i calculation
    T = np.ones(num_samples)
    for i in range(1, num_samples):
        T[i] = T[i-1] * (1 - alpha_i[i-1])
        
    # Final color
    pixel_color = np.sum(T * alpha_i[:, None] * c, axis=0)
    
    return pixel_color

def train_step(images, poses, spatial_mlp, sdf_fn, alpha, beta, brdf_lut, F0, roughness, lambda_sdf):
    """
    Training loop step [S1].
    Loss: L = L_RGB + lambda * L_SDF [S1]
    """
    rendered_images = []
    for i, (img, pose) in enumerate(zip(images, poses)):
        for y in range(img.shape[0]):
            for x in range(img.shape[1]):
                ray_o, ray_d = generate_ray_from_pose(pose, x, y, img.shape[1], img.shape[0])
                color = volume_render(ray_o, ray_d, sdf_fn, spatial_mlp, alpha, beta, brdf_lut, F0, roughness)
                rendered_images.append(color)
    rendered_images = np.array(rendered_images).reshape(images.shape)
    
    # L_RGB: Photometric loss (Mean Squared Error) [G]
    loss_rgb = np.mean((rendered_images - images) ** 2)
    
    # L_SDF: SDF loss (Eikonal + surface supervision) [G]
    # Source [S1] mentions L_SDF but does not define the specific formulation.
    # [G] Standard SDF losses include ||grad f(x)|| - 1 = 0 and f(x_gt) = 0.
    loss_sdf = 0.0 
    
    total_loss = loss_rgb + lambda_sdf * loss_sdf
    return total_loss
```

**Edge Cases and Pitfalls:**
*   **Boundaries:** The definition of SDF relies on the boundary $\partial\Omega$ [S1]. If the scene is unbounded or lacks clear boundaries, the SDF interpretation as a surface may fail, leading to incorrect density concentration [S1].
*   **Degenerate Input:** If $\alpha \to 0$, the material behaves like fog, potentially obscuring specular details intended by the PBR model [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples $N$ per ray and the depth of the MLPs [S1]. The split sum approximation reduces the complexity of the specular integration from a full hemisphere integral to a LUT lookup and a directional MLP query [S1].
*   **Memory Complexity:** Requires storing the Spatial MLP, Directional MLP (for prefiltering), and the BRDF LUT [S1].
*   **Strengths:** Provides smoother geometric structures and accurate specular reflections compared to standard NeRF [S1]. Uses interpretable parameters for materials (PBR) [S1].
*   **Limitations:** More complex than standard NeRF due to the integration of SDF and PBR components [S1]. Requires careful tuning of $\alpha$ and $\beta$ to balance surface vs. volume appearance [S1].
*   **When to use:** When high-fidelity specular reflections and smooth geometry are required, and standard NeRF produces foggy artifacts or coarse details [S1].
*   **When not to use:** When computational resources are limited and simple diffuse rendering is sufficient [G].

## Background
This method was proposed by Chenyang Lv et al. in the paper "Volume rendering based on PBR and neural implicit surfaces" [S1]. It addresses the limitations of NeRF, such as coarse detail and foggy artifacts in specular regions, by integrating SDF representation for geometry with PBR material models [S1]. It builds upon VolSDF for the SDF-to-density mapping [S1].

## Sources
[S1] Volume rendering based on PBR and neural implicit surfaces, https://doi.org/10.1145/3650400.3650464, fetched 2026-10-27
