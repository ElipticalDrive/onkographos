# Per-Primitive Texture Mapping for Gaussian Splatting

Also called: TextureSplat

## Overview
Per-Primitive Texture Mapping for Gaussian Splatting assigns material properties as texture maps in the splat's local coordinate system rather than single attribute values per primitive, enabling higher-frequency spatial detail without increasing primitive count [S1]. It decouples geometry from appearance, allowing complex visual features and detailed normal maps to be captured within the existing Gaussian representation [S1]. This method differs from standard Gaussian Splatting by treating alpha-blending as a smoothing filter in a deferred rendering pipeline, which stabilizes the optimization of texture-sampled features and produces more cohesive results compared to shading directly on Gaussians [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of 2D Gaussian primitives, each defined by position, covariance, opacity, and rotation [S1].
*   A target image or set of images for training [S1].
*   A learnable environment map for direct lighting [S1].
*   An extracted mesh for indirect lighting visibility approximation [S1].

**Outputs:**
*   Rendered RGB image [S1].
*   Optimized primitive parameters: positions, covariances, opacities [S1].
*   Optimized texture maps for each primitive: Albedo, Metallic, Roughness, and Tangent Normal [S1].
*   Per-splat indirect lighting Spherical Harmonics (SH) coefficients [S1].

### Data Structures
Each primitive $k$ maintains the following optimized parameters [S1]:
*   **Splat parameters:** Position, covariance (or 2D projection parameters), opacity $o_k$ [S1].
*   **Local coordinates:** $t_{uk}, t_{vk}$ defining the local space of the Gaussian [S1].
*   **Texture coordinates:** $s_{uk}, s_{vk}$ mapping local space to texture space [S1].
*   **Material texture maps:** $T^k_\lambda$ (Albedo, $\in [0, 1]^3$), $T^k_m$ (Metallic, $\in [0, 1]$), $T^k_r$ (Roughness, $\in [0, 1]$), $T^k_n$ (Tangent Normal, $\in [0, 1]^3$) [S1].
*   **Indirect Lighting:** SH coefficients for $L^{ind}$ [S1].
*   **Environment Maps:** $L^{diffuse}_{env}$ and $L_{env}$ (specular) [S1].

**Texture Atlas:**
To leverage hardware-accelerated texture filtering, individual primitive textures are packed into texture atlases, inspired by Ptex and seamless texture atlases [S1].

### Numbered Steps

1.  **Coordinate Mapping:**
    Map the local splat coordinates $(u, v)$ to texture coordinates $(s, t)$ accounting for the Gaussian kernel's support [S1]. The Gaussian kernel effectively drops to zero at approximately $S\sigma = 3$ standard deviations [S1]. The effective support $[-S\sigma, S\sigma] \times [-S\sigma, S\sigma]$ is mapped to texture space $[0, 1] \times [0, 1]$ [S1]:
    $$
    s = \frac{u + S\sigma}{2S\sigma}, \quad t = \frac{v + S\sigma}{2S\sigma}
    $$
    where $S\sigma = 3$ [S1].

2.  **Attribute Splatting (Deferred Rendering):**
    Splat material attributes to screen-space buffers using alpha blending [S1]. For each pixel $(x, y)$, the combined buffer $X(x, y)$ aggregates attributes from $N$ primitives [S1]:
    $$
    X(x, y) = \sum_{i=1}^{N} x_i(x, y) \alpha_i(x, y) \prod_{j=1}^{i-1} (1 - \alpha_j(x, y))
    $$
    where $x_i(x, y)$ is the attribute vector for primitive $i$ [S1]:
    $$
    x_i(x, y) = \begin{bmatrix} \lambda_i(x, y) \\ m_i(x, y) \\ r_i(x, y) \\ N_i(x, y) \\ L^{ind}_i(x, y) \end{bmatrix}
    $$
    Here, $\lambda$ is Albedo, $m$ is Metallic, $r$ is Roughness, $N$ is the world-space normal, and $L^{ind}$ is indirect lighting [S1].

3.  **Texture Sampling:**
    Obtain the attribute value $a_k(x, y)$ for primitive $k$ by bilinear filtering from its texture map $T^k$ using the mapped coordinates [S1]:
    $$
    a_k(x, y) = \text{BilinearFilter}(T^k, s(u_k(x, y)), t(v_k(x, y)))
    $$
    where $T^k$ is the texture map for primitive $k$, and $u_k, v_k$ are the local coordinates [S1].

4.  **Normal Reconstruction and Transformation:**
    *   **Reconstruction:** Tangent normals are encoded using only two components $(n_{tx}, n_{ty})$ for memory efficiency [S1]. The third component is reconstructed at runtime [S1]:
        $$
        n_{tz} = \max(0, \sqrt{1 - (n_{tx})^2 - (n_{ty})^2})
        $$
    *   **Transformation:** Transform the tangent normal $n_t^k(x, y)$ to world space using the primitive's rotation matrix $R_k$ [S1]:
        $$
        n_k(x, y) = R_k \cdot n_t^k(x, y)
        $$
        This enables detailed normal variations across the surface of each primitive [S1].

5.  **Physically-Based Shading:**
    Compute the outgoing radiance $L_o(x, y, \omega_o)$ in the direction $\omega_o$ using the deferred buffers [S1]:
    $$
    L_o(x, y, \omega_o) = L_d(x, y, \omega_o) + L_s(x, y, \omega_o)
    $$
    *   **Diffuse Term:**
        $$
        L_d(x, y, \omega_o) = \frac{(1 - M(x, y)) L^{diffuse}_{env}(N(x, y))}{\pi}
        $$
        where $M(x, y)$ is the aggregated metallic value and $L^{diffuse}_{env}$ is the pre-integrated diffuse environment irradiance [S1].
    *   **Specular Term:**
        $$
        L_s(x, y, \omega_o) \approx \text{BRDFLUT}(N(x, y) \cdot \omega_o, R(x, y)) \cdot (V(x, y)L_{dir}(x, y, \omega_r, R(x, y)) + (1 - V(x, y))L^{ind}(x, y))
        $$
        *   $\text{BRDFLUT}$ is a precomputed 2D lookup texture depending on view angle and roughness [S1].
        *   $L_{dir}$ is the direct environment lighting queried from a learnable environment map in the reflection direction $\omega_r$, using roughness $R(x, y)$ for mipmap selection [S1].
        *   $L^{ind}$ is the indirect lighting, modeled by approximating visibility with ray tracing an extracted mesh and encoding indirect lighting with spherical harmonics [S1].
        *   $V(x, y)$ represents visibility [S1].

6.  **Training Optimization:**
    Use a two-stage optimization process for stability [S1]:
    *   **Stage 1:** Train for half the total number of iterations using per-splat single attribute optimization (standard Gaussian Splatting attributes) [S1].
    *   **Stage 2:** Optimize material and normal textures initialized from the corresponding attributes from the first stage [S1]. Freeze the positions of the primitives [S1].
    *   **Loss Function:**
        $$
        \mathcal{L} = \mathcal{L}_{img} + \lambda_n \mathcal{L}_n
        $$
        where $\mathcal{L}_{img} = (1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{D-SSIM}$ with balancing weight $\lambda = 0.2$ [S1].
    *   **Normal Consistency Loss:**
        $$
        \mathcal{L}_n = 1 - \tilde{N}(x, y)^T N(x, y)
        $$
        This minimizes the cosine difference between the rendered normal $N(x, y)$ and the surface normal $\tilde{N}(x, y)$ derived from rendered depth [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_per_primitive_texture_gaussians(primitives, camera, env_map, mesh):
    width, height = camera.resolution
    # Buffer channels: Albedo(3), Metallic(1), Roughness(1), Normal(3), IndirectSH(3)
    buffer = [[(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    
    projected = []
    for k in primitives:
        cov_2d, inv_cov_2d = project_gaussian_2d(k.pos, k.rot, k.scale, camera)
        pixels = get_pixels_covered_by_gaussian(k.pos, cov_2d, camera.resolution)
        projected.append({'k': k, 'cov_2d': cov_2d, 'inv_cov_2d': inv_cov_2d, 'pixels': pixels})
    
    # Sort front-to-back for correct alpha blending accumulation
    projected.sort(key=lambda p: p['k'].depth)
    
    for pg in projected:
        k = pg['k']
        for (x, y) in pg['pixels']:
            u, v = get_local_coordinates(x, y, k.pos, k.rot, camera)
            S_sigma = 3.0
            s = (u + S_sigma) / (2 * S_sigma)
            t = (v + S_sigma) / (2 * S_sigma)
            
            albedo = bilinear_filter(k.tex_albedo, s, t)
            metallic = bilinear_filter(k.tex_metallic, s, t)
            roughness = bilinear_filter(k.tex_roughness, s, t)
            n_tx, n_ty = bilinear_filter_2comp(k.tex_normal, s, t)
            n_tz = max(0.0, math.sqrt(max(0.0, 1.0 - n_tx**2 - n_ty**2)))
            n_world = tuple(sum(a*b for a,b in zip(k.rot[i], [n_tx, n_ty, n_tz])) for i in range(3))
            l_indirect = evaluate_sh(k.sh_indirect, n_world)
            
            attr = albedo + (metallic,) + (roughness,) + n_world + l_indirect
            alpha = compute_alpha(pg['cov_2d'], u, v)
            
            buf = buffer[y][x]
            buffer[y][x] = tuple(buf[i] * (1 - alpha) + attr[i] * alpha for i in range(len(buf)))
            
    rendered_image = [[(0.0, 0.0, 0.0)] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            buf = buffer[y][x]
            albedo = buf[0:3]
            metallic = buf[3]
            roughness = buf[4]
            normal = buf[5:8]
            l_indirect = buf[8:]
            omega_o = get_view_direction(x, y, camera)
            
            l_diffuse_env = get_diffuse_env_irradiance(normal, env_map)
            l_diffuse = tuple((1.0 - metallic) * c / math.pi for c in l_diffuse_env)
            
            ndotv = sum(a*b for a,b in zip(normal, omega_o))
            brdf_val = lookup_brdf_lut(ndotv, roughness)
            omega_r = reflect(omega_o, normal)
            l_dir = get_env_map_sample(env_map, omega_r, roughness)
            v = approx_visibility(normal, x, y, mesh, camera)
            
            l_specular = tuple(brdf_val[i] * (v * l_dir[i] + (1.0 - v) * l_indirect[i]) for i in range(3))
            rendered_image[y][x] = tuple(l_diffuse[i] + l_specular[i] for i in range(3))
    return rendered_image

def train_per_primitive_texture_gaussians(primitives, images, env_map, mesh, num_iterations, lambda_n=1.0):
    half_iter = num_iterations // 2
    for i in range(half_iter):
        loss = train_stage_1(primitives, images, env_map, mesh)
        optimize(primitives, loss)
        
    initialize_textures_from_attributes(primitives)
    freeze_positions(primitives)
    
    for i in range(half_iter, num_iterations):
        rendered = render_per_primitive_texture_gaussians(primitives, images[0].camera, env_map, mesh)
        l_img = compute_image_loss(rendered, images[i % len(images)], lambda_weight=0.2)
        n_rendered = get_rendered_normal(primitives, images[0].camera)
        n_depth = get_depth_normal(images[i % len(images)].depth, images[0].camera)
        l_n = compute_normal_loss(n_rendered, n_depth)
        total_loss = l_img + lambda_n * l_n
        optimize_textures(primitives, total_loss)

# Helper definitions
def project_gaussian_2d(pos, rot, scale, camera):
    # Computes 2D screen-space covariance and inverse using projection Jacobian [G]
    return (pos, pos)

def get_pixels_covered_by_gaussian(pos, cov_2d, resolution):
    # Returns list of (x, y) within bounding box of 3-sigma support [G]
    return [(0, 0)]

def get_local_coordinates(x, y, pos, rot, camera):
    # Returns local (u, v) relative to primitive center in camera space [G]
    return (0.0, 0.0)

def compute_alpha(cov_2d, u, v):
    # Evaluates 2D Gaussian PDF at (u, v) [G]
    return 0.5

def bilinear_filter(tex, s, t):
    # Samples 3-channel texture at (s, t) with clamping [G]
    return (0.8, 0.8, 0.8)

def bilinear_filter_2comp(tex, s, t):
    # Samples 2-channel texture at (s, t) with clamping [G]
    return (0.0, 0.0)

def evaluate_sh(sh_coeffs, direction):
    # Evaluates 3 SH bands for direction [G]
    return (0.5, 0.5, 0.5)

def get_view_direction(x, y, camera):
    # Returns normalized view vector for pixel [G]
    return (0.0, 0.0, 1.0)

def reflect(incident, normal):
    # Returns reflection vector [G]
    return (0.0, 0.0, 1.0)

def approx_visibility(normal, x, y, mesh, camera):
    # Returns visibility factor [0, 1] via ray tracing extracted mesh [S1]
    return 1.0

def get_diffuse_env_irradiance(normal, env_map):
    # Returns pre-integrated diffuse irradiance [S1]
    return (1.0, 1.0, 1.0)

def lookup_brdf_lut(ndotv, roughness):
    # Returns BRDF LUT sample [S1]
    return (0.5, 0.5, 0.5)

def get_env_map_sample(env_map, direction, roughness):
    # Returns direct lighting sample with mipmap selection [S1]
    return (1.0, 1.0, 1.0)

def compute_image_loss(rendered, target, lambda_weight):
    # Returns composite RGB loss: (1-lambda)L1 + lambda*L_D-SSIM [S1]
    return 0.1

def compute_normal_loss(rendered_normal, depth_normal):
    # Returns 1 - dot(N, N_tilde) [S1]
    return 0.05

def optimize(primitives, loss):
    # Gradient descent step on primitive parameters [G]
    pass

def initialize_textures_from_attributes(primitives):
    # Copies per-splat attributes into 2x2 texture maps [S1]
    pass

def freeze_positions(primitives):
    # Disables gradients for position/scale/covariance [S1]
    pass

def train_stage_1(primitives, images, env_map, mesh):
    # Runs standard 2DGS training loop [S1]
    return 0.1

def optimize_textures(primitives, loss):
    # Gradient descent step on texture maps and SH coefficients [S1]
    pass

def get_rendered_normal(primitives, camera):
    # Extracts the world-space normal channel from the deferred screen-space buffer [S1]
    return [[(0.0, 0.0, 0.0) for _ in range(camera.resolution[0])] for _ in range(camera.resolution[1])] # [G]

def get_depth_normal(depth_image, camera):
    # Computes surface normal from rendered depth via finite differences [G]
    return [[(0.0, 0.0, 0.0) for _ in range(camera.resolution[0])] for _ in range(camera.resolution[1])]
```

### Parameters
*   **Gaussian kernel support scaling factor:** $S\sigma = 3$ standard deviations [S1].
*   **Texture resolution:** $2 \times 2$ in all evaluations [S1].
*   **Balancing weight:** $\lambda = 0.2$ for the SSIM term in the image loss [S1].
*   **BRDFLUT:** Precomputed 2D lookup texture depending on view angle and roughness [S1].
*   **Hardware:** Single NVIDIA RTX A6000 GPU used in experiments [S1].

### Edge Cases and Pitfalls
*   **Hardware Acceleration:** Individual primitive textures must be packed into texture atlases to leverage hardware-accelerated texture filtering [S1]. This is inspired by Ptex and seamless texture atlases [S1].
*   **Precision:** Tangent normal reconstruction uses $\max(0, \dots)$ to handle numerical errors that might result in negative values under the square root [S1].
*   **Optimization Stability:** A two-stage optimization is required [S1]. Training textures directly from the start can lead to instability [S1]. Positions are frozen in the second stage to focus on appearance optimization [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Memory:** Increases significantly due to the storage of texture maps per primitive [S1]. Each primitive stores Albedo, Metallic, Roughness, and Tangent Normal textures [S1]. The source uses $2 \times 2$ resolution textures, which minimizes this overhead compared to higher resolutions [S1].
*   **Time:** The deferred rendering approach adds a shading pass after splatting [S1]. The texture sampling and bilinear filtering are hardware-accelerated via texture atlases, mitigating the cost of per-primitive texture lookups [S1].

### Measured Performance
*   Evaluated on standard reflective benchmarks for novel view synthesis [S1].
*   Uses a single NVIDIA RTX A6000 GPU [S1].
*   Qualitative results show improved fidelity in reflections compared to baseline methods like Ref-Gaussian, GShader, and 3DGSDR [S1].

### Strengths and Limitations
*   **Strengths:**
    *   Decouples geometry and appearance, allowing high-frequency details without increasing primitive count [S1].
    *   Enables normal mapping for detailed specular effects [S1].
    *   Deferred rendering stabilizes optimization [S1].
*   **Limitations:**
    *   Requires texture atlas construction and management [S1].
    *   Indirect lighting approximation relies on ray tracing an extracted mesh, which may not capture all inter-reflections perfectly [S1].

### When to Use
*   Use when high-fidelity reflective surfaces and detailed normal maps are required [S1].
*   Use when the primitive count is constrained but high-frequency appearance details are needed [S1].

### When Not to Use
*   Use standard Gaussian Splatting if memory is extremely constrained and high-frequency details are not critical [S1].
*   Use if real-time performance is paramount and the overhead of texture atlas management and deferred shading is unacceptable [S1].

## Background

### Origin
The method was introduced in the paper "TextureSplat: Per-Primitive Texture Mapping for Reflective Gaussian Splatting" [S1].

### History and Development
The approach builds upon 2D Gaussian Splatting and reflective Gaussian splatting methods like Ref-Gaussian and 3DGSDR [S1]. It adapts techniques from traditional rendering (Gouraud vs. Phong shading) and texture mapping (Ptex) to the Gaussian Splatting framework [S1].

### Where it is Used
Used for novel view synthesis of real and synthetic scenes with reflective materials [S1].

## Sources

[S1] TextureSplat: Per-Primitive Texture Mapping for Reflective Gaussian Splatting, https://hal.science/hal-05484246v1, fetched 2026-10-26
