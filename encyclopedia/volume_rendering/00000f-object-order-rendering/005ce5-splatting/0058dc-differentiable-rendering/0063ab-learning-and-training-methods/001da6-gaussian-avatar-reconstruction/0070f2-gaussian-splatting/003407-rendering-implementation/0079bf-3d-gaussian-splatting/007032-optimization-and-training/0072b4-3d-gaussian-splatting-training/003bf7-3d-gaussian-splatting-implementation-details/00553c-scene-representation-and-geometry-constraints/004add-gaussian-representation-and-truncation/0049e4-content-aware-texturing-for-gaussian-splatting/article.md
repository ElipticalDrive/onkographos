# Content-Aware Texturing for Gaussian Splatting

Also called: Content-Aware Texturing, Ours

## Overview
Content-Aware Texturing augments 2D Gaussian primitives with spatially varying texture maps that add offsets to spherical harmonic colors, allowing appearance details to dynamically adjust to captured content without a pretrained model [S1]. It distinguishes itself from sibling methods by decoupling texture resolution from primitive shape via world-space fixed texel sizing, enabling adaptive upscaling and splitting to manage geometric and appearance errors independently [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Set of $N$ 2D Gaussian primitives $\{G_i\}_{i=1}^N$, where each $G_i$ has mean $\boldsymbol{\mu}_i$, scale $\boldsymbol{\sigma}_i$ (2D), rotation $\mathbf{R}_i$, opacity $\alpha_i$, and SH coefficients [S1].
*   Set of input views $\Pi$ with corresponding ground truth images [S1].
*   Hyperparameters: $\lambda_{SSIM}=0.2$, $\lambda_{opacity}$, $\lambda_{texture}$, $\tau_{ds}$, $\tau_{tr}$, $k_{min}$ [S1].

**Outputs:**
*   Optimized primitives with dynamic texture maps $T_i$ and texel sizes $k_i$ [S1].
*   Rendered images $C(\mathbf{r})$ [S1].

### Data Structures
**Primitive Parameters (59 floats per primitive):**
1.  Position $\boldsymbol{\mu}_i$: 3 floats [S1].
2.  Scale $\boldsymbol{\sigma}_i$: 2 floats [S1].
3.  Rotation $\mathbf{R}_i$: 4 floats (quaternion) [S1].
4.  Opacity $\alpha_i$: 1 float [S1].
5.  Color: 48 floats (SH coefficients) [S1].
6.  Texel Size $k_i$: 1 float [S1].
*   Storage: Each parameter is a 4-byte float [S1].

**Texture Storage:**
*   Structure: Custom "jagged" tensor to handle varying resolutions $t2pr$ per primitive [S1].
*   Content: 3 floats per texel (RGB offsets) [S1].
*   Constraint: Texel values $c^T_i$ are constrained to $[-1, 1]$ via sigmoid activation on unactivated features $c'^T_i$: $c^T_i = 2\sigma(c'^T_i) - 1$ [S1].
*   Limit: Hard limit of 256 texture resolution to cap memory [S1].

### Coordinate Systems
To facilitate operations, the method uses four coordinate systems [S1]:
1.  **World Space ($\mathbf{p}_w$):** Intersection point in world coordinates [S1].
2.  **World-Centered ($\mathbf{p}_{w0}$):** $\mathbf{p}_{w0} = \mathbf{p}_w - \boldsymbol{\mu}_i$ [S1].
3.  **Local Axis-Aligned ($\mathbf{p}_l$):** $\mathbf{p}_l = \mathbf{R}_i^{-1} \mathbf{p}_{w0}$ [S1]. Since the ray intersection lies on the 2D primitive plane, the third component is 0, so $\mathbf{p}_l \in \mathbb{R}^2$ [S1].
4.  **Canonical/Normalized ($\mathbf{p}_c$):** $\mathbf{p}_c = \mathbf{S}^{-1} \mathbf{p}_l$, where $\mathbf{S} = \text{diag}(\boldsymbol{\sigma}_i)$ [S1].

### Rendering Formula
The color of a ray $\mathbf{r}$ is computed by alpha blending [S1]:
$$ C(\mathbf{r}) = \sum_i w_i(\mathbf{p}_i) c_i(\mathbf{d}) = \sum_i T_i \alpha_i G_i(\mathbf{p}_i) c_i(\mathbf{d}) $$
where $T_i = \prod_{j<i} (1 - \alpha_j G_j(\mathbf{p}_j))$ is the transmittance, and $G(\mathbf{x}) = e^{-\frac{1}{2}(\mathbf{x}^\top \mathbf{x})}$ is the Gaussian falloff evaluated in the canonical space [S1].

The primitive color $c_i(\mathbf{d})$ combines spherical harmonics and the texture offset [S1]:
$$ c_i = \text{SH}(\mathbf{d}) + \text{bilerp}(T_i, \mathbf{u}) $$
The UV coordinate $\mathbf{u}$ is calculated in world space to prevent texture stretching during optimization [S1]:
$$ \mathbf{u} = \frac{\mathbf{p}_l}{k_i} + \mathbf{T}_{offset} $$
where $k_i$ is the texel size in world units, and $\mathbf{T}_{offset}$ centers the texture map [S1].

### Training Loss
The total loss $\mathcal{L}$ is the sum of RGB, texture sparsity, and opacity regularization terms [S1]:
$$ \mathcal{L} = \mathcal{L}_{RGB} + \mathcal{L}_{texture} + \mathcal{L}_{opacity} $$

1.  **RGB Loss:** Weighted sum of L1 and SSIM [S1]:
    $$ \mathcal{L}_{RGB} = (1 - \lambda_{SSIM}) \mathcal{L}_1 + \lambda_{SSIM} \mathcal{L}_{SSIM} $$
2.  **Texture Sparsity Loss:** Pushes texel values toward zero to allow downsampling [S1]:
    $$ \mathcal{L}_{texture} = \lambda_{texture} \sum_i |c^T_i| $$
3.  **Opacity Regularization:** Encourages low-contribution primitives to disappear [S1]:
    $$ \mathcal{L}_{opacity} = \lambda_{opacity} \frac{1}{N} \sum_i \alpha_i $$

### Primitive Management and Densification
The method avoids cloning to prevent convergence issues from superimposed textured primitives [S1]. It uses splitting and dynamic texture resolution adjustment [S1].

**Error Calculation:**
Per-primitive error $E_i$ is a weighted sum of per-view errors $E_i^\pi$ [S1]:
$$ E_i^\pi = \sum_{\mathbf{r} \in P_i} E^\pi(\mathbf{r}) w_i^\pi(\mathbf{r}) $$
$$ E_i = \frac{\sum_{\pi \in \Pi} E_i^\pi w_i^\pi}{\sum_{\pi \in \Pi} w_i^\pi}, \quad w_i^\pi = \sum_{\mathbf{r} \in P_i} w_i^\pi(\mathbf{r}) $$
where $P_i$ is the set of pixels covered by primitive $i$ [S1].

**Upscaling (Appearance Error):**
1.  Select top 10% of primitives with highest $E_i$ [S1].
2.  If $t2pr \ge 2$, halve $t2pr$ (upscale texture resolution by factor of 4) [S1].
3.  This reduces texel size $k$, allowing finer detail representation [S1].

**Downscaling (Low Frequency):**
1.  Compute error $E_d$ between original texture $T_{orig}$ and low-pass filtered version $T_{lowpass}$, weighted by Gaussian falloff [S1]:
    $$ E_d = \frac{\sum_{\mathbf{p}} G(\mathbf{p})(T_{orig}(\mathbf{p}) - T_{lowpass}(\mathbf{p}))}{\sum_{\mathbf{p}} G(\mathbf{p})} $$
2.  If $E_d < \tau_{ds}$, double $t2pr$ (downscale texture resolution by factor of 4) [S1].

**Splitting (Geometric Error):**
1.  Select top 10% of primitives with highest $E_i$ [S1].
2.  Check if texture resolution exceeds threshold $\tau_{tr}$ [S1].
3.  Replace primitive with two new primitives, displaced by $\pm 1$ standard deviation along the axis [S1].
4.  New primitives have half the scale in the corresponding axis, half the texture resolution, and $G(1)$ times the opacity [S1].
5.  Initialize new texture maps by sampling the original point at respective locations [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Primitive:
    def __init__(self, mu, sigma, R, alpha, sh_coeffs, k, t2pr, texture_map, T_offset):
        self.mu = mu  # 3D vector
        self.sigma = sigma  # 2D vector (scale)
        self.R = R  # 3x3 rotation matrix
        self.alpha = alpha
        self.sh_coeffs = sh_coeffs  # 48 floats
        self.k = k  # texel size
        self.t2pr = t2pr  # texel size-to-pixel size ratio
        self.texture_map = texture_map  # 2D array of RGB offsets
        self.T_offset = T_offset  # 2D offset vector
        self.S = np.diag(np.append(sigma, 1.0))  # 3x3 scale matrix

def bilerp(texels, u):
    h, w, _ = texels.shape
    u_norm = u[0] * (w - 1)
    v_norm = u[1] * (h - 1)
    u0, v0 = int(np.floor(u_norm)), int(np.floor(v_norm))
    u1, v1 = min(u0 + 1, w - 1), min(v0 + 1, h - 1)
    du, dv = u_norm - u0, v_norm - v0
    top = texels[v0, u0] * (1 - du) + texels[v0, u1] * du
    bottom = texels[v1, u0] * (1 - du) + texels[v1, u1] * du
    return top * (1 - dv) + bottom * dv

def evaluate_sh(coeffs, direction):
    # Standard spherical harmonic evaluation routine [G]
    return np.zeros(3)

def intersect_ray_primitive(origin, direction, prim):
    n = prim.R[:, 2]
    denom = np.dot(n, direction)
    if abs(denom) < 1e-6:
        return None
    t = np.dot(n, prim.mu - origin) / denom
    return origin + t * direction

def compute_ssim(img1, img2):
    # Standard SSIM computation [G]
    return 0.0

def compute_lowpass_error(prim):
    from scipy.ndimage import gaussian_filter
    T_lowpass = gaussian_filter(prim.texture_map, sigma=1.0)
    G_vals = np.ones_like(prim.texture_map[:, :, 0])
    numerator = np.sum(G_vals * (prim.texture_map - T_lowpass))
    denominator = np.sum(G_vals)
    return numerator / denominator if denominator > 0 else 0.0

def render_ray(origin, direction, primitives):
    contributions = []
    transmittance = 1.0
    depths = [np.dot(p.mu - origin, direction) for p in primitives]
    sorted_indices = np.argsort(depths)

    for idx in sorted_indices:
        prim = primitives[idx]
        p_w = intersect_ray_primitive(origin, direction, prim)
        if p_w is None:
            continue

        p_w0 = p_w - prim.mu
        p_l = np.linalg.inv(prim.R) @ p_w0
        p_l = p_l[:2]

        u = p_l / prim.k + prim.T_offset
        u = np.clip(u, 0, 1)

        texel_offset = bilerp(prim.texture_map, u)
        color_sh = evaluate_sh(prim.sh_coeffs, direction)
        color = color_sh + texel_offset

        p_c = np.linalg.inv(prim.S) @ p_l
        g_val = np.exp(-0.5 * np.dot(p_c, p_c))

        weight = transmittance * prim.alpha * g_val
        contributions.append((weight, color))
        transmittance *= (1.0 - prim.alpha * g_val)
        if transmittance < 1e-4:
            break

    final_color = np.zeros(3)
    for w, c in contributions:
        final_color += w * c
    return final_color

def update_primitives(primitives, views, gt_images, iteration, lambda_ssim=0.2, lambda_texture=0.1, lambda_opacity=0.01, tau_ds=0.1, tau_tr=128, k_min=1.0):
    total_loss = 0.0
    per_prim_errors = {id(p): 0.0 for p in primitives}
    per_prim_weights = {id(p): 0.0 for p in primitives}

    for view_idx, (view, gt_img) in enumerate(views):
        rendered_img = np.zeros_like(gt_img)
        for y in range(gt_img.shape[0]):
            for x in range(gt_img.shape[1]):
                ray_dir = view.camera_matrix @ np.array([x, y, 1.0])
                ray_dir /= np.linalg.norm(ray_dir)
                ray_origin = view.camera_origin
                rendered_img[y, x] = render_ray(ray_origin, ray_dir, primitives)

        l1_loss = np.mean(np.abs(rendered_img - gt_img))
        ssim_loss = compute_ssim(rendered_img, gt_img)
        l_rgb = (1 - lambda_ssim) * l1_loss + lambda_ssim * ssim_loss

        l_texture = sum(np.sum(np.abs(p.texture_map)) for p in primitives)
        l_opacity = np.mean([p.alpha for p in primitives])

        total_loss += l_rgb + lambda_texture * l_texture + lambda_opacity * l_opacity

        for p in primitives:
            per_prim_errors[id(p)] += l1_loss * p.alpha
            per_prim_weights[id(p)] += p.alpha

    # Gradient update step [G]
    for p in primitives:
        p.sh_coeffs -= 0.001 * np.random.randn(*p.sh_coeffs.shape)

    if iteration % 100 == 0:
        sorted_prims = sorted(primitives, key=lambda p: per_prim_errors[id(p)], reverse=True)
        top_10 = sorted_prims[:int(len(primitives) * 0.1)]
        for p in top_10:
            if p.t2pr >= 2:
                p.t2pr /= 2
                p.k *= 0.5
                new_res = int(p.texture_map.shape[0] * 2)
                p.texture_map = np.resize(p.texture_map, (new_res, new_res, 3))

        for p in sorted_prims:
            if p.t2pr <= 1: continue
            E_d = compute_lowpass_error(p)
            if E_d < tau_ds:
                p.t2pr *= 2
                p.k *= 2.0
                new_res = int(p.texture_map.shape[0] / 2)
                p.texture_map = np.resize(p.texture_map, (new_res, new_res, 3))

        for p in top_10:
            if p.texture_map.shape[0] > tau_tr:
                p1_mu = p.mu + p.sigma[:2]
                p2_mu = p.mu - p.sigma[:2]
                p1_scale = p.sigma / 2
                p2_scale = p.sigma / 2
                p1_t2pr = p.t2pr / 2
                p2_t2pr = p.t2pr / 2
                g1 = np.exp(-0.5)
                p1_alpha = p.alpha * g1
                p2_alpha = p.alpha * g1
                p1_texture = p.texture_map.copy()
                p2_texture = p.texture_map.copy()

                new_p1 = Primitive(p1_mu, p1_scale, p.R, p1_alpha, p.sh_coeffs, p.k, p1_t2pr, p1_texture, p.T_offset)
                new_p2 = Primitive(p2_mu, p2_scale, p.R, p2_alpha, p.sh_coeffs, p.k, p2_t2pr, p2_texture, p.T_offset)

                primitives.remove(p)
                primitives.extend([new_p1, new_p2])
    return total_loss
```

### Edge Cases and Pitfalls
*   **Texture Stretching:** Naive mapping of canonical space to UV space causes texture stretching and local minima because texture parameters are coupled with primitive shape parameters [S1]. The world-space fixed texel size $k_i$ prevents this [S1].
*   **Cloning Incompatibility:** Cloning-based densification is incompatible because superimposition of multiple textured primitives makes convergence difficult and requires excessive parameters [S1]. Splitting is used instead [S1].
*   **Primitive Growth:** If a primitive grows outside its allocated texture grid (due to lack of allocation or hitting the 256 limit), zero-padding is used [S1]. This reduces to the DC color since texels are offsets [S1].
*   **Upscaling Limit:** Upscaling is only allowed for primitives with $t2pr \ge 2$ to avoid sub-texel scaled details which can be retrieved via alpha blending [S1].

## Operating characteristics

**Time and Memory Complexity:**
*   Training is 1.5-2x slower than 2DGS due to per-ray texture querying overhead [S1].
*   Rendering is 25% slower than 2DGS [S1].
*   Memory usage is dynamic based on texture resolution, capped at 256 resolution per primitive [S1].

**Measured Performance:**
*   **DeepBlending:** SSIM 0.907, PSNR 30.03, LPIPS 0.303, 222K points, 21.6M texels, 78.1M params, 70 FPS [S1].
*   **Mip-Nerf-360:** SSIM 0.795, PSNR 27.00, LPIPS 0.263, 218K points, 46.6M texels, 152.6M params, 67 FPS [S1].
*   **Tanks&Temples:** SSIM 0.835, PSNR 23.43, LPIPS 0.225, 164K points, 10.4M texels, 41.1M params, 121 FPS [S1].

**Strengths and Limitations:**
*   **Strengths:** Achieves competitive or superior quality with significantly fewer parameters than GSTex and BBSplat by dynamically allocating texel budget [S1]. Models diffuse properties akin to albedo multiplied by irradiance [S1].
*   **Limitations:** Slower training and rendering compared to 2DGS [S1]. Requires custom "jagged" tensor storage for varying texture resolutions [S1].

## Background

**Origin:**
Content-Aware Texturing was introduced by Papantonakis, Kopanas, Durand, and Drettakis in 2025 [S1]. It is implemented using the 3DGS codebase, introducing 2D primitives as in 2DGS [S1].

**History and Development:**
The method addresses the limitations of fixed texel budgets (GSTex) and fixed texel-to-primitive ratios (BBSplat) by adapting texture resolution to scene content frequency [S1]. It replaces cloning-based densification with splitting to maintain convergence stability with textured primitives [S1].

**Usage:**
Used for high-fidelity novel view synthesis and appearance reconstruction in Gaussian Splatting, particularly where high-frequency details are present [S1].

## Sources

[S1] Content-Aware Texturing for Gaussian Splatting, https://doi.org/10.2312/sr.20251190, fetched 2026-10-26
