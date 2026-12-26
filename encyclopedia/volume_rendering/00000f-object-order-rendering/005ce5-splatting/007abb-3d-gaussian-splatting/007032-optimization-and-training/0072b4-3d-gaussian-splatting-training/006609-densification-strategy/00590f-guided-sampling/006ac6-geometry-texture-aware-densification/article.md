# Geometry-Texture-Aware Densification

Also called: GeoTexDensifier

## Overview
Geometry-Texture-Aware Densification (GeoTexDensifier) is a densification strategy for 3D Gaussian Splatting that utilizes geometry priors (monocular depth and normal maps) to guide splitting in weakly textured regions and texture gradients to control densification in fully textured areas, thereby avoiding the over-splitting of floaters in textureless regions [S1]. It distinguishes itself from sibling methods like Mini-Splatting-D by replacing the static contribution-area threshold with a texture-weighted statistic and validating split positions against geometric consistency, ensuring splats conform to actual surface tangents rather than drifting into background noise [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Training images $\{I_t\}$ and their camera poses $\{M_t\}$ estimated by COLMAP [S1].
*   Sparse Structure-from-Motion (SfM) points used to initialize initial Gaussian splats [S1].
*   Monocular depth maps $\{D_t\}$ estimated by ZoeDepth [S1].
*   Normal maps $\{N_t\}$ computed from the depth maps $\{D_t\}$ [S1].
*   Current set of Gaussian splats $\mathcal{G}$, each with position $\mu$, covariance $\Sigma$, opacity $\alpha$, color $c$, and attributes $V^{(a)}$ (reference view ID) and $w^{(a)}$ (maximal rendering weight) [S1].
*   Optimization iteration counter $l$ [S1].

**Outputs:**
*   Updated set of Gaussian splats $\mathcal{G}'$ with new splats generated via splitting, where invalid children are discarded and parents are retained [S1].

### Data Structures
Each Gaussian splat $G_i$ maintains the following attributes relevant to densification:
*   $\mu_i \in \mathbb{R}^3$: 3D position.
*   $V^{(a)}_i \in \mathbb{Z}$: Image ID of the reference view where $G_i$ provides maximal rendering weight [S1].
*   $w^{(a)}_i \in \mathbb{R}$: Maximal rendering weight $w_{V^{(a)}}(G_i)$ in $\alpha$-blending [S1].
*   $V^{(b)}_i \in \mathbb{Z}$: Initial reference view ID (view with smallest reprojection error for the initial SfM point) [S1].
*   $\hat{R}^{(b)}_i \in \mathbb{R}$: Initial depth ratio $R^{V^{(b)}}_i(G_i)$ calculated at initialization [S1].

### Parameters
*   $\alpha_s = 20$: Linear regression coefficient for texture weight activation [S1].
*   $\beta_s = 0.16$: Linear regression coefficient for texture weight activation [S1].
*   $T_s = 40$: Start threshold value for adaptive threshold calculation [S1].
*   $T_e = 4$: End threshold value for adaptive threshold calculation [S1].
*   $\delta_p = 0.1$: Threshold for discarding child splats based on relative depth ratio change [S1].
*   $l_s, l_e$: Start and end iteration numbers for densification [S1].

### Initialization
1.  **Camera Pose and SfM Initialization:** Run COLMAP to estimate camera poses $\{M_t\}$ for all input views [S1].
2.  **Initial Splat Filtering:** Filter out SfM map points with track lengths less than 3 or reprojection errors exceeding 1 pixel to ensure correct initial locations [S1].
3.  **Geometric Prior Estimation:** Estimate monocular depth maps $D_t$ for each training image $I_t$ using ZoeDepth [S1].
4.  **Normal Map Computation:** Compute normal maps $N_t$ from the depth maps $D_t$ [S1].
5.  **Initial Reference View Selection:** For each initial Gaussian $G_a$ derived from an SfM point, choose the image view $V^{(b)}_a$ with the smallest reprojection error as its initial reference view [S1].
6.  **Initial Depth Ratio Recording:** Record the initial depth ratio $\hat{R}^{(b)}_a(G_a)$ for each Gaussian [S1].

### Texture-Aware Densification
The method replaces the fixed contribution area threshold with a texture-weighted statistic to identify splats that require splitting [S1].

1.  **Texture Weight Calculation:** For each training image $I_t$, calculate the pixel-wise texture weight $s_t(\bar{x})$ using the normalized image gradient $\nabla I_t(\bar{x})$ (gray values normalized from $[0, 255]$ to $[0, 1]$):
    $$
    s_t(\bar{x}) = \frac{\tanh(\alpha_s (\nabla I_t(\bar{x}) + \beta_s)) + 1}{2}
    $$
    This weight reflects the likelihood that a Gaussian contributes to a textured region [S1].

2.  **Adaptive Threshold:** Define an adaptive threshold $\hat{T}$ that decreases over iterations to allow smaller splats to split later:
    $$
    \hat{T} = T_s + (T_e - T_s) \frac{l - l_s}{l_e - l_s}
    $$
    where $l$ is the current iteration number [S1].

3.  **Contribution Area Redefinition:** For each Gaussian $G_i$ and image $I_t$, calculate the maximal contribution area $\hat{S}^t_i$ by summing texture weights only for pixels where $G_i$ has the maximal rendering contribution:
    $$
    \hat{S}^t_i = \sum_{\bar{x}=(1,1)}^{(W,H)} s_t(\bar{x}) \delta(I_i(\bar{x}) = I_{max}(\bar{x}))
    $$
    where $I_i(\bar{x})$ is the contribution of $G_i$ at pixel $\bar{x}$, $I_{max}(\bar{x})$ is the maximal contribution at that pixel, and $\delta$ is an indicator function [S1]. Fully textured areas yield higher statistics, enforcing splitting, while weakly textured areas remain sparse [S1].

4.  **Blur Splat Identification:** Identify blur splats $G^b_t$ for image $I_t$ as those where $\hat{S}^t_i > \hat{T}$ [S1].

### Geometry-Aware Splitting
For each identified blur splat $G_a$, perform splitting with geometric validation [S1].

1.  **Reference View Selection:** Choose the reference view $V^{(a)}$ where $G_a$ provides the maximal rendering weight $w_{V^{(a)}}(G_a)$ in $\alpha$-blending [S1]. If another view provides a higher weight during optimization, update $V^{(a)}$ and $w_{V^{(a)}}(G_a)$ [S1].

2.  **Parent Validation (VDRC for Parent):** Before splitting, validate the parent $G_a$ itself [S1]. Project $G_a$ to its initial reference view $V^{(b)}_a$ to calculate the current depth ratio $R^{V^{(b)}_a}(G_a)$ [S1]. Compare it with the initial depth ratio $\hat{R}^{(b)}_a(G_a)$ using the Validation of Depth Ratio Change (VDRC) to validate its own change $P^{V^{(b)}_a}(G_a) = |R^{V^{(b)}_a}(G_a) - \hat{R}^{(b)}_a(G_a)| / \hat{R}^{(b)}_a(G_a)$ [S1].

3.  **Child Generation and Positioning:**
    *   Generate a child splat $G_c$ with a randomly sampled position $\tilde{\mu}_c$ [S1].
    *   Project both the parent $G_a$ and the random child $\tilde{\mu}_c$ to the reference view $V^{(a)}$ [S1]. Let the projection pixels be $\bar{x}_a$ and $\bar{x}_c$ respectively [S1].
    *   Calculate the projection pixel coordinates:
        $$
        \bar{x}_a = \pi(M_{V^{(a)}} \mu_a), \quad \bar{x}_c = \pi(M_{V^{(a)}} \tilde{\mu}_c)
        $$
        where $\pi(x, y, z) = (f_u \frac{x}{z} + c_u, f_v \frac{y}{z} + c_v)$, with $f_u, f_v$ as focal lengths and $(c_u, c_v)$ as the optical center [S1].
    *   Calculate the perpendicular projection $\mu^\perp$ of $\tilde{\mu}_c$ onto the tangential plane of $G_a$ at $\bar{x}_a$:
        $$
        \mu^\perp = \tilde{\mu}_c - ((\tilde{\mu}_c - \mu_a) \cdot N_{V^{(a)}}(\bar{x}_a)) N_{V^{(a)}}(\bar{x}_a)
        $$
        where $N_{V^{(a)}}(\bar{x}_a)$ is the normal vector at pixel $\bar{x}_a$ in the reference view [S1].
    *   Determine the optimal child position $\mu_c$ using the image gradient $\nabla I_{V^{(a)}}(\bar{x}_c)$ at the child's pixel:
        $$
        \mu_c = (\tilde{\mu}_c - \mu^\perp) \nabla I_{V^{(a)}}(\bar{x}_c) + \mu^\perp
        $$
        This normal-guided positioning ensures the child stays close to the geometric surface in textureless areas [S1].

4.  **Depth Ratio Change Validation (VDRC):**
    *   Calculate the projection depth of the parent $G_a$ to $V^{(a)}$:
        $$
        Z_{V^{(a)}}(G_a) = [M_{V^{(a)}} \mu_a]_z
        $$
    *   Obtain the monocular depth $D_{V^{(a)}}(\bar{x}_a)$ from the ZoeDepth map at pixel $\bar{x}_a$ [S1].
    *   Calculate the depth ratio for the parent:
        $$
        R_{V^{(a)}}(G_a) = \frac{D_{V^{(a)}}(\bar{x}_a)}{Z_{V^{(a)}}(G_a)}
        $$
    *   Similarly, calculate the depth ratio for the child $G_c$ at its projected pixel $\bar{x}_c$:
        $$
        R_{V^{(a)}}(G_c) = \frac{D_{V^{(a)}}(\bar{x}_c)}{Z_{V^{(a)}}(G_c)}
        $$
    *   Compute the relative depth ratio change:
        $$
        P_{V^{(a)}}(G_a, G_c) = \frac{|R_{V^{(a)}}(G_a) - R_{V^{(a)}}(G_c)|}{R_{V^{(a)}}(G_a)}
        $$
    *   If $P_{V^{(a)}}(G_a, G_c) > \delta_p$, discard the child splat $G_c$ and retain the parent $G_a$ to take its place [S1]. Otherwise, accept $G_c$ [S1].

5.  **Child Inheritance:** For a valid child splat $G_c$, inherit the parent's initial reference view $V^{(b)}_c = V^{(a)}$ and set its initial depth ratio $\hat{R}^{(b)}_c(G_c) = R_{V^{(a)}}(G_c)$ for future verification steps [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Gaussian:
    def __init__(self, mu, sigma, alpha, color, V_a, w_a, V_b, R_b):
        self.mu = np.array(mu, dtype=np.float32)
        self.sigma = np.array(sigma, dtype=np.float32)
        self.alpha = alpha
        self.color = color
        self.V_a = V_a
        self.w_a = w_a
        self.V_b = V_b
        self.R_b = R_b

def compute_gradient(image):
    """Compute gradient magnitude for a grayscale image."""
    gx = np.abs(np.gradient(image, axis=1))
    gy = np.abs(np.gradient(image, axis=0))
    return np.sqrt(gx**2 + gy**2)

def sample_from_gaussian(mu, sigma):
    """Sample a 3D position from a Gaussian distribution."""
    return np.random.normal(loc=mu, scale=sigma, size=3)

def project_to_view(point_3d, projection_matrix, focal_lengths, optical_center):
    point_h = np.append(point_3d, 1.0)
    projected_h = projection_matrix @ point_h
    x, y, z = projected_h[:3]
    if z <= 1e-6:
        return None, 0.0
    u = focal_lengths[0] * (x / z) + optical_center[0]
    v = focal_lengths[1] * (y / z) + optical_center[1]
    return (u, v), z

def calculate_depth_ratio(depth_map, pixel_coords, projection_depth):
    u, v = pixel_coords
    d = depth_map[int(round(v)), int(round(u))]
    return d / projection_depth

def get_texture_statistic(texture_weights, contribution_mask):
    """Calculate sum of texture weights where Gaussian has maximal contribution."""
    return np.sum(texture_weights * contribution_mask)

def normal_guided_positioning(parent_mu, random_mu_c, ref_view_id, normal_maps, image_gradients, projection_matrices, focal_lengths, optical_center):
    M_ref = projection_matrices[ref_view_id]
    N_ref = normal_maps[ref_view_id]
    I_grad = image_gradients[ref_view_id]

    pixel_a, _ = project_to_view(parent_mu, M_ref, focal_lengths, optical_center)
    if pixel_a is None:
        return random_mu_c

    normal_vec = N_ref[int(round(pixel_a[1])), int(round(pixel_a[0]))]
    normal_vec = normal_vec / np.linalg.norm(normal_vec)

    pixel_c, _ = project_to_view(random_mu_c, M_ref, focal_lengths, optical_center)
    if pixel_c is None:
        return random_mu_c

    mu_perp = random_mu_c - np.dot(random_mu_c - parent_mu, normal_vec) * normal_vec

    grad_mag = I_grad[int(round(pixel_c[1])), int(round(pixel_c[0]))]
    mu_c = (random_mu_c - mu_perp) * grad_mag + mu_perp
    return mu_c

def validate_split(parent_mu, child_mu, ref_view_id, depth_maps, projection_matrices, focal_lengths, optical_center, delta_p=0.1):
    M_ref = projection_matrices[ref_view_id]
    D_ref = depth_maps[ref_view_id]

    pixel_a, z_a = project_to_view(parent_mu, M_ref, focal_lengths, optical_center)
    if pixel_a is None or z_a <= 0: return False
    R_a = calculate_depth_ratio(D_ref, pixel_a, z_a)

    pixel_c, z_c = project_to_view(child_mu, M_ref, focal_lengths, optical_center)
    if pixel_c is None or z_c <= 0: return False
    R_c = calculate_depth_ratio(D_ref, pixel_c, z_c)

    if R_a == 0: return False
    P = abs(R_a - R_c) / R_a
    return P <= delta_p

def validate_parent(parent_mu, ref_view_id, depth_maps, projection_matrices, focal_lengths, optical_center, initial_R_b, delta_p=0.1):
    M_init = projection_matrices[ref_view_id]
    D_init = depth_maps[ref_view_id]
    pixel, z = project_to_view(parent_mu, M_init, focal_lengths, optical_center)
    if pixel is None or z <= 0: return False
    R_curr = calculate_depth_ratio(D_init, pixel, z)
    if initial_R_b == 0: return False
    P = abs(R_curr - initial_R_b) / initial_R_b
    return P <= delta_p

def densify_step(gaussians, images, depth_maps, normal_maps, projection_matrices, 
                 focal_lengths, optical_center, l, l_s, l_e):
    new_gaussians = []
    
    for G_a in gaussians:
        # 1. Parent Validation against initial reference view
        if not validate_parent(G_a.mu, G_a.V_b, depth_maps, projection_matrices, focal_lengths, optical_center, G_a.R_b):
            new_gaussians.append(G_a)
            continue
            
        # 2. Determine Reference View V^(a)
        ref_view_id = G_a.V_a
        
        # 3. Calculate Texture Weights and Contribution Statistics
        max_S_hat = 0.0
        for t, I_t in enumerate(images):
            grad_t = compute_gradient(I_t)
            s_t = (np.tanh(20 * (grad_t + 0.16)) + 1) / 2
            # contribution_mask is obtained by rendering G_a to I_t and marking pixels where G_a has maximal alpha-blending weight [G]
            contribution_mask = get_contribution_mask(G_a, I_t) 
            S_hat_t = get_texture_statistic(s_t, contribution_mask)
            if S_hat_t > max_S_hat:
                max_S_hat = S_hat_t
        
        # 4. Check Adaptive Threshold
        T_hat = 40 + (4 - 40) * (l - l_s) / (l_e - l_s) if l_e != l_s else 40
        
        if max_S_hat > T_hat:
            # 5. Split
            random_mu_c = sample_from_gaussian(G_a.mu, G_a.sigma)
            mu_c = normal_guided_positioning(G_a.mu, random_mu_c, ref_view_id, 
                                             normal_maps, images, projection_matrices, 
                                             focal_lengths, optical_center)
            
            child = Gaussian(mu=mu_c, sigma=G_a.sigma, alpha=G_a.alpha, color=G_a.color,
                             V_a=ref_view_id, w_a=G_a.w_a, V_b=G_a.V_b, R_b=0.0)
            
            # 6. Validate with VDRC
            if validate_split(G_a.mu, child.mu, ref_view_id, depth_maps, projection_matrices, focal_lengths, optical_center):
                # Inherit initial reference view and depth ratio
                M_init = projection_matrices[G_a.V_b]
                pixel_c_init, z_c_init = project_to_view(child.mu, M_init, focal_lengths, optical_center)
                if pixel_c_init is not None and z_c_init > 0:
                    D_init = depth_maps[G_a.V_b]
                    child.R_b = calculate_depth_ratio(D_init, pixel_c_init, z_c_init)
                new_gaussians.append(child)
            else:
                new_gaussians.append(G_a)
        else:
            new_gaussians.append(G_a)
            
    return new_gaussians
```

### Edge Cases and Pitfalls
*   **Depth Scale Ambiguity:** ZoeDepth provides monocular depth without true scale [S1]. The method uses relative depth ratios ($R = D/Z$) to mitigate this, as both numerator and denominator are affected by scale in a consistent way for nearby points, but large depth discrepancies still trigger VDRC [S1].
*   **Noisy Outliers:** SfM points with high reprojection errors or short track lengths are filtered during initialization to prevent bad initial splats from propagating errors [S1].
*   **Parent Position Drift:** Optimization iterations may shift parent splats to improper locations [S1]. VDRC is applied to parents before splitting to validate their current depth ratio against their initial reference view and initial depth ratio [S1].
*   **Textureless Regions:** In weakly textured areas, image gradients are small, leading to low texture weights $s_t$ [S1]. This prevents over-splitting, but requires normal guidance to place children correctly on the surface [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Memory:** On the 'Bonsai' case from Mip-NeRF 360, GeoTexDensifier uses 3.75GB peak GPU memory, compared to 6.61GB for Mini-Splatting-D [S1].
*   **Time:** On the 'Bonsai' case, GeoTexDensifier takes 42m 31s for training, compared to 28m 16s for Mini-Splatting-D [S1].
*   **Rendering:** GeoTexDensifier achieves 177 FPS, compared to 132 FPS for Mini-Splatting-D [S1].

### Strengths and Limitations
*   **Strengths:** Reduces floaters in textureless regions by preventing over-splitting [S1]. Improves rendering quality in textured areas by enforcing splitting based on texture gradients [S1]. Lower memory usage and higher FPS due to fewer unnecessary splats [S1].
*   **Limitations:** Relies on the accuracy of monocular depth and normal estimates (ZoeDepth) [S1]. Incorrect priors can influence splitting, especially if the true depth scale is unavailable or priors are noisy [S1].

### When to Use
*   Use when high-quality photorealistic reconstruction is required, especially in scenes with mixed texture density (some textureless, some highly textured) [S1].
*   Use when memory and rendering speed are constraints, and floaters in textureless regions are a common issue [S1].

### When Not to Use
*   Avoid if monocular depth estimation is unreliable for the scene (e.g., highly reflective or transparent surfaces where ZoeDepth fails) [S1].

## Background

### Origin and History
GeoTexDensifier was introduced in the paper "GeoTexDensifier: Geometry-Texture-Aware Densification for High-Quality Photorealistic 3D Gaussian Splatting" [S1]. It addresses limitations in original 3D Gaussian Splatting (3DGS) and subsequent densification strategies like Mini-Splatting-D, which split splats based solely on contribution area size, leading to over-splitting in textureless regions [S1]. The method builds on geometry prior-based approaches like MonoSDF, DNSplatter, and DNGaussian, but integrates these priors directly into the densification and splitting process rather than just as loss constraints [S1].

### Applications
The method is used for high-quality 3D Gaussian Splatting reconstruction, enabling photorealistic rendering and VR navigation, as demonstrated on the Oculus Quest II using the Gaussian Splatting VR Viewer Unity Plugin [S1].

## Sources

[S1] GeoTexDensifier: Geometry-Texture-Aware Densification for High-Quality Photorealistic 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3644697, fetched 2026-10-26
