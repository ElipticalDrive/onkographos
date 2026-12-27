# Plenoptic Sampling Guided 3DGS Construction
Also called: White-Box 3DGS Construction

## Overview
Plenoptic Sampling Guided 3DGS Construction is a method for initializing 3D Gaussian Splatting (3DGS) representations directly from mesh geometry, using plenoptic sampling theory to theoretically derive the minimum sampling rate for views and the optimal distribution of 3D Gaussians [S1, unofficial]. Unlike heuristic initialization methods that rely on trial-and-error, this approach precisely constrains Gaussian density and camera sampling to achieve Nyquist-level performance for global illumination caching [S1, unofficial]. It sets itself apart by grounding the initialization in signal processing principles, ensuring that the number of Gaussians and sampled views is minimized while maintaining high-fidelity rendering [S1, unofficial].

## How it works
The method constructs 3D Gaussians from a given scene mesh $G$ by deriving sampling parameters from camera intrinsics and scene depth bounds [S1, unofficial]. The process involves determining the camera sampling interval, computing the world-space Gaussian sampling interval, initializing Gaussian attributes (position, scale, rotation, opacity), and optimizing color attributes using an albedo-shading decomposition strategy [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Scene geometry: A mesh $G$ representing the scene surfaces [S1, unofficial].
*   Camera parameters: Focal length $f$, pixel size $\Delta v$ (or resolution $R$ and field of view $\theta$), minimum observation distance $z_{min}$, and maximum observation distance $z_{max}$ [S1, unofficial].
*   Light field properties: Highest spatial frequency in the continuous light field $B_v$ [S1, unofficial].

**Outputs:**
*   A set of 3D Gaussians $\mathcal{G}$ with initialized positions, scales, rotations, opacities, and colors [S1, unofficial].
*   A neural illumination enhancement module (optional, for non-Lambertian effects) [S1, unofficial].

### Data Structures
The core data structure is a list of 3D Gaussians [S1, unofficial]. Each Gaussian $g_i$ contains:
*   **Position** $\mathbf{p}_i \in \mathbb{R}^3$: 3D coordinates [S1, unofficial].
*   **Scale** $\mathbf{s}_i \in \mathbb{R}^3$: Diagonal elements of the scaling matrix, typically $r_x, r_y, r_z$ [S1, unofficial].
*   **Rotation** $\mathbf{q}_i \in \mathbb{R}^4$: A quaternion representing orientation [S1, unofficial].
*   **Opacity** $\alpha_i \in [0, 1]$: Scalar opacity value [S1, unofficial].
*   **Color** $\mathbf{c}_i \in \mathbb{R}^3$: RGB color value (optimized; initial value is derived or set to 0.5 opacity base) [S1, unofficial].

### Step-by-Step Method

1.  **Compute Maximum Camera Sampling Interval ($\Delta t$):**
    Calculate the highest spatial frequency $K_v$ and the maximum interval between sampled views [S1, unofficial]:
    $$
    K_v = \min\left(B_v, \frac{1}{2\Delta v}\right)
    $$
    $$
    \Delta t = \frac{1}{K_v f \left(\frac{1}{z_{min}} - \frac{1}{z_{max}}\right)}
    $$
    If the scene is decomposed into $D$ depth ranges, the interval increases by a factor of $D$:
    $$
    \Delta t = \frac{D}{K_v f \left(\frac{1}{z_{min}} - \frac{1}{z_{max}}\right)}
    $$
    [S1, unofficial]

2.  **Sample Camera Views:**
    Uniformly sample views from a spherical space around each object in the scene [S1, unofficial]. Maintain a minimum observation distance of $z_{min}$ and ensure adequate coverage of all visible surfaces [S1, unofficial]. The number of views $n_c$ is determined such that the sampling interval $\Delta t$ is satisfied [S1, unofficial].

3.  **Compute World-Space Sampling Interval ($\Delta w$):**
    Derive the sampling interval in world space from the image space sampling interval $\Delta v$ [S1, unofficial]:
    $$
    \Delta v = \frac{2f \tan\left(\frac{\theta}{2}\right)}{R}
    $$
    $$
    \Delta w = \frac{z_{min} \Delta v}{f}
    $$
    where $\theta$ is the field of view angle and $R$ is the camera resolution (e.g., width or height) [S1, unofficial].

4.  **Initialize Gaussian Positions:**
    Uniformly sample points on the mesh $G$ according to the sampling interval $\Delta w$ [S1, unofficial]. For each point, calculate the downward offset from the surface to place the Gaussian just below the visible surface [S1, unofficial]. The Gaussian position is set at a downward offset of the surface by $\frac{\Delta w^2}{4z_{min}}$ [S1, unofficial]. The theoretical offset derivation is $d_{off} = \frac{\Delta w^2 \sin\alpha}{2(z_{min} + z_{max})}$, where $\alpha$ is the angle between the surface and the principal axis of the camera [S1, unofficial].

5.  **Initialize Gaussian Scales:**
    Set the scale parameters based on $\Delta w$ and $z_{min}$ [S1, unofficial]:
    $$
    r_x = r_y = \Delta w
    $$
    $$
    r_z = \frac{\Delta w^2}{4z_{min}}
    $$
    [S1, unofficial]

6.  **Initialize Gaussian Rotation:**
    Align the rotation of each Gaussian with the surface normal at its position [S1, unofficial]. The Gaussians are aligned with the surface [S1, unofficial].

7.  **Initialize Gaussian Opacity:**
    Set the initial opacity for all Gaussians to 0.5 [S1, unofficial].

8.  **Freeze Non-Color Attributes:**
    Freeze all attributes of the 3D Gaussians except for the color values [S1, unofficial]. This allows for efficient caching of global illumination in dynamic scenes [S1, unofficial].

9.  **Optimize Color Attributes (Albedo-Shading Decomposition):**
    Decompose the scene into albedo $I_a$ and shading $I_s$ [S1, unofficial]. The Gaussian image is represented as the product $I_g = I_a * I_s$ [S1, unofficial]. The albedo image $I_a$ is obtained from G-Buffers [S1, unofficial]. Optimize the color attributes of the Gaussians to fit the shading image $I_s$ derived from path-traced renderings [S1, unofficial]. Use noisy 1-spp path-traced renderings with an exponential moving average (EMA) strategy for real-time shared rendering applications [S1, unofficial].

10. **Neural Illumination Enhancement (Optional):**
    For non-Lambertian regions, introduce a neural residual $I_n$ [S1, unofficial]. The final rendered image $I$ is the sum of the Gaussian image $I_g$ and the neural residual $I_n$ [S1, unofficial]:
    $$
    I = I_g + I_n
    $$
    The neural module handles non-Lambertian effects and view-dependent highlights [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def compute_camera_sampling_interval(f, dv, zv_min, zv_max, Bv, D=1):
    Kv = min(Bv, 1.0 / (2.0 * dv))
    delta_t = D / (Kv * f * (1.0/zv_min - 1.0/zv_max))
    return delta_t

def compute_world_sampling_interval(f, dv, zv_min):
    delta_w = (zv_min * dv) / f
    return delta_w

def compute_pixel_size(f, fov_theta, R):
    dv = (2.0 * f * math.tan(fov_theta / 2.0)) / R
    return dv

def initialize_gaussians(mesh, f, fov_theta, R, zv_min, zv_max, Bv, D=1):
    dv = compute_pixel_size(f, fov_theta, R)
    delta_w = compute_world_sampling_interval(f, dv, zv_min)
    
    # [G] Uniformly sample points on mesh G according to interval Δw. Not given in the sources.
    sampled_points = mesh.sample_uniform_points(interval=delta_w)
    
    gaussians = []
    for pos, normal in sampled_points:
        # Compute alpha: angle between surface normal and camera principal axis
        view_dir = np.array([0.0, 0.0, -1.0])
        cos_alpha = np.dot(normal, view_dir) / (np.linalg.norm(normal) * np.linalg.norm(view_dir))
        sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha**2))
        
        # Downward offset from surface
        d_off = (delta_w**2 * sin_alpha) / (2.0 * (zv_min + zv_max))
        # Sources specify a fixed downward offset of Δw²/(4z_min) for positioning [S1, unofficial]
        final_pos = pos - normal * (delta_w**2 / (4.0 * zv_min))
        
        rx = delta_w
        ry = delta_w
        rz = (delta_w**2) / (4.0 * zv_min)
        scale = np.array([rx, ry, rz])
        
        # Align rotation with surface normal
        z_axis = np.array([0.0, 0.0, 1.0])
        v = np.cross(z_axis, normal)
        s = np.linalg.norm(v)
        if s < 1e-6:
            rotation = np.array([0.0, 0.0, 0.0, 1.0]) if normal[2] > 0 else np.array([1.0, 0.0, 0.0, 0.0])
        else:
            c = np.dot(z_axis, normal)
            q = np.array([v[0], v[1], v[2], 1.0 + c])
            rotation = q / np.linalg.norm(q)
            
        opacity = 0.5
        color = np.array([0.5, 0.5, 0.5])
        
        gaussians.append({
            'position': final_pos,
            'scale': scale,
            'rotation': rotation,
            'opacity': opacity,
            'color': color
        })
    return gaussians
```

### Parameters and Typical Values
*   $z_{min}$: Minimum observation distance. Not given in the sources.
*   $z_{max}$: Maximum observation distance. Not given in the sources.
*   $f$: Camera focal length. Not given in the sources.
*   $\theta$: Field of view angle. Not given in the sources.
*   $R$: Camera resolution. Not given in the sources.
*   $B_v$: Highest spatial frequency in the continuous light field. Not given in the sources.
*   $D$: Number of depth ranges. Not given in the sources.

### Edge Cases and Pitfalls

## Operating characteristics
*   **Time Complexity:** The initialization step is linear with respect to the number of sampled points on the mesh, which is determined by $\Delta w$ [S1, unofficial]. The optimization step involves path-traced renderings and EMA updates, which are computationally intensive but optimized for real-time shared rendering [S1, unofficial].
*   **Memory Complexity:** The memory usage is proportional to the number of Gaussians, which is minimized by the plenoptic sampling theory [S1, unofficial]. The method achieves Nyquist-level performance, meaning it uses the minimum necessary Gaussians for the given resolution and depth range [S1, unofficial].
*   **Measured Performance:** The method surpasses state-of-the-art baselines in both qualitative and quantitative metrics for global illumination rendering [S1, unofficial].
*   **Strengths:**
    *   Theoretically grounded initialization reduces trial-and-error [S1, unofficial].
    *   Efficient caching of global illumination in dynamic scenes [S1, unofficial].
    *   Supports real-time shared rendering with noisy 1-spp path-traced renderings [S1, unofficial].
*   **Limitations:**
    *   Requires mesh geometry as input [S1, unofficial].
    *   Limited in modeling non-Lambertian effects without the neural enhancement module [S1, unofficial].
*   **When to Use:** When high-quality global illumination caching is required, and mesh geometry is available. Particularly suitable for real-time shared rendering applications [S1, unofficial].
*   **When Not to Use:** When mesh geometry is not available, or when the scene is primarily non-Lambertian and the neural enhancement module is not desired [S1, unofficial].

## Background
The method was introduced in the paper "Mesh2GS: White-Box 3DGS Construction via Plenoptic Sampling" [S1, unofficial]. It is based on plenoptic sampling theory, which derives the minimum sampling rate for light fields [S1, unofficial]. The method addresses the limitations of heuristic 3DGS construction methods (e.g., SuGaR, GaussianMesh) by providing a rigorous formulation for Gaussian distribution and camera sampling density [S1, unofficial]. It is used for high-quality global illumination rendering and real-time shared rendering applications [S1, unofficial].

## Sources
[S1] Mesh2GS: White-Box 3DGS Construction via Plenoptic Sampling, https://doi.org/10.48550/arXiv.2606.21898, fetched 2026-10-30 (unofficial)
