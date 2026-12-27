# Filtered Back-Projection for Volume Rendering

Also called: D2VR (Direct from Projections Volume Rendering), Direct from Projections Volume Rendering, Projection-based Volume Rendering

## Overview
Filtered Back-Projection for Volume Rendering (D2VR) is a technique that reconstructs density values and gradients at arbitrary sample points along a ray directly from 2D projection images, bypassing the intermediate step of creating a 3D rectilinear grid [S1][S2, unofficial]. It solves the problem of reconstruction errors and information loss inherent in traditional volume rendering pipelines that first convert projections into voxels [S2, unofficial]. Unlike grid-based DVR, which suffers from interpolation errors when estimating gradients from discrete voxels, D2VR computes density and derivatives directly from the continuous projection functions, yielding higher visual quality for thin structures [S1].

## How it works
**Inputs:** A set of $K$ filtered 2D projection images $Q_{\theta_i}$, where $i \in \{1, \dots, K\}$ corresponds to the projection angle $\theta_i$ [S1].
**Outputs:** For each pixel in the final image, a color and opacity value computed via front-to-back compositing [S1].

**Data Structures:**
*   **Projections:** A list of 2D arrays. Each array $Q_{\theta_i}$ has dimensions $W_i \times H_i$ [S1].
*   **Ray Parameters:** Origin $O$, direction $D$, step size $s$ [G].
*   **Sample Point:** 3D coordinate $P = O + t D$ [G].

**Algorithm Steps:**

1.  **Ray Casting:** For each pixel of the image plane, cast a ray through the volumetric space enclosed by the filtered projections [S1].
2.  **Sampling Loop:** Traverse the ray with step size $s$, which must be less than half the voxel size to ensure accuracy [S1].
3.  **Density Reconstruction:** At each resample location, reconstruct the underlying 3D density value using the discrete FBP formula [S1]. Map the sample position to the projected coordinate $t_i = x \cos \theta_i + y \sin \theta_i$ on the $i$-th projection plane [S1]. Interpolate the value $Q_{\theta_i}(t_i, z)$ from the $i$-th projection image using bilinear interpolation [S1]. Compute the density:
    $$ \tilde{f}(P) = \frac{\pi}{K} \sum_{i=1}^K Q_{\theta_i}(t_i, z) \quad \text{[S1, Eq. 2]} $$
4.  **Gradient Estimation:** Compute the partial derivatives $\tilde{f}_x$ and $\tilde{f}_y$ of the density at $P$ directly from the projections to avoid interpolation errors associated with grid-based finite differences [S1]. For the x-derivative:
    $$ \tilde{f}_x = \frac{\pi}{K} \sum_{i=1}^K \lim_{\Delta x \rightarrow 0} \frac{1}{\Delta x} (Q_{\theta_i}(t_i + \Delta x \cos \theta_i, z) - Q_{\theta_i}(t_i, z)) \quad \text{[S1, Eq. 3]} $$
    For the y-derivative:
    $$ \tilde{f}_y = \frac{\pi}{K} \sum_{i=1}^K \lim_{\Delta y \rightarrow 0} \frac{1}{\Delta y} (Q_{\theta_i}(t_i + \Delta y \sin \theta_i, z) - Q_{\theta_i}(t_i, z)) \quad \text{[S1]} $$
    In practice, the limit is approximated by a small finite difference $\Delta$ (e.g., one pixel step in the projection space) [S1]. The terms $\cos \theta_i$ and $\sin \theta_i$ scale the derivative contribution based on the projection angle [S1].
5.  **Shading and Compositing:** Use the estimated gradient $\nabla \tilde{f} = (\tilde{f}_x, \tilde{f}_y)$ as the surface normal for lighting calculations [S1]. Perform transfer function lookup to get opacity $\alpha$ and color $C$ based on density $\tilde{f}$ and normal [S2, unofficial]. Composite samples front-to-back using the over-operator [S1]:
    $$ C_{out} = C_{in} + C_{sample} \alpha_{sample} (1 - C_{in}.a) $$
    $$ \alpha_{out} = \alpha_{in} + \alpha_{sample} (1 - \alpha_{in}) \quad \text{[S1]} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def d2vr_render(ray_origin, ray_direction, projections, angles, step_size, bounds_min, bounds_max):
    """
    Render a single ray using D2VR.
    
    Args:
        ray_origin: (x, y, z) tuple
        ray_direction: (dx, dy, dz) tuple (normalized)
        projections: List of 2D arrays Q_theta_i
        angles: List of float angles theta_i in radians
        step_size: float, must be < 0.5 * voxel_size
        bounds_min: (x_min, y_min, z_min) tuple
        bounds_max: (x_max, y_max, z_max) tuple
        
    Returns:
        (color, opacity) tuple
    """
    num_projections = len(projections)
    pi_over_K = math.pi / num_projections
    acc_color = [0.0, 0.0, 0.0]
    acc_opacity = 0.0
    
    # Compute ray intersection with axis-aligned bounding box
    t_min = float('inf')
    t_max = float('-inf')
    for d, o, b_min, b_max in zip(ray_direction, ray_origin, bounds_min, bounds_max):
        if abs(d) > 1e-8:
            t1 = (b_min - o) / d
            t2 = (b_max - o) / d
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
        else:
            if o < b_min or o > b_max:
                return ([0.0, 0.0, 0.0], 0.0)
    t_max = max(t_max, 0.0)
    t = max(t_min, 0.0)
    
    while t <= t_max:
        x = ray_origin[0] + t * ray_direction[0]
        y = ray_origin[1] + t * ray_direction[1]
        z = ray_origin[2] + t * ray_direction[2]
        
        density = 0.0
        grad_x = 0.0
        grad_y = 0.0
        delta_proj = 1.0 # 1 pixel step in projection image coordinates
        
        for i in range(num_projections):
            theta = angles[i]
            Q = projections[i]
            t_i = x * math.cos(theta) + y * math.sin(theta)
            
            # Interpolate Q at (t_i, z)
            val = interpolate_2d(Q, t_i, z)
            density += pi_over_K * val
            
            # Gradient estimation
            t_i_dx = t_i + delta_proj * math.cos(theta)
            val_dx = interpolate_2d(Q, t_i_dx, z)
            deriv_x = (val_dx - val) / delta_proj
            
            t_i_dy = t_i + delta_proj * math.sin(theta)
            val_dy = interpolate_2d(Q, t_i_dy, z)
            deriv_y = (val_dy - val) / delta_proj
            
            grad_x += pi_over_K * deriv_x
            grad_y += pi_over_K * deriv_y
        
        normal = normalize(grad_x, grad_y, 0.0)
        alpha, color = transfer_function_lookup(density, normal)
        
        if acc_opacity >= 1.0:
            break
            
        acc_color[0] += color[0] * alpha * (1.0 - acc_opacity)
        acc_color[1] += color[1] * alpha * (1.0 - acc_opacity)
        acc_color[2] += color[2] * alpha * (1.0 - acc_opacity)
        acc_opacity += alpha * (1.0 - acc_opacity)
        
        t += step_size
        
    return (acc_color, acc_opacity)

def interpolate_2d(image, u, v):
    """Bilinear interpolation of image at coordinate (u, v)."""
    h, w = image.shape
    u_floor = int(math.floor(u))
    v_floor = int(math.floor(v))
    u_ceil = u_floor + 1
    v_ceil = v_floor + 1
    u_frac = u - u_floor
    v_frac = v - v_floor
    
    u_floor = max(0, min(u_floor, w - 1))
    u_ceil = max(0, min(u_ceil, w - 1))
    v_floor = max(0, min(v_floor, h - 1))
    v_ceil = max(0, min(v_ceil, h - 1))
    
    val = (image[v_floor][u_floor] * (1 - u_frac) + image[v_floor][u_ceil] * u_frac) * (1 - v_frac) + \
          (image[v_ceil][u_floor] * (1 - u_frac) + image[v_ceil][u_ceil] * u_frac) * v_frac
    return val

def normalize(x, y, z):
    mag = math.sqrt(x*x + y*y + z*z)
    if mag == 0: return (0.0, 0.0, 1.0)
    return (x/mag, y/mag, z/mag)

def transfer_function_lookup(density, normal):
    """Simplified transfer function for demonstration."""
    alpha = min(1.0, max(0.0, density * 0.1))
    color = [density * 0.5, density * 0.3, density * 0.2]
    return alpha, color
```

**Parameters:**
*   **Number of Projections ($K$):** For alias-free reconstruction of a slice with $N^2$ voxels in fan-beam geometry, $K \approx \frac{\pi}{2} N$ [S2, unofficial].
*   **Step Size:** Must be less than half the voxel size of the equivalent grid [S1].

**Pitfalls:**
*   **Interpolation Error:** Traditional grid-based methods require interpolating additional samples for gradients, causing information loss [S1].
*   **Computational Cost:** Each sample requires $\frac{\pi}{2} N$ bilinear interpolations, which is substantially more than the $K^3$ neighbors needed for volume space interpolation [S2, unofficial]. GPU acceleration is necessary [S2, unofficial].
*   **Boundary Conditions:** Interpolation at the edges of projection images must be handled carefully to avoid artifacts [G].

## Subtopics

### [Gradient Estimation via Filtered Back-Projection](5441-gradient-estimation-via-filtered-back-projection.md)
Estimates spatial derivatives directly from filtered projection data, bypassing the 3D grid reconstruction step. It differs from grid-based finite differences by eliminating interpolation errors. Choose this when high-quality gradient estimation for shading is critical and grid reconstruction is too lossy.

## Operating characteristics
*   **Time Complexity:** Each sample requires $O(K)$ interpolations, where $K \approx \frac{\pi}{2} N$ for alias-free reconstruction [S2, unofficial]. This is significantly higher than grid-based DVR which requires $O(1)$ lookups per sample after reconstruction [S2, unofficial].
*   **Memory Complexity:** Requires storing all $K$ projection images [S2, unofficial]. No 3D volume grid is stored, reducing memory usage compared to high-resolution grid-based DVR [S2, unofficial].
*   **Performance:** Computationally expensive due to high interpolation count [S2, unofficial]. Requires GPU acceleration and techniques like empty space skipping and early ray termination to achieve interactive speeds [S2, unofficial].
*   **Strengths:** Higher visual quality than grid-based DVR with equivalent pixel/voxel counts, particularly for thin structures [S1]. Eliminates reconstruction errors [S2, unofficial].
*   **Limitations:** High computational cost [S2, unofficial]. Not suitable for real-time on CPU [S2, unofficial].

## Background
D2VR addresses the limitations of traditional volume rendering pipelines that rely on lossy CT reconstruction [S2, unofficial]. The method leverages the Filtered Back-Projection formula as a resampling scheme for arbitrary points [S1].

## Sources
[S1] D2VR: High-Quality Volume Rendering of Projection-based Volumetric Data, https://doi.org/10.2312/vissym/eurovis06/211-218, fetched 2026-10-26
[S2] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
