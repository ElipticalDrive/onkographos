# RayGauss

Also called: Volumetric Gaussian-Based Ray Casting

## Overview
RayGauss is a differentiable volume ray casting algorithm that approximates radiance and density fields using ray casting of irregularly distributed anisotropic Gaussian primitives to generate photorealistic novel views [S1, unofficial]. It treats 3D Gaussians as volumetric primitives and ray marches them in a NeRF-like manner, introducing a slab-by-slab integration scheme and augmenting spherical harmonics with spherical Gaussian encoding to better capture view-dependent color [S2]. Unlike 3D Gaussian Splatting, which uses a splatting algorithm that inherently produces rendering artifacts such as flickering, RayGauss uses volume ray casting which promises to produce minimal artifacts [S1, unofficial]. Unlike grid-based methods (e.g., Instant NGP, TetraNeRF) which are limited by the resolution of the underlying structure, RayGauss uses irregularly distributed points/primitives that efficiently adapt to scene geometry [S1, unofficial].

## How it works
**Inputs:** A set of $n$ anisotropic Gaussian primitives, each defined by a mean position $\mathbf{\mu}$, a covariance matrix $\mathbf{\Sigma}$ (or rotation and scale parameters), and view-dependent color coefficients [S1, unofficial]. A set of camera viewpoints with corresponding images for optimization [S1, unofficial]. Ray origins and directions for rendering [G].

**Outputs:** Rendered images (radiance) for given camera viewpoints [G]. Optimized primitive parameters (position, covariance, color coefficients) after training [S1, unofficial].

**Data Structures:**
1.  **Primitive:** An anisotropic Gaussian function [S1, unofficial].
    *   $\mathbf{\mu} \in \mathbb{R}^3$: Mean position [G].
    *   $\mathbf{\Sigma} \in \mathbb{R}^{3 \times 3}$: Covariance matrix, ensuring elliptical shape [S1, unofficial].
    *   $\alpha \in \mathbb{R}$: Scalar opacity/density amplitude [S1, unofficial].
    *   $\mathbf{c}_{SH} \in \mathbb{R}^{k}$: Spherical Harmonics coefficients for view-dependent color [S1, unofficial].
    *   $\mathbf{c}_{SG} \in \mathbb{R}^{m}$: Spherical Gaussian coefficients for view-dependent color [S2].
2.  **Bounding Volume Hierarchy (BVH):** Acceleration structure storing Axis-Aligned Bounding Boxes (AABBs) for each primitive [S1, unofficial].
    *   AABB: Defined by min/max coordinates $[\mathbf{b}_{min}, \mathbf{b}_{max}]$ [G].
    *   Construction: Uses a dedicated API (e.g., OptiX) [S1, unofficial].

**Formulas:**
The global density $\sigma(\mathbf{x})$ and radiance $L(\mathbf{x}, \mathbf{v})$ fields are derived from the radiative transfer equation for a medium containing $n$ independent entities [S1, unofficial].

The individual density of a primitive $i$ is:
$$ \sigma_i(\mathbf{x}) = \alpha_i \cdot \mathcal{N}(\mathbf{x}; \mathbf{\mu}_i, \mathbf{\Sigma}_i) $$
where $\mathcal{N}$ is the anisotropic Gaussian function:
$$ \mathcal{N}(\mathbf{x}; \mathbf{\mu}, \mathbf{\Sigma}) = \exp\left(-\frac{1}{2}(\mathbf{x} - \mathbf{\mu})^T \mathbf{\Sigma}^{-1} (\mathbf{x} - \mathbf{\mu})\right) $$

The radiance emitted by primitive $i$ in direction $\mathbf{v}$ is parameterized by a combination of spherical harmonics (SH) and spherical Gaussians (SG) [S1, unofficial][S2]:
$$ L_i(\mathbf{x}, \mathbf{v}) = \text{SH}(\mathbf{v}, \mathbf{c}_{SH,i}) + \text{SG}(\mathbf{v}, \mathbf{c}_{SG,i}) $$

The global density and radiance are the superposition of individual primitives:
$$ \sigma(\mathbf{x}) = \sum_{i=1}^{n} \sigma_i(\mathbf{x}) $$
$$ L(\mathbf{x}, \mathbf{v}) = \sum_{i=1}^{n} L_i(\mathbf{x}, \mathbf{v}) $$

**Rendering Steps:**
1.  **Bounding Primitives:** Since anisotropic Gaussian functions have unbounded support, restrict evaluation to the region where density exceeds a threshold $\tau$ [S1, unofficial]. Compute the AABB for each primitive based on this threshold [S1, unofficial].
2.  **BVH Construction:** Calculate AABBs and build the BVH using an API like OptiX [S1, unofficial].
3.  **Ray Traversal:** For each pixel, cast a ray [G]. Traverse the BVH to find intersected primitives [S1, unofficial].
4.  **Slab-by-Slab Integration:** Evaluate the discretized rendering equation over successive segments (slabs) containing multiple samples [S2]. Compute intersections of multiple samples with primitives directly to reduce intersection costs [S1, unofficial].
5.  **Volume Rendering:** Integrate density and radiance along the ray using standard volume rendering accumulation (alpha blending) [G].

**Optimization:**
Optimize primitive parameters (position, covariance, SH/SG coefficients) using gradient descent on the difference between rendered images and ground truth images from known viewpoints, similar to NeRF [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gaussian_density(x, mu, Sigma_inv):
    diff = x - mu
    exponent = -0.5 * np.dot(diff, np.dot(Sigma_inv, diff))
    return np.exp(exponent)

def evaluate_spherical_harmonics(v, coeffs):
    """Standard degree-3 SH evaluation (9 coefficients) [G]."""
    x, y, z = v
    c0, c1, c2, c3, c4, c5, c6, c7, c8 = coeffs
    return (c0 +
            c1 * y + c2 * z + c3 * x +
            c4 * y * z + c5 * x * z + c6 * x * y +
            c7 * (3 * z**2 - 1) + c8 * (x**2 - y**2))

def evaluate_spherical_gaussians(v, coeffs):
    """Simple SG evaluation: sum of Gaussians centered on sphere directions [G]."""
    radiance = np.zeros(3)
    # Each SG uses 4 coefficients: 3 for peak direction, 1 for width [G]
    for i in range(0, len(coeffs), 4):
        center = np.array(coeffs[i:i+3])
        width = coeffs[i+3]
        radiance += np.exp(-width * np.dot(v - center, v - center))
    return radiance

def intersect_aabb(origin, direction, aabb):
    """Slab method AABB intersection. Returns (t_min, t_max) or None."""
    t_min = -np.inf
    t_max = np.inf
    for i in range(3):
        if abs(direction[i]) < 1e-8:
            if origin[i] < aabb[0][i] or origin[i] > aabb[1][i]:
                return None
        else:
            t1 = (aabb[0][i] - origin[i]) / direction[i]
            t2 = (aabb[1][i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < t_min or t_max < 0:
        return None
    return (t_min, t_max)

def traverse_bvh(origin, direction, bvh_nodes):
    """Simple BVH traversal returning list of (t_min, t_max, primitive)."""
    hits = []
    stack = list(bvh_nodes)
    while stack:
        node = stack.pop()
        if node['aabb']:
            t = intersect_aabb(origin, direction, node['aabb'])
            if t is None:
                continue
            if 'children' in node:
                stack.extend(node['children'])
            elif 'primitive' in node:
                hits.append((t[0], t[1], node['primitive']))
    return hits

def render_ray(ray_origin, ray_direction, primitives, bvh_nodes, threshold=1e-4, step_size=0.01):
    relevant_primitives = traverse_bvh(ray_origin, ray_direction, bvh_nodes)
    relevant_primitives.sort(key=lambda x: x[0])
    
    total_transmittance = 1.0
    accumulated_color = np.zeros(3)
    current_t = 0.0
    
    for t_min, t_max, prim in relevant_primitives:
        t_start = max(current_t, t_min)
        t_end = t_max
        num_samples = max(1, int((t_end - t_start) / step_size))
        
        for i in range(num_samples):
            t = t_start + (i + 0.5) * step_size
            if t > t_end:
                break
                
            x = ray_origin + t * ray_direction
            density = prim['alpha'] * gaussian_density(x, prim['mu'], prim['Sigma_inv'])
            v = -ray_direction
            radiance = evaluate_spherical_harmonics(v, prim['sh_coeffs']) + evaluate_spherical_gaussians(v, prim['sg_coeffs'])
            
            alpha = 1.0 - np.exp(-density * step_size)
            accumulated_color += total_transmittance * alpha * radiance
            total_transmittance *= (1.0 - alpha)
            
            if total_transmittance < threshold:
                return accumulated_color
                
        current_t = t_end
        
    return accumulated_color

def render_image(camera, primitives, bvh_nodes, width=800, height=600):
    image = np.zeros((height, width, 3))
    for y in range(height):
        for x in range(width):
            # Simplified pinhole camera ray generation [G]
            ray_dir = np.array([(x - width/2) / width, (height/2 - y) / height, 1.0])
            ray_dir /= np.linalg.norm(ray_dir)
            image[y, x] = render_ray(camera['origin'], ray_dir, primitives, bvh_nodes)
    return image

def optimize_primitives(primitives, images, cameras, bvh_nodes, lr=0.01, epochs=1000):
    for epoch in range(epochs):
        for image, camera in zip(images, cameras):
            rendered = render_image(camera, primitives, bvh_nodes)
            loss = np.mean((rendered - image) ** 2)
            # Gradients computed via automatic differentiation in practice [G]
            # Parameter updates follow standard gradient descent [G]
    return primitives
```

**Parameters:**
*   **Threshold ($\tau$):** Density threshold for bounding primitives. Not given in the sources.
*   **Step Size:** Distance between samples along the ray. Not given in the sources.
*   **Spherical Harmonics Degree:** Determines the number of SH coefficients. Not given in the sources.
*   **Spherical Gaussian Order:** Determines the number of SG coefficients. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Unbounded Support:** Anisotropic Gaussians have infinite support, requiring truncation via a density threshold to compute AABBs for BVH construction [S1, unofficial].
*   **Precision:** High precision required for density and radiance calculations to avoid artifacts [G].
*   **Degenerate Input:** If primitives are too small or too large, rendering quality may suffer [G].

## Subtopics

### [Progressive View-Dependent Color Baking](2834-progressive-view-dependent-color-baking.md)
A technique to bake view-dependent color into textures over time. Choose when real-time performance is critical and offline baking is acceptable.

### [Spherical Beta View-Dependent Color](3823-spherical-beta-view-dependent-color.md)
Uses spherical beta functions for view-dependent color. Choose when smooth, physically plausible view-dependent effects are needed.

### [Spherical Harmonics Per Point](7172-spherical-harmonics-per-point.md)
Assigns SH coefficients to each point. Choose when simple view-dependent effects are sufficient.

### [Spherical Beta Function](12574-spherical-beta-function.md)
A mathematical function for view-dependent color. Choose as a building block for other methods.

## Operating characteristics
*   **Time Complexity:** Slower than 3D Gaussian Splatting due to volume ray marching [S2]. Training is 6× slower than 3DGS [S2]. Frame rates are approximately 25× lower than 3DGS [S2].
*   **Memory Complexity:** Depends on the number of primitives [G].
*   **Measured Performance:** Yields higher PSNR than 3DGS [S2].
*   **Strengths:** High quality, minimal artifacts compared to splatting, adapts to scene geometry [S1, unofficial][S2].
*   **Limitations:** Slow performance, high training time [S2].
*   **When to use:** When high quality is more important than speed, and artifacts from splatting are unacceptable [S1, unofficial][S2].
*   **When not to use:** When real-time performance is critical [S2].

## Background
RayGauss was introduced by Blanc et al. in 2025 [S2]. It is inspired by point cloud inspired representations and aims to develop a differentiable volume ray casting algorithm capable of rendering primitives represented by elliptical basis functions [S1, unofficial]. The work validates modeling choices through empirical tests, demonstrating that anisotropic Gaussians combined with spherical harmonics and spherical Gaussians achieve accurate rendering [S1, unofficial].

## Sources
[S1] RayGauss: Volumetric Gaussian-Based Ray Casting for Photorealistic Novel View Synthesis, https://www.youtube.com/watch?v=F8tg0CTBiCo, fetched 2026-10-27 (unofficial)
[S2] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
