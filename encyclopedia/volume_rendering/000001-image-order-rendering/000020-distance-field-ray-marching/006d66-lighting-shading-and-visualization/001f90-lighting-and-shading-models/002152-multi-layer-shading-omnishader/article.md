# Multi-Layer Shading / OmniShader

Also called: OmniShader

## Overview
Multi-Layer Shading (OmniShader) computes eight distinct visualization layers simultaneously in a single forward pass, returning them as a tuple of tensors [S1, unofficial]. It decouples geometric, photometric, and artistic attributes into parallel, independent shaders rather than combining them into a single reflectance equation [S1, unofficial]. This allows real-time switching or compositing of different visual representations without re-evaluating the underlying Signed Distance Function (SDF) or ray-marching logic [S1, unofficial].

## How it works
The method operates on the output of a ray-marching step, specifically the intersection point $\mathbf{p}$, the surface normal $\mathbf{n}$, and associated geometric data [G]. It computes eight layers in parallel.

**Inputs:**
*   $\mathbf{p}$: Surface intersection coordinates.
*   $\mathbf{n}$: Surface normal vector.
*   $\mathbf{v}$: Ray direction (from camera to $\mathbf{p}$, or vice versa depending on convention; code uses `ray_directions`) [G].
*   $\mathbf{Q}$: Camera orientation quaternion.
*   $D(\mathbf{x})$: Signed Distance Function values.
*   $\epsilon$: Small constant for finite difference estimation.
*   `decay_factor`: Float, default $0.01$ [S1, unofficial].

**Outputs:**
A tuple of 8 tensors: `(lambertian_layer, distance_layer, proximity_layer, vignette_layer, normal_layer, laplacian_layer, tangent_layer, spin_layer)` [S1, unofficial].

**Data Structures:**
*   `cyclic_cmap`: A colormap tensor, rolled by 65 indices with offset -2 [S1, unofficial].
*   `degree`: Integer parameter used in tangent/spin shading [S1, unofficial].

**Step 1: Geometric Pre-computation**
Compute the surface normal $\mathbf{n}$ at $\mathbf{p}$ using the gradient of the SDF $f$ [G]. Using a regular tetrahedron centered at $0$ with vertices $v_i$ ($i=0..3$):
$$ \mathbf{n} = \frac{\nabla f(\mathbf{p})}{\|\nabla f(\mathbf{p})\|} $$
where $\nabla f(\mathbf{p})$ is solved via the linear system derived from:
$$ (\nabla f)(\mathbf{p}) \cdot (\epsilon v_i - \epsilon v_0) \approx f(\mathbf{p} + \epsilon v_i) - f(\mathbf{p} + \epsilon v_0) $$
[S1, unofficial]. Compute the Laplacian $\Delta f(\mathbf{p})$ using the same finite difference samples:
$$ \Delta f(\mathbf{p}) \approx \frac{6}{\epsilon^2} \left( f(\mathbf{p}) - \frac{1}{4}\sum_{i=0}^3 f(\mathbf{p} + \epsilon v_i) \right) $$
[S1, unofficial].

**Step 2: Parallel Layer Computation**
The eight layers are computed as follows:

1.  **Lambertian Layer:** Diffuse shading using $\mathbf{n}$ and $\mathbf{v}$ [S1, unofficial].
2.  **Distance Layer:** Depth-based shading using pixel coordinates, surface coordinates, and `decay_factor` [S1, unofficial].
3.  **Proximity Layer:** Uses `surface_distances`. The exact mapping function is not specified in the sources.
4.  **Vignette Layer:** Edge darkening based on ray direction and pixel frame [S1, unofficial].
5.  **Normal Layer:** Visualizes $\mathbf{n}$ by mapping $(x,y,z)$ to $(|x|, |y|, |z|)$ [S1, unofficial].
6.  **Laplacian Layer:** Visualizes $\Delta f$, normalized to $[0, 1]$ and gamma corrected [S1, unofficial].
7.  **Tangent Layer:** Uses conjugate camera orientation, $\mathbf{v}$, $\mathbf{n}$, `cyclic_cmap`, and `degree` [S1, unofficial].
8.  **Spin Layer:** Uses conjugate camera orientation, $\mathbf{n}$, `cyclic_cmap`, and `degree` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def multi_layer_shading(p, n, ray_directions, surface_coords, px_coords, 
                        surface_distances, surface_laplacian, pixel_frames,
                        camera_orientation, decay_factor=0.01, degree=0, cyclic_cmap=None):
    """
    Computes 8 visualization layers in a single pass.
    """
    # Pre-compute conjugate orientation for tangent/spin shaders
    camera_orientation_conj = camera_orientation.conjugate()
    camera_orientation_conj = camera_orientation_conj[..., None, None, :]
    
    # Roll colormap as per implementation detail
    if cyclic_cmap is not None:
        cyclic_cmap = cyclic_cmap.roll(65, -2)
    
    # 1. Lambertian (Diffuse)
    lambertian_layer = _lambertian_shader(ray_directions, n)
    
    # 2. Distance
    distance_layer = _distance_shader(px_coords, surface_coords, decay_factor)
    
    # 3. Proximity
    proximity_layer = _proximity_shader(surface_distances)
    
    # 4. Vignette
    vignette_layer = _vignette_shader(ray_directions, pixel_frames)
    
    # 5. Normal
    normal_layer = _normal_shader(n)
    
    # 6. Laplacian
    laplacian_layer = _laplacian_shader(surface_laplacian)
    
    # 7. Tangent
    tangent_layer = _tangent_shader(camera_orientation_conj, ray_directions, n, cyclic_cmap, degree)
    
    # 8. Spin
    spin_layer = _spin_shader(camera_orientation_conj, n, cyclic_cmap, degree)
    
    return (lambertian_layer, distance_layer, proximity_layer, vignette_layer, 
            normal_layer, laplacian_layer, tangent_layer, spin_layer)

def _lambertian_shader(ray_directions, surface_normals):
    # Standard diffuse: max(dot(n, -v), 0)
    dot_val = sum(a * b for a, b in zip(surface_normals, [-v for v in ray_directions]))
    return max(0.0, dot_val)

def _distance_shader(px_coords, surface_coords, decay_factor):
    # Exponential depth decay
    dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(px_coords, surface_coords)))
    return math.exp(-decay_factor * dist)

def _proximity_shader(surface_distances):
    # Inverse proximity falloff
    return 1.0 / (1.0 + surface_distances)

def _vignette_shader(ray_directions, pixel_frames):
    # Edge darkening based on ray direction magnitude and frame bounds
    ray_mag = math.sqrt(sum(v ** 2 for v in ray_directions))
    max_frame = max(pixel_frames)
    frame_norm = [f / max_frame for f in pixel_frames]
    max_frame_norm = max(frame_norm)
    return max(0.0, min(1.0, 1.0 - max_frame_norm * ray_mag))

def _normal_shader(surface_normals):
    # Map normal (x,y,z) to RGB using absolute values
    return [abs(x) for x in surface_normals]

def _laplacian_shader(surface_laplacian):
    # Normalize to [0, 1] and apply gamma correction
    min_val = min(surface_laplacian)
    max_val = max(surface_laplacian)
    normalized = [(v - min_val) / (max_val - min_val + 1e-8) for v in surface_laplacian]
    return [v ** (1.0 / 2.2) for v in normalized]

def _tangent_shader(camera_orientation_conj, ray_directions, surface_normals, cyclic_cmap, degree):
    # Rotate ray direction by conjugate camera orientation
    rotated_ray = _rotate_quaternion(camera_orientation_conj, ray_directions)
    # Sample colormap based on rotated direction and degree
    angle = math.atan2(rotated_ray[1], rotated_ray[0])
    idx = int(((angle / (2 * math.pi) + 1) * (len(cyclic_cmap) - 1)) % len(cyclic_cmap))
    return cyclic_cmap[idx]

def _spin_shader(camera_orientation_conj, surface_normals, cyclic_cmap, degree):
    # Similar to tangent but uses surface normals directly
    rotated_normal = _rotate_quaternion(camera_orientation_conj, surface_normals)
    angle = math.atan2(rotated_normal[1], rotated_normal[0])
    idx = int(((angle / (2 * math.pi) + 1) * (len(cyclic_cmap) - 1)) % len(cyclic_cmap))
    return cyclic_cmap[idx]

def _rotate_quaternion(q, v):
    # Standard quaternion rotation: v' = v + 2*q_w*(q_vec x v) + 2*(q_vec x (q_vec x v))
    q_w, q_vec = q[0], q[1:]
    cross_qv = [q_vec[1]*v[2] - q_vec[2]*v[1],
                q_vec[2]*v[0] - q_vec[0]*v[2],
                q_vec[0]*v[1] - q_vec[1]*v[0]]
    t = [2 * c for c in cross_qv]
    cross_qt = [q_vec[1]*t[2] - q_vec[2]*t[1],
                q_vec[2]*t[0] - q_vec[0]*t[2],
                q_vec[0]*t[1] - q_vec[1]*t[0]]
    u = [2 * c for c in cross_qt]
    return [v[i] + q_w * t[i] + u[i] for i in range(3)]
```

## Subtopics

### Two-Stage Shading Detection
A variant implementation context where the shading logic is integrated into a larger training/inference pipeline [S2, unofficial]. It involves checking if the architecture is a "two-stage renderer" by verifying if `opt.arch.shading.model` is in `["MLP_Fea_TwoStage2_2", "MLP_Fea_TwoStage1_3"]` [S2, unofficial]. Optimization flags are set accordingly [S2, unofficial].

### Layer Definition
In the context of holographic near-eye displays, "layers" refer to depth-clustered surface sources of light [S3]. A layer $i$ is defined as a surface source emitting a complex wave $U_i$ sampled on a regular grid $(N_x \times N_y)$ [S3]. The wave is defined as:
$$ U_i(x,y;c) = \begin{cases} I(x,y;c) \exp(j\phi(x,y)) & \text{if } D(x,y) \in [d_i; d_{i+1}[ \\ 0 & \text{otherwise} \end{cases} $$
where $c$ is the color channel, $\phi(x,y) \in [0; 2\pi[$ is an initial phase (uniform random for diffuse scenes), and $[d_i; d_{i+1}[$ are depth intervals computed via k-means clustering of depth map histograms [S3].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of surface pixels, as all 8 layers are computed in a single forward pass over the same ray-marched points [S1, unofficial].
*   **Memory Complexity:** Requires storing 8 output tensors plus intermediate geometric data (normals, Laplacians) [S1, unofficial].
*   **Strengths:** High efficiency for debugging, artistic control, and multi-modal visualization [S1, unofficial].
*   **Limitations:** The "Laplacian" and "Normal" layers require additional SDF evaluations (finite differences) which are computationally expensive compared to a simple color lookup [S1, unofficial]. The holographic layer definition requires depth clustering (k-means), which adds preprocessing overhead [S3].
*   **When to use:** Real-time debugging, educational visualization, or applications requiring simultaneous access to geometric and photometric data [G].
*   **When not to use:** When memory bandwidth is the bottleneck and only one visualization is needed, or when the holographic wave propagation model is required instead of simple rasterization [G].

## Background
The 8-layer visualization system is implemented in the `kyle-rosa/ray_marching` repository [S1, unofficial]. The geometric techniques (tetrahedral gradient estimation, Laplacian via finite differences) are standard in SDF rendering literature [S1, unofficial]. The holographic "layer" definition comes from a 2023 conference paper on embedded holographic near-eye displays, which uses depth clustering to reduce the number of layers for real-time rendering [S3]. The two-stage shading detection logic originates from the `Nemo1999/Joint-TensoRF` repository [S2, unofficial].

## Sources
[S1] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S2] Nemo1999/Joint-TensoRF, https://github.com/Nemo1999/Joint-TensoRF, fetched 2026-10-27 (unofficial)
[S3] Holographic Near-eye Display with Real-time Embedded Rendering, https://doi.org/10.1145/3610548.3618179, fetched 2026-10-28
