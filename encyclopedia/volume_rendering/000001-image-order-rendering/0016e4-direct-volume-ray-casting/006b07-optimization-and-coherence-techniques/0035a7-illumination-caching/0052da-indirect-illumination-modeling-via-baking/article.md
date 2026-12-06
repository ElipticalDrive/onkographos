# Indirect Illumination Modeling via Baking

Also called: Baking-based Occlusion for Indirect Lighting, Irradiance Volume Baking, SH Occlusion Caching

## Overview
This method models indirect illumination in 3D Gaussian Splatting (3DGS) by precomputing occlusion information and storing it in Spherical Harmonics (SH) coefficients within 3D volumes [S1]. It solves the difficulty of calculating occlusion in 3DGS, which uses differentiable forward mapping splatting rather than ray marching [S1]. It sets itself apart from sibling methods like the Light Cache Rendering Pipeline by explicitly baking geometric occlusion into SH coefficients to approximate indirect lighting, inspired by real-time rendering techniques such as Irradiance Volumes and Light Probes [S1].

## How it works
**Inputs:**
*   Optimized 3D Gaussians $\mathcal{G}$ (mean $\mu$, covariance $\Sigma$, opacity, color) [S1].
*   A 3D space where occlusion volumes are regularly placed [S1].
*   A distance threshold $\tau$ for binary occlusion determination [S1].

**Outputs:**
*   Occlusion Volumes $\mathcal{V}_{occl}$, where each volume $v_i^{occl}$ contains SH coefficients $f_i^o$ representing the occlusion function $O(\theta, \phi)$ [S1].
*   Illumination Volumes $\mathcal{V}_{illu}$ containing SH coefficients for environment illumination [S1].

**Data Structures:**
*   **Occlusion Volume $v_i^{occl}$**: A cell in a 3D grid of volumes [S1].
    *   Field `coeffs`: Array of SH coefficients $f_i^o$ representing the occlusion function $O(\theta, \phi)$ [S1].

**Steps:**
1.  **Placement**: Regularly place occlusion volumes $\mathcal{V}_{occl}$ in the 3D space [S1].
2.  **Depth Rendering**: For each volume $v_i^{occl}$, perform six forward mapping splatting passes to render a depth cubemap $\{\hat{D}_p^i\}_{p=1}^6$, where $p$ indexes the six faces of the cubemap [S1].
3.  **Binary Conversion**: Convert the depth cubemap $\{\hat{D}_p^i\}$ into a binary occlusion cubemap $\{\hat{O}_p^i\}$ using the distance threshold $\tau$ [S1]. Let $d$ be the depth value at a pixel in the cubemap. $\hat{O}_p^i(x,y) = 1$ if $d < \tau$, else $0$ [S1].
4.  **SH Convolution**: Numerically calculate the convolution of the binary occlusion cubemap with SH basis functions $Y_{lm}$ to obtain the SH coefficients $f_i^o$ for the volume [S1]. The occlusion function $O(\omega)$ is approximated as:
    $$ O(\omega) \approx \sum_{l=0}^{L} \sum_{m=-l}^{l} f_i^o(l,m) Y_{lm}(\omega) $$
    The coefficients $f_i^o(l,m)$ are derived from the integral of the occlusion cubemap against the basis functions [S1].
5.  **Illumination Caching**: Similarly, cache environment illumination into illumination volumes $\mathcal{V}_{illu}$ using SH coefficients derived from captured environment cubemaps $\{\hat{I}_p^i\}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def bake_occlusion_volumes(gaussians, grid_points, threshold):
    """
    Precompute occlusion SH coefficients for a set of volume centers.
    """
    occlusion_volumes = []
    # Standard cubemap face directions (right, left, up, down, front, back)
    face_directions = [[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]]
    
    for point in grid_points:
        v_occl = {}
        depth_cubemap = []
        
        for face_idx in range(6):
            cam_forward = face_directions[face_idx]
            cam_up = [0, 1, 0] if abs(cam_forward[1]) < 0.9 else [1, 0, 0]
            # 3DGS forward mapping splatting projects 3D Gaussians onto the 2D plane [S1]
            depth_map = forward_splat_depth(gaussians, point, cam_forward, cam_up)
            depth_cubemap.append(depth_map)
        
        occlusion_cubemap = []
        for depth_map in depth_cubemap:
            # Binary thresholding based on distance threshold
            binary_map = [[1.0 if d < threshold else 0.0 for d in row] for row in depth_map]
            occlusion_cubemap.append(binary_map)
        
        sh_coeffs = compute_sh_coefficients(occlusion_cubemap)
        v_occl['coeffs'] = sh_coeffs
        occlusion_volumes.append(v_occl)
    return occlusion_volumes

def forward_splat_depth(gaussians, cam_pos, cam_fwd, cam_up):
    # Standard 3DGS forward mapping volume rendering projects 3D Gaussians onto the 2D plane [S1].
    # The exact differentiable splatting formula is standard [G] and not detailed in [S1].
    # Returns a 2D depth map.
    pass # Step not given in sources [G]

def compute_sh_coefficients(cubemap_faces):
    L = 2 # Typical order for irradiance caching [G]
    num_coeffs = (L + 1) ** 2
    coeffs = [0.0] * num_coeffs
    
    for face in cubemap_faces:
        h, w = len(face), len(face[0])
        for y in range(h):
            for x in range(w):
                omega = cubemap_pixel_to_direction(face, x, y)
                val = face[y][x]
                for l in range(L + 1):
                    for m in range(-l, l + 1):
                        idx = l * l + l + m
                        y_lm = eval_sh(l, m, omega)
                        coeffs[idx] += val * y_lm
    # Riemann sum approximation of the integral over the sphere [G]
    solid_angle = 4.0 * math.pi / (6 * h * w)
    return [c * solid_angle for c in coeffs]

def cubemap_pixel_to_direction(face, x, y):
    # Reconstruct 3D direction from 2D pixel coordinates on a cubemap face
    h, w = len(face), len(face[0])
    u = (2.0 * x / w) - 1.0
    v = (2.0 * y / h) - 1.0
    local_dir = [u, v, 1.0]
    norm = (local_dir[0]**2 + local_dir[1]**2 + local_dir[2]**2)**0.5
    return [d / norm for d in local_dir]

def eval_sh(l, m, omega):
    # Real SH basis functions Y_lm(theta, phi)
    x, y, z = omega
    if l == 0:
        return 0.28209479177387814
    elif l == 1:
        if m == -1: return 0.4886025119029199 * y
        elif m == 0: return 0.4886025119029199 * z
        else: return 0.4886025119029199 * x
    elif l == 2:
        if m == -2: return 1.0925484305920792 * x * y
        elif m == -1: return 1.0925484305920792 * y * z
        elif m == 0: return 0.9461746957575600 * (3 * z**2 - 1) / 2.0
        elif m == 1: return 1.0925484305920792 * x * z
        else: return 0.5462742152960396 * (x**2 - y**2)
    return 0.0
```

**Parameters:**
*   **Distance Threshold $\tau$**: Manually set threshold to determine occlusion from depth [S1]. Value: Not given in the sources.
*   **Grid Spacing**: Controls the density of occlusion volumes. Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Precision**: The conversion from depth to binary occlusion is sensitive to the threshold $\tau$ [S1].

## Subtopics

### Light Cache Rendering Pipeline
A sibling method that uses a light cache rendering pipeline. It differs by focusing on the rendering pipeline structure rather than explicit SH baking of occlusion. Choose when a full pipeline integration is preferred over explicit volume caching. [Light Cache Rendering Pipeline](9159-light-cache-rendering-pipeline.md)

## Operating characteristics
*   **Time Complexity**: Precomputation requires six forward mapping splatting passes per occlusion volume [S1]. Exact time complexity is Not given in the sources.
*   **Memory Complexity**: Memory scales with the number of occlusion volumes and SH coefficients per volume [S1]. Exact complexity is Not given in the sources.
*   **Measured Performance**: Not given in the sources.
*   **Strengths**: Efficient online calculation of indirect illumination by leveraging precomputed SH coefficients [S1].
*   **Limitations**: Requires precomputation step; accuracy depends on grid density and threshold [S1].
*   **When to Use**: When indirect illumination is needed in 3DGS and real-time performance is critical, and precomputation is acceptable [S1].
*   **When Not to Use**: For dynamic scenes where geometry changes frequently, as precomputation would need to be repeated [S1].

## Background
The method is inspired by the "Indirect Lighting Cache" used in real-time rendering [S1]. It draws inspiration from precomputation techniques in the video game industry, such as Irradiance Volume in Blender, Lightmass Volume in Unreal, and Light Probes in Unity [S1]. It was introduced in the GS-IR (3D Gaussian Splatting for Inverse Rendering) framework [S1].

## Sources
[S1] GS-IR: 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52733.2024.02045, fetched 2026-10-26
