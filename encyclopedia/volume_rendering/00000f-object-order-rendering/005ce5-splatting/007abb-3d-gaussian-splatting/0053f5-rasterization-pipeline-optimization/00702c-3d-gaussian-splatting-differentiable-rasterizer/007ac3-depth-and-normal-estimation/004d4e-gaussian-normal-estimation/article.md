# Gaussian Normal Estimation

Also called: Alpha-composited Gaussian normals, Per-pixel Normal Map Estimation from Depth, Per-pixel normal estimation from Gaussians

## Overview
Gaussian Normal Estimation derives per-pixel surface normals directly from the geometric properties of 3D Gaussians during rasterization, providing a differentiable normal map for supervision without requiring additional learnable parameters [S1]. Unlike post-hoc depth gradient methods, it computes normals by alpha-compositing the shortest-axis orientation of each Gaussian, ensuring that updates to the Gaussian's rotation and scale directly influence the normal estimate [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A list of 3D Gaussians defined by position, covariance (derived from quaternion rotation $\mathbf{R}$ and scaling coefficients $\boldsymbol{s}$), opacity $\alpha$, and depth $d$ [S1][S2, unofficial]. A camera view matrix (rotation $\mathbf{R}_{cam}$) to transform world coordinates to camera space [G].
*   **Outputs:** A per-pixel normal map $\hat{\boldsymbol{N}}$ and a per-pixel depth map $\hat{D}$ [S1][S2, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** $\boldsymbol{s}_i = (s_1, s_2, s_3)$ scaling coefficients, $\mathbf{R}_i \in \mathbb{R}^{3 \times 3}$ rotation matrix, $\alpha_i \in [0, 1]$ opacity, $d_i \in \mathbb{R}$ depth [S1][S2, unofficial].
*   **Pixel Accumulators:** $\hat{\boldsymbol{N}}_{pix} \in \mathbb{R}^3$ accumulated normal, $\hat{D}_{pix} \in \mathbb{R}$ accumulated depth numerator, $\alpha_{pix} \in \mathbb{R}$ accumulated opacity denominator, $T \in \mathbb{R}$ transmittance initialized to 1.0 [G].

**Step-by-Step Method:**

1.  **Normal Extraction:** For each Gaussian $i$, determine the geometric normal $\hat{\boldsymbol{n}}_i$ by identifying the axis of minimum scale [S1]. The normal corresponds to the column of the rotation matrix $\mathbf{R}_i$ associated with the minimum scaling coefficient [S1]:
    $$
    \hat{\boldsymbol{n}}_i = \mathbf{R}_i \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))
    $$
    where $\text{OneHot}(k)$ returns a unit vector with 1 at index $k$ and 0 elsewhere [S1]. The rotation matrix $\mathbf{R}_i$ is computed from the quaternion $q_i=(w,x,y,z)^\top$ as [S1]:
    $$
    \mathbf{R}_i = \begin{bmatrix} 1 - 2(y^2+z^2) & 2(xy-wz) & 2(xz+wy) \\ 2(xy+wz) & 1 - 2(x^2+z^2) & 2(yz-wx) \\ 2(xz-wy) & 2(yz+wx) & 1 - 2(x^2+y^2) \end{bmatrix}
    $$

2.  **Orientation Correction:** Transform $\hat{\boldsymbol{n}}_i$ into camera space using the camera rotation matrix $\mathbf{R}_{cam}$:
    $$
    \boldsymbol{n}_i^{cam} = \mathbf{R}_{cam} \hat{\boldsymbol{n}}_i
    $$
    Check the orientation relative to the camera viewing direction $\boldsymbol{v} = (0, 0, 1)^\top$ in camera space [S1]. If $\boldsymbol{v} \cdot \boldsymbol{n}_i^{cam} < 0$, flip the normal to ensure it faces the camera [S1]:
    $$
    \text{if } \boldsymbol{v} \cdot \boldsymbol{n}_i^{cam} < 0: \quad \boldsymbol{n}_i^{cam} \leftarrow -\boldsymbol{n}_i^{cam}
    $$

3.  **Alpha Compositing:** For each pixel, iterate through the sorted list of contributing Gaussians $N$ (front-to-back) [S2, unofficial]. Accumulate the normal and depth using alpha compositing [S1][S2, unofficial]. Let $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ be the transmittance from previous Gaussians [S2, unofficial]. The per-pixel normal estimate is:
    $$
    \hat{\boldsymbol{N}} = \sum_{i \in N} \boldsymbol{n}_i^{cam} \alpha_i T_i
    $$
    The depth is accumulated similarly:
    $$
    \hat{D}_{num} = \sum_{i \in N} d_i \alpha_i T_i
    $$
    The accumulated opacity is:
    $$
    \alpha_{pix} = \sum_{i \in N} \alpha_i T_i
    $$
    Update transmittance for the next Gaussian: $T_{i+1} = T_i (1 - \alpha_i)$ [S2, unofficial].

4.  **Normalization:** Normalize the accumulated normal vector to unit length [G]. If the accumulated normal magnitude is below a threshold $\epsilon$, set the normal to the default view direction [G]:
    $$
    \hat{\boldsymbol{N}}_{final} = \begin{cases} \frac{\hat{\boldsymbol{N}}}{\|\hat{\boldsymbol{N}}\| + \epsilon} & \text{if } \|\hat{\boldsymbol{N}}\| > \epsilon \\ (0, 0, 1)^\top & \text{otherwise} \end{cases}
    $$
    Normalize the depth by the accumulated opacity to handle transparency [G]:
    $$
    \hat{D}_{final} = \begin{cases} \frac{\hat{D}_{num}}{\alpha_{pix}} & \text{if } \alpha_{pix} > \epsilon \\ 0 & \text{otherwise} \end{cases}
    $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gaussian_normal_estimation(gaussians, camera_rot, image_h, image_w):
    """
    Computes per-pixel normals and depth via alpha-compositing of Gaussian geometry.
    
    Args:
        gaussians: List of dicts/objects with keys:
            'scale': (3,) array of scaling coefficients (s1, s2, s3)
            'quat': (4,) array of quaternion (w, x, y, z)
            'alpha': float opacity
            'depth': float depth along camera z-axis
        camera_rot: (3, 3) numpy array, rotation matrix from world to camera space
        image_h: int height of the image
        image_w: int width of the image
        
    Returns:
        normals: (H, W, 3) numpy array of unit normal vectors
        depths: (H, W) numpy array of normalized depth values
    """
    normals = np.zeros((image_h, image_w, 3))
    depths = np.zeros((image_h, image_w))
    
    # Epsilon for numerical stability
    eps = 1e-6
    
    # Precompute rotation matrices and camera-space normals for all Gaussians
    n_gaussians = len(gaussians)
    normals_cam = np.zeros((n_gaussians, 3))
    
    for i, g in enumerate(gaussians):
        w, x, y, z = g['quat']
        # Construct rotation matrix from quaternion [S1]
        R = np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
        ])
        
        # Find index of minimum scale and extract normal column [S1]
        s = g['scale']
        min_idx = int(np.argmin(s))
        n_world = R[:, min_idx]
        
        # Transform to camera space [S1]
        n_cam = camera_rot @ n_world
        
        # Orientation correction: flip if pointing away from camera [S1]
        if np.dot(n_cam, np.array([0.0, 0.0, 1.0])) < 0:
            n_cam = -n_cam
            
        normals_cam[i] = n_cam

    # Rasterization loop
    for y in range(image_h):
        for x in range(image_w):
            # Not given in the sources; provided by the parent rasterizer.
            contributing_indices = [] 
            
            if not contributing_indices:
                continue

            T = 1.0
            acc_normal = np.zeros(3)
            acc_depth_num = 0.0
            acc_alpha = 0.0

            for idx in contributing_indices:
                g = gaussians[idx]
                n_cam = normals_cam[idx]
                alpha = g['alpha']
                depth = g['depth']
                
                # Weight for this Gaussian [S1][S2, unofficial]
                weight = alpha * T
                
                # Accumulate normal and depth
                acc_normal += n_cam * weight
                acc_depth_num += depth * weight
                acc_alpha += weight
                
                # Update transmittance [S2, unofficial]
                T *= (1.0 - alpha)

            # Normalize normal [G]
            norm_val = np.linalg.norm(acc_normal)
            if norm_val > eps:
                normals[y, x] = acc_normal / (norm_val + eps)
            else:
                normals[y, x] = np.array([0.0, 0.0, 1.0])

            # Normalize depth by accumulated opacity [G]
            if acc_alpha > eps:
                depths[y, x] = acc_depth_num / acc_alpha
            else:
                depths[y, x] = 0.0

    return normals, depths
```

## Subtopics

### Differentiable Gaussian Rasterization with Plane/Depth Output
Extends the rasterizer to output plane parameters or depth alongside color, enabling direct depth supervision [S1]. [Link](19257-differentiable-gaussian-rasterization-with-plane-depth-outpu.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Provides differentiable normals that are consistent with the rendered geometry. No extra learnable parameters are required, as normals are derived directly from the Gaussian covariance [S1].
*   **Limitations:** Normals can be noisy in regions with low opacity or high depth ambiguity [S2, unofficial].
*   **When to use:** When depth and normal supervision are needed for 3D Gaussian Splatting optimization, particularly for geometry-aware tasks like meshing or mirror reflection handling [S1][S2, unofficial].
*   **When not to use:** Not given in the sources [G].

## Background
The method originates from the observation that during 3D Gaussian Splatting optimization, Gaussians tend to become flat and disc-like, aligning with the underlying surface geometry [S1]. The shortest axis of the Gaussian's covariance matrix serves as a natural estimate for the surface normal [S1]. This approach was formalized in works such as *DN-Splatter* [S1] for depth and normal regularization, and *Gaussian Splatting in Mirrors* [S2, unofficial] for reflection-aware rendering. It allows for the use of monocular depth and normal priors as supervision signals during training [S1].

## Sources
[S1] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
[S2] Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization, https://doi.org/10.48550/arxiv.2410.01614, fetched 2026-10-26 (unofficial)
