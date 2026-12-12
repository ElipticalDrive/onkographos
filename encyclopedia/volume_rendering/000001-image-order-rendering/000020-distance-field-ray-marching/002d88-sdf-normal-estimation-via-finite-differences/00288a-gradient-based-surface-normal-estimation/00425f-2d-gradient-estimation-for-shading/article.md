# 2D Gradient Estimation for Shading

Also called: Depth Image Gradient Shading, Normal Map Calculation, Post-processing Normal Estimation from Depth, finite difference normal estimation from depth points

## Overview
2D Gradient Estimation for Shading computes surface normal vectors from a rendered depth image or a batch of 3D point clouds arranged in a grid using central finite differences on adjacent grid points [S1, unofficial][S2, book]. It solves the problem of deriving shading information for volume-rendered scenes without recomputing the volume integration or ray marching, allowing for post-processing illumination [S2, book]. Unlike sibling methods that compute normals during the rendering pass, such as [SDF Bevel Generation](4312-sdf-bevel-generation.md) or [Surface Normal Computation from MDF](9299-surface-normal-computation-from-mdf.md), this method operates on the final 2D depth buffer as a lightweight, image-order technique [S2, book][S3, unofficial]. Its primary limitation is that it may blur sharp features across disjoint object boundaries when depth values represent separate regions in the volume [S2, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A depth map $D$ of size $H \times W$ containing distance from the view plane to the surface, or a batch of 3D point clouds $P$ with shape $(B, 3, H, W)$ [S1, unofficial][S2, book][S3, unofficial].
*   **Output:** A normal map $N$ of size $H \times W$ containing unit normal vectors [S2, book][S3, unofficial].

**Data Structures:**
*   **Depth Map:** A 2D array or tensor of floating-point values representing distance along the view ray [S2, book].
*   **Point Cloud:** A 4D tensor $(B, 3, H, W)$ where the channel dimension indexes $X, Y, Z$ coordinates [S1, unofficial].
*   **Validity Mask:** A boolean or float tensor indicating valid depth values within $[d_{min}, d_{max}]$ [S1, unofficial].

**Numbered Steps:**
1.  **Padding:** Pad the input tensor with zeros along spatial dimensions using radius $r = (k - 1) // 2$ [S1, unofficial].
2.  **Validity Mask:** Generate a mask by checking if the depth channel lies between $d_{min}$ and $d_{max}$ (or only $> d_{min}$ if $d_{max}$ is `None`) [S1, unofficial].
3.  **Gradient Vectors:** Compute vertical vector $\vec{v}_{vert}$ by subtracting the bottom neighbor from the top neighbor, and horizontal vector $\vec{v}_{hori}$ by subtracting the right neighbor from the left neighbor [S1, unofficial].
4.  **Normal Calculation:** Compute normal $N$ as the normalized cross product of the gradient vectors [S3, unofficial].
5.  **Validity Masking:** Combine validity of the center point and its four immediate neighbors, thresholded at $> 0.5$, and apply to the final normals [S1, unofficial].

**Formulas:**
Central difference gradients for depth image $Z$ are estimated as [S2, book]:
$$
\frac{\partial Z}{\partial x} \simeq \frac{Z(x_p + \Delta x, y_p) - Z(x_p - \Delta x, y_p)}{2 \Delta x}, \quad
\frac{\partial Z}{\partial y} \simeq \frac{Z(x_p, y_p + \Delta y) - Z(x_p, y_p - \Delta y)}{2 \Delta y}, \quad
\frac{\partial Z}{\partial z} \simeq 1
$$
where $x_p, y_p$ are pixel coordinates [S2, book]. The surface normal $N$ is derived via the cross product of the depth map's spatial gradients [S3, unofficial]:
$$
N = \frac{\nabla_x D \times \nabla_y D}{||\nabla_x D \times \nabla_y D||}
$$
where $\nabla_x D$ and $\nabla_y D$ are the gradients of the depth map $D$ in the $x$ and $y$ directions [S3, unofficial].

**Parameters:**
*   **$\Delta x, \Delta y$:** Pixel spacing in $x$ and $y$ directions, typically $1$ pixel but larger values smooth the image [S2, book].
*   **$k$:** Kernel size for the finite difference stencil, default $3$ (implies $1$-pixel radius padding and difference) [S1, unofficial].
*   **$d_{min}, d_{max}$:** Minimum and maximum valid depth thresholds, with $d_{max}$ optional [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Disjoint Regions:** Normals computed from depth values may represent disjoint regions in the volume, leading to blurring of sharp features on object edges [S2, book].
*   **Boundary Conditions:** Padding with zeros can introduce artifacts at image borders [G].
*   **Precision:** Floating-point precision issues can arise when computing cross products for nearly parallel vectors [G].
*   **Missing Cross Product:** The source [S1, unofficial] snippet computes difference vectors but omits the cross product and normalization; implementers must add these steps [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def compute_normals(points, d_min=0.1, d_max=None, k=3):
    """
    Computes surface normals from a batch of 3D point clouds (B, 3, H, W).
    For scalar depth maps, unproject to 3D points first [S2, book][S3, unofficial].
    """
    B, C, H, W = points.shape
    r = (k - 1) // 2

    # 1. Padding
    points_pad = F.pad(points, (r, r, r, r), mode='constant', value=0)

    # 2. Validity Mask
    depth_pad = points_pad[:, 2:, :, :]
    depth_center = points[:, 2:, :, :]
    valid_center = (depth_center > d_min).float()
    if d_max is not None:
        valid_center = valid_center & (depth_center < d_max)
    valid_pad = F.pad(valid_center, (r, r, r, r), mode='constant', value=0)

    # 3. Difference Vectors (matches evidence slicing with radius r)
    top = points_pad[:, :, :H, r:W+r]
    bottom = points_pad[:, :, 2*r:H+2*r, r:W+r]
    vec_vert = top - bottom

    left = points_pad[:, :, r:H+r, :W]
    right = points_pad[:, :, r:H+r, 2*r:W+2*r]
    vec_hori = left - right

    # 4. Cross Product & Normalization
    normals = torch.cross(vec_vert, vec_hori, dim=1)
    norms = torch.norm(normals, dim=1, keepdim=True)
    norms = torch.clamp(norms, min=1e-8)
    normals = normals / norms

    # 5. Validity Masking
    valid_top = valid_pad[:, :, :H, r:W+r]
    valid_bottom = valid_pad[:, :, 2*r:H+2*r, r:W+r]
    valid_left = valid_pad[:, :, r:H+r, :W]
    valid_right = valid_pad[:, :, r:H+r, 2*r:W+2*r]
    valid_mask = (valid_center & valid_top & valid_bottom & valid_left & valid_right) > 0.5

    default_normal = torch.zeros_like(normals)
    default_normal[:, 2, :, :] = 1.0
    normals = torch.where(valid_mask.unsqueeze(1), normals, default_normal)

    return normals
```

## Subtopics

### [Curvature-Constrained 2D Gradient Estimation](10749-curvature-constrained-2d-gradient-estimation.md)
Curvature-Constrained 2D Gradient Estimation refines standard 2D gradient estimation by restricting normal computation to pixels within the same continuous curvature region, preventing the blurring of sharp features across disjoint object boundaries. Unlike standard 2D gradient estimation, which computes normals from depth values that may represent disjoint regions in the volume, this method ensures that edges remain sharp by avoiding the blending of gradients across discontinuities. It builds on [2D Gradient Estimation for Shading](10739-2d-gradient-estimation-for-shading.md) by adding a context-aware filtering step before gradient calculation [G]. Choose this variant when rendering scenes with sharp, disjoint object boundaries and feature preservation is critical.

### [Explicit Surface Normal Estimation via Ray Sampling](19554-explicit-surface-normal-estimation-via-ray-sampling.md)
This method estimates surface normals by evaluating the depth of a primary ray and two adjacent rays to construct a local surface plane. It computes normals by evaluating depth at discrete adjacent rays and forming a plane from the resulting 3D points, rather than differentiating a rendered depth map. Choose this variant when accurate geometric normals are required for complex lighting or when depth map artifacts from volume rendering would corrupt finite-difference estimates.

### Depth-Normal Encoding for Deferred Shading
This variant encodes depth and normal information into a single texture for deferred shading pipelines [S4, unofficial]. It samples the camera depth texture at the current UV coordinates and extracts the red channel, then samples the camera G-Buffer texture 2, applies the affine transformation `mad(rgb, 2.0, -1.0)`, and normalizes the result to get the normal [S4, unofficial]. The depth and normal are then passed to an `EncodeDepthNormal` function [S4, unofficial]. Choose this variant when integrating normal estimation into GPU deferred rendering pipelines that require packed G-Buffer formats.

## Operating characteristics
*   **Time Complexity:** $O(H \times W)$ per frame, as it processes each pixel once with a fixed stencil [G].
*   **Memory Complexity:** $O(H \times W)$ for input depth, output normals, and temporary padded tensors [G].
*   **Strengths:** Lightweight post-processing that avoids recomputing volume integration or ray marching [S2, book].
*   **Limitations:** Blurs sharp features across disjoint object boundaries when depth values represent separate volume regions [S2, book].
*   **When to Use:** When shading is needed for pre-rendered depth maps or point clouds without access to the original volume data [S2, book][S3, unofficial].
*   **When Not to Use:** When objects have sharp, disjoint edges in the depth buffer and feature preservation is critical, requiring curvature-constrained or ray-sampling variants [S2, book].

## Background
The method originates from the need to efficiently compute surface normals for volume-rendered scenes without the computational cost of 3D gradient estimation during the rendering pass [S2, book]. It was described in the VTK Book, Chapter 7, as a technique for post-processing depth images to obtain surface normals for shading [S2, book]. The use of central finite differences is a standard numerical analysis technique applied to image processing [S2, book]. The approach has been adapted in various contexts, including Gaussian Splatting for normal map calculation [S3, unofficial] and deferred shading pipelines [S4, unofficial].

## Sources
[S1] muskie82/MonoGS, https://github.com/muskie82/MonoGS, fetched 2026-10-27 (unofficial)
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S3] AtomGS: Atomizing Gaussian Splatting for High-Fidelity Radiance Field, https://core.ac.uk/works/391753628, fetched 2026-10-30 (unofficial)
[S4] Looooong/Unity-SRP-VXGI, https://github.com/Looooong/Unity-SRP-VXGI, fetched 2026-10-28 (unofficial)
