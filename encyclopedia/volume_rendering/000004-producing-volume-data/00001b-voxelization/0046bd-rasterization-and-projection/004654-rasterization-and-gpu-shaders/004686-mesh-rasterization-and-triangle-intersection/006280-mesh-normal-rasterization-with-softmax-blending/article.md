# Mesh Normal Rasterization with Softmax Blending

Also called: Barycentric Normal Interpolation, GT Normal Rendering, Mesh Normal Rasterization with Barycentric Interpolation and Softmax Blending

## Overview
This method renders ground-truth normal maps by interpolating per-vertex normals across rasterized faces using barycentric coordinates, then blending overlapping faces per pixel via softmax [S1, unofficial]. It builds on [Rasterization and GPU Shaders](11755-rasterization-and-gpu-shaders.md) [G].

## How it works
**Inputs:** `vertex_normals`, `faces`, `fragments`, and `blend_params` [S1, unofficial].
**Outputs:** `images` containing the interpolated and blended normal vectors per pixel [S1, unofficial].
**Data Structures:** `pix_to_face` maps each pixel to the indices of overlapping faces, and `barycentric_coords` stores the barycentric weights for those faces [S1, unofficial].

**Steps:**
1. Extract barycentric coordinates from fragments [S1, unofficial].
2. Fetch vertex normal colors for the face vertices [S1, unofficial].
3. Weight and sum the vertex normals by barycentric coordinates [S1, unofficial].
4. Return interpolated normal colors per pixel [S1, unofficial].

**Formulas:**
**Encode Vertex Normals:** Transform raw vertex normals into an RGB-compatible format by applying offsets and scaling, then L2-normalizing across channels [S1, unofficial].
$$
\mathbf{t} = \begin{bmatrix} \frac{n_x + 1}{2} \\ \frac{n_y + 1}{2} \\ \frac{n_z + 3}{4} \end{bmatrix}, \quad \mathbf{n}' = \frac{\mathbf{t}}{\|\mathbf{t}\|_2}
$$
[S1, unofficial]

**Map to Face Textures:** Create a texture representation for each face by fetching the encoded normals of its vertices [S1, unofficial].
$$
\text{faces\_textures}[f] = \text{vertex\_textures}[\text{faces}[f]]
$$
[S1, unofficial]

**Interpolate Across Faces:** For each pixel, interpolate the vertex normal colors using the barycentric coordinates [S1, unofficial].
$$
\text{texels}[p, k] = \sum_{i=0}^{2} \text{barycentric\_coords}[p, k, i] \times \text{faces\_textures}[\text{pix\_to\_face}[p, k], i]
$$
[S1, unofficial]

**Softmax Blend:** Blend the contributions from multiple overlapping faces per pixel using a softmax function [S1, unofficial].
$$
\text{images}[p] = \text{softmax\_rgb\_blend}(\text{texels}[p], \text{fragments}[p], \text{blend\_params})
$$
[S1, unofficial]

**Parameters:**
- `blur_radius`: Controls soft edge blending radius in rasterization. Set to 0.0 for hard edges [S1, unofficial].
- `faces_per_pixel`: Number of faces considered per pixel during rasterization. Set to 1 [S1, unofficial].
- `perspective_correct`: Enables perspective-correct interpolation of attributes across faces. Set to True [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def mesh_normal_rasterization_with_softmax_blending(
    vertex_normals: torch.Tensor,
    faces: torch.Tensor,
    fragments: dict,
    blend_params: dict
) -> torch.Tensor:
    """
    Rasterize mesh normals with softmax blending.
    
    Args:
        vertex_normals: (V, 3) tensor of vertex normals.
        faces: (F, 3) tensor of face vertex indices.
        fragments: dict with 'pix_to_face' and 'barycentric_coords'.
        blend_params: dict with 'blur_radius', 'faces_per_pixel', 'perspective_correct'.
        
    Returns:
        images: (H, W, 3) tensor of rendered normals.
    """
    # Step 1: Encode vertex normals
    v = vertex_normals.clone()
    v[:, :2] += 1.0
    v[:, :2] /= 2.0
    v[:, 2] += 3.0
    v[:, 2] /= 4.0
    v /= torch.norm(v, p=2, dim=-1, keepdim=True)
    
    # Step 2: Map to face textures
    faces_textures = v[faces]  # (F, 3, 3)
    
    # Step 3: Interpolate face attributes
    pix_to_face = fragments['pix_to_face']  # (H, W, K)
    barycentric_coords = fragments['barycentric_coords']  # (H, W, K, 3)
    
    # Gather face textures for the faces overlapping each pixel
    face_textures_at_pixel = faces_textures[pix_to_face]  # (H, W, K, 3, 3)
    
    # Interpolate using barycentric coordinates
    texels = torch.sum(face_textures_at_pixel * barycentric_coords.unsqueeze(-1), dim=-2)  # (H, W, K, 3)
    
    # Step 4: Softmax blend over the face dimension K [G]
    weights = torch.softmax(texels, dim=-2)
    images = torch.sum(texels * weights, dim=-2)
    
    return images
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
This method is used in the context of differentiable rendering and neural rendering, specifically in the `dn-splatter` project [S1, unofficial].

## Sources
[S1] maturk/dn-splatter, https://github.com/maturk/dn-splatter, fetched 2026-10-27 (unofficial)
