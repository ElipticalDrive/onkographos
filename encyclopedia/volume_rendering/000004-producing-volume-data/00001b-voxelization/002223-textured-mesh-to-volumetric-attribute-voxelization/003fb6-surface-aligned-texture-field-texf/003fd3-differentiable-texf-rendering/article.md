# Differentiable TexF Rendering

Also called: TexF Rendering

## Overview
Differentiable TexF Rendering evaluates a Surface-aligned Texture Field (TexF) at arbitrary 3D surface positions to produce rendered images, enabling gradient-based optimization of texture attributes [S1, unofficial]. Unlike UV-based rendering which maps 3D points to 2D texture coordinates, this method queries the 3D voxel grid directly at the rasterized surface position $p$ using trilinear interpolation [S1, unofficial]. It serves as the differentiable forward pass for refining TexF attributes via photometric loss against reference images [S1, unofficial].

## How it works
**Inputs:**
- A sparse set of active voxel indices $Q$ and their associated texture attributes $t(q)$ [S1, unofficial].
- A set of 3D surface positions $p$ obtained from rasterization or surface sampling [S1, unofficial].
- Optional Input Reconstruction (IR) parameters if refinement is active [S1, unofficial].

**Outputs:**
- Rendered color values $c(p)$ for each position $p$ [S1, unofficial].
- Gradients of the output with respect to the voxel attributes for backpropagation [G].

**Data Structures:**
- **Active Set $Q$**: A sparse collection of voxel indices $q \in \mathbb{Z}^3$ where $0 \le q < K$, constructed efficiently without allocating a dense $K^3$ grid [S1, unofficial].
- **Texture Attributes**: For each $q \in Q$, a vector $t(q)$ storing the color or attribute data [S1, unofficial].

**Steps:**
1. **Query Neighborhood**: For each surface position $p$, identify the $2 \times 2 \times 2$ neighborhood of active grid points $N(p)$ that surround $p$ [S1, unofficial].
2. **Compute Weights**: Calculate trilinear interpolation weights $\omega_i$ for each neighbor $q_i \in N(p)$ based on the relative position of $p$ within the grid cell [S1, unofficial].
3. **Interpolate**: Compute the color $c(p)$ by summing the weighted attributes of the neighbors [S1, unofficial]:
   $$ c(p) = \sum_{i \in N(p)} \omega_i t(q_i) $$
   where $N(p)$ is the set of active grid points within the $2 \times 2 \times 2$ neighborhood of $p$, and $\omega_i$ are the trilinear weights [S1, unofficial].
4. **Refinement (Optional)**: If Input Reconstruction (IR) is enabled, optimize the voxel attributes $t(q)$ using a photometric loss between the rendered TexF image and UV reference images [S1, unofficial]. IR can be omitted when preprocessing time is a priority [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __mul__(self, scalar):
        return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __add__(self, other):
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

def render_texf(active_voxels: dict, surface_points: list) -> list:
    """
    Renders colors for surface points by querying the TexF.
    
    Args:
        active_voxels: Sparse map from voxel index (x,y,z) to attribute Vector3.
        surface_points: List of 3D positions p to query.
        
    Returns:
        List of rendered color Vector3s.
    """
    rendered_colors = []
    
    for p in surface_points:
        cell_min = (math.floor(p.x), math.floor(p.y), math.floor(p.z))
        
        neighbors = []
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    idx = (cell_min[0] + dx, cell_min[1] + dy, cell_min[2] + dz)
                    if idx in active_voxels:
                        neighbors.append(idx)
                        
        local_p = Vector3(p.x - cell_min[0], p.y - cell_min[1], p.z - cell_min[2])
        color = Vector3(0.0, 0.0, 0.0)
        
        for idx in neighbors:
            offset = (idx[0] - cell_min[0], idx[1] - cell_min[1], idx[2] - cell_min[2])
            w = 1.0
            if offset[0] == 0: w *= (1.0 - local_p.x)
            else: w *= local_p.x
            if offset[1] == 0: w *= (1.0 - local_p.y)
            else: w *= local_p.y
            if offset[2] == 0: w *= (1.0 - local_p.z)
            else: w *= local_p.z
            color = color + active_voxels[idx] * w
            
        rendered_colors.append(color)
        
    return rendered_colors
```

**Edge Cases:**
- Out-of-bounds queries and empty neighborhoods are not specified in the sources [G].

## Subtopics

### TexF/Unicorn
A variant where Input Reconstruction (IR) is omitted to prioritize preprocessing speed over input fidelity [S1, unofficial].

### Conditional Texture Reconstruction (Supervised)
A supervised training setting where the Texture Field is conditioned on an embedding $z$ of an input image to predict texture [S2]. The model predicts color $\hat{c}_i$ for each pixel $u_i$ at 3D location $p_i$, conditioned on shape embedding $s$ and image embedding $z$ [S2]. Training renders 10 additional images and depth maps per object from random views in the upper hemisphere [S2]. It minimizes the $L_1$ loss:
$$ L_{cond} = \frac{1}{B} \sum_{b=1}^{B} \sum_{i=1}^{N_b} \| t_\theta(p_b^i, s_b, z_b) - c_b^i \|_1 $$
where $B$ is the mini-batch size, $N_b$ is the number of foreground pixels, $p$ is the 3D location, $s$ is the shape embedding, $z$ is the image embedding, and $c$ is the ground truth color [S2]. Training uses the Adam optimizer with a learning rate of $10^{-4}$ [S2].

## Operating characteristics
- **Time Complexity**: Linear in the number of surface points and the constant neighborhood size (8 voxels) [G].
- **Memory Complexity**: Proportional to the number of active voxels $|Q|$, avoiding dense $K^3$ grid allocation [S1, unofficial].
- **Performance**: TexF/3DNTC achieved 37.5 PSNR and 0.9900 SSIM at 4.52 MB, outperforming UV baselines like UV-Source/ASTC (31.3 PSNR, 5.28 MB) [S1, unofficial].
- **Strengths**: UV-free representation, preserved spatial locality, and sparse voxel support [S1, unofficial]. Differentiable optimization is enabled by the trilinear interpolation formulation [G].
- **Limitations**: Requires surface sampling and voxelization; performance depends on the density of active voxels [S1, unofficial].

## Background
Originating from the concept of Surface-aligned Texture Fields (TexF), this method was introduced to address the limitations of UV mapping in mesh texture compression and neural rendering [S1, unofficial]. It builds on the idea of associating texture attributes with voxels derived from a mesh surface, avoiding global UV atlases [S1, unofficial]. The differentiable rendering aspect enables refinement of these attributes via photometric loss [S1, unofficial]. Conditional variants were explored in earlier work on learning texture representations in function space [S2].

## Sources
[S1] Beyond UV Mapping: Mesh Texture Compression via Surface-Aligned Texture Fields, https://doi.org/10.48550/arxiv.2609.23606, fetched 2026-10-26 (unofficial)
[S2] Texture Fields: Learning Texture Representations in Function Space, https://doi.org/10.1109/iccv.2019.00463, fetched 2026-10-26
