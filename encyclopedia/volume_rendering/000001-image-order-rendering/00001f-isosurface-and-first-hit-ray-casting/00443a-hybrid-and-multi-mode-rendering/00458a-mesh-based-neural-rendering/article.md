# Mesh-based Neural Rendering

Also called: Neural Mesh Rendering

## Overview
Mesh-based Neural Rendering determines the final color of a pixel by evaluating a neural network at the intersection point between a camera ray and a mesh surface, rather than integrating along a ray through a volume [S1, unofficial]. It reformulates the volume rendering integral into a discrete sum where the object is assumed solid and opaque, meaning the final color is determined solely by the first intersection point [S1, unofficial]. This approach differs from [Hybrid Isosurface Ray Tracing](11176-hybrid-implicit-isosurface-ray-tracing.md) by explicitly maintaining a triangular mesh topology for intersection, and from [Multi-Mode Rendering with Iso-surfaces and Meshes](2165-multi-mode-rendering-with-iso-surfaces-and-meshes.md) by using a neural network to predict color and features directly from mesh attributes instead of relying on traditional shading or volume compositing for the surface component [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A triangular mesh (vertices and faces), camera parameters (origin $o$, direction $v$), and a neural rendering network $c_\theta$ [S1, unofficial].
*   **Output:** The predicted color $\hat{C}(r)$ for each ray $r$ [S1, unofficial].

**Data Structures**
*   **Mesh:** Defined by a set of vertices $V$ and faces $F$. Each face is a triangle defined by three vertex indices [G].
*   **Neural Network:** A multi-layer perceptron that takes embedded geometric attributes as input and outputs color [G].
*   **Ray:** Defined as $p(t) = o + tv$ for $t \ge 0$, where $o$ is the camera center and $v$ is the direction vector [S1, unofficial].

**Numbered Steps**
1.  **Ray Casting:** For each pixel, generate a camera ray $r$ defined by origin $o$ and direction $v$ [S1, unofficial].
2.  **Intersection Detection:** Find the first intersection point $x_m$ between the ray $r$ and the mesh surface [S1, unofficial].
3.  **Attribute Interpolation:** Calculate the attributes at the intersection point $x_m$ by interpolating the values of the three vertices of the triangle containing $x_m$ [S1, unofficial]. The attributes are: Position $x_m$ (the intersection point itself), Normal vector $n_m$ (interpolated vertex normals), and Feature vector $h_m$ (interpolated vertex features) [S1, unofficial].
4.  **Embedding:** Embed the 3D position $x_m$ using positional encoding [S1, unofficial]. The source specifies using $k=3$ octaves for the position embedding [S1, unofficial]. The normal $n_m$, feature $h_m$, and viewing direction $d$ (the normalized ray direction) are concatenated with the embedded position [S1, unofficial].
5.  **Neural Evaluation:** Feed the embedded position, normal, feature vector, and viewing direction into the neural rendering network $c_\theta$ to predict the color [S1, unofficial].
6.  **Color Assignment:** Since the object is assumed solid and opaque, the final color $\hat{C}(r)$ is the output of the neural network for the first intersection [S1, unofficial].

**Formulas**
The volume rendering integral is reformulated as:
$$ \hat{C}(r) = \sum_{i=1}^{n} T_i \alpha_i c_i $$
where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$, $\alpha_i$ is discrete opacity, and $c_i$ is color [S1, unofficial].

However, under the solid and opaque assumption, this simplifies to:
$$ \hat{C}(r) = c_\theta (x_m, n_m, h_m, d) $$
where:
*   $x_m$ is the position of the intersection point [S1, unofficial].
*   $n_m$ is the normal vector at the intersection point [S1, unofficial].
*   $h_m$ is the feature vector at the intersection point [S1, unofficial].
*   $d$ is the direction of the ray [S1, unofficial].

**Parameters**
*   **Positional Encoding Octaves ($k$):** The number of octaves for positional encoding of the 3D location $x$ [S1, unofficial]. The source empirically found $k=3$ to yield the best performance [S1, unofficial].
*   **Loss Weights:** In training, individual objective terms are weighted with $\lambda_1 = 2$, $\lambda_2 = 50$, and $\lambda'_1 = 4$ [S1, unofficial].

**Pitfalls and Edge Cases**
*   **Mesh Resolution vs. Ray Density:** A delicate balance is required between ray density and mesh resolution [S1, unofficial]. Excessively large triangles may yield multiple intersections with the same triangle, while excessively small triangles may leave regions untraversed by rays, incurring extra computations [S1, unofficial].
*   **Opacity Assumption:** The method assumes the object is solid and opaque [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def mesh_neural_rendering(mesh, ray_origins, ray_dirs, neural_network, k=3):
    """
    Render a scene using mesh-based neural rendering.
    
    Args:
        mesh: Object containing vertices (V: (N,3)) and faces (F: (M,3)).
        ray_origins: (H, W, 3) array of ray origins.
        ray_dirs: (H, W, 3) array of ray directions.
        neural_network: Function c_theta that takes (pos_embed, normal, feature, view_dir) -> color.
        k: Number of octaves for positional encoding.
        
    Returns:
        image: (H, W, 3) array of rendered colors.
    """
    H, W = ray_origins.shape[:2]
    image = np.zeros((H, W, 3))
    
    # Precompute vertex attributes [G]
    vertex_normals = compute_vertex_normals(mesh.V, mesh.F)
    vertex_features = np.zeros_like(mesh.V)
    
    # Flatten rays for processing
    ray_origins_flat = ray_origins.reshape(-1, 3)
    ray_dirs_flat = ray_dirs.reshape(-1, 3)
    num_rays = ray_origins_flat.shape[0]
    
    for i in range(num_rays):
        o = ray_origins_flat[i]
        v = ray_dirs_flat[i]
        
        # Find first intersection with mesh [G]
        hit = ray_triangle_intersection(o, v, mesh.V, mesh.F)
        
        if hit is not None:
            x_m, u, v_bary, face_idx = hit
            
            # Get triangle vertices
            v0, v1, v2 = mesh.V[mesh.F[face_idx]]
            n0, n1, n2 = vertex_normals[mesh.F[face_idx]]
            h0, h1, h2 = vertex_features[mesh.F[face_idx]]
            
            # Interpolate attributes
            n_m = u * n0 + v_bary * n1 + (1 - u - v_bary) * n2
            h_m = u * h0 + v_bary * h1 + (1 - u - v_bary) * h2
            
            # Embed position
            pos_embed = positional_encoding(x_m, k)
            
            # View direction
            d = v / np.linalg.norm(v)
            
            # Neural network evaluation
            color = neural_network(pos_embed, n_m, h_m, d)
            image[i // W, i % W] = color
        else:
            image[i // W, i % W] = [0, 0, 0]
            
    return image

def positional_encoding(x, k):
    """Standard positional encoding with k octaves [G]."""
    freq_bands = 2.0 ** np.arange(k)
    x_scaled = np.outer(x, freq_bands).flatten()
    return np.concatenate([np.sin(x_scaled), np.cos(x_scaled)])

def compute_vertex_normals(V, F):
    """Compute per-vertex normals from face normals [G]."""
    N = np.zeros_like(V)
    for i in range(len(F)):
        v0, v1, v2 = V[F[i]]
        face_normal = np.cross(v1 - v0, v2 - v0)
        for idx in F[i]:
            N[idx] += face_normal
    norms = np.linalg.norm(N, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return N / norms

def ray_triangle_intersection(o, v, V, F):
    """Möller–Trumbore ray-triangle intersection [G]. Returns closest hit or None."""
    closest_t = np.inf
    closest_hit = None
    for i in range(len(F)):
        v0, v1, v2 = V[F[i]]
        e1 = v1 - v0
        e2 = v2 - v0
        h = np.cross(v, e2)
        a = np.dot(e1, h)
        if a > -1e-8 and a < 1e-8:
            continue
        f = 1.0 / a
        s = o - v0
        u = f * np.dot(s, h)
        if u < 0.0 or u > 1.0:
            continue
        q = np.cross(s, e1)
        v_bary = f * np.dot(v, q)
        if v_bary < 0.0 or u + v_bary > 1.0:
            continue
        t = f * np.dot(e2, q)
        if t > 1e-8 and t < closest_t:
            closest_t = t
            closest_hit = (o + t * v, u, v_bary, i)
    return closest_hit
```

## Operating characteristics
*   **Time Complexity:** Dominated by ray-triangle intersection tests and neural network inference per pixel [G].
*   **Memory Complexity:** Depends on the mesh size ($O(V + F)$) and the neural network size [G].
*   **Performance:** Training times reported are 25-60 minutes for specific datasets on an NVIDIA RTX 2080Ti GPU with 11GB memory [S1, unofficial].
*   **Strengths:** Captures geometric intricacies without textures; differentiable rendering allows for end-to-end optimization of mesh and network [S1, unofficial].
*   **Limitations:** Assumes solid/opaque objects; sensitive to mesh resolution and ray density balance; requires a pre-existing or optimized mesh [S1, unofficial].

## Background
Mesh-based Neural Rendering was proposed as an alternative to implicit neural representations (like NeRF) that use volume rendering [S1, unofficial]. It leverages the efficiency of rasterization or ray-triangle intersection on explicit meshes while retaining the expressive power of neural networks for appearance modeling [G]. The method builds on the principles of [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) by using the first hit but replaces the volume integral with a direct neural evaluation at the surface point [S1, unofficial].

## Sources
[S1] FastMESH: Fast Surface Reconstruction by Hexagonal Mesh-based Neural Rendering, https://doi.org/10.48550/arxiv.2305.17858, fetched 2026-10-26 (unofficial)
