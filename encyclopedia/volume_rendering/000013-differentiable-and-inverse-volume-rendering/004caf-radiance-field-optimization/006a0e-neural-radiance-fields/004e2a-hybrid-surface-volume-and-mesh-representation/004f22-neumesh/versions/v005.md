# NeuMesh++

Also called: Hybrid rendering for unbounded scenes, Learning Disentangled Neural Mesh-Based Implicit Field, Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, NeuMesh++ Neural Mesh-based Radiance Field, NeuMesh++ background blending, Unbounded Scene Rendering with NeuMesh++

## Overview
NeuMesh++ is a mesh-based neural radiance representation that encodes a scene with disentangled geometry, texture, and semantic codes on a mesh scaffold to enable efficient volumetric editing [S2]. It solves the problem of high-fidelity rendering and fine-grained editing (geometry deformation, texture swapping/painting) for unbounded scenes by combining a foreground mesh-based neural representation with an implicit hash grid for the background [S2]. Unlike its predecessor NeuMesh, which relied on distillation from a pre-trained teacher model, NeuMesh++ introduces a novel local space parameterization and a decoder-free modification color to stabilize training and improve texture editing fidelity without requiring a teacher model [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view images with known camera poses, optional foreground masks, and an initial mesh scaffold (extracted from Neuralangelo or NeuS via Marching Cubes) [S1, S2].
*   **Outputs:** A rendered color image $\hat{C}(\mathbf{r})$ for a given ray $\mathbf{r}$, and a set of learnable per-vertex codes for editing [S2].

**Data Structures:**
The scene is represented by a mesh scaffold where each vertex $v$ stores a set of learnable parameters [S2]:
1.  **Geometry Code ($l_g$):** A latent vector encoding local geometry.
2.  **Texture Code ($l_t$):** A latent vector encoding local appearance.
3.  **Modification Color ($c_m$):** A view-independent, decoder-free color attribute for editing [S2].
4.  **Semantic Code ($l_s$):** A latent vector storing semantic attributes for semantic-guided editing [S2].

**Numbered Steps:**

1.  **Mesh Acquisition:** Extract a foreground mesh from an external reconstruction method (e.g., Neuralangelo) using Marching Cubes with a voxel resolution of 256 in the spatial range $[-1, 1]$ [S1, S2].
2.  **Occupancy Grid Initialization:** Initialize an occupancy grid using the mesh scaffold to guide sampling and bypass unoccupied spaces [S2]. Update this grid if the mesh is deformed [S2].
3.  **Ray Casting and Sampling:** Cast rays into the scene. Sample $N$ points along each ray. The standard configuration uses 64 coarse points and 64 fine points (128 total) [S1]. Pre-compute near-far bounds for each ray based on ray-to-mesh intersections to accelerate rendering [S1].
4.  **Local Neighbor Retrieval:** For each query point $x$ along a ray, find the $K$ nearest vertices $\{v_k\}_{k=1}^K$ from the mesh scaffold within a fixed radius. The standard value is $K=8$ [S1, S2].
5.  **Local Indicator Calculation:** Calculate the local indicator vector $\mathbf{h}_k$ for each neighbor $v_k$ to signify relative spatial relationships [S2]:
    *   Normalized inverse distance: $w_k = \frac{\|v_k - x\|}{\sum_{i=1}^K \|v_i - x\|}$
    *   Projection distance: $p_k = (v_k - x) \cdot \mathbf{n}_k$, where $\mathbf{n}_k$ is the normal of vertex $v_k$ [S2].
    *   Local indicator: $\mathbf{h}_k = (p_k, w_k)$ [S2].
6.  **Decoding Density and Color:** Forward the local codes and indicators to separate MLP decoders [S2]:
    *   **Geometry Decoder ($F_G$):** Inputs are $l_g^k$ and $\mathbf{h}_k$. Outputs density $\sigma_k$.
    *   **Radiance Decoder ($F_R$):** Inputs are $l_t^k$, $\mathbf{h}_k$, viewing direction $\mathbf{d}$, and normal $\mathbf{n}_k$. Outputs base color.
    *   **Final Color:** The color contribution $c_k$ from vertex $v_k$ is:
        $$ c_k = F_R(l_t^k, \mathbf{h}_k, \mathbf{d}, \mathbf{n}_k) + c_m^k $$
        where $c_m^k$ is the modification color of vertex $v_k$ [S2].
7.  **Volume Rendering:** Aggregate the contributions from all sampled points using the standard emission-absorption model [S2]:
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i c_i $$
    where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$, and $\delta_i$ is the step size [S2].
8.  **Background Blending (Unbounded Scenes):** For unbounded scenes, blend the foreground NeuMesh++ color with a background model (e.g., an implicit hash grid) weighted by the accumulated transmittance $T$ of the foreground [S2]:
    $$ \hat{C}(\mathbf{r})_{\text{comp}} = \hat{C}(\mathbf{r}) \cdot T + \hat{C}(\mathbf{r})_{\text{bg}} \cdot (1 - T) $$
    where $\hat{C}(\mathbf{r})_{\text{bg}}$ is the volume-rendered color of the background model [S2].

**Pseudocode:**

```python
import numpy as np

def neu_mesh_plus_plus_render(ray_origin, ray_direction, mesh_vertices, mesh_normals, 
                              vertex_codes, vertex_mod_colors, geometry_decoder, 
                              radiance_decoder, occupancy_grid, background_model):
    """
    Renders a single ray using NeuMesh++.
    
    Args:
        ray_origin: (3,) array, ray origin.
        ray_direction: (3,) array, normalized ray direction.
        mesh_vertices: (V, 3) array, mesh vertex positions.
        mesh_normals: (V, 3) array, mesh vertex normals.
        vertex_codes: (V, C) array, concatenated latent codes [l_g, l_t, l_s].
        vertex_mod_colors: (V, 3) array, modification colors c_m.
        geometry_decoder: Function taking (latent_code, local_indicator) -> density.
        radiance_decoder: Function taking (latent_code, local_indicator, view_dir, normal) -> color.
        occupancy_grid: Occupancy grid structure for sampling.
        background_model: Function taking (point) -> background_color.
        
    Returns:
        color: (3,) array, rendered color.
    """
    # 1. Sample points along the ray using occupancy grid
    # Pre-compute near-far bounds from mesh intersections
    t_min, t_max = compute_ray_mesh_bounds(ray_origin, ray_direction, mesh_vertices)
    
    # Sample N points (e.g., 64 coarse + 64 fine)
    # For simplicity, assume uniform sampling within bounds for this pseudocode
    # In practice, use progressive sampling as in Wang et al. [55]
    num_samples = 128
    t_vals = np.linspace(t_min, t_max, num_samples)
    points = ray_origin + ray_direction * t_vals[:, np.newaxis]
    
    accumulated_transmittance = 1.0
    accumulated_color = np.zeros(3)
    
    for i, point in enumerate(points):
        # 2. Find K nearest vertices
        K = 8
        distances = np.linalg.norm(mesh_vertices - point, axis=1)
        nearest_indices = np.argsort(distances)[:K]
        nearest_vertices = mesh_vertices[nearest_indices]
        nearest_normals = mesh_normals[nearest_indices]
        
        # 3. Calculate local indicators
        # w_k: normalized inverse distance
        dists = np.linalg.norm(nearest_vertices - point, axis=1)
        w_k = dists / np.sum(dists)
        
        # p_k: projection distance along vertex normal
        # (v_k - x) . n_k
        diffs = nearest_vertices - point
        p_k = np.sum(diffs * nearest_normals, axis=1)
        
        # Local indicator h_k = (p_k, w_k)
        # Note: w_k and p_k are scalars per vertex, so h_k is (2,) per vertex
        h_k = np.stack([p_k, w_k], axis=1) # Shape (K, 2)
        
        # 4. Decode density and color for each neighbor
        # Get codes for nearest vertices
        # Assuming vertex_codes contains l_g and l_t. 
        # For simplicity, assume l_g is first half, l_t is second half
        C_latent = vertex_codes.shape[1] // 2
        l_g_k = vertex_codes[nearest_indices, :C_latent]
        l_t_k = vertex_codes[nearest_indices, C_latent:]
        c_m_k = vertex_mod_colors[nearest_indices]
        
        # Decode density sigma_k
        # geometry_decoder takes (l_g, h_k)
        sigma_k = np.zeros(K)
        for k in range(K):
            sigma_k[k] = geometry_decoder(l_g_k[k], h_k[k])
            
        # Decode color c_k
        # radiance_decoder takes (l_t, h_k, view_dir, normal)
        base_color_k = np.zeros((K, 3))
        for k in range(K):
            base_color_k[k] = radiance_decoder(l_t_k[k], h_k[k], ray_direction, nearest_normals[k])
            
        # Add modification color
        final_color_k = base_color_k + c_m_k
        
        # 5. Volume Rendering Step
        # alpha_i = 1 - exp(-sigma_i * delta_i)
        # delta_i is step size. For uniform sampling, delta = (t_max - t_min) / N
        delta = (t_max - t_min) / num_samples
        
        alpha = 1.0 - np.exp(-sigma_k * delta)
        
        # Transmittance T_i for this sample
        # T_i = product_{j=1}^{i-1} (1 - alpha_j)
        # We maintain accumulated_transmittance from previous steps
        T_i = accumulated_transmittance
        
        # Contribution
        contribution = T_i * alpha * final_color_k
        
        accumulated_color += contribution
        accumulated_transmittance *= (1.0 - alpha)
        
        # Early termination if transmittance is very low
        if accumulated_transmittance < 1e-4:
            break
            
    # 6. Background Blending
    # If unbounded, blend with background
    # T is the final accumulated_transmittance (transmittance through foreground)
    # C_bg is the background color at the end of the ray
    # For simplicity, assume background model is queried at the last point or infinity
    # In practice, cast ray to infinity or use hash grid
    bg_color = background_model(ray_origin + ray_direction * t_max)
    
    final_color = accumulated_color + bg_color * (1.0 - accumulated_transmittance)
    
    return final_color

def compute_ray_mesh_bounds(origin, direction, vertices):
    """
    Computes near-far bounds for a ray intersecting a mesh.
    Simplified: returns min/max distance to all vertices.
    In practice, use ray-triangle intersection.
    """
    # Placeholder for actual ray-triangle intersection logic
    # This is a simplification for the pseudocode requirement
    # Real implementation would use BVH or similar
    return 0.0, 10.0
```

**Parameters:**
*   $K$: Number of nearest vertices. Default: 8 [S1, S2].
*   $K_{tv}$: Number of closest vertices for Total Variation loss. Not given in the sources.
*   Positional Encoding Frequencies: Signed distances (8), Interpolated codes (2), Viewing directions (4) [S1].
*   Geometry Decoder: 3 hidden layers, 256 hidden size, SoftPlus activation [S1].
*   Radiance Decoder: 4 hidden layers, 256 hidden size, ReLU activation [S1].
*   Latent Code Dimension: 32 dimensions for geometry and texture codes [S1].
*   Rendering Resolution: 800 × 800 [S2].
*   Loss Weight for Modification Color: 0.01 [S2].

**Edge Cases and Pitfalls:**
*   **Spatial Distinguishability:** Naive trilinear interpolation of single-layer codes on mesh vertices lacks spatial distinguishability perpendicular to the surface (inner/outer queries) [S1, S2]. NeuMesh++ solves this with the local indicator $\mathbf{h}_k$ [S2].
*   **Training Stability:** Vertex-bounded representations lack the spatial continuity of MLP-based methods, leading to unstable training [S1]. NeuMesh++ avoids the need for a teacher model (used in NeuMesh) by using the local space parameterization and modification color [S2].
*   **Texture Overfitting:** Fine-tuning with a single image can cause overfitting to a specific view, degrading other views [S1]. NeuMesh++ uses a spatial-aware optimization strategy, selecting only affected modification colors via probing rays [S2].
*   **Decoder Color Range:** Neural decoders narrow the data range of decoded colors due to fixed weights and view-dependence, limiting texture editing fidelity [S2]. The decoder-free modification color $c_m$ addresses this [S2].

## Operating characteristics
*   **Time Complexity:** Rendering speed is approximately 15 fps on an Nvidia GTX 4070 GPU for 800 × 800 images [S2].
*   **Memory Complexity:** Uses compact latent codes and lightweight decoders to minimize memory [S2].
*   **Editing Efficiency:**
    *   Geometry editing (occupancy grid update): ~1 second [S2].
    *   Texture painting (fine-tuning modification colors): ~1 second [S2].
    *   Semantic-guided editing (3D semantic propagation): ~2 seconds [S2].
    *   Texture swapping/filling: Immediate, no fine-tuning required [S2].
*   **Strengths:** High-fidelity rendering of high-frequency details (e.g., texts, fur) [S2]; efficient mesh-guided editing; no need for UV mapping; disentangled geometry and texture [S2].
*   **Limitations:** Requires an initial mesh scaffold; performance depends on mesh quality; unbounded scenes require a separate background model [S2].
*   **When to use:** When high-quality novel view synthesis and interactive, fine-grained editing (geometry and texture) of complex 3D objects are required [S2].
*   **When not to use:** When real-time performance on low-end hardware is critical (15 fps is not real-time for interactive applications); when the scene is purely unbounded with no distinct foreground object [S2].

## Background
NeuMesh++ is an extension of NeuMesh [S1]. NeuMesh was introduced to encode neural implicit fields on a mesh scaffold for editing, using a distillation scheme from a teacher model (NeuS) [S1]. NeuMesh++ rebuilds this representation on the neural radiance field instead of the implicit SDF field, introducing a novel local space parameterization and a modification color to improve rendering quality and training stability without a teacher model [S2]. It was evaluated on the DTU dataset and NeRF 360° Synthetic dataset [S2].

## Sources

[S1] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26
[S2] NeuMesh++: Toward Versatile and Efficient Volumetric Editing With Disentangled Neural Mesh-Based Implicit Field, https://doi.org/10.1109/TPAMI.2025.3600473, fetched 2026-10-29
