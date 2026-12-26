# Gradient-Based Mesh Optimization via Spherical Harmonics

Also called: Geometric texture generation, Paparazzi-style optimization

## Overview
This method optimizes high-frequency surface details of a mesh by backpropagating image-space gradients into spherical harmonic (SH) coefficients within a TetWeave representation [S1]. It solves the problem of generating geometric textures or refining mesh details without altering the coarse topology or significantly deviating from a reference shape [S1]. Unlike direct vertex displacement, it adjusts normals to tilt surface details, making it suitable for applications like photogrammetry refinement or artistic texture generation [S1].

## How it works
**Inputs:**
- A reference mesh or coarse shape $M_{\text{ref}}$ [S1].
- A TetWeave representation initialized with a blue-noise point cloud, SDF values, and spherical harmonic coefficients [S1].
- An image filter $F$ (e.g., Guided filter, L0-Smoothing, or K-means quantization) [S1].
- A loss function $L$ combining mask, depth map, and normal map differences against the reference [S1].

**Outputs:**
- An optimized TetWeave representation with updated SH coefficients [S1].

**Data Structures:**
- **TetWeave Parameters:** Point positions $\mathbf{p}_i$, SDF values $s_i$, and spherical harmonic coefficients $\mathbf{c}_{l,m}$ [S1].
- **SH Degree:** Degree $L=2$ for initial fitting, $L=1$ for refinement stages [S1].
- Exact field sizes, memory layouts, and bit packing are Not given in the sources.

**Steps:**
1. **Initialization:** Fit the TetWeave representation to the reference shape $M_{\text{ref}}$ using spherical harmonics of degree 2 [S1].
2. **Freeze Geometry:** Once the fit is complete, fix the point positions $\mathbf{p}_i$ and SDF values $s_i$ [S1].
3. **Reference Update:** Periodically update the reference shape with the current mesh during optimization to avoid being constrained too much by the initial reference [S1].
4. **Rendering:** Render the normal map $\mathbf{N}$ of the current mesh $\tilde{M}$ from a randomly sampled camera view [S1].
5. **Filtering:** Apply the chosen image filter $F$ to the rendered normal map to obtain $\mathbf{N}_{\text{filtered}} = F(\mathbf{N})$ [S1].
6. **Gradient Computation:** Compute the gradient as the difference between the filtered and rendered normal maps: $\nabla = F(\tilde{M}) - \tilde{M}$ [S1].
7. **Backpropagation:** Backpropagate the gradient through the differentiable renderer and TetWeave representation to update only the SH coefficients $\mathbf{c}_{l,m}$ [S1].
8. **Loss Calculation:** Compute a loss $L$ on the mask, depth map, and normal map compared to the reference mesh to ensure the generated shape remains close to the reference and does not degenerate [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_geometric_texture(tetweave_model, reference_mesh, image_filter, num_iterations, update_interval, learning_rate):
    # Step 1: Initial fit with degree 2 SH
    tetweave_model.fit_to_reference(reference_mesh, sh_degree=2)
    
    # Step 2: Fix point positions and SDF values
    tetweave_model.freeze_geometry()
    
    # Step 3: Set SH degree to 1 for refinement
    tetweave_model.set_sh_degree(1)
    
    for iteration in range(num_iterations):
        # Step 3: Periodically update reference
        if iteration % update_interval == 0:
            reference_mesh = tetweave_model.get_current_mesh()
        
        # Step 4: Render normal map from random camera
        camera = generate_random_camera_view()
        normal_map = tetweave_model.render_normal_map(camera)
        
        # Step 5: Apply image filter
        filtered_normal_map = image_filter(normal_map)
        
        # Step 6: Compute gradient
        gradient = filtered_normal_map - normal_map
        
        # Step 7 & 8: Backpropagate to update SH coefficients
        # Loss combines mask, depth, and normal map differences against reference [S1]
        loss = mean_squared_error(normal_map, reference_mesh.normal_map)
        # Depth and mask losses are computed via standard differentiable rasterization [G]
        loss.backward()
        
        # Step 7: Update SH coefficients via gradient descent [G]
        for l in range(tetweave_model.sh_degree + 1):
            for m in range(-l, l + 1):
                tetweave_model.sh_coefficients[l][m] -= learning_rate * gradient[l][m]
            
    return tetweave_model

def generate_random_camera_view():
    # Generate a random camera position and orientation [G]
    import math
    import random
    pos = [random.uniform(-1.0, 1.0) for _ in range(3)]
    rot = [random.uniform(0.0, 2 * math.pi) for _ in range(3)]
    return {"position": pos, "orientation": rot}

def mean_squared_error(a, b):
    # Standard element-wise squared difference and mean [G]
    return sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
```

**Parameters:**
- **SH Degree:** 2 for initial fitting, 1 for refinement [S1].
- **Image Filters:** Guided filter [He et al. 2013], L0-Smoothing [Xu et al. 2011], or K-means image quantization [MacQueen 1967] [S1].

**Pitfalls:**
- Adjusting SH coefficients primarily tilts normals to affect high-frequency details without deviating significantly from the reference shape [S1].
- Ensure the reference shape is updated periodically to avoid stagnation [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Efficiently generates high-frequency geometric textures without altering coarse geometry. Supports user-defined energies (e.g., CLIP loss, developability energy) via automatic differentiation [S1].
- **Limitations:** May not recover large-scale geometric changes. Performance depends on the quality of the initial fit and the choice of image filter [S1].
- **When to Use:** Geometric texture generation, photogrammetry refinement, artistic mesh editing [S1].
- **When Not to Use:** Not given in the sources.

## Background
This method is a pipeline stage within the TetWeave framework, which uses on-the-fly Delaunay tetrahedral grids for gradient-based mesh optimization [S1]. It builds on the Paparazzi method for geometric texture generation [Liu et al. 2018] and integrates with differentiable rendering frameworks like NVDiffRec [Munkberg et al. 2022] for photogrammetry [S1]. The approach leverages spherical harmonics to represent high-frequency details, allowing for efficient optimization via backpropagation [S1].

## Sources
[S1] TetWeave: Isosurface Extraction using On-The-Fly Delaunay Tetrahedral Grids for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2505.04590v2, fetched 2026-10-26
