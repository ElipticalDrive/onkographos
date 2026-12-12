# Two-stage Training for Deformable NeRF

Also called: Deformable NeRF Two-stage Training

## Overview
A training process designed to reduce GPU memory usage and enhance training speed by separating mesh initialization from refinement [S1]. It differs from single-stage training by first constructing a sparse, occupancy-aware coarse mesh and then refining it, whereas single-stage methods initialize with a dense, uniform grid regardless of scene occupancy [S1].

## How it works
The method optimizes a deformable neural radiance field represented by a recursively subdivided tetrahedral mesh [S1]. The training is split into two distinct phases to manage memory and computational load [S1].

### Inputs and Outputs
Inputs: Camera poses and images from a dataset (e.g., Synthetic NeRF, Tanks and Temples) [S1]. A unit cube bounding box for the scene [S1]. Hyperparameters: Grid spacing for initialization ($\delta = 0.02$), total subdivision levels ($L=6$), optimizer settings (Adam, $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-15}$), initial learning rate ($\eta = 1 \times 10^{-2}$), and cosine annealing schedule [S1]. Outputs: A refined tetrahedral mesh with associated neural field parameters (density, color, deformation fields) optimized for novel view synthesis [S1].

### Data Structures
The core data structure is a tetrahedral mesh [S1]. Vertices are defined in 3D space. Tetrahedra are defined by 4 vertex indices. The Subdivision Hierarchy is a tree structure where each tetrahedron can be subdivided into smaller tetrahedra up to level $L$ [S1]. The coefficient matrix $C$ relates barycentric coordinates across levels (derived in supplementary material of [S1]). The Occupancy Mask is a boolean array indicating which tetrahedra are retained [S1].

### Steps
1. Generate Initial Tetrahedralization: Apply the QuarTet algorithm to the unit cube with a grid spacing parameter of 0.02 [S1]. This creates a uniform tetrahedral mesh filling the cube [S1]. Result: A mesh with 17,933 vertices and 92,234 tetrahedra [S1].
2. Compute Occupancy: Use an occupancy mesh to determine which tetrahedra intersect with the object geometry [S1].
3. Prune Mesh: Retain only tetrahedra marked as occupied [S1]. Discard empty tetrahedra to minimize memory usage [S1]. Goal: Obtain a coarse tetrahedral mesh that roughly envelops the object [S1].
4. Initialize Subdivision: Start with the coarse mesh from Stage 1 [S1]. Set the total number of subdivision levels to $L=6$ for all scenes [S1].
5. Optimize: Perform gradient-based optimization (Adam) on the neural field parameters associated with the retained tetrahedra [S1]. The subdivision levels allow for higher resolution in areas requiring detail [S1]. The optimization is focused on refining the structure established in Stage 1 [S1].
6. Schedule: Use a cosine annealing learning rate schedule starting at $1 \times 10^{-2}$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def two_stage_training(dataset, scene_bbox_size=1.0, grid_spacing=0.02,
                       total_levels=6, lr=1e-2, beta1=0.9, beta2=0.999,
                       epsilon=1e-15, total_epochs=1000):
    # Stage 1: Coarse Initialization
    initial_mesh = quarTet_init(cube_size=scene_bbox_size, spacing=grid_spacing)
    occupancy_mask = compute_occupancy(initial_mesh, dataset)
    coarse_mesh = [t for i, t in enumerate(initial_mesh.tetrahedra) if occupancy_mask[i]]
    model = initialize_model(coarse_mesh, levels=total_levels)

    # Stage 2: Refined Optimization
    m = {p: [0.0] * len(p) for p in model.parameters()}
    v = {p: [0.0] * len(p) for p in model.parameters()}
    t = 0

    for epoch in range(total_epochs):
        current_lr = lr * 0.5 * (1 + math.cos(math.pi * epoch / total_epochs))
        rays = sample_rays(dataset)
        rendered_colors, depths = render_rays(model, rays)
        loss = compute_loss(rendered_colors, rays.gt_colors)
        grads = compute_gradients(model, loss)

        t += 1
        for p in model.parameters():
            for i in range(len(p)):
                m[p][i] = beta1 * m[p][i] + (1 - beta1) * grads[p][i]
                v[p][i] = beta2 * v[p][i] + (1 - beta2) * grads[p][i]**2
                m_hat = m[p][i] / (1 - beta1**t)
                v_hat = v[p][i] / (1 - beta2**t)
                p[i] -= current_lr * m_hat / (math.sqrt(v_hat) + epsilon)
    return model

def quarTet_init(cube_size, spacing):
    # Generates a uniform tetrahedral mesh filling a cube of given size
    # using the QuarTet algorithm with specified grid spacing.
    return Mesh(vertices=generate_grid(cube_size, spacing), connectivity=generate_tets())

def compute_occupancy(mesh, dataset):
    # Determines which tetrahedra intersect with object geometry
    # using an occupancy mesh or rendering pass.
    return [intersect_with_geometry(t, dataset) for t in mesh.tetrahedra]

def initialize_model(mesh, levels):
    # Initializes neural field parameters for the mesh up to subdivision level L.
    return Model(mesh=mesh, levels=levels, params=random_init())

def sample_rays(dataset):
    # Samples camera rays from the dataset for training.
    return dataset.sample_batch()

def render_rays(model, rays):
    # Renders rays through the subdivided tetrahedral mesh.
    return model.forward(rays)

def compute_loss(rendered, gt):
    # Computes reconstruction loss (e.g., MSE) between rendered and ground truth colors.
    return mean_squared_error(rendered, gt)

def compute_gradients(model, loss):
    # Computes gradients of the loss with respect to model parameters.
    return model.backward(loss)
```

### Parameters and Typical Values
Grid Spacing: 0.02 [S1]. Total Subdivision Levels: 6 for all scenes [S1]. Learning Rate: $1 \times 10^{-2}$ [S1]. Optimizer: Adam with $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-15}$ [S1].

### Edge Cases and Pitfalls
Occupancy Accuracy: If the occupancy mesh is inaccurate, Stage 1 may retain empty tetrahedra (wasting memory) or discard occupied ones (causing holes) [S1]. Memory Scaling: While two-stage training reduces memory, Stage 2 still requires significant resources for high subdivision levels [S1]. Degenerate Input: The method assumes the scene can be bounded by a unit cube [S1].

## Operating characteristics
Memory Usage: Significantly lower than single-stage training [S1]. On the Synthetic NeRF dataset, Stage 1 uses 5.34 GB and Stage 2 uses 2.70 GB, compared to 9.79 GB for single-stage training [S1]. Performance: Improves rendering quality [S1]. On the Tanks and Temples dataset, two-stage training achieves PSNR 29.09, SSIM 0.903, and LPIPS 0.124, compared to single-stage PSNR 28.01, SSIM 0.887, and LPIPS 0.155 [S1]. Speed: Enhances training speed by reducing the number of tetrahedra processed in the initial phase and focusing computation on relevant areas [S1]. Strengths: Memory efficiency, faster convergence, better handling of complex geometries via occupancy-aware pruning [S1]. Limitations: Requires an initial occupancy estimation step [S1]. Performance is sensitive to the grid spacing parameter and number of subdivision levels [S1].

## Background
Origin: Proposed in "Deformable NeRF using Recursively Subdivided Tetrahedra" [S1]. Context: Builds on Tetra-NeRF [16] and Instant-NGP [27] [S1]. It addresses the high memory cost of dense tetrahedral grids in deformable NeRFs [S1]. History: The method leverages the QuarTet algorithm [17] for mesh generation and integrates it with a multi-resolution subdivision hierarchy [S1].

## Sources
[S1] Deformable NeRF using Recursively Subdivided Tetrahedra, https://doi.org/10.1145/3664647.3681019, fetched 2026-10-26
