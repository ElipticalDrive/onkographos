# Shape-from-Projections Optimization Pipeline

Also called: run/ours.py main loop

## Overview
An iterative optimization pipeline that initializes a mesh, refines it through subdivision and mesh cleaning, runs differentiable rendering optimization, and saves results [S1, unofficial]. It builds on [Domain-Specific Optimization Pipelines](22012-domain-specific-optimization-pipelines.md) by decomposing the optimization into domain-specific stages with tailored loss functions and regularization [S1, unofficial].

## How it works
**Inputs:**
- Projection dataset (images and camera parameters) [S1, unofficial].
- Configuration arguments (`args`): `args.niter0` (coarse refinement iterations), `args.niter` (final optimization iterations), `args.nmu0` (initial attenuation values), `args.wlap` (Laplacian smoothing weight), `args.wflat` (flatness constraint weight), `args.subdiv` (subdivision level), `args.dataroot` (data path), `args.resroot` (result path), `args.cuda` (GPU device ID), `args.nmaterials` (number of materials) [S1, unofficial].

**Outputs:**
- Optimized mesh (vertices, faces, labels) and attenuation values (`mu`) saved to HDF5 [S1, unofficial].

**Data Structures:**
- `Model`: Encapsulates mesh geometry, differentiable rendering state, and material parameters [S1, unofficial].
- `mu`: Attenuation coefficients for materials [S1, unofficial].
- Mesh: Defined by vertices $V$, faces $F$, and material labels $L$ [S1, unofficial].

**Steps:**
1. **Initialization:** Load dataset and compute physical dimensions. Initialize mesh via `save_init_mesh`. Set initial attenuation values `mu` to `args.nmu0` [S1, unofficial].
2. **Coarse Refinement (if `args.niter0 > 0`):** Create `Model` instance. Estimate/set initial `mu`. Run `optimize.run` for `args.niter0` iterations. Extract vertices, faces, and labels from the optimized model. Update `mu` based on refined geometry. Save subdivided mesh. Clean mesh using external tools: `pymeshfix` (with `max_iters=10, inner_loops=3`) and `manifold` (requires `outresolution` from the first refinement pass) [S1, unofficial].
3. **Final Optimization:** Run `optimize.run` for `args.niter` iterations on the cleaned mesh, applying regularization weights `args.wlap` and `args.wflat` [S1, unofficial].
4. **Result Saving:** Save final vertices, faces, labels, and `mu` to HDF5 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def run_pipeline(args):
    # 1. Initialization
    dataset = read_projection_data(args.dataroot)  # Standard: parse projection images and camera parameters
    mesh = generate_initial_mesh(dataset)          # Standard: create base geometry from dataset physical dimensions
    mu = args.nmu0                                 # Initial attenuation coefficients

    # 2. Coarse Refinement
    if args.niter0 > 0:
        model = DifferentiableRenderer(mesh, mu, args)  # Standard: initialize differentiable rasterizer and optimizer
        for i in range(args.niter0):
            rendered = model.rasterize(dataset)         # Standard: project mesh to 2D projections
            loss = compute_loss(rendered, dataset, args.wlap, args.wflat)
            model.apply_gradients(loss)                 # Standard: optimizer step (e.g., Adam)
            mu = model.update_attenuation(rendered)     # Standard: update material attenuation values

        mesh = model.get_geometry()                     # Standard: extract vertices, faces, and labels
        save_mesh_to_disk(mesh, args.resroot)           # Standard: write subdivided mesh to file

        # Mesh Cleaning
        mesh = fix_topology_and_holes(mesh, max_iters=10, inner_loops=3)  # Standard: pymeshfix equivalent
        outresolution = compute_coarse_resolution(mesh) # Standard: derive resolution from first refinement pass
        mesh = enforce_manifold(mesh, outresolution)    # Standard: manifold equivalent

        model.mesh = mesh                               # Update renderer with cleaned mesh

    # 3. Final Optimization
    for i in range(args.niter):
        rendered = model.rasterize(dataset)
        loss = compute_loss(rendered, dataset, args.wlap, args.wflat)
        model.apply_gradients(loss)
        mu = model.update_attenuation(rendered)

    # 4. Save Results
    write_hdf5(model.vertices, model.faces, model.labels, mu, args.resroot)
```

**Parameters:**
- `args.niter0`: Coarse refinement iterations. Typical value: Not given in the sources. [G]
- `args.niter`: Final optimization iterations. Typical value: Not given in the sources. [G]
- `args.nmu0`: Initial attenuation values. Typical value: Not given in the sources. [G]
- `args.wlap`: Laplacian smoothing weight. Typical value: Not given in the sources. [G]
- `args.wflat`: Flatness constraint weight. Typical value: Not given in the sources. [G]
- `args.subdiv`: Subdivision level. Typical value: Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- `pymeshfix` uses fixed parameters `max_iters=10, inner_loops=3` [S1, unofficial].
- `manifold` requires `outresolution` from the first refinement pass, which must be correctly passed [S1, unofficial].

## Subtopics

### Mesh Initialization via QEM Decimation
This variant initializes the optimization with a coarse geometric prior obtained by decimating a MobileNeRF output using Quadratic Error Metrics (QEM) [S2]. It iteratively prunes transparent primitives during optimization to obtain a clean triangle soup [S2]. This approach achieves comparable reconstruction fidelity with drastically reduced triangle count and significantly less time (average 8 minutes and 40 seconds) than retraining MobileNeRF (over 6 hours) [S2]. It is chosen when a coarse geometric prior is available and computational efficiency is prioritized over random initialization [S2].

### [Differentiable Object Pose Optimization](17340-differentiable-object-pose-optimization.md)
This method refines the 6D pose and scale of segmented 3D objects by minimizing the discrepancy between rendered and observed image data. It addresses coarse pose initialization by optimizing object parameters directly in image space using differentiable rendering. It operates as a sub-component of the Shape-from-Projections Optimization Pipeline.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** With QEM initialization, training took an average of 8 minutes and 40 seconds [S2]. MobileNeRF retraining takes over 6 hours [S2].
- **Scaling:** Not given in the sources. [G]
- **Limitations:** Reliance on external mesh cleaning tools (`pymeshfix`, `manifold`) adds pipeline complexity [S1, unofficial].

## Background
The pipeline originates from the ShapeFromProjections repository [S1, unofficial] and integrates with differentiable rasterization methods for radiance field simplification [S2]. It was developed to address the need for efficient and high-fidelity 3D reconstruction from 2D projections, leveraging differentiable optimization [S1, unofficial][S2].

## Sources
[S1] jakeoung/ShapeFromProjections, https://github.com/jakeoung/ShapeFromProjections, fetched 2026-10-26 (unofficial)
[S2] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30
