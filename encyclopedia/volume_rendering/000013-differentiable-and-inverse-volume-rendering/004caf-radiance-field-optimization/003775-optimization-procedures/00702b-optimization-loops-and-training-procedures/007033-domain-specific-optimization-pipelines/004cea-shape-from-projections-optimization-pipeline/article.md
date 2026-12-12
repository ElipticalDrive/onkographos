# Shape-from-Projections Optimization Pipeline

Also called: run/ours.py main loop

## Overview
An iterative optimization pipeline that initializes a mesh, refines it through subdivision and mesh cleaning, runs differentiable rendering optimization, and saves results [S1, unofficial]. It addresses the problem of reconstructing 3D geometry from 2D projections by combining coarse geometric priors with fine-grained differentiable rasterization [S1, unofficial]. It sets itself apart from sibling methods like the Camera Group Optimization Pipeline by focusing specifically on mesh topology refinement and cleaning rather than just camera parameter estimation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Dataset path (`args.dataroot`), result path (`args.dresult`), number of coarse iterations (`args.niter0`), number of final iterations (`args.niter`), initial attenuation values (`args.nmu0`), regularization weights (`args.wlap`, `args.wflat`), and subdivision level (`args.subdiv`) [S1, unofficial].
- **Outputs:** Optimized mesh (vertices, faces, labels) and attenuation values (`mus`) saved to an HDF5 file [S1, unofficial].

**Data Structures:**
- `Model`: The differentiable renderer instance holding the current mesh state and parameters [S1, unofficial].
- `mus`: Vector of attenuation values associated with mesh primitives [S1, unofficial].
- Mesh: Defined by vertices, faces, and labels [S1, unofficial].

**Steps:**
1. **Load Dataset:** Read projection data and compute physical dimensions [S1, unofficial].
2. **Initialize Mesh:** Call `save_init_mesh` to create the initial mesh geometry [S1, unofficial].
3. **Coarse Refinement (if `args.niter0 > 0`):**
   a. Create a `Model` instance [S1, unofficial].
   b. Estimate and set initial `mu` values [S1, unofficial].
   c. Run `optimize.run` for `args.niter0` iterations [S1, unofficial].
   d. Extract vertices, faces, and labels from the optimized model [S1, unofficial].
   e. Update `mus` based on the extracted geometry [S1, unofficial].
   f. Save the subdivided mesh [S1, unofficial].
   g. Clean the mesh using `pymeshfix` with `max_iters=10` and `inner_loops=3` [S1, unofficial].
   h. Clean the mesh using the `manifold` tool, requiring the `outresolution` from the first refinement pass [S1, unofficial].
4. **Final Optimization:** Run `optimize.run` for `args.niter` iterations on the cleaned mesh [S1, unofficial].
5. **Save Results:** Write the final mesh and parameters to an HDF5 file [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def run_pipeline(args):
    # 1. Load Dataset
    dataset = load_dataset(args.dataroot)
    physical_dims = compute_physical_dimensions(dataset)
    
    # 2. Initialize Mesh
    mesh = save_init_mesh(physical_dims)
    
    # 3. Coarse Refinement
    if args.niter0 > 0:
        model = Model(mesh)
        mus = estimate_initial_mu(args.nmu0, mesh)
        
        # Run coarse optimization
        for i in range(args.niter0):
            loss = optimize.run(model, mus, dataset, args.wlap, args.wflat)
            # Internal optimization step
        
        # Extract and update
        vertices, faces, labels = extract_geometry(model)
        mus = update_mus(vertices, faces, labels, mus)
        
        # Save and clean
        save_subdivided_mesh(vertices, faces, labels, args.dresult)
        mesh = pymeshfix_clean(vertices, faces, max_iters=10, inner_loops=3)
        outresolution = get_outresolution_from_first_pass()
        mesh = manifold_clean(mesh, outresolution)
        
        # Update model with cleaned mesh
        model.update_mesh(mesh)
        
    # 4. Final Optimization
    for i in range(args.niter):
        optimize.run(model, mus, dataset, args.wlap, args.wflat)
        
    # 5. Save Results
    save_hdf5(model, mus, args.dresult)
```

**Parameters:**
- `args.niter0`: Number of coarse refinement iterations [S1, unofficial].
- `args.niter`: Number of final optimization iterations [S1, unofficial].
- `args.nmu0`: Initial attenuation values [S1, unofficial].
- `args.wlap`: Laplacian regularization weight [S1, unofficial].
- `args.wflat`: Flatness regularization weight [S1, unofficial].
- `args.subdiv`: Subdivision level for mesh refinement [S1, unofficial].

**Edge Cases and Pitfalls:**
- Mesh cleaning relies on external executables (`pymeshfix` and `manifold`) [S1, unofficial].
- The `manifold` tool requires the `outresolution` from the first refinement pass; missing this causes failure [S1, unofficial].
- `pymeshfix` parameters are fixed at `max_iters=10` and `inner_loops=3` [S1, unofficial].

## Subtopics

### [Differentiable Object Pose Optimization](17340-differentiable-object-pose-optimization.md)
This method refines the 6D pose and scale of segmented 3D objects by minimizing the discrepancy between rendered and observed image data. It addresses coarse pose initialization by optimizing object parameters directly in image space using differentiable rendering. It operates as a sub-component of the Shape-from-Projections Optimization Pipeline.

### Mesh Initialization via QEM Decimation
This variant takes a coarse geometric prior, such as a mesh decimated from a MobileNeRF output using QEM [S2, unofficial]. It initializes the DiffSoup optimization with this decimated mesh [S2, unofficial]. It iteratively prunes transparent primitives during optimization to obtain a clean triangle soup [S2, unofficial]. Training time with QEM initialization averages 8 minutes and 40 seconds [S2, unofficial]. Using QEM initialization achieves comparable reconstruction fidelity with drastically reduced triangle count and significantly less time than retraining MobileNeRF (which takes over 6 hours) [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Not given in the sources.

**Measured Performance:**
- With QEM initialization, training takes an average of 8 minutes and 40 seconds [S2, unofficial].
- MobileNeRF retraining takes over 6 hours [S2, unofficial].
- QEM initialization reduces triangle count from 159K/275K (MobileNeRF) to 15K [S2, unofficial].

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Drastically reduced triangle count and training time compared to retraining coarse priors like MobileNeRF [S2, unofficial]. Comparable or slightly higher PSNR scores across most scenes [S2, unofficial].
- **Limitations:** Relies on external mesh cleaning tools which may introduce dependencies or failure points [S1, unofficial]. Requires careful initialization of `mu` values [S1, unofficial].

**When to Use:**
- Use when a coarse geometric prior is available and computational efficiency is critical [S2, unofficial].
- Use when high-fidelity reconstruction with low triangle count is required [S2, unofficial].

**When Not to Use:**
- Not given in the sources.

## Background
The Shape-from-Projections Optimization Pipeline originates from the DiffSoup method [S2, unofficial]. It was developed to simplify radiance field representations by directly optimizing triangle soups [S2, unofficial]. The pipeline integrates differentiable rasterization with mesh cleaning techniques to achieve efficient 3D reconstruction [S1, unofficial]. It is used in scenarios where real-time rendering across diverse platforms is required [S2, unofficial].

## Sources
[S1] jakeoung/ShapeFromProjections, https://github.com/jakeoung/ShapeFromProjections, fetched 2026-10-26 (unofficial)
[S2] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
