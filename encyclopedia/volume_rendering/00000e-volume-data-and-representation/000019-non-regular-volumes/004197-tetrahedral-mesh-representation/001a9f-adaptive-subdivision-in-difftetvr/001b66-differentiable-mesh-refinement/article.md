# Differentiable Mesh Refinement

Also called: Differentiable Surface Refinement, Gradient-based mesh refinement, Mesh refinement via differentiable rendering

## Overview
Differentiable Mesh Refinement is a technique that improves the geometric and appearance quality of an explicit triangular mesh extracted from a voxel grid by optimizing vertex positions and performing adaptive subdivision or simplification based on rendering error and normal consistency [S2, unofficial]. It solves the problem of rough surfaces and inefficient representation in initial meshes generated directly from volumetric density fields [S2, unofficial]. Unlike static meshing methods, it uses differentiable rendering to compute gradients with respect to vertex coordinates, allowing the mesh to adapt its resolution locally to complex geometry (via subdivision) or simplify in uniform regions (via decimation) [S2, unofficial]. It distinguishes itself from sibling methods like [Recursive Subdivision](1304-recursive-subdivision.md) by using gradient-based error metrics rather than fixed hierarchical rules, and from [3-root-2 Subdivision](6931-3-root-2-subdivision.md) by allowing both refinement and coarsening [S2, unofficial].

## How it works
**Inputs:**
- Initial voxel grid density field [S2, unofficial].
- Camera parameters (intrinsics, extrinsics) and training images [S2, unofficial].
- Hyperparameters: learning rate, refinement step count, max faces per batch, subdivision thresholds (percentiles), simplification thresholds (percentiles) [S1, unofficial][S2, unofficial].

**Outputs:**
- Refined explicit triangular mesh with optimized vertex positions and colors/appearance [S2, unofficial].

**Data Structures:**
- **Vertices ($V$):** Tensor of shape $(N_v, 3)$, stored as a trainable PyTorch parameter `torch.nn.Parameter` [S1, unofficial].
- **Faces ($F$):** Tensor of shape $(N_f, 3)$, indices into $V$.
- **Rendering Error ($E_{render}$):** Per-face scalar error, accumulated during differentiable rasterization [S2, unofficial].
- **Normal Angle ($A_{normal}$):** Per-face scalar, representing the angle between the face normal and its adjacent face normals [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization
v0 = marching_cubes(voxel_grid)  # Extract initial mesh from density field [S2, unofficial]
v = torch.nn.Parameter(v0.clone())  # Trainable vertex positions [S1, unofficial]
optimizer = optim.RMSprop([v], lr=1e-5)  # [S1, unofficial]

for step in range(refinement_steps):
    # 1. Differentiable Rasterization & Loss
    intersections, rendered_pixels = nvdiffrast.rasterize(v, faces, camera_params)  # [S2, unofficial]
    appearance = query_voxel_representation(intersections)  # [S2, unofficial]
    loss = compute_rendering_loss(rendered_pixels, ground_truth)  # [S2, unofficial]
    loss.backward()
    optimizer.step()

    # 2. Metric Tracking
    E_render = track_face_rendering_error(intersections, loss)  # Per-face error [S2, unofficial]
    # Compute face normals
    face_v1 = v[faces[:, 1]] - v[faces[:, 0]]
    face_v2 = v[faces[:, 2]] - v[faces[:, 1]]
    face_normal = torch.cross(face_v1, face_v2)
    face_normal = face_normal / (face_normal.norm(dim=1, keepdim=True) + 1e-10)  # [S1, unofficial]
    A_normal = compute_normal_angle_variance(face_normal, faces)  # [S2, unofficial]

    # 3. Adaptive Thresholds
    e_sub = percentile(E_render, 90)
    a_sub = percentile(A_normal, 95)
    e_dec = percentile(E_render, 50)
    a_dec = percentile(A_normal, 10)  # [S2, unofficial]

    # 4. Subdivision & Simplification (batched for memory)
    for face_batch in subsample_faces(faces, max_faces):  # [S1, unofficial]
        if E_render[face_batch] > e_sub or A_normal[face_batch] > a_sub:
            mid_point_subdivide(v, faces, face_batch)  # [S2, unofficial]
        elif E_render[face_batch] < e_dec or A_normal[face_batch] < a_dec:
            simplify_face(v, faces, face_batch)  # [S2, unofficial]
```

**Vertex Optimization Variant (Concurrent/Optional):**
When optimizing vertex positions directly via gradient descent against a neural scalar field [S1, unofficial]:
- Sample points on the triangle surface using a Dirichlet distribution: $\epsilon \sim \text{Dirichlet}((0.5, 0.5, 0.5))$ [S1, unofficial].
- Compute point position: $p = \sum_{i=0}^2 \epsilon_i v_i$ [S1, unofficial].
- Query the neural network for the scalar field value at $p$: $val = \sigma(\text{model.decode}(p, c).\text{logits})$ [S1, unofficial].
- Compute target normal via automatic differentiation: $n_{target} = -\nabla_p val$ [S1, unofficial].
- Compute loss: $L = \text{MSE}(val, \text{threshold}) + 0.01 \cdot \text{MSE}(\hat{n}, n_{target})$ [S1, unofficial].
- Update vertices: $\text{loss.backward()}$, $\text{optimizer.step()}$ [S1, unofficial].

**Parameters:**
- Learning rate: $10^{-5}$ [S1, unofficial].
- Subdivision percentiles: 90% for error, 95% for angle [S2, unofficial].
- Simplification percentiles: 50% for error, 10% for angle [S2, unofficial].
- Epsilon for normalization: $10^{-10}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Normalization of face normals requires a small epsilon to avoid division by zero for degenerate faces [S1, unofficial].
- **Memory:** Subdividing all faces at once can exceed GPU memory; batched processing is recommended [S1, unofficial].
- **Convergence:** The method is sensitive to the initialization of vertex offsets. Using Marching Cubes provides a reasonable starting point [S2, unofficial].
- **Threshold Stability:** Percentile-based thresholds adapt to the current state of the mesh, preventing over-subdivision in early training stages when errors are high globally [S2, unofficial].

## Subtopics

### [Mesh Refinement via Vertex Optimization](989-mesh-refinement-via-vertex-optimization.md)
Mesh Refinement via Vertex Optimization adjusts the vertex positions and colors of a template mesh to match input photographs or occupancy fields. It treats vertex coordinates as learnable parameters optimized via gradient descent to minimize reconstruction error. Unlike pose estimation, where each vertex influences many pixels, mesh optimization involves fewer pixels per vertex, making the method more sensitive to errors in image derivatives and requiring robust convergence strategies like multi-layer splatting. It distinguishes itself from sibling methods by directly optimizing the geometric vertices of a pre-existing template mesh rather than refining a grid or changing mesh connectivity.

### [SOAR-based Adaptive Refinement](10020-soar-based-adaptive-refinement.md)
SOAR-based Adaptive Refinement is a crack-free mesh generation scheme for adaptive subdivision of tetrahedral meshes. It solves the problem of maintaining geometric consistency during incremental refinement by storing object-space error terms and bounding spheres for "diamonds" (pairs of cousin patches). It sets itself apart from [Mesh Refinement via Vertex Optimization](989-mesh-refinement-via-vertex-optimization.md), [Topology Change Handling](21508-topology-change-handling.md), and [Adaptive Tensor Field Segmentation via Edge-Weighted Refinement](22287-adaptive-tensor-field-segmentation-via-edge-weighted-refinem.md) by enforcing a strict nesting hierarchy where parent error/sphere values dominate children and cousins agree on shared values, ensuring globally consistent refinement decisions without full mesh reconstruction.

### [Topology Change Handling](21508-topology-change-handling.md)
Topology Change Handling manages the blending and splitting of implicit surfaces in dynamic rendering by decoupling mechanical simulation from geometric representation. It detects topological changes on a high-resolution geometric mesh and applies corresponding modifications to a coarse mechanical mesh, enabling stable physics with finer visual detail. Unlike mass-spring systems that struggle with inverted elements, this method uses Finite Element Method (FEM) for mechanics and adaptive refinement for geometry.

### [Adaptive Tensor Field Segmentation via Edge-Weighted Refinement](22287-adaptive-tensor-field-segmentation-via-edge-weighted-refinem.md)
A topology-based segmentation method for visualizing 2D symmetric tensor fields that delineates cells of similar or dissimilar behavior based on directional and eigenvalue characteristics. It refines an initial topological pre-segmentation by merging (coarsening) or splitting (subdividing) cells using edge-weighted priority queues to maintain mesh validity and avoid hanging nodes. Unlike static segmentation, it offers focus+context visualization by adaptively adjusting resolution and accuracy thresholds.

### SubdivNet
SubdivNet performs a remeshing step to create a regular, hierarchical structure using self-parametrization [S3]. It enforces subdivision sequence connectivity to guarantee that every face is surrounded by exactly three adjacent faces, effectively creating a uniform mesh pyramid analogous to a 2D image pyramid [S3]. It defines a highly flexible mesh convolution operator that supports variable kernel sizes, strides, and dilations [S3]. Pooling and upsampling are implemented as uniform 4-to-1 face merging and 1-to-4 face splitting operations [S3].

### Quality-based Meshing
Quality-based Meshing identifies regions where mesh and voxel representations have comparable quality by calculating a conversion error field, allowing selective meshing of density fields [S2, unofficial]. It allocates rendering errors to spatial positions: for voxels, based on sampling weights; for mesh, at ray-surface intersections [S2, unofficial]. It accumulates errors in grids to calculate average voxel error $E_{voxel}$ and mesh error $E_{mesh}$ [S2, unofficial]. For contraction-based scenes, it defines a central region $[-0.5, 0.5]$ and the outside as background [S2, unofficial]. The conversion error is $E_{convert} = E_{mesh} - E_{voxel}$, calculated in regions where neither error is zero [S2, unofficial]. Voxels with $E_{convert} > e_{remove}$ in the background are removed, where $e_{remove} = \text{percentile}(E_{convert}, p_{remove})$ and $p_{remove}$ is typically 0.9 [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Provides high-quality surfaces with adaptive resolution, reducing memory usage in simple regions while maintaining detail in complex areas [S2, unofficial].
- **Strengths:** Automatic adaptation to geometry complexity; joint optimization of geometry and appearance; reduces roughness of initial Marching Cubes meshes [S2, unofficial].
- **Limitations:** Requires differentiable rendering infrastructure; sensitive to hyperparameters (thresholds, learning rate); may converge to local minima if initialization is poor [S2, unofficial].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Differentiable Mesh Refinement originates from the integration of differentiable rendering with explicit mesh representations [S2, unofficial]. It builds on earlier work such as NeRF2Mesh [S2, unofficial], which used differentiable rendering to optimize mesh appearance. The specific use of rendering error and normal angle percentiles for adaptive subdivision and simplification was introduced in the Voxel-Mesh Hybrid Representation for Real-Time View Synthesis [S2, unofficial]. The method leverages libraries like nvdiffrast [S2, unofficial] for efficient differentiable rasterization. It is used in view synthesis and 3D reconstruction tasks where a hybrid representation of voxels and meshes is beneficial [S2, unofficial].

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S2] Voxel-Mesh Hybrid Representation for Real-Time View Synthesis, https://doi.org/10.48550/arxiv.2403.06505, fetched 2026-10-26 (unofficial)
[S3] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
