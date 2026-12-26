# Differentiable Mesh Refinement

Also called: Differentiable Surface Refinement, Gradient-based mesh refinement, Mesh refinement via differentable rendering

## Overview
Differentiable Mesh Refinement improves the geometric fidelity and rendering quality of an explicit mesh extracted from a voxel grid by optimizing vertex positions and performing adaptive subdivision or simplification based on differentiable rendering errors and geometric normal angles [S2, unofficial]. It solves the problem of rough surfaces and inefficient resolution distribution in initial meshes derived from volumetric data [S2, unofficial]. Unlike static extraction methods, it uses gradient-based optimization to learn vertex offsets, and unlike pure grid-based refinement, it operates on explicit triangle connectivity, allowing for hybrid representations where mesh and voxel data coexist [S2, unofficial]. It builds on [Adaptive Subdivision in DiffTetVR](807-adaptive-subdivision-in-difftetvr.md) by providing the explicit mesh representation that can be further refined or hybridized [S2, unofficial].

## How it works
The method refines an explicit mesh by combining differentiable rasterization with geometric criteria (normal angles) to drive subdivision and decimation [S2, unofficial].

**Inputs and Outputs:**
- **Input:** Initial voxel grid density field, camera parameters (intrinsics, extrinsics), and a set of training images [S2, unofficial].
- **Output:** Refined mesh with optimized vertex positions and appearance, and optionally a hybrid voxel-mesh representation [S2, unofficial].

**Data Structures:**
- **Mesh:** Defined by vertex positions $V \in \mathbb{R}^{N_v \times 3}$ and face indices $F \in \mathbb{N}^{N_f \times 3}$ [S2, unofficial].
- **Trainable Parameters:** Vertex positions $V$ initialized as a PyTorch parameter from initial positions $V_0$ [S1, unofficial].
- **Error Tracking:** Per-face rendering error $E_{render}$ and per-face normal angle change $A_{normal}$ [S2, unofficial].

**Steps:**

1.  **Initialization:**
    - Extract an initial explicit mesh from the voxel grid density field using Marching Cubes [S2, unofficial]. Let the initial vertex positions be $V_0$ [S2, unofficial].
    - Initialize trainable vertex positions as a PyTorch parameter: $V = \text{torch.nn.Parameter}(V_0.\text{clone}())$ [S1, unofficial].
    - Initialize an optimizer (e.g., RMSprop) for $V$ [S1, unofficial]. Typical learning rate: $10^{-5}$ [S1, unofficial].

2.  **Differentiable Rasterization and Error Calculation:**
    - Perform differentiable rasterization on the mesh to obtain ray-surface intersections [S2, unofficial].
    - Query the voxel representation for appearance at these intersection positions [S2, unofficial].
    - Render the image and compare it with the ground truth image to compute the rendering loss [S2, unofficial].
    - Accumulate the rendering error $E_{render}$ for each face based on the rays intersecting it [S2, unofficial]. For voxels, errors are allocated based on sampling weights; for meshes, errors are recorded at ray-surface intersections [S2, unofficial].

3.  **Geometric Normal Calculation:**
    - For each face $f$ with vertices $v_0, v_1, v_2$, compute the face normal $n_f$:
      $$
      \begin{aligned}
      \vec{e}_1 &= v_1 - v_0 \\
      \vec{e}_2 &= v_2 - v_1 \\
      n_f &= \frac{\vec{e}_1 \times \vec{e}_2}{\|\vec{e}_1 \times \vec{e}_2\| + \epsilon}
      \end{aligned}
      $$
      where $\epsilon = 10^{-10}$ for numerical stability [S1, unofficial].
    - Compute the normal angle change $A_{normal}$ for each face as the angle between the current face normal and the normals of adjacent faces [S2, unofficial].
    - *Target Normal Calculation (Optional/Advanced):* If optimizing against a scalar field, sample points on the face using a Dirichlet distribution $\epsilon \sim \text{Dirichlet}((0.5, 0.5, 0.5))$ [S1, unofficial]. Compute face points $p = \sum v_i \epsilon_i$ [S1, unofficial]. Query the scalar field $S(p)$ and compute the target normal via automatic differentiation: $n_{target} = -\nabla S(p) / \|\nabla S(p)\|$ [S1, unofficial].

4.  **Vertex Optimization:**
    - Compute the loss function. A common formulation combines field value proximity and normal alignment [S1, unofficial]:
      $$
      \mathcal{L} = \underbrace{\text{MSE}(I_{rendered}, I_{gt})}_{\text{Rendering Loss}} + \lambda_{normal} \underbrace{\|n_f - n_{target}\|^2}_{\text{Normal Loss}}
      $$
      where $\lambda_{normal}$ is a weighting factor (e.g., 0.01) [S1, unofficial].
    - Backpropagate the loss through the differentiable rasterizer and mesh operations to update $V$ using the optimizer [S1, unofficial].

5.  **Adaptive Subdivision and Simplification:**
    - After a certain number of optimization steps (or iteratively), evaluate the refinement criteria for each face based on $E_{render}$ and $A_{normal}$ [S2, unofficial].
    - **Subdivision:** For faces where $E_{render} > e_{sub}$ or $A_{normal} > a_{sub}$, perform mid-point subdivision [S2, unofficial]. This increases face density in regions with high error or complex geometry [S2, unofficial].
    - **Simplification:** For faces where $E_{render} < e_{dec}$ or $A_{normal} < a_{dec}$, perform face simplification (decimation) [S2, unofficial]. This reduces memory usage in smooth regions [S2, unofficial].
    - **Thresholds:** The thresholds are typically set dynamically using percentiles of the current error/angle distributions [S2, unofficial]:
      $$
      \begin{aligned}
      e_{sub} &= \text{percentile}(E_{render}, 90) \\
      a_{sub} &= \text{percentile}(A_{normal}, 95) \\
      e_{dec} &= \text{percentile}(E_{render}, 50) \\
      a_{dec} &= \text{percentile}(A_{normal}, 10)
      \end{aligned}
      $$
      [S2, unofficial].
    - **Implementation Note:** To manage memory on small GPUs, subdivision and simplification operations are often performed in batches, subsampling faces (e.g., `refine_max_faces`) [S1, unofficial].

6.  **Hybrid Representation (Optional):**
    - Calculate the conversion error $E_{convert} = E_{mesh} - E_{voxel}$ in regions where neither error is zero [S2, unofficial].
    - Define a background region (e.g., outside $[-0.5, 0.5]$ for contraction-based scenes) [S2, unofficial].
    - Remove mesh faces corresponding to voxels with $E_{convert} > e_{remove}$ in the background, where $e_{remove} = \text{percentile}(E_{convert}, p_{remove})$ and $p_{remove}$ is typically 0.9 [S2, unofficial]. This retains the mesh only where it offers comparable or better quality than voxels [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as optim
import torch.autograd as autograd
import numpy as np

def extract_mesh(voxel_grid):
    """Extracts initial mesh faces F from voxel grid using Marching Cubes."""
    return voxel_grid.marching_cubes()

def sample_views(images, cameras, batch_size):
    """Randomly samples a batch of training views."""
    idx = torch.randint(0, len(images), (batch_size,))
    return images[idx], cameras[idx]

def rasterize_mesh(vertices, faces, cameras):
    """Performs differentiable rasterization to render images and record per-face ray hits."""
    # Standard differentiable rasterization call returning rendered image and face indices per ray
    rendered, face_hits = torch.ops.diff_render.rasterize(vertices, faces, cameras)
    return rendered, face_hits

def query_appearance(voxel_grid, hits):
    """Queries voxel/neural field for color/density at intersection points."""
    return voxel_grid.sample(hits)

def compute_face_normals(vertices, faces):
    """Computes geometric face normals with epsilon normalization."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v1
    normals = torch.cross(e1, e2)
    return normals / (torch.norm(normals, dim=1, keepdim=True) + 1e-10)

def compute_target_normals(vertices, faces, scalar_model, chunk_size=20000):
    """Computes target normals via Dirichlet sampling and autograd."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_vertices = torch.stack([v0, v1, v2], dim=1)
    eps = np.random.dirichlet((0.5, 0.5, 0.5), size=face_vertices.shape[0])
    face_points = (face_vertices * eps[:, :, None]).sum(dim=1)
    
    target_normals = []
    for i in range(0, len(face_points), chunk_size):
        chunk = face_points[i:i+chunk_size]
        values = torch.sigmoid(scalar_model.decode(chunk).logits)
        grad = autograd.grad(values.sum(), chunk, create_graph=True)[0]
        target_normals.append(-grad / (torch.norm(grad, dim=1, keepdim=True) + 1e-10))
    return torch.cat(target_normals, dim=0)

def accumulate_face_errors(rendered, gt, hits):
    """Accumulates rendering error per face based on ray hits."""
    errors = torch.mean((rendered - gt) ** 2, dim=-1)
    face_errors = torch.zeros(hits.shape[0]).scatter_add(0, hits, errors)
    return face_errors

def compute_normal_angles(normals, target_normals):
    """Computes angle change between current and target normals."""
    cos_angle = torch.sum(normals * target_normals, dim=1)
    return torch.acos(torch.clamp(cos_angle, -1.0, 1.0))

def mid_point_subdivision(vertices, faces, mask):
    """Performs mid-point subdivision on faces where mask is True."""
    new_vertices = vertices.clone()
    new_faces = faces.clone()
    edges = torch.cat([faces[mask][:, [0,1]], faces[mask][:, [1,2]], faces[mask][:, [2,0]]], dim=0)
    edges = torch.sort(edges, dim=1)[0]
    unique_edges, inverse = torch.unique(edges, dim=0, return_inverse=True)
    midpoints = (new_vertices[unique_edges[:, 0]] + new_vertices[unique_edges[:, 1]]) / 2
    new_vertices = torch.cat([new_vertices, midpoints], dim=0)
    # Reconstruct faces using new midpoint indices (simplified mapping)
    new_face_indices = torch.cat([
        faces[mask][:, [0,1,2]],
        faces[mask][:, [0, len(new_vertices)-len(unique_edges):len(new_vertices)-len(unique_edges)+1, len(new_vertices)-len(unique_edges)+1]],
        faces[mask][:, [1, len(new_vertices)-len(unique_edges)+1, len(new_vertices)-len(unique_edges)+2]],
        faces[mask][:, [2, len(new_vertices)-len(unique_edges)+2, len(new_vertices)-len(unique_edges)]]
    ], dim=0)
    return new_vertices, new_face_indices

def simplify_faces(vertices, faces, mask):
    # Sources do not specify the exact simplification algorithm.
    return vertices, faces

def differentiable_mesh_refinement(v0, voxel_grid, images, cameras, num_steps=100, batch_size=1):
    """
    Refines a mesh extracted from a voxel grid using differentiable rendering.
    """
    f0 = extract_mesh(voxel_grid)
    v = torch.nn.Parameter(v0.clone().float())
    optimizer = optim.RMSprop([v], lr=1e-5)
    
    for step in range(num_steps):
        optimizer.zero_grad()
        batch_images, batch_cameras = sample_views(images, cameras, batch_size)
        rendered_images, ray_hits = rasterize_mesh(v, f0, batch_cameras)
        colors = query_appearance(voxel_grid, ray_hits)
        
        loss_target = torch.mean((rendered_images - batch_images) ** 2)
        
        normals = compute_face_normals(v, f0)
        target_normals = compute_target_normals(v, f0, voxel_grid.model)
        loss_normal = torch.mean((normals - target_normals) ** 2)
        
        loss = loss_target + 0.01 * loss_normal
        loss.backward()
        optimizer.step()
        
        if step % 10 == 0 and step > 0:
            E_render = accumulate_face_errors(rendered_images, batch_images, ray_hits)
            A_normal = compute_normal_angles(normals, target_normals)
            
            e_sub = torch.quantile(E_render, 0.9)
            a_sub = torch.quantile(A_normal, 0.95)
            e_dec = torch.quantile(E_render, 0.5)
            a_dec = torch.quantile(A_normal, 0.1)
            
            sub_faces = (E_render > e_sub) | (A_normal > a_sub)
            if torch.any(sub_faces):
                v, f0 = mid_point_subdivision(v, f0, sub_faces)
                
            dec_faces = (E_render < e_dec) & (A_normal < a_dec)
            if torch.any(dec_faces):
                v, f0 = simplify_faces(v, f0, dec_faces)
                
    return v, f0
```

**Parameters:**
- **Learning Rate:** $10^{-5}$ (RMSprop) [S1, unofficial].
- **Subdivision Percentiles:** 90% for error, 95% for normal angle [S2, unofficial].
- **Simplification Percentiles:** 50% for error, 10% for normal angle [S2, unofficial].
- **Removal Percentile ($p_{remove}$):** 0.9 for hybrid representation background removal [S2, unofficial].
- **Normal Loss Weight:** 0.01 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Use epsilon ($10^{-10}$) in normal normalization to avoid division by zero [S1, unofficial].
- **Memory:** Subdivision can explode the number of faces. Use batched refinement (`refine_max_faces`) to manage GPU memory [S1, unofficial].
- **Boundaries:** Ensure ray intersections are correctly handled at mesh boundaries. Use padding (e.g., 0.1) when intersecting rays with the unit cube to avoid numerical issues [S1, unofficial].

## Subtopics

### [Mesh Refinement via Vertex Optimization](989-mesh-refinement-via-vertex-optimization.md)
Mesh Refinement via Vertex Optimization adjusts the vertex positions and colors of a template mesh to match input photographs or occupancy fields. It treats vertex coordinates as learnable parameters optimized via gradient descent to minimize reconstruction error. Unlike pose estimation, where each vertex influences many pixels, mesh optimization involves fewer pixels per vertex, making the method more sensitive to errors in image derivatives and requiring robust convergence strategies like multi-layer splatting. It distinguishes itself from sibling methods by directly optimizing the geometric vertices of a pre-existing template mesh rather than refining a grid or changing mesh connectivity.

### [SOAR-based Adaptive Refinement](10020-soar-based-adaptive-refinement.md)
SOAR-based Adaptive Refinement is a crack-free mesh generation scheme for adaptive subdivision of tetrahedral meshes. It solves the problem of maintaining geometric consistency during incremental refinement by storing object-space error terms and bounding spheres for "diamonds" (pairs of cousin patches). It sets itself apart from [Mesh Refinement via Vertex Optimization](989-mesh-refinement-via-vertex-optimization.md), [Topology Change Handling](21508-topology-change-handling.md), and [Adaptive Tensor Field Segmentation via Edge-Weighted Refinement](22287-adaptive-tensor-field-segmentation-via-edge-weighted-refinem.md) by enforcing a strict nesting hierarchy where parent error/sphere values dominate children and cousins agree on shared values, ensuring globally consistent refinement decisions without full mesh reconstruction.

### [Topology Change Handling](21508-topology-change-handling.md)
Topology Change Handling manages the blending and splitting of implicit surfaces by detecting topological changes on a high-resolution geometric mesh and applying corresponding modifications to a coarse mechanical mesh. The mechanical mesh is then used to regenerate the geometric representation.

### [Adaptive Tensor Field Segmentation via Edge-Weighted Refinement](22287-adaptive-tensor-field-segmentation-via-edge-weighted-refinem.md)
A topology-based segmentation method for visualizing 2D symmetric tensor fields that delineates cells of similar or dissimilar behavior based on directional and eigenvalue characteristics. It refines an initial topological pre-segmentation by merging (coarsening) or splitting (subdividing) cells using edge-weighted priority queues to maintain mesh validity and avoid hanging nodes. Unlike static segmentation, it offers focus+context visualization by adaptively adjusting resolution and accuracy thresholds.

### SubdivNet
SubdivNet is a method that performs a remeshing step to create a regular, hierarchical structure using self-parametrization [S3]. It enforces subdivision sequence connectivity to guarantee that every face is surrounded by exactly three adjacent faces, effectively creating a uniform mesh pyramid analogous to a 2D image pyramid [S3]. It defines a highly flexible mesh convolution operator that supports variable kernel sizes, strides, and dilations [S3]. It implements pooling and upsampling as uniform 4-to-1 face merging and 1-to-4 face splitting operations [S3].

### Quality-based Meshing
Quality-based Meshing is a method to identify regions where mesh and voxel representations have comparable quality by calculating a conversion error field, allowing selective meshing of density fields [S2, unofficial]. It allocates rendering errors to spatial positions: for voxels, based on sampling weights; for mesh, at ray-surface intersections [S2, unofficial]. It accumulates errors in grids to calculate average voxel error $E_{voxel}$ and mesh error $E_{mesh}$ [S2, unofficial]. It defines a background region for contraction-based scenes as the central region $[-0.5, 0.5]$, with the outside as background [S2, unofficial]. The conversion error is calculated as $E_{convert} = E_{mesh} - E_{voxel}$ in regions where neither error is zero [S2, unofficial]. Voxels with $E_{convert} > e_{remove}$ in the background are removed, where $e_{remove} = \text{percentile}(E_{convert}, p_{remove})$ and $p_{remove}$ is typically 0.9 [S2, unofficial].

## Operating characteristics
- **Scaling:** Scales with the number of training views and the complexity of the mesh. Batched refinement helps scale to larger meshes on limited GPU memory [S1, unofficial].
- **Strengths:** Improves rendering quality by smoothing rough surfaces. Reduces memory usage by simplifying smooth regions. Allows hybrid representations for efficiency [S2, unofficial].
- **Limitations:** Requires differentiable rasterization support. Sensitive to initialization. May introduce cracks if subdivision is not handled carefully, though SOAR-based methods address this for tetrahedral meshes [S1, unofficial].

## Background
Differentiable Mesh Refinement originates from the integration of differentiable rendering with traditional mesh processing techniques [S2, unofficial]. It builds on earlier work like NeRF2Mesh [14] (cited in [S2, unofficial]), which used differentiable rendering to optimize mesh appearance. The specific use of normal angles alongside rendering errors for adaptive subdivision was introduced in the Voxel-Mesh Hybrid Representation for Real-Time View Synthesis [S2, unofficial].

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S2] Voxel-Mesh Hybrid Representation for Real-Time View Synthesis, https://doi.org/10.48550/arxiv.2403.06505, fetched 2026-10-26 (unofficial)
[S3] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
