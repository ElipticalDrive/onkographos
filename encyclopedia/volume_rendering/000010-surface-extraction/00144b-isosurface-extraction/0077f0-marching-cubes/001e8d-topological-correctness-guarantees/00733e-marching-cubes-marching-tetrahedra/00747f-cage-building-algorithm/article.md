# Cage-Building Algorithm

Also called: Cage construction, Voxel grid extraction, automated cage-generation algorithm, render-reconstruct-simplify pipeline

## Overview

The Cage-Building Algorithm is an automated pipeline that generates a simple, tight, and artifact-free deformation cage enclosing a 3D Gaussian Splatting (3DGS) scene [S1, unofficial]. It solves the problem of creating a suitable proxy mesh for cage-based deformation by converting the scene into depth maps, reconstructing a solid voxel grid via Truncated Signed Distance Field (TSDF) integration, and simplifying it with a two-stage decimation process that enforces non-negative Mean Value Coordinates (MVCs) [S1, unofficial]. Unlike methods that treat the 3DGS scene directly as an opacity field, this approach extracts underlying geometry through a standardized render-reconstruct-simplify pipeline, making it robust against low-opacity floaters and applicable to both standard and non-volumetric 3DGS variants [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A trained 3DGS scene $S$ (or its variants) [S1, unofficial].
*   Configuration parameters:
    *   $n_r$: Number of evenly spaced rings for camera placement [S1, unofficial].
    *   $n_c$: Number of cameras placed per ring [S1, unofficial].
    *   $s$: Expand factor used to scale the bounding sphere radius [S1, unofficial].
    *   $\rho$: Regularization weight for MVC penalty optimization [S1, unofficial].
    *   A prescribed vertex count threshold for decimation termination (exact value not specified in sources) [S1, unofficial].

**Outputs:**
*   A simplified cage mesh $C$ that encloses the scene $S$ [S1, unofficial].

### Data Structures
*   **3DGS Scene $S$**: A collection of 3D Gaussians with mean positions and covariance matrices [G].
*   **Camera Array $A$**: A set of virtual camera poses with position, orientation, and intrinsics [S1, unofficial].
*   **Depth Maps $D$**: 2D images representing distance from the camera to the nearest surface point [S1, unofficial].
*   **TSDF Volume $F_{tsdf}$**: A 3D voxel grid storing truncated signed distance values [S1, unofficial].
*   **Voxel Grid $V$**: A binary occupancy grid representing the solid volume [S1, unofficial].
*   **Cage Mesh $C$**: A polygonal mesh defined by vertices and faces [S1, unofficial].

### Steps

1.  **Compute Expanded Bounding Sphere**
    Calculate the mean position of all Gaussian means in $S$:
    $$ \mathbf{m} = \frac{1}{|M|} \sum_{\mathbf{m}_i \in M} \mathbf{m}_i $$
    Calculate the maximum L2 distance from any Gaussian mean to $\mathbf{m}$:
    $$ r_{max} = \max_{\mathbf{m}_i \in M} \|\mathbf{m}_i - \mathbf{m}\|_2 $$
    Compute the radius $r$ for camera placement:
    $$ r = r_{max} \times s $$
    [S1, unofficial]

2.  **Generate Camera Array**
    Generate a set of cameras $A$ by placing $n_c$ cameras in $n_r$ evenly spaced rings on a sphere of radius $r$ centered at $\mathbf{m}$ [S1, unofficial]. Add cameras at the top and bottom poles of the sphere [S1, unofficial]. Orient all cameras to look toward the center $\mathbf{m}$ [S1, unofficial].

3.  **Render Depth Maps**
    Render depth images $D$ from the 3DGS scene $S$ using the generated cameras $A$ [S1, unofficial]. This produces a set of depth maps corresponding to each camera in $A$ [S1, unofficial].

4.  **Reconstruct Voxel Grid**
    *   **TSDF Integration**: Fuse the rendered depth maps $D$ and camera poses $A$ into a 3D volume using Truncated Signed Distance Field (TSDF) integration (e.g., KinectFusion algorithm) to obtain $F_{tsdf}$ [S1, unofficial].
    *   **Surface Extraction**: Extract surface voxels $V_s$ from $F_{tsdf}$ [S1, unofficial].
    *   **Clean Depth Rendering**: Re-render clean depth maps $D_{clean}$ from the T-SDF volume $F_{tsdf}$ using cameras $A$ [S1, unofficial].
    *   **Depth Carving**: Perform depth carving using $D_{clean}$ and $A$ to fill the interior and carve away empty space, yielding interior voxels $V_i$ [S1, unofficial].
    *   **Merge**: Merge $V_s$ and $V_i$ into a single voxel grid $V$ [S1, unofficial].

5.  **Smooth and Simplify**
    *   **Morphological Closing**: Apply a morphological closing operator (dilation followed by erosion) to $V$ to remove noise and details, producing a simplified solid volumetric shape $V_b$ [S1, unofficial].
    *   **Marching Cubes**: Apply the Marching Cubes algorithm to $V_b$ to extract a dense polygonal mesh $C_{raw}$ [S1, unofficial].
    *   **Bilateral Filtering**: Apply bilateral filtering to $C_{raw}$ to obtain a smoothed mesh $C_s$ [S1, unofficial].
    *   **Two-Stage Decimation**: Simplify $C_s$ using a constrained edge-collapse algorithm to produce the final cage $C$ [S1, unofficial].

### Two-Stage Decimation Details

The simplification process alternates between two stages until the vertex count falls below a prescribed threshold [S1, unofficial].

**Stage 1: Constrained QEM Edge Collapse**
*   Collapse edges using a constrained Quadric Error Metric (QEM) approach [S1, unofficial].
*   **Constraint**: Ensure the new vertex does not move to the wrong side of its neighboring faces [S1, unofficial]. Let $\mathbf{v}$ be the new vertex and $f$ be a neighboring face with outward normal $\mathbf{n}_f$ [S1, unofficial]. The constraint prevents local surface inversion during decimation [S1, unofficial].

**Stage 2: Refinement with MVC Penalty**
*   Optimize vertex positions to reduce negative Mean Value Coordinate (MVC) weights [S1, unofficial].
*   Minimize the loss function $L_{MVC}$ using gradient descent for a fixed number of iterations [S1, unofficial]:
    $$ L_{MVC} = L_{MVC\_penalty} + \rho L_{reg} $$
    where $\rho \ge 0$ is a regularization weight that anchors vertices near their pre-refinement positions to stabilize optimization [S1, unofficial].
*   Interleave Stage 1 and Stage 2: Collapse edges in Stage 1, then optimize positions in Stage 2, repeating until the target vertex count is reached [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cage_building_algorithm(scene_S, nr, nc, s, rho, threshold):
    # Step 1: Compute expanded bounding sphere
    M = [g.mean for g in scene_S.gaussians]
    m = sum(M) / len(M)
    r_max = max(l2_norm(g.mean - m) for g in M)
    r = r_max * s

    # Step 2: Generate camera array
    A = []
    for i in range(nr):
        theta = math.pi * (i + 0.5) / nr
        for j in range(nc):
            phi = 2 * math.pi * j / nc
            x = r * math.sin(theta) * math.cos(phi)
            y = r * math.sin(theta) * math.sin(phi)
            z = r * math.cos(theta)
            A.append(Camera(position=vec3(x, y, z)))
    A.append(Camera(position=vec3(0, 0, r)))
    A.append(Camera(position=vec3(0, 0, -r)))
    for cam in A:
        cam.look_at(m)

    # Step 3: Render depth maps
    D = [render_3dgs_depth(scene_S, cam) for cam in A]

    # Step 4: Reconstruct voxel grid
    F_tsdf = tsdf_fuse(D, A)
    Vs = extract_surface_voxels(F_tsdf)
    D_clean = render_tsdf_depth(F_tsdf, A)
    Vi = carve_interior(D_clean, A)
    V = merge_voxels(Vs, Vi)

    # Step 5: Smooth and simplify
    Vb = morphological_closing(V)
    Craw = marching_cubes(Vb)
    Cs = bilateral_filter_mesh(Craw)
    C = two_stage_decimation(Cs, rho, threshold)
    return C

def two_stage_decimation(mesh_Cs, rho, threshold):
    while len(mesh_Cs.vertices) > threshold:
        # Stage 1: Constrained QEM Edge Collapse
        mesh_Cs = constrained_qem_edge_collapse(mesh_Cs)
        # Stage 2: MVC Penalty Refinement
        mesh_Cs = optimize_mvc_penalty(mesh_Cs, rho)
    return mesh_Cs

# Helper definitions
def l2_norm(v):
    return math.sqrt(sum(c * c for c in v))

def vec3(x, y, z):
    return [x, y, z]

class Camera:
    def __init__(self, position):
        self.position = position
        self.look_dir = None
    def look_at(self, target):
        self.look_dir = [target[i] - self.position[i] for i in range(3)]

def render_3dgs_depth(scene_S, cam):
    # [G] Standard 3DGS rasterization: project each Gaussian to screen space,
    # compute depth, and write to depth buffer
    depth_buffer = [[0.0] * cam.width for _ in range(cam.height)]
    for g in scene_S.gaussians:
        depth = project_gaussian_to_depth(g, cam)
        write_to_depth_buffer(depth_buffer, depth, cam)
    return depth_buffer

def tsdf_fuse(depths, cameras):
    # [G] Standard TSDF integration: for each camera, raycast into 3D grid,
    # compute signed distance, truncate, and average across views
    grid = [[[0.0] * cam.resolution for _ in range(cam.resolution)] for _ in range(cam.resolution)]
    for depth_map, cam in zip(depths, cameras):
        raycast_and_update_tsdf(grid, depth_map, cam)
    return grid

def extract_surface_voxels(F_tsdf):
    # [G] Return list of voxels where TSDF value crosses zero
    return [v for v in F_tsdf if abs(F_tsdf[v]) < 1e-3]

def render_tsdf_depth(F_tsdf, cameras):
    # [G] Raymarch TSDF volume to produce clean depth maps
    return [raymarch_volume(F_tsdf, cam) for cam in cameras]

def carve_interior(D_clean, cameras):
    # [G] Raycast from cameras into volume, marking all voxels along rays as filled
    interior = set()
    for depth_map, cam in zip(D_clean, cameras):
        for ray in rays_from_depth_map(depth_map, cam):
            interior.update(mark_voxels_along_ray(ray))
    return interior

def merge_voxels(Vs, Vi):
    return Vs.union(Vi)

def morphological_closing(V):
    # [G] Dilation: mark voxel as filled if any neighbor is filled.
    # Erosion: mark voxel as filled only if all neighbors are filled.
    dilated = set()
    for v in V:
        dilated.add(v)
        dilated.update(neighbors(v))
    eroded = set()
    for v in dilated:
        if all(n in dilated for n in neighbors(v)):
            eroded.add(v)
    return eroded

def marching_cubes(V):
    # [G] Standard Marching Cubes lookup table algorithm extracting mesh from voxel grid
    return extract_mesh_from_voxels(V)

def bilateral_filter_mesh(Craw):
    # [G] Bilateral filtering: smooth vertex positions weighted by spatial and normal distance
    return smooth_mesh_with_bilateral_filter(Craw)

def constrained_qem_edge_collapse(mesh):
    # [G] Constrained QEM: evaluate edge collapse cost using quadric error metric,
    # enforce constraint for neighboring faces, collapse best edge
    return collapse_best_constrained_edge(mesh)

def optimize_mvc_penalty(mesh, rho):
    # [G] Gradient descent: compute MVC weights for each vertex,
    # adjust positions to minimize negative weights, add regularization rho * ||v - v_old||^2
    return gradient_descent_mvc_optimization(mesh, rho)
```

### Parameters
*   $n_r$: Number of evenly spaced rings for camera placement around the scene [S1, unofficial].
*   $n_c$: Number of cameras placed per ring [S1, unofficial].
*   $s$: Expand factor used to scale the bounding sphere radius for camera placement [S1, unofficial].
*   $\rho$: Regularization weight for MVC penalty optimization [S1, unofficial].

### Edge Cases and Pitfalls
*   **Noise and Floaters**: Rendering depth maps directly from 3DGS without TSDF integration can result in noise on the voxel grid (e.g., on the top of objects) due to low-opacity floaters [S1, unofficial].
*   **Porous Volumes**: Skipping the depth carving/filling step results in a porous and hollow voxel grid, which morphological closing cannot effectively remedy [S1, unofficial].
*   **Negative MVC Weights**: Standard constrained QEM may leave object vertices outside the cage, leading to negative MVC weights and deformation artifacts [S1, unofficial].
*   **Rotation Handling**: The algorithm currently copies spherical harmonics parameters for viewpoint-dependent color without accounting for the effect of rotation during deformation [S1, unofficial].

## Operating characteristics

*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Measured Performance**: On the LEGO scene, the two-stage method made 8.7% of MVC entries non-negative and reduced the magnitude of negative MVC values compared to standard QEM [S1, unofficial].
*   **Scaling**: The method is agnostic to the specifics of the underlying 3DGS representation, making it applicable to both standard 3DGS and non-volumetric variants [S1, unofficial].
*   **Strengths**: Robust geometry extraction; artifact-free deformations due to non-negative MVC enforcement; works across various scenes (e.g., vase, LEGO) [S1, unofficial].
*   **Limitations**: Does not account for rotation in spherical harmonics; point-based deformation is better suited for small deformations like facial expressions [S1, unofficial].

## Background

The Cage-Building Algorithm was introduced in the paper "GSDeformer: Direct Cage-based Deformation for 3D Gaussian Splatting" [S1, unofficial]. It builds on the concept of cage-based deformation, where a proxy mesh (cage) is used to deform a scene [S1, unofficial]. The algorithm addresses the limitations of previous methods that treated 3DGS as an opacity field, which were susceptible to artifacts from low-opacity floaters [S1, unofficial]. By using a render-reconstruct-simplify pipeline with TSDF integration and two-stage decimation, it provides a more robust and artifact-free solution for deforming 3DGS scenes [S1, unofficial].

## Sources

[S1] GSDeformer: Direct Cage-based Deformation for 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2405.15491, fetched 2026-10-30 (unofficial)
