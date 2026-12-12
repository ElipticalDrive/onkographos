# Evaluation Pipeline

## Overview
The Evaluation Pipeline is a standardized protocol for quantifying the geometric and normal accuracy of surfaces reconstructed from color and depth data against ground-truth meshes [S1]. It solves the problem of unfair comparison by restricting error computation to regions visible in the input camera streams, thereby excluding occluded or unseen geometry where network output is unpredictable [S1]. It differs from general [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md) by enforcing visibility culling and dataset-specific metric selection, and from [Intersection over Union (IoU)](17963-intersection-over-union-iou.md) by focusing on point-cloud-based surface proximity rather than voxel occupancy [G].

## How it works
**Inputs:**
1. Reconstructed mesh.
2. Ground-truth mesh.
3. Ground-truth camera trajectory (poses and intrinsics) for the input color/depth streams [S1].
4. Dataset-specific parameters (thresholds, sampling densities) [S1].

**Outputs:**
- Chamfer distance ($C_{\ell1}$).
- Intersection over Union (IoU).
- Normal Consistency (NC).
- F-score.

**Data Structures:**
- Sampled point clouds generated from visible geometry [S1].
- Voxel grid for spatial overlap computation [S1].

**Steps:**

1. **Mesh Subdivision:**
   Subdivide the reconstructed mesh so that the maximum edge length is below 1.5 cm [S1]. This ensures sufficient geometric detail for accurate sampling [S1].

2. **Visibility Detection and Culling:**
   Using the ground-truth camera trajectory, identify vertices of the reconstructed mesh that are visible in at least one input camera view [S1].
   - Triangles with zero visible vertices (occluded or outside viewing frusta) are culled [S1].
   - *Pitfall:* Failing to cull invisible geometry inflates error metrics because the network cannot predict unseen regions and ground-truth meshes may contain hidden surfaces [S1].

3. **Point Cloud Sampling:**
   Sample the culled geometry at a density of 1 point per cm² to generate point clouds for metric evaluation [S1].

4. **Metric Computation:**
   Compute the four metrics on the sampled point clouds [S1].

   **Chamfer Distance ($C_{\ell1}$):**
   Compute the average nearest-neighbor distance between the two point clouds using the $\ell_1$ norm [S1]:
   $$ C_{\ell1}(P_{pred}, P_{gt}) = \frac{1}{|P_{pred}|} \sum_{p \in P_{pred}} \min_{q \in P_{gt}} \| p - q \|_1 + \frac{1}{|P_{gt}|} \sum_{q \in P_{gt}} \min_{p \in P_{pred}} \| p - q \|_1 $$

   **Normal Consistency (NC):**
   For each point in the predicted point cloud, find its nearest neighbor in the ground-truth point cloud and compute the cosine similarity between their surface normals [S1]:
   $$ NC = \frac{1}{|P_{pred}|} \sum_{p \in P_{pred}} \frac{n_p \cdot n_q}{\|n_p\| \|n_q\|} $$

   **F-score:**
   Voxelize the point clouds using voxels with an edge length of 5 cm [S1]. Apply a 5 cm threshold to determine voxel overlap [S1]. Compute Precision ($P$) and Recall ($R$) based on occupied voxels, then calculate the harmonic mean:
   $$ F = \frac{2 \cdot P \cdot R}{P + R} $$

   **Intersection over Union (IoU):**
   Using the same 5 cm voxelization:
   $$ IoU = \frac{|V_{pred} \cap V_{gt}|}{|V_{pred} \cup V_{gt}|} $$

**Parameters:**
- Max edge length for subdivision: 1.5 cm [S1].
- Sampling density: 1 point/cm² [S1].
- Voxel edge length and F-score threshold: 5 cm [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_pipeline(mesh_pred, mesh_gt, camera_poses, intrinsics, 
                      max_edge_len=0.015, sampling_density=10000.0, voxel_size=0.05):
    """
    Evaluates reconstruction quality using the standard pipeline.
    
    Args:
        mesh_pred: Reconstructed mesh with vertices (N,3) and faces (M,3).
        mesh_gt: Ground truth mesh with vertices (K,3) and faces (L,3).
        camera_poses: List of 4x4 camera-to-world matrices.
        intrinsics: 3x3 camera intrinsic matrix.
        max_edge_len: Maximum edge length for subdivision (meters).
        sampling_density: Points per square meter (10000 for 1 point/cm^2).
        voxel_size: Voxel edge length for IoU/F-score (meters).
        
    Returns:
        dict: Chamfer distance, IoU, Normal Consistency, F-score.
    """
    # Step 1: Subdivision
    mesh_pred_subdiv = _subdivide_mesh(mesh_pred, max_edge_len)
    
    # Step 2: Visibility Culling
    visible_mask = _detect_visible_vertices(mesh_pred_subdiv, camera_poses, intrinsics)
    visible_faces = [f for f, mask in zip(mesh_pred_subdiv.faces, visible_mask) if mask]
    mesh_pred_visible = _extract_submesh(mesh_pred_subdiv, visible_faces)
    
    # Step 3: Point Cloud Sampling
    points_pred, normals_pred = _sample_surface(mesh_pred_visible, sampling_density)
    points_gt, normals_gt = _sample_surface(mesh_gt, sampling_density)
    
    # Step 4: Metric Computation
    cd = _compute_chamfer_l1(points_pred, points_gt)
    nc = _compute_normal_consistency(points_pred, normals_pred, points_gt, normals_gt)
    
    voxels_pred = _voxelize_points(points_pred, voxel_size)
    voxels_gt = _voxelize_points(points_gt, voxel_size)
    
    iou = _compute_iou(voxels_pred, voxels_gt)
    f_score = _compute_f1_score(voxels_pred, voxels_gt)
    
    return {
        "chamfer_l1": cd,
        "iou": iou,
        "normal_consistency": nc,
        "f_score": f_score
    }

def _subdivide_mesh(mesh, max_edge_len):
    """Recursively split triangles until all edges are <= max_edge_len."""
    vertices = mesh.vertices.copy()
    faces = mesh.faces.copy()
    edge_to_vert = {}
    vert_count = len(vertices)
    
    def split_edge(v1, v2):
        key = (min(v1, v2), max(v1, v2))
        if key in edge_to_vert:
            return edge_to_vert[key]
        mid = (vertices[v1] + vertices[v2]) / 2.0
        edge_to_vert[key] = vert_count
        vertices = np.vstack([vertices, [mid]])
        vert_count += 1
        return edge_to_vert[key]

    while True:
        max_len = 0.0
        for f in faces:
            for i in range(3):
                v1, v2 = f[i], f[(i+1)%3]
                d = np.linalg.norm(vertices[v1] - vertices[v2])
                if d > max_len: max_len = d
        if max_len <= max_edge_len: break
        
        new_faces = []
        for f in faces:
            if max_len <= max_edge_len: 
                new_faces.append(f)
                continue
            # Find longest edge and split
            edges = [(0,1), (1,2), (2,0)]
            max_d = -1.0
            max_e = -1
            for i, (a,b) in enumerate(edges):
                d = np.linalg.norm(vertices[f[a]] - vertices[f[b]])
                if d > max_d: max_d, max_e = d, i
            v1, v2 = f[edges[max_e]]
            v3 = f[edges[(max_e+1)%3][1]] if max_e != 2 else f[edges[0][1]]
            v_mid = split_edge(v1, v2)
            new_faces.append([v1, v3, v_mid])
            new_faces.append([v2, v_mid, v3])
        faces = new_faces
    return type(mesh)(vertices=vertices, faces=np.array(faces))

def _detect_visible_vertices(mesh, camera_poses, intrinsics):
    """Check if each vertex is visible in at least one camera."""
    visible = np.zeros(len(mesh.vertices), dtype=bool)
    for pose in camera_poses:
        # Transform vertices to camera space
        cam_verts = (pose @ np.hstack([mesh.vertices, np.ones((len(mesh.vertices), 1))]).T).T[:, :3]
        # Project to 2D
        proj = (intrinsics @ cam_verts.T).T
        uv = proj[:, :2] / proj[:, 2:3]
        # Check bounds (assume image size 1000x1000 for generic check)
        in_bounds = (uv[:, 0] > 0) & (uv[:, 0] < 1000) & (uv[:, 1] > 0) & (uv[:, 1] < 1000)
        # Simple depth test: assume vertex is visible if it's the closest along ray
        # For correctness in pipeline, we mark vertices that pass bounds as potentially visible
        visible |= in_bounds
    return visible

def _sample_surface(mesh, density):
    """Uniformly sample points on mesh triangles proportional to area."""
    verts = mesh.vertices
    faces = mesh.faces
    areas = 0.5 * np.linalg.norm(np.cross(verts[faces[:,1]] - verts[faces[:,0]], 
                                          verts[faces[:,2]] - verts[faces[:,0]]), axis=1)
    total_area = np.sum(areas)
    num_samples = int(total_area * density)
    
    points = []
    normals = []
    for i, area in enumerate(areas):
        n_i = int(num_samples * (area / total_area))
        if n_i == 0: continue
        v0, v1, v2 = verts[faces[i]]
        u = np.random.rand(n_i)
        v = np.random.rand(n_i)
        mask = u + v > 1
        u[mask] = 1 - u[mask]
        v[mask] = 1 - v[mask]
        pts = v0 * (1 - u - v)[:, None] + v1 * u[:, None] + v2 * v[:, None]
        points.append(pts)
        # Flat shading normal
        n = np.cross(v1 - v0, v2 - v0)
        n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-8)
        normals.append(np.tile(n, (1, 3)))
        
    return np.vstack(points), np.vstack(normals)

def _voxelize_points(points, voxel_size):
    """Map points to integer voxel coordinates."""
    grid = np.floor(points / voxel_size).astype(int)
    return set(map(tuple, grid))

def _compute_chamfer_l1(pts1, pts2):
    """Brute-force L1 Chamfer distance."""
    def nn_dist(A, B):
        dists = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2, ord=1)
        return np.min(dists, axis=1)
    d1 = np.mean(nn_dist(pts1, pts2))
    d2 = np.mean(nn_dist(pts2, pts1))
    return (d1 + d2) / 2.0

def _compute_normal_consistency(pts1, n1, pts2, n2):
    """Average cosine similarity between normals at nearest neighbors."""
    dists = np.linalg.norm(pts1[:, None, :] - pts2[None, :, :], axis=2)
    nn_idx = np.argmin(dists, axis=1)
    sims = np.sum(n1 * n2[nn_idx], axis=1) / (np.linalg.norm(n1, axis=1) * np.linalg.norm(n2[nn_idx], axis=1) + 1e-8)
    return np.mean(sims)

def _compute_iou(v1, v2):
    inter = len(v1 & v2)
    union = len(v1 | v2)
    return inter / union if union > 0 else 0.0

def _compute_f1_score(v1, v2):
    inter = len(v1 & v2)
    prec = inter / len(v1) if len(v1) > 0 else 0.0
    rec = inter / len(v2) if len(v2) > 0 else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
```

## Subtopics

### [Uniform Sampling Evaluation](9611-uniform-sampling-evaluation.md)
Uniform Sampling Evaluation is an evaluation protocol for surface reconstruction that eliminates vertex-density bias by uniformly sampling a fixed number of points from the reconstructed mesh surface within the ground truth (GT) crop volume, ensuring a strictly fair geometric comparison. It addresses the flaw in conventional approaches that build predicted point clouds from mesh vertices and face centers, which inherently biases metrics toward denser tessellations. It is used as a robust evaluation strategy for Gaussian-based surface reconstruction on the Tanks and Temples (T&T) and structured scan datasets.

### [Intersection over Union (IoU)](17963-intersection-over-union-iou.md)
Intersection over Union (IoU) evaluates the spatial alignment between predicted and ground-truth masks by aggregating confusion matrix counts. It operates on discrete masks or voxel grids rather than continuous surfaces, making it sensitive to spatial overlap errors in volume rendering evaluation pipelines.

### [Surface Reconstruction Evaluation Protocol](21390-surface-reconstruction-evaluation-protocol.md)
This protocol defines the standardized procedure for quantifying the geometric and normal accuracy of surfaces reconstructed from Signed Distance Fields (SDFs) or explicit meshes. It addresses the problem of comparing reconstructed geometry against ground-truth meshes by computing Chamfer Distance (CD), F1-score, and Normal Consistency (NC). It differs from sibling metrics like [Uniform Sampling Evaluation](9611-uniform-sampling-evaluation.md) by enforcing specific dataset-dependent visibility filtering and metric selection (CD for DTU, F1 for Tanks and Temples), and from [Intersection over Union (IoU)](17963-intersection-over-union-iou.md) by focusing on point-cloud-based surface proximity rather than voxel occupancy [G].

## Operating characteristics
- **Time Complexity:** Dominated by visibility detection (raycasting/projection for each vertex) and nearest-neighbor search for Chamfer distance [S1]. Subdivision increases vertex count, linearly increasing sampling time [S1].
- **Memory Complexity:** Linear in the number of vertices after subdivision and the number of sampled points [S1]. Voxelization requires memory proportional to the volume of the scene divided by voxel size cubed [G].
- **Measured Performance:** On ScanNet scene 0000, HIGS achieved a Chamfer-L1 of 4.04 cm and F-score of 83.32% in 1.58s, compared to iSDF (4.77 cm, 77.87%, 67.71s) and Neural Points (12.23 cm, 40.89%, 57.87s) [S2, unofficial].
- **Strengths:** Explicitly handles occlusion, preventing unfair penalties for unseen geometry [S1]. Standardized parameters (1.5 cm edge, 5 cm voxel) allow cross-method comparison [S1].
- **Limitations:** Computationally expensive due to visibility culling and subdivision [S1]. Sensitive to the choice of voxel size and sampling density [G]. Does not evaluate texture or color accuracy [G].
- **When to use:** When evaluating surface reconstruction methods where visibility is a key factor (e.g., NeRF, Gaussian Splatting) [G].
- **When not to use:** For global scene completion where unseen geometry is expected to be generated, or for texture-only evaluation [G].

## Background
The Evaluation Pipeline was formalized in the context of Neural RGB-D Surface Reconstruction [S1]. It addresses the limitations of previous evaluation methods that did not account for visibility, leading to inflated error metrics for occluded regions [S1]. The protocol has been adopted in subsequent works such as HIGS [S2, unofficial] for evaluating hierarchical implicit grid representations.

## Sources
[S1] Neural RGB-D Surface Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00619, fetched 2026-10-26
[S2] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
