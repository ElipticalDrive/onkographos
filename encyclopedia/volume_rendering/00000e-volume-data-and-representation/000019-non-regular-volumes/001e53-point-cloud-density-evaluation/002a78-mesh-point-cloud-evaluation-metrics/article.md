# Mesh/Point Cloud Evaluation Metrics

Also called: F-Score, F1 score, Mesh Evaluation Metrics

## Overview
Mesh/Point Cloud Evaluation Metrics quantify the geometric fidelity and normal consistency between a predicted surface (mesh or point cloud) and a ground-truth reference (mesh or point cloud) [S1, S2, S5, unofficial]. Unlike [Chamfer Distance](2446-chamfer-distance.md), which provides a single aggregate error value, this method computes a suite of bidirectional metrics including Accuracy, Completeness, Normal Correctness, and F-Score to provide a more comprehensive assessment of reconstruction quality [S2, S3, unofficial]. It differs from [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md) by focusing on proximity to ground truth rather than internal geometric regularity, and from [Evaluation Pipeline](9358-evaluation-pipeline.md) by providing the specific mathematical definitions for these point-cloud-based distances rather than enforcing visibility culling protocols [G].

## How it works
The method evaluates the similarity between a predicted mesh $M_{pred}$ and a target mesh $M_{tgt}$ (or point cloud) by sampling points proportional to surface area and measuring bidirectional distances and normal alignments [S2, unofficial].

### Inputs and Outputs
**Inputs:**
- `mesh_pred`: The predicted mesh (triangle mesh) [S2, unofficial].
- `mesh_tgt`: The ground-truth mesh or point cloud [S2, unofficial].
- `threshold`: Distance threshold for F-Score calculation (default: 0.05 meters) [S2, S5, unofficial].
- `num_points`: Number of points to sample from each mesh (default: 100,000) [S3, unofficial].
- `down_sample_res`: Voxel size for uniform downsampling if applied (optional) [S5, unofficial].
- `gt_bbx_mask_on`: Boolean flag to crop prediction to ground truth bounding box (optional) [S5, unofficial].

**Outputs:**
A dictionary containing:
- `Acc`: Accuracy (lower is better).
- `Comp`: Completeness (lower is better).
- `C-L1`: Chamfer L1 distance (lower is better).
- `NC`: Normal Correctness (higher is better).
- `F-score`: F1 score at threshold (higher is better) [S2, unofficial].

### Data Structures
- **KDTree**: A spatial index structure (e.g., `scipy.spatial.cKDTree`) used for efficient nearest-neighbor queries [S2, S3, unofficial].
- **Point Cloud**: An array of 3D coordinates $(x, y, z)$ and associated normals $(n_x, n_y, n_z)$ if available [S2, unofficial].

### Parameters
- `threshold`: Default 0.05 [S2, S5, unofficial].
- `f1_threshold`: Default 0.001 (used in some variants for finer granularity) [S3, unofficial].
- `num_points`: Default 100,000 [S3, unofficial].

### Steps
1. **Preprocessing**: If `gt_bbx_mask_on` is true, compute the minimal oriented bounding box of the target and crop the predicted mesh to this volume [S5, unofficial]. If `down_sample_res` is specified, uniformly downsample both meshes/point clouds to this voxel size [S5, unofficial].
2. **Sampling**: Sample points from `mesh_pred` proportional to face area. The number of samples $N_{pred}$ is derived from the mesh area: `area_pred = int(mesh_pred.area * 1e4)` [S2, unofficial]. Retrieve the face index for each sampled point to access the corresponding face normal [S2, unofficial]. Sample points from `mesh_tgt` similarly (or use existing point cloud) [S2, unofficial].
3. **Distance Computation**: Build a KDTree on the target points $P_{tgt}$ [S2, unofficial]. Query the nearest neighbor distance for each predicted point $p \in P_{pred}$ to find $d(p, P_{tgt})$ [S2, unofficial]. Build a KDTree on the predicted points $P_{pred}$ [S2, unofficial]. Query the nearest neighbor distance for each target point $q \in P_{tgt}$ to find $d(q, P_{pred})$ [S2, unofficial].
4. **Metric Calculation**:
   - **Accuracy**: Mean distance from predicted points to target: $\text{Acc} = \frac{1}{N_{pred}} \sum_{p \in P_{pred}} d(p, P_{tgt})$ [S2, S5, unofficial].
   - **Completeness**: Mean distance from target points to predicted: $\text{Comp} = \frac{1}{N_{tgt}} \sum_{q \in P_{tgt}} d(q, P_{pred})$ [S2, S5, unofficial].
   - **Chamfer L1**: $C_{L1} = 0.5 \times (\text{Acc} + \text{Comp})$ [S2, S5, unofficial].
   - **Chamfer L2**: Sources disagree on aggregation: [S2, unofficial] defines $C_{L2} = 0.5 \times (\text{Acc}^2 + \text{Comp}^2)$, while [S5, unofficial] uses $d_{L2} = \sqrt{0.5 \times (\overline{d_p^2} + \overline{d_r^2})}$ where $\overline{d_p^2}$ and $\overline{d_r^2}$ are mean squared distances.
   - **Normal Correctness**: $NC = 0.5 \times \text{completeness}_{norm} + 0.5 \times \text{accuracy}_{norm}$, computed as the average absolute dot product between aligned normals in both directions [S2, unofficial].
   - **Precision**: Percentage of predicted points within `threshold` of the target: $P = 100 \times \frac{1}{N_{pred}} \sum_{i=1}^{N_{pred}} \mathbb{I}(d_{p,i} < \text{threshold})$ [S5, unofficial].
   - **Recall**: Percentage of target points within `threshold` of the predicted: $R = 100 \times \frac{1}{N_{tgt}} \sum_{i=1}^{N_{tgt}} \mathbb{I}(d_{r,i} < \text{threshold})$ [S5, unofficial].
   - **F-Score**: $F = \frac{2 \times P \times R}{P + R}$ evaluated at threshold 0.05 [S1, S2, S5, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial import cKDTree

def evaluate_mesh(mesh_pred, mesh_tgt, threshold=0.05, num_points=100000):
    """
    Evaluate geometric and normal fidelity between predicted and target meshes.
    
    Args:
        mesh_pred: Object with .vertices, .faces, .area, .sample(), .face_normals
        mesh_tgt: Object with .vertices, .faces, .area, .sample(), .face_normals
        threshold: Distance threshold for F-Score
        num_points: Number of points to sample
        
    Returns:
        dict: Evaluation metrics
    """
    # 1. Sample points proportional to area
    # Scale area to integer sample count as per [S2, unofficial]
    area_pred = int(mesh_pred.area * 1e4)
    area_tgt = int(mesh_tgt.area * 1e4)
    
    # Sample points and indices proportional to area; implementation depends on mesh library [S2, unofficial]
    points_pred, idx_pred = mesh_pred.sample(area_pred, return_index=True)
    points_tgt, idx_tgt = mesh_tgt.sample(area_tgt, return_index=True)
    
    # 2. Retrieve and normalize normals
    normals_pred = mesh_pred.face_normals[idx_pred]
    normals_tgt = mesh_tgt.face_normals[idx_tgt]
    
    norms_pred = np.linalg.norm(normals_pred, axis=1, keepdims=True)
    norms_tgt = np.linalg.norm(normals_tgt, axis=1, keepdims=True)
    # Guard against zero-length normals [G]
    norms_pred = np.where(norms_pred > 0, normals_pred, 1.0)
    norms_tgt = np.where(norms_tgt > 0, normals_tgt, 1.0)
    normals_pred = normals_pred / norms_pred
    normals_tgt = normals_tgt / norms_tgt
    
    # 3. Build KDTree and query distances
    kdtree_tgt = cKDTree(points_tgt)
    dist_pred_to_tgt, idx_pred_to_tgt = kdtree_tgt.query(points_pred, k=1)
    
    kdtree_pred = cKDTree(points_pred)
    dist_tgt_to_pred, idx_tgt_to_pred = kdtree_pred.query(points_tgt, k=1)
    
    # 4. Compute Accuracy and Completeness
    acc = np.mean(dist_pred_to_tgt)
    comp = np.mean(dist_tgt_to_pred)
    
    # 5. Compute Chamfer Distances
    # L1
    c_l1 = 0.5 * (acc + comp)
    
    # L2 (using mean squared distances, standard Euclidean aggregation [S5, unofficial]; alternative without sqrt exists [S2, unofficial])
    mean_sq_pred = np.mean(dist_pred_to_tgt**2)
    mean_sq_tgt = np.mean(dist_tgt_to_pred**2)
    c_l2 = np.sqrt(0.5 * (mean_sq_pred + mean_sq_tgt))
    
    # 6. Compute Normal Correctness
    # Dot product of normals for predicted points -> target neighbors
    normals_pred_aligned = normals_tgt[idx_pred_to_tgt]
    dot_prod_pred = np.abs(np.sum(normals_pred * normals_pred_aligned, axis=1))
    
    # Dot product of normals for target points -> predicted neighbors
    normals_tgt_aligned = normals_pred[idx_tgt_to_pred]
    dot_prod_tgt = np.abs(np.sum(normals_tgt * normals_tgt_aligned, axis=1))
    
    nc = 0.5 * np.mean(dot_prod_pred) + 0.5 * np.mean(dot_prod_tgt)
    
    # 7. Compute F-Score
    # Precision: fraction of pred points within threshold of tgt
    precision = 100.0 * np.sum(dist_pred_to_tgt < threshold) / len(dist_pred_to_tgt)
    
    # Recall: fraction of tgt points within threshold of pred
    recall = 100.0 * np.sum(dist_tgt_to_pred < threshold) / len(dist_tgt_to_pred)
    
    if precision + recall == 0:
        f_score = 0.0
    else:
        f_score = (2 * precision * recall) / (precision + recall)
        
    return {
        'Acc': acc,
        'Comp': comp,
        'C-L1': c_l1,
        'NC': nc,
        'F-score': f_score
    }
```

### Edge Cases and Pitfalls
- **Scale Sensitivity**: The `threshold` parameter is absolute (meters) [S5, unofficial].
- **Self-Intersections**: Standard point-cloud metrics do not detect self-intersections; use [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md) for that [S4, unofficial].
- **Degenerate Input**: If the predicted mesh has zero area or no vertices, the sampling step will fail [G].

## Subtopics

### [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md)
Mesh Quality Evaluation assesses the geometric regularity of triangular meshes, specifically penalizing long, skinny, or degenerate triangles in favor of well-shaped ones. It builds on [Mesh/Point Cloud Evaluation Metrics](4797-mesh-point-cloud-evaluation-metrics.md) by focusing on shape regularity rather than point-wise proximity to a ground truth.

### [Evaluation Pipeline](9358-evaluation-pipeline.md)
The Evaluation Pipeline is a standardized protocol for quantifying the geometric and normal accuracy of surfaces reconstructed from color and depth data against ground-truth meshes. It solves the problem of unfair comparison by restricting error computation to regions visible in the input camera streams, thereby excluding occluded or unseen geometry where network output is unpredictable. It differs from general [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md) by enforcing visibility culling and dataset-specific metric selection, and from [Intersection over Union (IoU)](17963-intersection-over-union-iou.md) by focusing on point-cloud-based surface proximity rather than voxel occupancy [G].

### [Evaluation Metrics](9899-evaluation-metrics.md)
Evaluation Metrics provide a quantitative framework to assess the visual fidelity, 3D structural coherence, and semantic alignment of rendered volume data against ground truth or human perception. Unlike qualitative inspection, these metrics compute numerical scores—such as Mean Squared Error (MSE), Peak Signal-to-Noise Ratio (PSNR), and Structural Similarity Index (SSIM)—to objectively compare rendered images with reference data, while Chamfer Distance compares extracted isosurfaces. They are distinct from [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md) which focuses on geometric topology, and [Reference-free Image Quality Metrics](15295-reference-free-image-quality-metrics.md) which operate without ground truth.

### [Cloud-to-Mesh Accuracy Metrics](10560-cloud-to-mesh-accuracy-metrics.md)
Cloud-to-Mesh (C2M) Accuracy Metrics quantify the geometric fidelity of a reconstructed point cloud by measuring the Euclidean distance from each point in the cloud to the nearest facet of a ground truth mesh. The method computes displacements between each point in the compared point cloud and the nearest facet in the reference mesh. It provides statistical measures of how dispersed the data is in relation to the ground truth mesh.

### [SDF Consistency Metrics](13280-sdf-consistency-metrics.md)
SDF Consistency Metrics evaluate how closely a reconstructed mesh matches the trained Signed Distance Function (SDF) field by measuring the network's SDF output at points on the mesh surface and at its vertices. The method assesses the internal consistency of the implicit representation by computing statistical errors of the SDF values at these specific locations.

### [Evaluation Metrics for 3D Reconstruction](15306-evaluation-metrics-for-3d-reconstruction.md)
This method defines a comprehensive protocol for evaluating the geometric, photometric, and procedural quality of 3D reconstruction systems, particularly those involving Implicit Neural Representations (INRs) and SLAM. It addresses the need to quantify both static reconstruction fidelity and dynamic tracking performance. It distinguishes itself from [Mesh Quality Evaluation](8534-mesh-quality-evaluation.md) by focusing on point-cloud-based geometric distances and SLAM-specific trajectory errors, and from [Evaluation Pipeline](9358-evaluation-pipeline.md) by providing the specific mathematical definitions for accuracy, completeness, and photometric metrics.

### Shape Novelty Verification
To verify generated models are new shapes and not memorized training data, given a generated mesh, retrieve the most similar mesh in the training set by computing the Chamfer distance of point cloud samples from the generated mesh against all meshes in the training set [S4, unofficial].

## Operating characteristics
- **Performance**: Efficient for meshes with up to hundreds of thousands of points. Sampling reduces high-resolution meshes to a manageable point cloud size (e.g., 100k points) [S3, unofficial].
- **Strengths**: Provides a balanced view of accuracy (how close predicted points are to GT) and completeness (how well GT is covered by predicted points) [S2, unofficial]. Normal Correctness adds orientation fidelity [S2, unofficial].
- **Limitations**: Does not detect topological errors or self-intersections [S4, unofficial].
- **Time Complexity**: Not given in the sources. [G]
- **Memory Complexity**: Not given in the sources. [G]
- **When to use**: Not given in the sources. [G]

## Background
Originating from standard 3D reconstruction evaluation protocols, these metrics are widely used in benchmarks like Tanks and Temples, ScanNet, and Replica [S1, unofficial]. The F-Score and Chamfer Distance are standard measures for point cloud and mesh comparison [S1, S2, unofficial]. The metrics are applied in mesh generation pipelines to verify geometric and normal fidelity [S2, unofficial].

## Sources
[S1] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S2] maturk/dn-splatter, https://github.com/maturk/dn-splatter, fetched 2026-10-27 (unofficial)
[S3] AlexandreBinninger/TetWeave, https://github.com/AlexandreBinninger/TetWeave, fetched 2026-10-27 (unofficial)
[S4] Neural Volumetric Mesh Generator, https://arxiv.org/abs/2210.03158v1, fetched 2026-10-27 (unofficial)
[S5] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
