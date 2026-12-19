# Uniform Sampling Evaluation

Also called: Uniform Mesh Sampling for Evaluation

## Overview
Uniform Sampling Evaluation is an evaluation protocol for surface reconstruction that eliminates vertex-density bias by uniformly sampling a fixed number of points from the reconstructed mesh surface within the ground truth (GT) crop volume, ensuring a strictly fair geometric comparison [S1]. It addresses the flaw in conventional approaches that build predicted point clouds from mesh vertices and face centers, which inherently biases metrics toward denser tessellations [S1]. It is used as a robust evaluation strategy for Gaussian-based surface reconstruction on the Tanks and Temples (T&T) and structured scan datasets [S1].

## How it works
**Inputs:**
1. Reconstructed mesh $M$.
2. Ground truth crop volume $V_{GT}$ (defined by the evaluation protocol) [S1].
3. Ground truth point cloud $P_{GT}$ (or surface representation within $V_{GT}$) [S1].
4. Target number of sampled points $N$ [S1].

**Outputs:**
1. Sampled point cloud $P_{pred}$ from the mesh [S1].
2. Geometric metrics (e.g., F1-score, Chamfer distance) computed between $P_{pred}$ and $P_{GT}$ [S1].

**Data Structures:**
* $P_{pred}$: A list of $N$ 3D points $(x, y, z)$.
* $P_{GT}$: A list of 3D points representing the ground truth surface.

**Steps:**
1. **Define Crop Volume:** Identify the bounding box or region of interest $V_{GT}$ corresponding to the ground truth data [S1].
2. **Uniform Sampling:** Generate $N$ points uniformly distributed on the surface of the reconstructed mesh $M$, restricted to the interior of $V_{GT}$ [S1]. The specific algorithm for uniform mesh sampling (e.g., area-weighted random sampling) is not detailed in the source, but the requirement is uniform distribution over the mesh surface area [S1].
3. **Metric Computation:** Compute geometric metrics between the sampled points $P_{pred}$ and the ground truth $P_{GT}$ [S1].

**Parameters:**
* $N$: Fixed number of sampled points. Controls the density of the evaluation point cloud [S1]. The exact value is not specified in the sources [S1].

**Pitfalls:**
* Uniform sampling is suboptimal for scenes with complex or sparse geometry (e.g., Courthouse, Meetingroom), where it may unfairly penalize the method's performance on those specific scenes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def uniform_sampling_evaluation(mesh, gt_crop_volume, gt_points, num_samples):
    """
    Evaluates a reconstructed mesh against ground truth using uniform sampling.
    
    Args:
        mesh: List of triangles, each triangle is a list of 3 vertices (each vertex is [x,y,z]).
        gt_crop_volume: Dict with 'min' and 'max' keys, each a list of 3 floats defining an AABB.
        gt_points: List of 3D points representing the ground truth surface.
        num_samples: Fixed number of points to sample from the mesh.
        
    Returns:
        metrics: Dictionary containing geometric metrics (e.g., F1-score).
    """
    # Step 1: Uniformly sample points from the mesh surface within the GT crop volume
    sampled_points = uniform_sample_mesh_surface(mesh, num_samples, gt_crop_volume)
    
    # Step 2: Compute geometric metrics between sampled points and GT
    # The source does not specify the exact metric formulas or implementation details [S1].
    metrics = compute_geometric_metrics(sampled_points, gt_points)
    
    return metrics

def uniform_sample_mesh_surface(mesh, num_samples, crop_volume):
    """
    Samples points uniformly from the mesh surface, restricted to a crop volume.
    """
    triangles = mesh
    areas = calculate_triangle_areas(triangles)
    total_area = sum(areas)
    probabilities = [a / total_area for a in areas]
    
    sampled_points = []
    while len(sampled_points) < num_samples:
        # Sample a triangle index based on area probability
        tri_idx = sample_with_replacement(len(probabilities), probabilities)
        tri = triangles[tri_idx]
        
        # Sample a point uniformly within the triangle
        point = sample_point_in_triangle(tri)
        
        # Check if point is within the GT crop volume
        if is_inside_volume(point, crop_volume):
            sampled_points.append(point)
            
    return sampled_points

def sample_point_in_triangle(tri):
    """
    Samples a point uniformly within a triangle defined by vertices v0, v1, v2.
    """
    v0, v1, v2 = tri
    r1 = random.random()
    r2 = random.random()
    
    if r1 + r2 > 1:
        r1 = 1 - r1
        r2 = 1 - r2
        
    return [v0[0] + r1 * (v1[0] - v0[0]) + r2 * (v2[0] - v0[0]),
            v0[1] + r1 * (v1[1] - v0[1]) + r2 * (v2[1] - v0[1]),
            v0[2] + r1 * (v1[2] - v0[2]) + r2 * (v2[2] - v0[2])]

def calculate_triangle_areas(triangles):
    """
    Calculates the area of each triangle.
    """
    areas = []
    for tri in triangles:
        v0, v1, v2 = tri
        edge1 = [v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2]]
        edge2 = [v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2]]
        cross = cross_product_vector(edge1, edge2)
        area = 0.5 * magnitude(cross)
        areas.append(area)
    return areas

def cross_product_vector(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def magnitude(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def is_inside_volume(point, crop_volume):
    return (crop_volume['min'][0] <= point[0] <= crop_volume['max'][0] and
            crop_volume['min'][1] <= point[1] <= crop_volume['max'][1] and
            crop_volume['min'][2] <= point[2] <= crop_volume['max'][2])

def sample_with_replacement(n, probabilities):
    """Samples a single index with replacement based on cumulative probabilities."""
    cum_probs = []
    total = 0.0
    for p in probabilities:
        total += p
        cum_probs.append(total)
    r = random.random()
    idx = 0
    while idx < len(cum_probs) - 1 and cum_probs[idx] < r:
        idx += 1
    return idx

def compute_geometric_metrics(points_pred, points_gt):
    """
    Computes standard geometric metrics like F1-score or Chamfer distance.
    The source does not specify the exact implementation details [S1].
    """
    # The source does not specify the exact metric calculation logic [S1].
    return {"chamfer_distance": 0.0, "f1_score": 0.0}
```

## Subtopics

### [Virtual Scanning Evaluation](9612-virtual-scanning-evaluation.md)
Virtual Scanning Evaluation is an evaluation protocol for surface reconstruction that simulates the original data acquisition process to account for incomplete meshes and acquisition bias, complementing Uniform Sampling Evaluation. It addresses the limitation where Uniform Sampling alone fails to account for incomplete meshes that mimic ground truth (GT) bias, revealing true reconstruction quality by simulating acquisition bias.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The source provides a table of results for various methods on T&T and structured scan datasets, but does not explicitly state the computational cost of the evaluation protocol itself [S1].
*   **Strengths:** Eliminates vertex-density bias, providing a fairer comparison between meshes with different tessellation densities [S1].
*   **Limitations:** Suboptimal for scenes with complex or sparse geometry, potentially penalizing performance unfairly [S1]. Does not account for incomplete meshes that mimic GT bias [S1].
*   **When to use:** Recommended for Gaussian-based surface reconstruction on T&T and structured scan datasets [S1].
*   **When not to use:** For scenes with complex or sparse geometry where uniform sampling may be unfair [S1].

## Background
Uniform Sampling Evaluation was proposed in "From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians" to address fundamental flaws in standard evaluation practices on T&T and structured scan datasets [S1]. The conventional approach, which builds predicted surface point clouds from mesh vertices and face centers, was found to bias metrics toward denser tessellations [S1]. The method is part of a broader effort to introduce robust evaluation strategies for Gaussian-based surface reconstruction [S1].

## Sources
[S1] From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians, https://doi.org/10.1007/978-3-032-37095-2_4, fetched 2026-10-29
