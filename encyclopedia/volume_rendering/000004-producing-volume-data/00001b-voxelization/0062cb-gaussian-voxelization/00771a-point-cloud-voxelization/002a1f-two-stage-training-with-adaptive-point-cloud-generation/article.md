# Two-stage training with adaptive point cloud generation

Also called: Adding extra points, Supplemental point cloud generation

## Overview
This method expands the scene representation for point cloud voxelization by generating a supplemental point cloud based on the bounding volume of existing points [S1]. It splits training into two stages, generating additional points after the first stage to enable denser sampling in the second [S2, unofficial].

## How it works
The method splits training into two stages [S2, unofficial]. Stage 1 trains on the initial ground truth points [S2, unofficial]. After Stage 1, a supplemental point cloud is generated to fill gaps and increase resolution [S2, unofficial]. Stage 2 trains on the combined dataset [S2, unofficial].

**Inputs:**
*   Initial point cloud $P_{init}$ with positions $Q$ and features [S2, unofficial].
*   Ground truth UDF function $D(\cdot)$ and its gradient $\nabla D(\cdot)$ [S2, unofficial].
*   Parameters: $c=1.1$ (stability constant), $N_{max}=200,000$ (maximum supplemental points cap), $low\_range$ (noise standard deviation scaling factor), $df\_filter$ (UDF threshold for surface proximity), $outlier$ (distance truncation threshold for outlier removal) [S1][S2, unofficial].

**Outputs:**
*   Combined point cloud $P_{combined} = P_{init} \cup P_{supp}$ used for Stage 2 training [S2, unofficial].

**Data Structures:**
*   $P_{init}$: List of points with position vectors $\mathbf{p} \in \mathbb{R}^3$.
*   $P_{supp}$: List of generated points.
*   KD-Tree: Built on $P_{combined}$ for efficient neighbor queries in Stage 2 [S2, unofficial][S3].

**Step 1: Calculate Supplemental Point Count** [S1].
Determine the number of supplemental points $N_p$ based on the bounding box volume of the initial point cloud [S1]:
$$ N_p = \min\left(\frac{\text{prod}(Q_{max} - Q_{min})}{c^3}, N_{max}\right) $$
where:
*   $Q_{max}, Q_{min} \in \mathbb{R}^3$ are the element-wise maximum and minimum coordinates of all points in $P_{init}$ [S1].
*   $\text{prod}(\cdot)$ returns the product of all values in the input vector [S1].
*   $c = 1.1$ [S1].
*   $N_{max} = 200,000$ [S1].

**Step 2: Generate Supplemental Points** [S2, unofficial].
Iteratively generate points until $N_p$ are collected [S2, unofficial]:
1.  **Sampling:** Sample candidate points $\mathbf{s}$ within the bounding volume defined by $Q_{min}$ and $Q_{max}$ [S2, unofficial].
2.  **Noise Injection:** Compute offsets and standard deviation [S2, unofficial]. Generate noise $\mathbf{n}$ with standard deviation scaled by $low\_range$ [S2, unofficial]. Add noise to initial positions or samples: $\mathbf{p}_{noisy} = \mathbf{p}_{base} + \mathbf{n}$ [S2, unofficial].
3.  **Distance Evaluation:** Compute the UDF value $D(\mathbf{p}_{noisy})$ and its gradient $\nabla D(\mathbf{p}_{noisy})$ at the noisy point [S2, unofficial].
4.  **Projection:** Project the sample to the surface using the gradient information [S2, unofficial].
5.  **Filtering:** Accept the point if $D(\mathbf{p}_{proj}) < df\_filter$ [S2, unofficial].
6.  **Repeat:** Continue until $N_p$ valid points are found [S2, unofficial].
7.  **Outlier Removal:** Concatenate generated points and remove any points where the distance to the nearest neighbor in $P_{init}$ exceeds $outlier$ [S2, unofficial].

**Step 3: Combine and Rebuild** [S2, unofficial].
1.  Concatenate $P_{init}$ and the filtered $P_{supp}$ to form $P_{combined}$ [S2, unofficial].
2.  Build a KD-Tree (e.g., `cKDTree`) on $P_{combined}$ [S2, unofficial].
3.  Update the dataset for Stage 2 training using $P_{combined}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def generate_supplemental_points(P_init, UDF_func, grad_UDF_func, N_max=200000, c=1.1, low_range=0.1, df_filter=0.01, outlier=0.05):
    # Step 1: Calculate N_p
    Q_min = [min(p[i] for p in P_init) for i in range(3)]
    Q_max = [max(p[i] for p in P_init) for i in range(3)]
    bbox_volume = 1.0
    for i in range(3):
        bbox_volume *= (Q_max[i] - Q_min[i])
    N_p = min(bbox_volume / (c ** 3), N_max)
    
    P_supp = []
    
    # Step 2: Generate points
    while len(P_supp) < N_p:
        # Sample candidate point in bounding box
        p_base = [random.uniform(Q_min[i], Q_max[i]) for i in range(3)]
        
        # Compute offsets and standard deviation [G]
        # Generate noise scaled by low_range
        noise = [random.gauss(0, low_range) for _ in range(3)]
        p_noisy = [p_base[i] + noise[i] for i in range(3)]
        
        # Compute UDF and Gradient
        d_val = UDF_func(p_noisy)
        grad_val = grad_UDF_func(p_noisy)
        
        # Project to surface [G]
        grad_norm = math.sqrt(sum(g**2 for g in grad_val))
        if grad_norm > 1e-8:
            p_proj = [p_noisy[i] - d_val * (grad_val[i] / grad_norm) for i in range(3)]
        else:
            continue
            
        # Filter by UDF threshold
        d_proj = UDF_func(p_proj)
        if d_proj < df_filter:
            P_supp.append(p_proj)
            
    # Step 3: Outlier removal and combine
    if len(P_supp) > 0:
        P_supp_filtered = []
        for p in P_supp:
            dists = [math.sqrt(sum((p[i] - q[i])**2 for i in range(3))) for q in P_init]
            if min(dists) < outlier:
                P_supp_filtered.append(p)
        P_combined = list(P_init) + P_supp_filtered
    else:
        P_combined = list(P_init)
        
    return P_combined
```

## Subtopics

### Point Cloud Optimization Process
An additional process applied before a training epoch to optimize point cloud structure by addressing outliers and holes [S3]. It defines defects as outliers and holes, pruning outliers by driving confidence to zero, and growing points to probe holes [S3]. The process applies one growing epoch to obtain grown points, prunes isolated points and points with confidence values lower than 0.1, and constructs K-D voxels with the adjusted point cloud [S3]. During the growing phase, all rays in the training dataset are evaluated at a special epoch; for each ray, the point far from any existing point with the highest volume density is selected as a candidate [S3]. Candidates with higher pixel rendering loss receive higher priority [S3]. A K-D tree-guided algorithm down-samples candidates by recursing to a pre-set voxel size, adding only the highest priority candidate per voxel while disregarding others in the same voxel [S3]. Growth is finalized by setting candidate features to interpolated features and confidence values to 0.5 [S3].

### Adaptive Up-sampling
Point cloud densification is triggered at fixed iteration intervals to increase discretization resolution [S4, unofficial]. The up-sampling interval is set to 10,000 iterations [S4, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The "Adding extra points" formula for supplemental point generation is introduced in the context of deblurring 3D Gaussian Splatting [S1]. The two-stage training with UDF-based generation is detailed in the DCx repository [S2, unofficial]. The concept of optimizing point clouds via pruning and growing is rooted in PointNeRF and adapted in NeuralEditor [S3]. Adaptive up-sampling intervals are noted in VORTSDF [S4, unofficial].

## Sources
[S1] Deblurring 3D Gaussian Splatting, https://doi.org/10.1007/978-3-031-73636-0_8, fetched 2026-10-26
[S2] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
[S3] NeuralEditor: Editing Neural Radiance Fields via Manipulating Point Clouds, https://doi.org/10.1109/cvpr52729.2023.01197, fetched 2026-10-26
[S4] WACV 2025 Open Access Repository, https://openaccess.thecvf.com/content/WACV2025/html/Thomas_VortSDF_3D_Modeling_with_Centroidal_Voronoi_Tesselation_on_Signed_Distance_WACV_2025_paper.html, fetched 2026-10-30 (unofficial)
