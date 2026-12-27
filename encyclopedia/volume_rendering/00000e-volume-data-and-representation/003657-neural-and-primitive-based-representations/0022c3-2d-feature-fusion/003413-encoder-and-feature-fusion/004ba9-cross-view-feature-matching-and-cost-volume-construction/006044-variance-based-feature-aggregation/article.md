# Variance-based Feature Aggregation

Also called: SparseNeuS Geometry Encoding Volume Construction

## Overview
Variance-based Feature Aggregation constructs a 3D geometry encoding volume by projecting 2D features from multiple input views into a shared 3D space and fusing them using statistical variance as the consistency metric [S1].

## How it works
**Inputs:**
- Set of $N$ input images $\{I_i\}_{i=0}^{N-1}$ [S1].
- Camera parameters for each image $I_i$ [S1].
- A 2D feature extraction network to produce feature maps $\{F_i\}_{i=0}^{N-1}$ from $\{I_i\}_{i=0}^{N-1}$ [S1].
- A 3D bounding box defined by its vertices $v$ [S1].

**Outputs:**
- A geometry encoding volume $M$ [S1].

**Data Structures:**
- **Feature Maps ($F_i$):** 2D arrays extracted from input images [S1].
- **Cost Volume ($B$):** 3D volume where each voxel corresponds to a vertex $v$ of the bounding box, storing the computed variance value [S1].
- **Geometry Encoding Volume ($M$):** 3D volume resulting from sparse 3D CNN aggregation of $B$ [S1].

**Steps:**
1. **Feature Extraction:** Extract 2D feature maps $\{F_i\}_{i=0}^{N-1}$ from input images $\{I_i\}_{i=0}^{N-1}$ using a 2D feature extraction network [S1].
2. **Projection & Interpolation:** For each vertex $v$ of the bounding box and each view $i$: project $v$ onto the 2D feature map $F_i$ using camera parameters to obtain pixel location $\pi_i(v)$, then interpolate $F_i$ at $\pi_i(v)$ to obtain $F_i(v)$ [S1].
3. **Variance Calculation:** For each vertex $v$, compute the variance of the projected features across all $N$ views to form the cost volume $B$:
   $$ B(v) = \operatorname{Var}\left( \{F_i(v)\}_{i=0}^{N-1} \right) $$
   where $\operatorname{Var}$ computes the variance of the set of features $\{F_i(v)\}$ [S1].
4. **Aggregation:** Apply a sparse 3D CNN $\Psi$ to the cost volume $B$ to obtain the final geometry encoding volume $M$:
   $$ M = \Psi(B) $$
   [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def variance_based_feature_aggregation(images, camera_params, bounding_box_vertices, feature_extractor):
    """
    Construct geometry encoding volume using variance-based feature aggregation.
    """
    # Step 1: Extract 2D feature maps
    feature_maps = [feature_extractor(img) for img in images]
    N = len(images)
    cost_volume = {}

    # Step 2 & 3: Project, interpolate, and compute variance for each vertex
    for v in bounding_box_vertices:
        projected_features = []
        for i in range(N):
            # Standard pinhole projection: v_cam = R_i @ v + t_i; uv = K_i @ v_cam
            K, R, t = camera_params[i]
            v_homogeneous = list(v) + [1.0]
            v_cam = [sum(R[r][c] * v_homogeneous[c] for c in range(3)) + t[r] for r in range(3)]
            uv_homogeneous = [sum(K[r][c] * v_cam[c] for c in range(3)) for r in range(3)]
            u, y = uv_homogeneous[0] / uv_homogeneous[2], uv_homogeneous[1] / uv_homogeneous[2]

            # Bilinear interpolation of feature map Fi at (u, y)
            Fi = feature_maps[i]
            h, w, c = len(Fi), len(Fi[0]), len(Fi[0][0])
            u_clamped = max(0.5, min(u, w - 1.5))
            y_clamped = max(0.5, min(y, h - 1.5))
            u0, y0 = int(u_clamped), int(y_clamped)
            u1, y1 = u0 + 1, y0 + 1
            du, dy = u_clamped - u0, y_clamped - y0
            Fi_v = [(1 - du) * (1 - dy) * Fi[y0][u0][ch] + du * (1 - dy) * Fi[y0][u1][ch] + \
                    (1 - du) * dy * Fi[y1][u0][ch] + du * dy * Fi[y1][u1][ch] for ch in range(c)]
            projected_features.append(Fi_v)

        # Compute variance across views (per-channel)
        n_views = len(projected_features)
        mean_feat = [sum(f[ch] for f in projected_features) / n_views for ch in range(len(projected_features[0]))]
        var_feat = [sum((f[ch] - mean_feat[ch])**2 for f in projected_features) / n_views for ch in range(len(projected_features[0]))]
        cost_volume[v] = var_feat

    # Construct cost volume B (sparse representation)
    B = cost_volume

    # Step 4: Aggregate using sparse 3D CNN Ψ [S1].
    # Architecture details not given in the sources. [G]
    # M = sparse_3d_cnn(B)  # Placeholder for CNN forward pass
    M = B  # Placeholder assignment for syntactic validity
    return M
```

**Parameters:**
- $N$: Number of input views. Typical values not given in the sources. [G]
- Sparse 3D CNN $\Psi$: Architecture details not given in the sources. [G]

**Edge Cases and Pitfalls:**
- **Occlusion/Inconsistency:** High variance indicates photometric inconsistency or occlusion, which the method inherently handles by weighting or masking during subsequent CNN aggregation [S1].
- **Precision:** Interpolation accuracy directly affects feature quality [G].
- **Boundaries:** Vertices outside the frustum of any view yield missing features; standard practice is to mask or pad these locations [G].

## Subtopics

### [Feature Cost Volume Construction via Variance](24139-feature-cost-volume-construction-via-variance.md)
Constructs a multi-view feature cost volume by warping features from source views into a reference camera frustum and fusing them using statistical variance across views to measure photometric consistency. It differs from mean-based aggregation by using variance as the fusion metric, which inherently penalizes inconsistent features and highlights regions of high confidence or occlusion.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources. [G]
- **Strengths:** Inherently measures photometric consistency across views using variance [S1].
- **Limitations:** Not given in the sources. [G]
- **When to Use:** Not given in the sources. [G]
- **When Not to Use:** Not given in the sources. [G]

## Background
The method is used in SparseNeuS for geometry encoding volume construction [S1]. It builds on prior methods that use variance to build cost volumes [S1]. The resulting geometry encoding volume is subsequently used by an MLP to predict Signed Distance Functions (SDF) for surface representation [S1].

## Sources
[S1] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26
