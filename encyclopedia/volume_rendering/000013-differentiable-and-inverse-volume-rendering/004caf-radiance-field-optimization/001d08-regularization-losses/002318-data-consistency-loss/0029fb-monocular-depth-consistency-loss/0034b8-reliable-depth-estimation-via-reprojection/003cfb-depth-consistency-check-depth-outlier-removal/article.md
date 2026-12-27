# Depth Consistency Check / Depth Outlier Removal

Also called: Geometric Consistency Masking, Reprojection-based Depth Filtering

## Overview
Depth Consistency Check / Depth Outlier Removal filters noisy depth data by unprojecting depth maps to 3D space and reprojecting them into nearby views to verify geometric consistency [S1]. It sets itself apart from sibling methods like [Depth Supervision Loss (Laug)](8111-depth-supervision-loss-laug.md) by explicitly using reprojection-based geometric verification rather than direct photometric or feature-level consistency, and from [Multi-view Consistency Depth Filtering](12319-multi-view-consistency-depth-filtering.md) by focusing on pairwise reprojection errors to generate a binary consistency mask [S1, S2].

## How it works
**Inputs:**
- Depth map $D_i$ of a reference frame $i$ [S1].
- Camera projection matrix $\pi_i$ and inverse $\pi_i^{-1}$ for frame $i$ [G].
- Camera projection matrix $\pi_j$ for a nearby target frame $j$ [G].
- Depth map $D_j$ of the target frame $j$ [S1].
- Threshold $\sigma$ for absolute depth difference [S1].

**Outputs:**
- Geometric consistency mask $M_d$ of the same spatial dimensions as $D_i$ [S1].
- Filtered depth data (pixels where $M_d$ is false are removed or ignored) [S1].

**Data Structures:**
- $D_i, D_j$: 2D arrays of floating-point depth values [S1].
- $M_d$: 2D boolean array [S1].
- $\mathbf{u}_i$: Pixel coordinates $(u, v)$ in frame $i$ [S1].

**Steps:**
1. **Unproject:** Convert the depth map $D_i$ of frame $i$ into 3D points [S1]. For each pixel $\mathbf{u}_i$, compute the 3D point $\mathbf{X}_i = \pi_i^{-1}(\mathbf{u}_i, D_i(\mathbf{u}_i))$ [S1].
2. **Reproject:** Project the 3D point $\mathbf{X}_i$ into the coordinate system of a nearby view $j$ [S1]. Compute the projected pixel coordinates $\mathbf{u}_{i \to j} = \pi_j(\mathbf{X}_i)$ [S1].
3. **Sample Target Depth:** Retrieve the depth value $D_j(\mathbf{u}_{i \to j})$ from the target depth map $D_j$ at the projected coordinates [S1]. This is denoted as $D_{i \to j}$ [S1].
4. **Compare:** Calculate the absolute difference between the reprojected depth $D_{i \to j}$ and the actual depth $D_j$ at that location [S1].
5. **Mask:** Set $M_d(\mathbf{u}_i)$ to true if the absolute difference is less than the threshold $\sigma$, and false otherwise [S1].

**Formula:**
The geometric consistency mask $M_d$ is defined as [S1]:
$$ M_d = |D_{i \to j} - D_j| < \sigma $$
where:
- $D_{i \to j} = D_j(\pi_j \pi_i^{-1}(\mathbf{u}_i))$ is the reprojected depth [S1].
- $\mathbf{u}_i$ denotes pixel coordinates of the $i$-th frame [S1].
- $\sigma$ is the empirical threshold for the absolute depth difference [S1].

**Parameters:**
- $\sigma = 0.2$m: Empirical threshold for the absolute depth difference in reprojection [S1].

**Edge Cases and Pitfalls:**
- **Occlusions:** If the point is occluded in view $j$, the reprojected depth will likely differ significantly from $D_j$, causing the pixel to be filtered out [G]. This is intended behavior for removing outliers but may remove valid depth in occluded regions if not handled by multi-view consensus [G].
- **Precision:** Floating-point precision errors in unprojection/projection can cause small discrepancies [G]. The threshold $\sigma$ must account for these [G].
- **Boundary Conditions:** Pixels near the image border may project outside the valid range of the target view [G]. These should be handled by checking if $\mathbf{u}_{i \to j}$ is within the bounds of $D_j$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_consistency_check(D_i, pi_i_inv, pi_j, D_j, sigma):
    """
    Perform depth consistency check between frame i and frame j.
    Args:
        D_i: 2D list of floats, depth map of reference frame i [S1].
        pi_i_inv: Function, inverse projection matrix for frame i (pixel -> 3D) [G].
        pi_j: Function, projection matrix for frame j (3D -> pixel) [G].
        D_j: 2D list of floats, depth map of target frame j [S1].
        sigma: float, threshold for absolute depth difference in meters [S1].
    Returns:
        M_d: 2D list of booleans, geometric consistency mask [S1].
    """
    H = len(D_i)
    W = len(D_i[0])
    M_d = [[False] * W for _ in range(H)]

    for y in range(H):
        for x in range(W):
            depth_val = D_i[y][x]

            # Skip invalid depths (e.g., 0 or NaN) [G]
            if depth_val <= 0 or depth_val != depth_val:
                continue

            # Step 1: Unproject to 3D [S1]
            X_3D = pi_i_inv(x, y, depth_val)

            # Step 2: Reproject to target view j [S1]
            u_proj, v_proj = pi_j(X_3D)

            # Check if projected coordinates are within bounds of D_j [G]
            if 0 <= v_proj < H and 0 <= u_proj < W:
                # Step 3: Sample target depth [S1]
                D_reprojected = sample_depth(D_j, u_proj, v_proj)

                # Step 4 & 5: Compare and Mask [S1]
                if abs(D_reprojected - depth_val) < sigma:
                    M_d[y][x] = True
                else:
                    M_d[y][x] = False
            else:
                M_d[y][x] = False

    return M_d

def sample_depth(D, u, v):
    """Sample depth value at non-integer coordinates using bilinear interpolation [G]."""
    x0, y0 = int(u), int(v)
    x1, y1 = x0 + 1, y0 + 1
    dx, dy = u - x0, v - y0

    # Clamp coordinates to image bounds [G]
    x0 = max(0, min(x0, len(D[0]) - 1))
    x1 = max(0, min(x1, len(D[0]) - 1))
    y0 = max(0, min(y0, len(D) - 1))
    y1 = max(0, min(y1, len(D) - 1))

    d00 = D[y0][x0]
    d01 = D[y0][x1]
    d10 = D[y1][x0]
    d11 = D[y1][x1]

    d_top = d00 * (1 - dx) + d01 * dx
    d_bottom = d10 * (1 - dx) + d11 * dx
    return d_top * (1 - dy) + d_bottom * dy
```

## Subtopics

### [Probabilistic Depth Testing](11488-probabilistic-depth-testing.md)
Probabilistic Depth Testing is a method for resolving depth ambiguity in point-based neural rendering by determining the likelihood that points reprojected from a specific input view $n$ are closer to the camera than points from all other input views $m$ at a given pixel. It addresses the problem of "soft" point splatting, where point clouds lack the connectivity of meshes and noisy Multi-View Stereo (MVS) data makes hard visibility decisions unreliable, necessitating a soft resolution approach. Unlike sibling methods that may rely on hard filtering or simple reprojection confidence, this method explicitly models the depth distribution of splats using a mixture model to compute a continuous probability that view $n$ is the front-most source.

### [Reprojection Confidence Measurement](15150-reprojection-confidence-measurement.md)
Reprojection Confidence Measurement is a method to measure depth accuracy and locate outliers by warping pixels from source images to target images and comparing similarities. It solves the problem of wrong depth supervisions caused by moving objects, ill-posed views, and occlusions in neural rendering pipelines. It sets itself apart from sibling methods like [Probabilistic Depth Testing](11488-probabilistic-depth-testing.md) by explicitly using photometric and feature-level consistency of warped images rather than probabilistic depth distributions.

### Geometric Consistency Filtering
Geometric Consistency Filtering extends the basic reprojection check by requiring consistency across multiple source views [S2]. For each pixel $p$ in the reference view with depth $d_0$, it projects to a pixel $p_i$ in the $i$-th source view, retrieves depth $d_i$, and reprojects back to get $d_{reproj}$ at $p_{reproj}$ [S2]. The pixel is considered consistent with the $i$-th source view if $|p_{reproj} - p| < \delta$ and $|d_{reproj} - d_0|/d_0 < \varepsilon$ [S2]. The estimation is accepted as reliable only if it is consistent in at least $N_{geo}$ source views [S2]. Parameters: $\delta = 1$ (image space threshold), $\varepsilon = 0.01$ (depth consistency threshold), $N_{geo}$ (minimum number of consistent views) [S2].

### Depth-Based Validity Masking for EM Loss
This is a pre-training depth filtering step that identifies valid depth pixels by excluding a fixed invalid value, then computes median and maximum valid depths per camera [S3, unofficial]. It is used to prepare depth data for Expectation-Maximization (EM) loss calculations in Gaussian Splatting variants [S3, unofficial].

### Depth-map Baseline
A baseline method that synthesizes novel views by projecting fused depth information into the target camera, without explicit surface reconstruction [S4]. It uses the same camera poses and PatchMatch depth estimates as a mesh baseline [S4]. Conflicting samples are resolved through depth-consistency and visibility checks [S4]. A correspondence is accepted if reprojection displacement < 2 pixels and relative depth deviation < 1% [S4].

### Depth Normal Consistency Masking
This method filters out unreliable depth values by masking pixels where the depth surface normal deviates significantly from the camera view direction [S5, unofficial]. It computes the normalized view direction vector for each pixel, extracts the rendered depth normal, and calculates the angle between the view direction and the depth normal [S5, unofficial]. Pixels where the angle exceeds 80 degrees are masked out (depth values zeroed) [S5, unofficial]. Parameter: angle_threshold = 80.0 degrees [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of pixels in the depth map, assuming constant-time reprojection and sampling [G]. Multi-view consistency filtering increases complexity by a factor of the number of source views $V$ [S2].
- **Memory Complexity:** $O(N)$ to store the consistency mask and intermediate 3D points [G].
- **Measured Performance:** In EVolSplat, this method effectively removes "clear floaters" in unprojected point clouds [S1]. The threshold $\sigma = 0.2$m was found to be effective for urban scenes [S1].
- **Strengths:** Simple to implement, computationally efficient, effective at removing gross outliers and floaters [S1].
- **Limitations:** Relies on accurate camera poses and synchronized depth maps [G]. Fails in regions with significant parallax or occlusions if only a single view is used [G]. Sensitive to the choice of $\sigma$ [S1].
- **When to use:** When preprocessing depth maps for neural rendering or when filtering noisy point clouds [S1].
- **When not to use:** When high precision is required in occluded regions or when camera poses are inaccurate [G].

## Background
The method originates from the need to clean noisy depth data in neural rendering pipelines, particularly in Gaussian Splatting and MVS-based reconstruction [S1]. It was formalized in EVolSplat for efficient volume-based Gaussian Splatting for urban view synthesis [S1]. The concept of reprojection-based consistency is also used in VolRecon for generalizable multi-view reconstruction [S2] and in depth-map baselines for novel view synthesis [S4].

## Sources
[S1] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
[S2] VolRecon: Volume Rendering of Signed Ray Distance Functions for Generalizable Multi-View Reconstruction, https://doi.org/10.1109/cvpr52729.2023.01601, fetched 2026-10-26
[S3] oppo-us-research/SpacetimeGaussians, https://github.com/oppo-us-research/SpacetimeGaussians, fetched 2026-10-27 (unofficial)
[S4] High fidelity three dimensional reconstruction and interactive visualization of public art sculptures using neural radiance fields, https://link.springer.com/article/10.1007/s44163-026-02441-3, fetched 2026-10-26
[S5] zju3dv/PGSR, https://github.com/zju3dv/PGSR, fetched 2026-10-27 (unofficial)
