# RadSplat
## Overview
RadSplat is a hybrid 3D scene representation method that combines NeRF-level fidelity with 3DGS rendering speed [S3, unofficial]. It solves the initialization problem of standard 3DGS by generating a dense, topologically correct point cloud from a trained NeRF and converting it into Gaussians [S1, S2, unofficial]. Unlike raw SfM initialization, this approach circumvents topological pitfalls while achieving roughly 900 FPS [S1, S3, unofficial].
## How it works
**Inputs:** Sparse multi-view images [S1, unofficial].
**Outputs:** A set of pruned 3D Gaussians [S1, S2, unofficial].
**Data Structures:** Standard 3DGS Gaussian representation containing position, covariance, opacity, and spherical harmonics coefficients [G].
**Steps:**
1. Train a NeRF on the input images to learn the scene's implicit radiance field [G].
2. Sample the trained NeRF to generate a dense point cloud, circumventing topological pitfalls of raw SfM initialization [S1, unofficial].
3. Convert the extracted points into 3D Gaussians [S1, unofficial].
4. Evaluate the importance of each Gaussian across multiple views and prune those with low scores [S2, unofficial].
5. Render the pruned Gaussian set using the standard differentiable rasterization pipeline [G].
**Formulas:** Not given in the sources.
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rad_splat_init(images):
    # Step 1: Train NeRF on input images [G]
    nerf_model = optimize_nerf(images)
    # Step 2: Sample trained NeRF to generate dense point cloud [S1, unofficial]
    points = extract_dense_points(nerf_model)
    # Step 3: Convert points to 3D Gaussians [S1, unofficial]
    gaussians = initialize_gaussians(points)
    # Step 4: Prune Gaussians using multi-view importance score [S2, unofficial]
    scores = render_and_score(gaussians, images)
    gaussians = filter_gaussians(gaussians, scores)
    return gaussians

# Steps 1, 3, 4 use standard NeRF optimization, point-to-Gaussian conversion, and threshold filtering [G]
# Step 2 samples the implicit field [G]
# Step 4 computes importance across views [G]
```
## Operating characteristics
- **Performance:** Achieves roughly 900 FPS rendering [S3, unofficial].
- **Quality:** High fidelity comparable to NeRF [S3, unofficial].
- **Strengths:** Robust initialization, high rendering speed, topological correctness [S1, S3, unofficial].
## Background
RadSplat was introduced as a hybrid approach by Google, combining NeRF and 3DGS [S3, unofficial]. It addresses standard 3DGS initialization limitations by using a NeRF-derived point cloud [S1, S2, unofficial]. The method is cited in surveys on 3DGS rasterization and recent advances in radiance fields [S1, S2, unofficial].
## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S3] What Is a Radiance Field? A Complete Guide, https://radiancefields.com/what-is-a-radiance-field, fetched 2026-10-29 (unofficial)
