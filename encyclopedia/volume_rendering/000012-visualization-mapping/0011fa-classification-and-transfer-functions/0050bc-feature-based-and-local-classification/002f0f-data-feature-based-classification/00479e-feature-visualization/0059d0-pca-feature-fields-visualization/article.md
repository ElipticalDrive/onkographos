# PCA Feature Fields Visualization
Also called: Feature Map Visualization, PCA Feature Visualization

## Overview
PCA Feature Fields Visualization maps continuous, frozen encoder features to RGB color space by projecting token features onto the first three principal components [S1, unofficial]. It solves the problem of visualizing high-dimensional latent representations in 3D scenes by reducing dimensionality while preserving structural coherence [S1, S2, unofficial]. Unlike standard RGB rendering, this method reveals semantic or geometric relationships within the feature space, distinguishing object parts from background noise [S2, unofficial].

## How it works
**Inputs:**
- Frozen encoder token features propagated to input primitives (e.g., 3D Gaussians) [S1, unofficial].
- A set of frames or views containing pixel-aligned feature vectors [S2, unofficial].

**Outputs:**
- RGB images where each pixel's color is derived from the projected features, though absolute colors are not comparable across different method-object pairs because PCA is fitted independently [S1, S2, unofficial].

**Data Structures:**
- **Feature Vectors:** For each primitive or pixel, a vector $\mathbf{f} \in \mathbb{R}^D$, where $D$ is the latent dimension [S1, S2, unofficial].
- **PCA Components:** A $3 \times D$ matrix $\mathbf{W}$ containing the top 3 eigenvectors of the feature covariance matrix [S1, S2, unofficial].

**Steps:**
1. **Feature Propagation:** Propagate frozen encoder token features to the input primitives [S1, unofficial].
2. **Collection:** Collect all pixel-aligned feature vectors across all frames for the given method-object pair [S1, S2, unofficial].
3. **PCA Fitting:** Fit Principal Component Analysis on the collected features, jointly across all frames but independently for each method-object pair [S1, S2, unofficial].
   - Compute the covariance matrix of the centered feature vectors.
   - Extract the top 3 eigenvectors corresponding to the largest eigenvalues [S1, S2, unofficial].
4. **Projection:** Project each feature vector $\mathbf{f}_i$ onto the first three principal components:
   $$ \mathbf{p}_i = \mathbf{W} (\mathbf{f}_i - \boldsymbol{\mu}) $$
   where $\mathbf{p}_i \in \mathbb{R}^3$ and $\boldsymbol{\mu}$ is the mean feature vector [S1, S2, unofficial].
5. **RGB Mapping:** Map the three components of $\mathbf{p}_i$ directly to the Red, Green, and Blue channels [S1, unofficial].
6. **Background Handling:** Fill background areas with low density with noise according to the feature sampling equation [S2, unofficial]. In latentSplat, this aligns with setting the background standard deviation to one [S2, unofficial].

**Parameters:**
- **Number of Components:** 3 (fixed for RGB visualization) [S1, S2, unofficial].
- **PCA Scope:** Independent per method-object pair, jointly across frames [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
- **Color Incomparability:** Absolute colors are not comparable across different panels or methods because PCA is fitted independently for each method-object pair [S1, unofficial]. Colors must be interpreted within each panel [S1, unofficial].
- **Background Noise:** Background areas with low density are filled with noise, which may appear as uniform or random patterns depending on the sampling equation [S2, unofficial].
- **Normalization:** In global embedding analysis, features are $\ell_2$-normalized before PCA, but for field visualization, direct projection is used [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pca_feature_fields_visualization(frozen_features, primitives, frames):
    """
    Visualize frozen encoder features using PCA.
    
    Args:
        frozen_features: List of feature vectors for each primitive/frame.
        primitives: List of primitives (e.g., Gaussians) with positions and densities.
        frames: List of frames/views to process.
        
    Returns:
        RGB images for each frame.
    """
    # Step 1 & 2: Propagate features and collect pixel-aligned vectors across all frames [S1, S2, unofficial]
    all_features = []
    frame_ranges = []
    for frame in frames:
        start_idx = len(all_features)
        for prim in primitives:
            if is_visible(prim, frame):
                all_features.append(frozen_features[prim.id])
        frame_ranges.append((start_idx, len(all_features)))
        
    # Step 3: Fit PCA independently per method-object pair [S1, unofficial]
    # Compute mean vector
    D = len(all_features[0])
    mean = [sum(f[j] for f in all_features) / len(all_features) for j in range(D)]
    
    # Center features
    centered = [[f[j] - mean[j] for j in range(D)] for f in all_features]
    
    # Compute covariance matrix and extract top 3 eigenvectors [G]
    cov = [[sum(centered[i][k] * centered[i][l] for i in range(len(centered))) / len(centered) for l in range(D)] for k in range(D)]
    eigenvalues, eigenvectors = standard_eig(cov)
    top_3 = [eigenvectors[:, i] for i in sorted(range(D), key=lambda k: eigenvalues[k], reverse=True)[:3]]
    
    # Step 4: Project features onto first three principal components [S1, unofficial]
    projected = [[sum(top_3[k][d] * centered[i][d] for d in range(D)) for k in range(3)] for i in range(len(centered))]
    
    # Step 5: Map to RGB channels [S1, unofficial]
    # Normalize to [0, 1] per channel
    mins = [min(p[k] for p in projected) for k in range(3)]
    maxs = [max(p[k] for p in projected) for k in range(3)]
    normalized = [[(p[k] - mins[k]) / (maxs[k] - mins[k] + 1e-8) for k in range(3)] for p in projected]
    
    # Reconstruct frame images and handle background [S2, unofficial]
    rgb_images = []
    for start, end in frame_ranges:
        frame_rgb = normalized[start:end]
        for i in range(start, end):
            if primitives[i].density < LOW_DENSITY_THRESHOLD:
                # Fill background with noise per feature sampling equation [S2, unofficial]
                frame_rgb[i - start] = [random.uniform(0, 1) for _ in range(3)]
        rgb_images.append(frame_rgb)
    return rgb_images
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Reveals coherent fields over extended structures and preserves variation between object parts [S1, unofficial]. Clearly separates background from foreground [S2, unofficial].
- **Limitations:** Colors are not comparable across different methods or objects due to independent PCA fitting [S1, unofficial]. Requires frozen encoder features, which may not be available in all pipelines [S1, S2, unofficial].
- **When to Use:** When visualizing high-dimensional latent features in 3D scenes to understand semantic or geometric structure [S1, S2, unofficial].
- **When Not to Use:** When absolute color consistency across different methods or objects is required [S1, unofficial].

## Background
- **Origin:** Introduced in Gaussian-JEPA [S1, unofficial] and latentSplat [S2, unofficial] for visualizing frozen encoder features in 3D Gaussian splats.
- **Development:** Used to analyze the quality of learned feature representations in novel view synthesis and 3D reconstruction tasks [S1, S2, unofficial].
- **Usage:** Applied in research on joint-embedding predictive learning and variational Gaussians for 3D scene representation [S1, S2, unofficial].

## Sources
[S1] Gaussian-JEPA: Joint-Embedding Predictive Learning for 3D Gaussian Splats, https://arxiv.org/abs/2608.15651v1, fetched 2026-10-26 (unofficial)
[S2] latentSplat, https://arxiv.org/abs/2403.16292, fetched 2026-10-27 (unofficial)
