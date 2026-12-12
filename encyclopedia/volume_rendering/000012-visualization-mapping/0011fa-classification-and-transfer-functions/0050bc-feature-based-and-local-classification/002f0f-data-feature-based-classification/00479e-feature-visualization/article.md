# Feature Visualization
Also called: 3D PCA Feature Visualization
## Overview
Feature Visualization reduces high-dimensional feature maps to three dimensions using Principal Component Analysis (PCA) and maps the resulting components to RGB channels for visual inspection [S1]. It is used to inspect the semantic resolution and view consistency of features extracted by teacher networks in distillation pipelines [S1].
## How it works
**Inputs and Outputs:**
- Input: A 3D feature map from the first frame of training view images, extracted using a teacher network [S1].
- Output: A 3D RGB volume for visual reference [S1].

**Data Structures:**
- The feature map is stored as a multi-dimensional array of shape $(H, W, D, C)$, where $C$ is the feature dimension [G].
- The PCA projection matrix is stored as a $3 \times C$ matrix $P$ [G].
- Normalization bounds are stored as scalars per component [G].

**Steps:**
1. Extract the feature map $F$ from the first frame of the training view images using the teacher network [S1].
2. Calculate the 3-dimensional PCA components on $F$ using standard eigendecomposition [S1].
3. Project each feature vector $f_v \in \mathbb{R}^C$ onto the PCA components to obtain $p_v \in \mathbb{R}^3$ [S1].
4. Remove outliers from the projected values for each of the 3 components [S1].
5. Compute the minimum and maximum for each component after outlier removal [S1].
6. Apply min-max normalization to each component [S1].
7. Assign the three normalized components to the RGB channels of the output volume [S1].

**Formulas:**
Let $P \in \mathbb{R}^{3 \times C}$ be the PCA projection matrix [G]. For a voxel $v$ with feature vector $f_v$, the projection is:
$$ p_v = P f_v $$
For each component $k \in \{1, 2, 3\}$, let $S_k$ be the set of projected values after outlier removal [G]. Compute bounds:
$$ min_k = \min(S_k), \quad max_k = \max(S_k) $$
Normalize each component to $[0, 1]$:
$$ n_{v,k} = \frac{p_{v,k} - min_k}{max_k - min_k} $$
Map to RGB:
$$ V(v) = (n_{v,1}, n_{v,2}, n_{v,3}) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def feature_visualization(feature_map, outlier_sigma=3.0):
    # Step 1: feature_map is already extracted from the first training frame [S1]
    original_shape = feature_map.shape
    features_flat = feature_map.reshape(-1, feature_map.shape[-1])
    
    # Step 2: Compute 3D PCA components [S1]
    # Standard PCA via covariance eigendecomposition [G]
    mean = np.mean(features_flat, axis=0)
    centered = features_flat - mean
    cov = np.dot(centered.T, centered)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Select top 3 components
    top_indices = np.argsort(eigenvalues)[-3:][::-1]
    P = eigenvectors[:, top_indices].T  # Shape (3, C)
    
    # Step 3: Project features
    projected = np.dot(features_flat, P.T)  # Shape (N, 3)
    
    # Steps 4-6: Outlier removal, min-max normalization per component [S1]
    rgb_flat = np.zeros_like(projected)
    for k in range(3):
        vals = projected[:, k]
        # Outlier removal: keep values within sigma standard deviations [G]
        mean_val, std_val = np.mean(vals), np.std(vals)
        mask = (vals >= mean_val - outlier_sigma * std_val) & (vals <= mean_val + outlier_sigma * std_val)
        valid = vals[mask]
        
        if len(valid) == 0:
            min_val, max_val = np.min(vals), np.max(vals)
        else:
            min_val, max_val = np.min(valid), np.max(valid)
            
        denom = max_val - min_val
        if denom == 0:
            rgb_flat[:, k] = 0.5  # [G] Fallback for zero variance
        else:
            rgb_flat[:, k] = (vals - min_val) / denom
            
    return rgb_flat.reshape(original_shape[:-1] + (3,))
```

**Parameters:**
- `n_components`: 3, fixed by the source [S1].
- `outlier_sigma`: Not specified in the source [S1]. A typical value is 3.0 [G].

**Edge Cases and Pitfalls:**
- **Zero Variance:** If $max_k = min_k$ after outlier removal, normalization causes division by zero. The pseudocode handles this by assigning a constant value (e.g., 0.5) [G].
- **All-Outlier Removal:** If outlier filtering removes all points, the method falls back to the global min-max range [G].
- **Dimensionality Loss:** 3D PCA cannot perfectly visualize the full feature space; results are for reference and understanding only [S1].
## Subtopics

### [PCA Feature Fields Visualization](16488-pca-feature-fields-visualization.md)
Maps continuous, frozen encoder features to RGB by projecting onto the first three principal components [G]. Solves visualization of high-dimensional latent representations in 3D scenes [G]. Distinguishes object parts from background noise [G].

### [High-Dimensional Feature Projection](20967-high-dimensional-feature-projection.md)
Maps high-dimensional feature vectors encoding shape-based distances into a 2D scatterplot [G]. Focuses on comparing reference volumes against test volumes, more efficient than all-pairs comparisons [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides a visual reference for understanding feature spaces; view-consistent features can be visualized effectively [S1].
- **Limitations:** 3D PCA is a lossy compression and cannot perfectly visualize high-dimensional feature spaces [S1]. Visual quality depends on the underlying feature extractor (e.g., LSeg vs. DINO) [S1].
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.
## Background
Originated in the context of decomposing NeRF for editing via feature field distillation [S1]. The method visualizes features from teacher networks (such as LSeg and DINO) and NeRF to understand their semantic resolution and view consistency [S1]. It highlights differences in semantic granularity between models, with LSeg showing coarse-grained boundaries and DINO showing fine-grained edges [S1].
## Sources
[S1] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
