# Feature Visualization
Also called: 3D PCA Feature Visualization
## Overview
Feature Visualization maps high-dimensional feature vectors extracted from training images into a 3D RGB color space to enable visual inspection of latent representations [S1]. It solves the problem of interpreting abstract, high-dimensional feature spaces by reducing them to a viewable format using Principal Component Analysis (PCA) [S1]. Unlike direct scalar visualization, this method reveals semantic or geometric relationships within the feature space, distinguishing object parts from background noise based on learned feature consistency [S1].

## How it works
**Inputs:**
1. A set of training view images [S1].
2. A pre-trained teacher network (e.g., LSeg or DINO) capable of extracting feature maps from the input images [S1].
3. A volumetric representation (e.g., NeRF) or a set of 3D points sampled from the volume to be visualized [G].

**Outputs:**
1. A 3D RGB color volume where each voxel's color represents the projected position of its feature vector in the first three principal components [S1].

**Data Structures:**
- **Feature Map:** A 2D array of feature vectors for each training image [G].
- **PCA Components:** A matrix $P$ containing the top 3 principal component vectors [G].
- **Normalization Parameters:** Min and max values ($min\_val, max\_val$) computed from the projected features, excluding outliers [S1].

**Steps:**
1. **Extract Training Features:** Obtain the feature map from the first frame of the training view images using the pre-trained teacher network [S1].
2. **Flatten Features:** Flatten the 2D feature map of the first training frame into a list of $N$ feature vectors, where $N$ is the total number of pixels [S1].
3. **Compute PCA:** Calculate the 3-dimensional Principal Component Analysis components using the flattened feature vectors [S1].
4. **Project Features:** For any 3D point $\mathbf{x}$ in the volume, query its feature vector $\mathbf{f}(\mathbf{x})$ from the volumetric model. Project this vector onto the PCA components to get a 3D coordinate $\mathbf{p}(\mathbf{x})$:
   $$ \mathbf{p}(\mathbf{x}) = P \cdot \mathbf{f}(\mathbf{x})^T $$
   where $\mathbf{p}(\mathbf{x}) = [p_1, p_2, p_3]$ and $P$ is the $3 \times D$ component matrix [G].
5. **Normalize and Clip:** Compute the global minimum and maximum values across all projected features, excluding statistical outliers [S1]. Normalize the projected values to the $[0, 1]$ range:
   $$ c_j = \frac{p_j - min\_val_j}{max\_val_j - min\_val_j}, \quad j \in \{1, 2, 3\} $$
   Clip $c_j$ to $[0, 1]$ [G].
6. **Assign Color:** Assign the normalized components as RGB values: $Color(\mathbf{x}) = (c_1, c_2, c_3)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def feature_visualization(training_images, teacher_network, volume_query_func):
    # Step 1: Extract features from the first training frame
    img = training_images[0]
    feature_map = teacher_network(img)  # Shape: (H, W, D)
    
    # Step 2: Flatten features
    h, w, d = feature_map.shape
    features = feature_map.reshape(-1, d)  # Shape: (N, D)
    
    # Step 3: Compute PCA components (3 principal components)
    # Center the data
    mean_feat = np.mean(features, axis=0)
    centered = features - mean_feat
    # Compute covariance matrix and perform SVD
    cov = np.dot(centered.T, centered)
    U, S, Vt = np.linalg.svd(cov, full_matrices=False)
    components = Vt[:3, :]  # Shape: (3, D)
    
    # Step 4 & 5: Project training features to find normalization bounds
    projected_train = np.dot(centered, components.T)  # Shape: (N, 3)
    
    # Remove outliers for normalization (keep values within 2 standard deviations)
    mean_proj = np.mean(projected_train, axis=0)
    std_proj = np.std(projected_train, axis=0)
    mask = np.all((projected_train >= mean_proj - 2 * std_proj) & 
                  (projected_train <= mean_proj + 2 * std_proj), axis=1)
    projected_clean = projected_train[mask]
    
    min_vals = np.min(projected_clean, axis=0)
    max_vals = np.max(projected_clean, axis=0)
    
    # Step 6: Visualize arbitrary 3D points in the volume
    def get_color(xyz):
        feat = volume_query_func(xyz)  # Shape: (D,)
        feat_centered = feat - mean_feat
        proj = np.dot(feat_centered, components.T)  # Shape: (3,)
        
        # Normalize and clip
        norm = (proj - min_vals) / (max_vals - min_vals)
        norm = np.clip(norm, 0.0, 1.0)
        
        return norm  # RGB values

    return get_color
```

**Parameters:**
- **PCA Components:** Fixed at 3 for RGB visualization [S1].
- **Outlier Removal:** Method not specified in detail, but implied to be necessary for robust min-max normalization [S1].

**Edge Cases:**
- **Insufficient Variance:** If the feature space has low variance in certain dimensions, PCA may not separate features effectively [G].
- **View Consistency:** Features must be view-consistent across training images for the PCA to represent a coherent 3D structure [S1].
- **Approximation Limit:** 3D PCA cannot perfectly visualize the full feature space; results are for reference and understanding [S1].

## Subtopics

### [PCA Feature Fields Visualization](16488-pca-feature-fields-visualization.md)
Maps continuous, frozen encoder features to RGB by projecting token features onto the first three principal components. Solves visualization of high-dimensional latent representations in 3D scenes. Distinguishes object parts from background noise.

### [High-Dimensional Feature Projection](20967-high-dimensional-feature-projection.md)
Maps high-dimensional feature vectors encoding shape-based distances into a 2D scatterplot. Focuses on comparing a small set of reference volumes against a large set of test volumes.

## Operating characteristics
- **Strengths:** Provides an intuitive visual overview of semantic or geometric relationships in high-dimensional feature spaces [S1].
- **Limitations:** 3D PCA cannot perfectly visualize the full feature space; it is an approximation for reference and understanding [S1]. Performance depends on the quality and consistency of the underlying feature extractor (e.g., LSeg vs DINO) [S1].

## Background
The method leverages pre-trained teacher networks (such as LSeg or DINO) to extract view-consistent features from training images, which are then used to construct a feature field in the volumetric representation [S1]. It is used to analyze and compare the semantic resolution and consistency of different feature extractors in 3D scenes [S1].

## Sources
[S1] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
