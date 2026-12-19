# Foreground Selection with Cleanup

Also called: Data Preparation for PCbTF, Intensity Thresholding with Morphological Cleanup, Outlier Polylines Erasure, Region Growing Background Removal

## Overview
Foreground Selection with Cleanup isolates foreground voxels from background air and noise, producing a binary mask [S2, unofficial]. It builds on [Iterative Convolution and Thresholding for Noise Removal](1516-iterative-convolution-and-thresholding-for-noise-removal.md) and serves as a preprocessing step for [Mask Cleaning (Speckle Kill and Grow)](20201-mask-cleaning-speckle-kill-and-grow.md) [G].

## How it works
The method combines intensity-based thresholding, region-growing background removal, and optional morphological cleanup to generate a clean foreground mask [S2, unofficial].

**Inputs:**
- `volume`: 3D array of voxel intensities [S2, unofficial].
- `threshold`: Intensity cutoff value [S2, unofficial].
- `cleanup`: String specifying the cleanup strategy: `'none'`, `'connected'`, `'opening'`, or `'legacy'` [S2, unofficial].
- `min_region_voxels`: Integer, minimum size (in voxels) for a connected component to be retained [S2, unofficial].

**Outputs:**
- `mask`: 3D boolean array, `True` for foreground voxels, `False` otherwise [S2, unofficial].

**Data Structures:**
- `mask`: Boolean array of shape `(D, H, W)` matching `volume` [S2, unofficial].
- `labels`: Integer array of shape `(D, H, W)` labeling connected components [S2, unofficial].
- `sizes`: 1D integer array where `sizes[i]` is the count of voxels in label `i` [S2, unofficial].

**Steps:**

1. **Region Growing Background Removal:** Identify background voxels (air) using region growing from selected seeds to reduce computational complexity for subsequent steps [S1]. This step effectively removes large contiguous background regions before detailed voxel-wise processing [S1].

2. **Initial Thresholding:** Create the initial foreground mask by comparing voxel intensities against the threshold:
   $$ \text{mask}[v] = (\text{volume}[v] > \text{threshold}) $$
   Voxels above this threshold are considered potential foreground [S2, unofficial].

3. **Outlier Noise Removal:** Remove scattered noise voxels by applying the concept of an outlier to erase outlier polylines or isolated noise structures [S1]. In implementation, this is often handled by the subsequent morphological operations or connected component filtering [G].

4. **Cleanup Application:** Apply the selected cleanup strategy to the `mask`:

   - **If `cleanup == 'none'`:**
     No further processing. Return `mask` [S2, unofficial].

   - **If `cleanup == 'legacy'`:**
     a. **Border Removal:** Calculate margin:
        $$ \text{margin} = \min(3, \lfloor \min(\text{volume.shape}) / 10 \rfloor) $$
        If `margin > 0`, set `mask` to `False` for edge slices of size `margin` on all three axes (both positive and negative ends) [S2, unofficial].
     b. **Erosion:** If `min(volume.shape) > 10`, apply a 3x3x3 binary erosion:
        $$ \text{mask} = \text{binary\_erosion}(\text{mask}, \text{structure}=\mathbf{1}_{3\times3\times3}) $$
        This removes isolated single-voxel noise and shrinks boundaries slightly [S2, unofficial].

   - **If `cleanup == 'opening'`:**
     Apply a 3x3x3 binary opening (erosion followed by dilation) to remove small noise objects and smooth boundaries:
     $$ \text{mask} = \text{binary\_opening}(\text{mask}, \text{structure}=\mathbf{1}_{3\times3\times3}) $$
     [S2, unofficial].

   - **If `cleanup == 'connected'` or `cleanup == 'opening'`:**
     a. **Labeling:** Label connected components in the mask using six-neighbor connectivity (face-adjacent):
        $$ \text{labels}, \text{regions\_before} = \text{label}(\text{mask}, \text{structure}=\text{six-neighbor}) $$
     b. **Size Filtering:** Compute the size of each region:
        $$ \text{sizes}[i] = \sum_{v} (\text{labels}[v] == i) $$
     c. **Keep Mask:** Create a boolean mask for regions larger than `min_region_voxels`:
        $$ \text{keep}[i] = (\text{sizes}[i] \ge \text{min\_region\_voxels}) $$
        Set `keep[0] = False` to ensure the background label (usually 0) is excluded [S2, unofficial].
     d. **Apply:**
        $$ \text{mask} = \text{keep}[\text{labels}] $$

**Parameters:**
- `threshold`: Not given in the sources. Typically determined by histogram analysis or domain knowledge (e.g., air/tissue boundary in CT) [G].
- `cleanup`: Default `'none'`. Options: `'none'`, `'connected'`, `'opening'`, `'legacy'` [S2, unofficial].
- `min_region_voxels`: Default `512` [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Thresholding is sensitive to the choice of `threshold`. Incorrect thresholds may include background or exclude foreground [G].
- **Boundaries:** The `'legacy'` cleanup explicitly removes edge voxels, which may discard valid data if the object touches the volume boundary [S2, unofficial].
- **Degenerate Input:** If `min(volume.shape)` is small, `'legacy'` erosion may remove the entire volume. The condition `min(volume.shape) > 10` prevents this [S2, unofficial].
- **Connectivity:** Six-neighbor connectivity is used for labeling. Diagonal connections are not considered, which may split thin structures [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy import ndimage

def foreground_selection_with_cleanup(volume, threshold, cleanup='none', min_region_voxels=512):
    """
    Select foreground voxels using intensity thresholding and optional cleanup.
    
    Args:
        volume: 3D numpy array of voxel intensities.
        threshold: Intensity threshold for foreground selection.
        cleanup: String, one of 'none', 'connected', 'opening', 'legacy'.
        min_region_voxels: Minimum number of voxels for a region to be kept.
        
    Returns:
        mask: 3D boolean array.
    """
    # Step 2: Initial Thresholding
    mask = volume > threshold
    
    # Step 4: Cleanup Application
    if cleanup == 'none':
        return mask
    
    elif cleanup == 'legacy':
        # Border Removal
        min_dim = min(volume.shape)
        margin = min(3, min_dim // 10)
        if margin > 0:
            # Set edge slices to False
            mask[:margin, :, :] = False
            mask[-margin:, :, :] = False
            mask[:, :margin, :] = False
            mask[:, -margin:, :] = False
            mask[:, :, :margin] = False
            mask[:, :, -margin:] = False
            
        # Erosion if volume is large enough
        if min_dim > 10:
            structure = np.ones((3, 3, 3), dtype=bool)
            mask = ndimage.binary_erosion(mask, structure=structure)
            
    elif cleanup == 'opening':
        # Binary Opening
        structure = np.ones((3, 3, 3), dtype=bool)
        mask = ndimage.binary_opening(mask, structure=structure)
        # Proceed to connected component filtering as per 'connected' logic
        
    elif cleanup == 'connected':
        pass # Proceed to labeling
    else:
        raise ValueError(f"Unknown cleanup method: {cleanup}")
        
    # Connected Component Filtering (for 'connected' and 'opening')
    # Six-neighbor connectivity (face-adjacent)
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1, 1, :] = True
    structure[1, :, 1] = True
    structure[:, 1, 1] = True
    
    labels, _ = ndimage.label(mask, structure=structure)
    
    if labels.max() == 0:
        return np.zeros_like(mask, dtype=bool)
        
    # Compute region sizes
    sizes = np.bincount(labels.ravel())
    
    # Create keep mask
    keep = sizes >= min_region_voxels
    keep[0] = False # Background label is 0
    
    # Apply keep mask
    mask = keep[labels]
    
    return mask
```

## Subtopics

### Threshold-based Denoising for Black Backgrounds
A preprocessing strategy for images with large black backgrounds and noise, often used in training data preparation [S3]. It detects pixels with intensity smaller than a threshold $\tau = 10$ as invalid black regions, yielding a mask [S3]. The mask is processed with dilation and erosion to reduce isolated outliers [S3]. Connected components are evaluated, and only those with area larger than $s$ (where $s$ is 10% of the whole image area) are kept [S3]. Detected black invalid regions are set to 0 in the image [S3]. This variant is specific to 2D image preprocessing for neural surface reconstruction and differs from the 3D voxel-based approach by operating on image masks and using a fixed percentage-based area threshold [S3].

## Operating characteristics
- **Time Complexity:** Dominated by the connected component labeling and morphological operations [S2, unofficial].
- **Memory Complexity:** $O(N)$ for the mask and labels arrays [S2, unofficial].
- **Strengths:** Effectively removes background air and small noise artifacts [S2, unofficial]. The `'legacy'` option provides historical compatibility [S2, unofficial]. Region growing reduces computational load for large volumes [S1].
- **Limitations:** The `'legacy'` cleanup may remove valid data at boundaries [S2, unofficial]. The method is sensitive to the choice of `threshold` and `min_region_voxels` [S2, unofficial]. It does not preserve intensity information, only binary presence [S2, unofficial].
- **When to use:** When preparing volume data for rendering or analysis where background voxels are irrelevant and noise is present [S2, unofficial]. It is a prerequisite for [Mask Cleaning (Speckle Kill and Grow)](20201-mask-cleaning-speckle-kill-and-grow.md) [G].
- **When not to use:** When preserving boundary details is critical (avoid `'legacy'`) [S2, unofficial]. When intensity information within the foreground is needed (this method produces a binary mask) [S2, unofficial].

## Background
The method originates from data preparation steps in volume rendering and transfer function design [S1]. Region growing for background elimination was introduced to decrease computational time and operation complexity in parallel coordinate-based transfer function design [S1]. The concept of removing "outlier polylines" to erase random noise was also applied in this context [S1]. The specific implementation with `'legacy'`, `'connected'`, and `'opening'` options comes from a standalone volume segmentation pipeline [S2, unofficial]. The threshold-based denoising variant is used in neural surface reconstruction pipelines to clean training data [S3].

## Sources
[S1] Multi-dimensional Reduction and Transfer Function Design using Parallel Coordinates, https://doi.org/10.2312/vg/vg10/069-076, fetched 2026-10-26
[S2] Winson-L/VolumeSegmenter, https://github.com/Winson-L/VolumeSegmenter, fetched 2026-10-27 (unofficial)
[S3] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26
