# NeRF Accumulation Map Thresholding

Also called: Accumulation Map Thresholding

## Overview
NeRF Accumulation Map Thresholding is a post-processing method that extracts volumetric structures from Neural Radiance Field (NeRF) rendering by thresholding the accumulated transmittance map [S1, unofficial]. It differs from its parent, Density Threshold Filtering, by operating on the accumulated ray values rather than the raw density field [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A rendered NeRF accumulation map (3D grid) and the corresponding camera geometry (field-of-view, ray origins, ray directions, and mean ray depth per ray) [S1, unofficial].
- Output: A set of 3D points representing the detected regions [S1, unofficial].

**Data Structures:**
- The accumulation map is a 3D grid (e.g., $64^3$) where each voxel stores the accumulated value along the corresponding ray [S1, unofficial].
- Camera geometry stores field-of-view parameters, ray casting data, and per-ray mean depth values [S1, unofficial].

**Steps:**
1. **Thresholding:** Compute the 95th percentile of all voxel values in the accumulation map [S1, unofficial]. Any voxel exceeding this threshold is marked as part of the detected region [S1, unofficial].
2. **Back-projection:** For each detected voxel, compute its 3D position by back-projecting using the mean ray depth associated with the ray passing through that voxel and the field-of-view geometry [S1, unofficial].

**Formulas:**
- Threshold calculation: $T = \text{percentile}(V_{\text{acc}}, 95)$, where $V_{\text{acc}}$ is the set of all voxel values in the accumulation map [S1, unofficial].
- Back-projection: $\mathbf{p} = \mathbf{o}_r + d_r \cdot \mathbf{d}_r$, where $\mathbf{p}$ is the 3D point, $\mathbf{o}_r$ is the ray origin, $\mathbf{d}_r$ is the ray direction, and $d_r$ is the mean ray depth for the corresponding ray [G].

**Parameters:**
- Threshold percentile: 95th percentile [S1, unofficial].
- Grid resolution: $64^3$ (in the cited medical imaging application) [S1, unofficial].

**Edge Cases and Pitfalls:**
- The method frequently captures the full lung field rather than specific small structures like nodules if the threshold does not sufficiently discriminate local intensity peaks [S1, unofficial].
- Rendering saturation can collapse the accumulation map values to the range $[-1, 1]$, which degrades threshold selection and causes adaptive methods to fail [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nerf_accumulation_map_thresholding(accumulation_map, camera_geometry):
    # accumulation_map: 3D array of shape (D, H, W)
    # camera_geometry: object with fov, ray_origins, ray_directions, mean_ray_depth
    
    # Step 1: Threshold at 95th percentile
    flat_values = accumulation_map.flatten()
    sorted_values = sorted(flat_values)
    n = len(sorted_values)
    threshold = sorted_values[int(0.95 * n)]
    
    detected_mask = accumulation_map > threshold
    
    # Step 2: Back-project detected regions
    points = []
    for z in range(accumulation_map.shape[0]):
        for y in range(accumulation_map.shape[1]):
            for x in range(accumulation_map.shape[2]):
                if detected_mask[z, y, x]:
                    ray_idx = z * accumulation_map.shape[1] * accumulation_map.shape[2] + y * accumulation_map.shape[2] + x
                    origin = camera_geometry.ray_origins[ray_idx]
                    direction = camera_geometry.ray_directions[ray_idx]
                    depth = camera_geometry.mean_ray_depth[ray_idx]
                    point = origin + depth * direction
                    points.append(point)
    return points
```

## Subtopics

### Otsu Adaptive Thresholding
Replaces the fixed 95th percentile threshold with Otsu's adaptive criterion applied to the MedNeRF accumulation map [S1, unofficial]. However, this variant suffers from rendering saturation in MedNeRF, which causes the accumulation map values to collapse to the range $[-1, 1]$ [S1, unofficial]. This collapse leads Otsu's algorithm to select near-zero thresholds, resulting in a detected volume of only $5.4 \text{ mm}^3$ (99.9% error, 12/72 valid detections), which is worse than the fixed threshold method in every respect [S1, unofficial].

## Operating characteristics
- **Accuracy:** Achieves a 32.1% volumetric error with 45/72 valid detections in the tested medical imaging scenario [S1, unofficial].
- **Limitations:** Frequently captures the entire lung field rather than isolating specific nodules, indicating poor specificity for small structures [S1, unofficial].
- **Comparison:** Outperforms Otsu Adaptive Thresholding and 2D detection methods (CheXNet, LUNA16-style UNet), which yield errors above 86% and exceed 1000% on smaller patients [S1, unofficial].
- **Scalability:** Performance is sensitive to the choice of percentile and the quality of the NeRF rendering, particularly regarding saturation artifacts [S1, unofficial].

## Background
This method was evaluated in the context of sparse-view lung nodule volumetry using Anatomy-Regularized TensoRF (AReT) [S1, unofficial]. It serves as a baseline for comparing different thresholding strategies (fixed vs. adaptive) and 3D vs. 2D detection approaches [S1, unofficial]. The study highlights the challenges of isolating sub-centimeter nodules without explicit 3D geometric reasoning [S1, unofficial].

## Sources
[S1] Sparse-View Lung Nodule Volumetry from Digitally Reconstructed Radiographs via AReT: Anatomy-Regularized TensoRF, https://doi.org/10.48550/arxiv.2606.02639, fetched 2026-10-26 (unofficial)
