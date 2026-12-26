# Cloud-to-Cloud Comparison

Also called: C2C distance metric, C2C metric comparison, C2C metric evaluation, Cloud-to-Cloud (C2C) distance calculation, Cloud-to-Cloud (C2C) metric comparison, Euclidean Distance Assessment, Point Cloud Registration Error, point cloud distance evaluation

## Overview
Cloud-to-Cloud (C2C) comparison is a quantitative evaluation method that assesses the geometric accuracy and alignment of a reconstructed 3D model against a ground truth (GT) reference by computing the relative Euclidean distances between corresponding 3D sample points [S1, S2].

## How it works
**Inputs:**
1. **Reference Point Cloud ($P_{\text{ref}}$):** The ground truth dataset or high-accuracy baseline model [S1, S2].
2. **Target Point Cloud ($P_{\text{tgt}}$):** The reconstructed dataset to be evaluated [S1, S2].
3. **Alignment Parameters:** A rigid transformation aligning $P_{\text{tgt}}$ to $P_{\text{ref}}$, derived from control points or co-registration [S1, S2].

**Outputs:**
Statistical summaries of the distance distribution, typically including the Root Mean Square Error (RMSE), Mean Absolute Error (MAE), Standard Deviation (STD), and Maximum Distance [S1, S2].

**Data Structures:**
* $P_{\text{ref}}$: List of $N$ points, each represented as a 3D vector $\mathbf{p}_i \in \mathbb{R}^3$ [S2].
* $P_{\text{tgt}}$: List of $M$ points, each represented as a 3D vector $\mathbf{q}_j \in \mathbb{R}^3$ [S2].
* Distance Map: An array of size $N$ storing the nearest neighbor distance for each point in $P_{\text{ref}}$ [S2].

**Numbered Steps:**
1. **Preprocessing and Alignment:** Export point clouds from both the reference and target models [S2]. If the target model contains internal voxels or volume data, filter the point cloud to retain only points belonging to the domain of the reconstructed object (the shell) to avoid inflated error values [S2]. Co-register $P_{\text{tgt}}$ to $P_{\text{ref}}$ using control points or an alignment algorithm to ensure they share the same coordinate system [S1, S2].
2. **Nearest Neighbor Search:** For each point $\mathbf{p}_i$ in the reference cloud $P_{\text{ref}}$, find the nearest neighbor $\mathbf{q}_{k}$ in the target cloud $P_{\text{tgt}}$ [S2].
3. **Distance Calculation:** Compute the Euclidean distance $d_i$ for each point $\mathbf{p}_i$ to its nearest neighbor $\mathbf{q}_{k}$ using the standard $L_2$ norm $d_i = \|\mathbf{p}_i - \mathbf{q}_{k}\|_2$ [S2].
4. **Statistical Aggregation:** Calculate the Mean Absolute Error (MAE) as $\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} d_i$, the Root Mean Square Error (RMSE) as $\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} d_i^2}$, the Standard Deviation (STD) as the standard deviation of the distance distribution, and identify the Maximum Distance as $d_{\max} = \max_{i} (d_i)$ [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_c2c_metrics(reference_cloud, target_cloud):
    """
    Computes C2C metrics between a reference point cloud and a target point cloud.
    
    Args:
        reference_cloud: List of tuples or lists, shape (N, 3).
        target_cloud: List of tuples or lists, shape (M, 3).
        
    Returns:
        dict: Dictionary containing RMSE, MAE, STD, and Max Distance.
    """
    # Convert to lists of floats for consistency
    P_ref = [list(p) for p in reference_cloud]
    P_tgt = [list(q) for q in target_cloud]
    
    N = len(P_ref)
    distances = [0.0] * N
    
    # Step 2 & 3: Compute Euclidean distance for each reference point to its nearest neighbor
    # [G] Brute-force nearest neighbor search is used here because the sources do not specify spatial indexing
    for i in range(N):
        p = P_ref[i]
        min_dist_sq = float('inf')
        for j in range(len(P_tgt)):
            q = P_tgt[j]
            dx = p[0] - q[0]
            dy = p[1] - q[1]
            dz = p[2] - q[2]
            dist_sq = dx*dx + dy*dy + dz*dz
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
        distances[i] = math.sqrt(min_dist_sq)
    
    # Step 4: Aggregate statistics
    if N == 0:
        return {"RMSE": 0.0, "MAE": 0.0, "STD": 0.0, "Max": 0.0}
        
    mae = sum(distances) / N
    rmse = math.sqrt(sum(d*d for d in distances) / N)
    std = math.sqrt(sum((d - mae)**2 for d in distances) / N)
    max_dist = max(distances)
    
    return {
        "RMSE": rmse,
        "MAE": mae,
        "STD": std,
        "Max": max_dist
    }
```

**Parameters:**
* **Image Count:** The number of input images used to generate the target cloud affects accuracy [S1]. For example, in industrial datasets, 140 images were used for both photogrammetry and NeRF, whereas for synthetic datasets, photogrammetry used 25 images while NeRF used 200 [S1].
* **Unit of Measurement:** Distances are typically reported in millimeters (mm) or meters (m) depending on the scale of the object [S1, S2].

**Edge Cases and Pitfalls:**
* **Internal Voxels:** Comparing full point clouds that include internal voxels (common in NeRF outputs) yields artificially high error values [S2]. Only points on the object's shell should be considered for accurate metric comparison [S2].
* **Surface Properties:** Metallic, shiny, or texture-less surfaces cause significant errors in reconstruction methods like NeRF, leading to higher C2C distances [S1].
* **Image Count Diminishing Returns:** For photogrammetry, adding more images beyond a certain baseline does not improve accuracy, whereas NeRF may require all available images to avoid degradation [S1].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Not given in the sources.
* **Measured Performance:**
    * **Industrial Object:** Photogrammetry RMSE = 0.85 mm, NeRF RMSE = 0.78 mm [S1].
    * **Synthetic Object:** Photogrammetry RMSE = 0.13 mm, NeRF RMSE = 0.19 mm [S1].
    * **Ignatius (Statue):** Photogrammetry RMSE = 2.50 mm, NeRF RMSE = 5.50 mm [S1].
    * **Truck:** Photogrammetry RMSE = 16.0 mm, NeRF RMSE = 38.0 mm [S1].
    * **Buddha Dataset Profile:** Maximum distance = 0.07 cm, Mean distance = 0.002 m, Standard deviation = 0.002 m [S2].
* **Strengths:** Provides a direct, per-point error quantification that can be visualized as a color-coded distance map [S1, S2].
* **Limitations:** Not given in the sources.

## Background
The Cloud-to-Cloud comparison method is widely used in 3D reconstruction evaluation, particularly in comparing traditional photogrammetry (e.g., Colmap, Agisoft Metashape) with Neural Radiance Fields (NeRF) based methods (e.g., Instant-NGP) [S1, S2]. It is implemented in standard 3D processing software such as Cloud Compare [S2]. The metric has been applied to various object types, including industrial parts, synthetic models, and cultural heritage artifacts (statues) [S1, S2].

## Sources
[S1] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S2] Assessment of 3D Model for Photogrammetric Purposes Using AI Tools Based on NeRF Algorithm, https://doi.org/10.3390/heritage6080301, fetched 2026-10-28
