# Density-Based Point Upsampling
## Overview
Density-Based Point Upsampling augments a point cloud by generating new samples in regions identified as sparse based on local neighbor distances [S1, S2, unofficial]. It selectively adds points where the distance to the second nearest neighbor exceeds a fixed threshold, contrasting with methods that use adaptive noise scales derived from local sigma estimates [G].
## How it works
**Inputs:**
- `points`: A tensor of shape $(N, 3)$ containing the coordinates of $N$ input points [G].
- `density_threshold`: A scalar float defining the distance threshold to identify low-density points [S1, S2, unofficial].
- `displacement_scale`: A scalar float scaling the magnitude of random noise added to new points [S1, S2, unofficial].
- `iter_pass`: An integer used to adjust the number of neighbors considered during the nearest-neighbor query [S1, S2, unofficial].

**Outputs:**
- `new_points`: A tensor of shape $(M, 3)$ containing the coordinates of the generated upsampled points [G].

**Data Structures:**
- `NearestNeighbors`: A spatial index structure (specifically a Ball Tree) storing the input points to allow efficient $k$-nearest neighbor queries [G].

**Steps:**
1. **Build Index:** Fit a `NearestNeighbors` model using the `ball_tree` algorithm on the input `points`, setting the number of neighbors to $k = 2 + \text{iter\_pass}$ [S1, S2, unofficial].
2. **Query Distances:** Query the $k$-nearest neighbors for each point to obtain the distance array `distances` of shape $(N, k)$ [S2, unofficial].
3. **Identify Low-Density Points:** Extract the distance to the second nearest neighbor for each point and identify points where this distance exceeds `density_threshold` [S1, unofficial]:
   $$ \text{low\_density\_mask} = \text{distances}[:, 1] > \text{density\_threshold} $$
   $$ \text{low\_density\_points} = \text{points}[\text{low\_density\_mask}] $$
4. **Generate Displacements:** Create random displacements for each low-density point by sampling from a standard normal distribution and scaling by `displacement_scale`:
   $$ \text{displacements} = \text{torch.randn}(L, 3) \times \text{displacement\_scale} $$
   where $L$ is the number of low-density points [S1, unofficial].
5. **Create New Points:** Add the displacements to the low-density points to generate new coordinates:
   $$ \text{new\_points} = \text{low\_density\_points} + \text{displacements} $$

**Pitfalls:**
- If the Nearest Neighbors fit fails, the method should return the original points and empty tensors [S2, unofficial].
- The index `1` in `distances[:, 1]` assumes the first nearest neighbor is the point itself (distance 0) [G]. If the implementation excludes the point itself from the query, the index must be adjusted to `0` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
from sklearn.neighbors import NearestNeighbors

def density_based_upsample(points, density_threshold, displacement_scale, iter_pass):
    """
    Upsample point cloud based on local density.
    
    Args:
        points: Tensor of shape (N, 3)
        density_threshold: Float, max distance to 2nd nearest neighbor for low density
        displacement_scale: Float, scale for random noise
        iter_pass: Int, current iteration pass
        
    Returns:
        new_points: Tensor of shape (M, 3) containing generated points
    """
    try:
        # Step 1: Build Nearest Neighbors index
        n_neighbors = 2 + iter_pass
        nn_model = NearestNeighbors(n_neighbors=n_neighbors, algorithm='ball_tree')
        nn_model.fit(points)
        
        # Step 2: Query k-neighbors
        distances, indices = nn_model.kneighbors(points)
        
        # Step 3: Identify low-density points
        # Distance to second nearest neighbor is at index 1 (assuming self is index 0)
        dist_to_second_nn = distances[:, 1]
        low_density_mask = dist_to_second_nn > density_threshold
        low_density_points = points[low_density_mask]
        
        if low_density_points.shape[0] == 0:
            return torch.empty(0, 3)
            
        # Step 4: Generate random displacements
        num_low_density = low_density_points.shape[0]
        displacements = torch.randn(num_low_density, 3) * displacement_scale
        
        # Step 5: Create new points
        new_points = low_density_points + displacements
        
        return new_points
        
    except Exception:
        # Pitfall: If NN fit fails, return original points and empty tensors
        return points, torch.empty(0, 3)
```
## Subtopics

### Density-Based Upsampling
This variant explicitly handles potential failures in the Nearest Neighbors fitting process by returning the original points and empty tensors if the fit fails [S2, unofficial].

## Operating characteristics
Not given in the sources.
Not given in the sources.
Not given in the sources.
## Background
The method appears in unofficial implementations of 4D Gaussian Splatting (4DGS) repositories [S1, S2, unofficial]. It is positioned within the point cloud voxelization pipeline for volume rendering, specifically as a child of KD-Tree Guided Point Cloud Sampling [G].
## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] 1lmao/4DGaussians, https://github.com/1lmao/4DGaussians, fetched 2026-11-16 (unofficial)
