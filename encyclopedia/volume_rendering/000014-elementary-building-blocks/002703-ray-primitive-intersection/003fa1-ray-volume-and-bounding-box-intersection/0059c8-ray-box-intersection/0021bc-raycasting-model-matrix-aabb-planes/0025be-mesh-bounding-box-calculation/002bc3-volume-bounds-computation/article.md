# Volume Bounds Computation

Also called: computeVolumeBounds

## Overview
Volume Bounds Computation computes an Axis-Aligned Bounding Box (AABB) that encloses a set of 3D points, with optional padding [S1, unofficial]. It defines the spatial extent for downstream structures like voxel grids and spatial samplers [S1, unofficial]. Unlike sibling methods that enforce cubic aspect ratios or target skeletal hierarchies, this method produces a rectangular prism tailored to the input point distribution [S1, unofficial].

## How it works
**Inputs:**
- `points`: An array of 3D points, where each point is a tuple or vector `[x, y, z]` [S1, unofficial].
- `padding`: A scalar value representing the padding to add to all sides of the bounding box in world units [S1, unofficial].

**Outputs:**
- `VolumeBounds`: An object containing `min`, `max`, `size`, and `center`, each being a `[number, number, number]` array [S1, unofficial].

**Data Structures:**
The `VolumeBounds` object is a flat structure with four fields, each being a 3-element array of floating-point numbers [S1, unofficial].

**Algorithm Steps:**
1. Initialize `min` to `[Infinity, Infinity, Infinity]` and `max` to `[-Infinity, -Infinity, -Infinity]` [G].
2. Iterate through each point `p` in `points` to find the minimum and maximum x, y, and z coordinates [S1, unofficial].
3. Apply the configurable padding in world units to all sides of the computed bounds [S1, unofficial].
4. Compute `size` as `max - min` and `center` as `(min + max) / 2` [G].
5. Return the `VolumeBounds` object containing `min`, `max`, `size`, and `center` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_volume_bounds(points: list[tuple[float, float, float]], padding: float) -> dict:
    min_val = [float('inf'), float('inf'), float('inf')]
    max_val = [float('-inf'), float('-inf'), float('-inf')]
    for p in points:
        if p[0] < min_val[0]: min_val[0] = p[0]
        if p[1] < min_val[1]: min_val[1] = p[1]
        if p[2] < min_val[2]: min_val[2] = p[2]
        if p[0] > max_val[0]: max_val[0] = p[0]
        if p[1] > max_val[1]: max_val[1] = p[1]
        if p[2] > max_val[2]: max_val[2] = p[2]
    min_val[0] -= padding
    min_val[1] -= padding
    min_val[2] -= padding
    max_val[0] += padding
    max_val[1] += padding
    max_val[2] += padding
    size = [max_val[0] - min_val[0], max_val[1] - min_val[1], max_val[2] - min_val[2]]
    center = [(min_val[0] + max_val[0]) / 2.0, (min_val[1] + max_val[1]) / 2.0, (min_val[2] + max_val[2]) / 2.0]
    return {"min": min_val, "max": max_val, "size": size, "center": center}
```

**Parameters:**
- `padding`: Configurable padding in world units applied to all sides [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Empty Input:** If `points` is empty, `min` remains `[inf, inf, inf]` and `max` remains `[-inf, -inf, -inf]`, requiring caller-side validation [G].
- **Precision:** Using `float('inf')` ensures correct initialization regardless of input scale [G].
- **Degenerate Input:** If all points are identical, `size` becomes `[0, 0, 0]`, but padding ensures non-zero volume when `padding > 0` [S1, unofficial].

## Subtopics

### [Silhouette-based Bounding Box Initialization](5448-silhouette-based-bounding-box-initialization.md)
Silhouette-based Bounding Box Initialization computes an Axis-Aligned Bounding Box (AABB) that encloses a scene by projecting ground truth silhouettes from training cameras. It sets itself apart from extent-based or octree methods by using silhouette union to define spatial bounds before adaptive learning or sparse voxel grid construction begins.

### [Silhouette-Based Bounding Box Estimation](5457-silhouette-based-bounding-box-estimation.md)
Silhouette-Based Bounding Box Estimation computes a 3D volume that strictly encloses a target object by intersecting the back-projected foreground regions from multiple binary segmentation masks. It differs from [Octree-based Bounding Volume Computation](6270-octree-based-bounding-volume-computation.md) by relying solely on 2D image masks rather than hierarchical spatial partitioning.

### [Octree-based Bounding Volume Computation](6270-octree-based-bounding-volume-computation.md)
This method computes a convex bounding volume for a signed distance field (SDF) by adaptively decomposing space into an octree and extracting the convex hull from cubes that straddle the surface. It serves as an alternative to Sphere Carving, typically requiring significantly more SDF evaluations to obtain a good convex hull. Unlike Sphere Carving, this approach does not provide bounding guarantees that the resulting volume encloses the entire surface.

### [Oriented Bounding Box (OBB) Computation](14945-oriented-bounding-box-obb-computation.md)
Computes an oriented bounding box (OBB) that encloses a set of 3D points or sub-boxes by fitting an ellipsoid via Principal Component Analysis (PCA) on the covariance matrix of the vertices. Unlike its sibling [Volume Bounds Computation](5114-volume-bounds-computation.md), which produces axis-aligned boxes, this method determines optimal orientation and extent. It is primarily used in 3D cuboid detection for instance segmentation and for merging sub-boxes in signed distance field trees.

### [Selective Bounding Volume (SBV)](20489-selective-bounding-volume-sbv.md)
Selective Bounding Volume (SBV) is a 3D extension of the 2D bounding box method used to identify and extract a Volume of Interest (VOI) from a 3D medical image by ignoring blank slices and confining coordinates to active portions. It sets itself apart from shape-adaptive methods by refusing to discard any active portions in any slices, thereby preserving clinically significant background details that other methods might remove.

### Robust Bounding Box Computation
Robust Bounding Box Computation is a method to compute a bounding box for a 3DGS scene by clipping outliers using percentiles, preventing distant 'floater' splats from dominating the AABB [S2, unofficial]. It differs from the standard method by ignoring extreme values in the coordinate distribution [S2, unofficial].
- **Definition:** Computes a bounding box by sorting splat centers and selecting coordinates at percentile boundaries [S2, unofficial].
- **Steps:**
  1. Collect all X, Y, and Z coordinates of the splat centers into separate arrays [S2, unofficial].
  2. Sort each coordinate array in ascending order [S2, unofficial].
  3. Calculate the lower index as `floor(p * (N - 1))` and the upper index as `ceil((1 - p) * (N - 1))`, where N is the number of splats and p is `bboxPercentile` [S2, unofficial].
  4. Construct the bounding box using the coordinates at the lower and upper indices for each axis [S2, unofficial].
- **Parameters:** `bboxPercentile`: The fraction of splats to clip from each end of the distribution per axis. Typical value: 0.02 (clip outer 2%) [S2, unofficial].
- **Complexity:** O(N log N) due to sorting, where N is the number of splats [S2, unofficial].

## Operating characteristics
- **Time Complexity:** O(N) for the standard AABB computation, where N is the number of input points [S1, unofficial]. O(N log N) for the Robust Bounding Box Computation due to sorting [S2, unofficial].
- **Memory Complexity:** O(N) to store coordinate arrays for the robust method [S2, unofficial]. The standard method uses O(1) auxiliary space [S1, unofficial].
- **Strengths:** Simple, fast, and predictable performance for static datasets [S1, unofficial]. The robust variant effectively handles outliers common in neural rendering scenes [S2, unofficial].
- **Limitations:** The standard AABB may be too loose if the scene has significant anisotropy or outliers [S2, unofficial]. Silhouette-based methods require accurate camera poses and masks [S1, unofficial]. OBB computation is more expensive and complex [S1, unofficial][S2, unofficial].
- **When to use:** Use standard AABB for drill holes and sample points [S1, unofficial]. Use robust bounding box for 3D Gaussian Splatting scenes with potential outliers [S2, unofficial]. Use silhouette-based when no 3D geometry is available [S1, unofficial]. Use OBB when tight fitting for oriented instances is required [S1, unofficial][S2, unofficial].

## Background
Volume Bounds Computation is a fundamental technique in computer graphics for defining the spatial extent of a scene or object [S1, unofficial]. It is widely used in volume rendering to initialize voxel grids, splat carvers, and raymarchers [S1, S2, unofficial]. In the context of neural rendering and 3D Gaussian Splatting, robust variants have been developed to handle the specific challenges of outlier splats [S2, unofficial]. Silhouette-based methods are common in NeRF-like pipelines where explicit geometry is not available [S2, unofficial].

## Sources
[S1] feat: 3D IDW interpolation volume and voxel visualisation, https://github.com/darkmine-oss/baselode/pull/50, fetched 2026-10-27 (unofficial)
[S2] stevekwon211/splatcarve, https://github.com/stevekwon211/splatcarve, fetched 2026-10-27 (unofficial)
