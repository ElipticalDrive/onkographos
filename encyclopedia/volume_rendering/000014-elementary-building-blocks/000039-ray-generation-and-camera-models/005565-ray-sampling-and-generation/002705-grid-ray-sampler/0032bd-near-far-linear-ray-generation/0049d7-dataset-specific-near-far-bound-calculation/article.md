# Dataset-Specific Near/Far Bound Calculation

Also called: Dataset-dependent Near/Far Clipping, Near/Far Bound Calculation per Dataset, Near/Far Clipping per Dataset, Ray Sampling Bounds, Scene Normalization, Scene contraction strategy

## Overview
Computes the near and far clipping planes for ray sampling based on the dataset type and Normalized Device Coordinates (NDC) configuration [S3, unofficial]. It solves the problem of defining valid sampling intervals for differently scaled or unbounded scenes, ensuring rays intersect the volume of interest [S3, unofficial]. It applies dataset-specific heuristics, such as fixed ranges for Blender or trajectory-derived bounding spheres for unbounded scenes [S2][S3, unofficial].

## How it works
**Inputs:**
- `dataset_type`: String identifier for the dataset (e.g., `'llff'`, `'blender'`, `'deepvoxels'`, `'unbounded'`).
- `no_ndc`: Boolean flag. If `True`, disables NDC normalization [S3, unofficial].
- `bds`: Array of bounding box min/max values for LLFF datasets [S3, unofficial].
- `poses`: Array of camera pose matrices or translation vectors extracted from pose matrices [S3, unofficial].
- `manual_bounds`: Optional pre-defined `[near, far]` pair for specific synthetic datasets [S1].

**Outputs:**
- `near`: Float, the start of the sampling interval.
- `far`: Float, the end of the sampling interval.

**Data Structures:**
- `bds`: Contains minimum and maximum coordinate values [S3, unofficial].
- `poses`: Contains camera positions extracted as translation vectors (typically the first three elements of the fourth column of 4x4 pose matrices) [S3, unofficial].

**Numbered Steps & Formulas:**
1. **LLFF Dataset:**
   - If `no_ndc` is `True`:
     - `near = min(bds) * 0.9`
     - `far = max(bds) * 1.0` [S3, unofficial].
   - If `no_ndc` is `False`:
     - `near = 0.0`
     - `far = 1.0` [S3, unofficial].
2. **Blender Dataset:**
   - `near = 2.0`
   - `far = 6.0` [S3, unofficial].
3. **DeepVoxels Dataset:**
   - Compute the mean radius of the camera trajectory:
     $$ \text{hemi\_R} = \frac{1}{N} \sum_{i=1}^{N} \| \text{poses}_i[:3, 3] \|_2 $$
     where $\text{poses}_i[:3, 3]$ is the translation vector of the $i$-th camera [S3, unofficial].
   - `near = hemi_R - 1.0`
   - `far = hemi_R + 1.0` [S3, unofficial].
4. **Scene Normalization (Unbounded):**
   - Calculate the maximum distance between any two camera positions in the training log:
     $$ D_{max} = \max_{i,j} \| \text{poses}_i[:3, 3] - \text{poses}_j[:3, 3] \|_2 $$
   - Sphere diameter $D = D_{max} + 50.0$ meters [S2].
   - This defines the contraction sphere for scene normalization [S2].
5. **Manual Override:**
   - If specific synthetic datasets are used, apply hardcoded bounds [S1]:
     - ShapeNet Chairs: `[1.25, 2.75]` [S1].
     - ShapeNet Cars: `[0.8, 1.8]` [S1].
     - Kato et al. (Category Agnostic): `[1.2, 4.0]` [S1].
     - 2-Object Dataset: `[4.0, 9.0]` [S1].
     - DTU Input: `[0.1, 5.0]` [S1].

**Parameters:**
- Typical values for synthetic datasets are hardcoded per dataset as listed in Step 5 [S1].
- The `no_ndc` flag controls whether normalized device coordinates are used [S3, unofficial].
- The `lindisp` flag controls whether sampling occurs linearly in disparity rather than depth [S3, unofficial].

**Edge Cases and Pitfalls:**
- LLFF scenes require explicit scaling (`* 0.9` and `* 1.0`) when NDC is disabled; NDC scenes use fixed `[0, 1]` bounds [S3, unofficial].
- Sampling bounds are set manually for each dataset, which risks generalization errors if not updated for new data [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_near_far(dataset_type, no_ndc, bds=None, poses=None, manual_bounds=None):
    """
    Calculate near and far clipping planes based on dataset type.
    Expects poses as a list of 4x4 matrices or translation vectors.
    """
    if dataset_type == 'llff':
        if no_ndc:
            near = min(bds) * 0.9
            far = max(bds) * 1.0
        else:
            near = 0.0
            far = 1.0
        return near, far

    elif dataset_type == 'blender':
        return 2.0, 6.0

    elif dataset_type == 'deepvoxels':
        if poses is None:
            raise ValueError("Poses required for DeepVoxels")
        norms = []
        for p in poses:
            t = [p[0][3], p[1][3], p[2][3]]
            norms.append((t[0]**2 + t[1]**2 + t[2]**2)**0.5)
        hemi_R = sum(norms) / len(norms)
        return hemi_R - 1.0, hemi_R + 1.0

    elif dataset_type == 'unbounded':
        if poses is None:
            raise ValueError("Poses required for unbounded normalization")
        max_dist = 0.0
        for i in range(len(poses)):
            for j in range(i + 1, len(poses)):
                t_i = [poses[i][0][3], poses[i][1][3], poses[i][2][3]]
                t_j = [poses[j][0][3], poses[j][1][3], poses[j][2][3]]
                dist = ((t_i[0]-t_j[0])**2 + (t_i[1]-t_j[1])**2 + (t_i[2]-t_j[2])**2)**0.5
                if dist > max_dist:
                    max_dist = dist
        diameter = max_dist + 50.0
        return 0.0, diameter

    elif manual_bounds is not None:
        return manual_bounds[0], manual_bounds[1]
    
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
```

## Subtopics

### Camera Z-Range Optimization
Adjusts the camera's near and far clipping planes to maximize the usable Z-buffer precision range, reducing depth value collisions (z-fighting) between overlapping geometry [S4, unofficial]. Pitfall: Setting near too close causes clipping through walls; setting far too large reduces depth precision. Requires balancing Field of View (FOV) and draw distance [S4, unofficial].

## Operating characteristics
Adapts to diverse scene scales by handling both bounded datasets and unbounded environments via trajectory-derived bounding spheres [S2][S3, unofficial]. Hardcoded values for synthetic datasets reduce automation [S1]. NDC mode restricts scene representation to a unit cube [S3, unofficial].

## Background
Extended to LiDAR-based scenes (LidaRF) to handle unbounded environments via scene contraction [S2]. Used in pixelNeRF for few-shot synthesis [S1].

## Sources
[S1] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S2] LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes, https://doi.org/10.1109/cvpr52733.2024.01850, fetched 2026-10-26
[S3] YoujiaZhang/NeMF, https://github.com/YoujiaZhang/NeMF, fetched 2026-10-27 (unofficial)
[S4] Z fighting with voxel rendering, https://github.com/godotengine/godot/issues/79081, fetched 2026-10-26 (unofficial)
