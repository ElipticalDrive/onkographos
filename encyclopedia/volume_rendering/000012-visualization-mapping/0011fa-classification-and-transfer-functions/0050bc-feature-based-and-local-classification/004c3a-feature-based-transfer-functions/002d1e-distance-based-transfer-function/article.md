# Distance-based Transfer Function

Also called: Distance-based TF, dbTF

## Overview
The Distance-based Transfer Function (dbTF) is a feature-based classification method that maps optical properties using two metrics: the scalar data value and the Euclidean distance to a previously segmented reference structure [S1]. It solves the problem of contextualizing tissue appearance by modulating color and opacity based on proximity to specific anatomical or pathological features, such as tumors [S1]. Unlike global transfer functions that apply uniform rules, dbTF localizes visualization effects to the neighborhood of a reference object, and unlike purely data-driven methods, it requires an external segmentation mask as a prerequisite [S1].

## How it works
**Inputs:**
1. Volume dataset $V$ with scalar values [S1].
2. Segmentation volume $S$ defining the reference structure (binary mask or label map) [S1].
3. Transfer function definition $TF(v, d)$ mapping data value $v$ and distance $d$ to color and opacity [S1].

**Outputs:**
Rendered image with optical properties modulated by distance to the segmented structure [S1].

**Data Structures:**
* **Segmentation Volume:** A volume defining the reference structure (binary mask or label map) [S1].
* **Distance Volume:** A 3D grid storing the distance to the surface of the segmented structure [S1]. The resolution of this volume may be lower than $V$ because distances are trilinearly interpolated during rendering, introducing only small inaccuracies near surfaces [S1].
* **2D Look-up Table (LUT):** The transfer function is implemented as a 2D LUT indexed by $(v, d)$ [S1].

**Preprocessing:**
1. Compute the distance transform of the segmentation volume $S$ to generate the Distance Volume [S1].
   * For simple geometric references (points, spheres), this step is skipped; distances are computed analytically at runtime [S1].
   * Typical preprocessing time is ~20 seconds for a $256^3$ volume using CPU-based methods [S1]. GPU acceleration or heuristics can reduce this [S1].

**Rendering Steps:**
1. For each sample point $\mathbf{x}$ along the ray:
2. Read the scalar value $v = V(\mathbf{x})$ [S1].
3. Read the distance $d$ to the segmented structure. If a Distance Volume is used, perform trilinear interpolation on the Distance Volume at $\mathbf{x}$ [S1].
4. Query the 2D LUT with inputs $(v, d)$ to retrieve color $\mathbf{c}$ and opacity $\alpha$ [S1].
5. Composite the sample using standard volume rendering integration [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_dbtf(volume_data, volume_dims, volume_bounds, distance_data, distance_dims, distance_bounds, tf_lut, ray_origin, ray_direction, step_size):
    # Normalize direction to ensure step_size represents physical distance
    dir_len = (ray_direction[0]**2 + ray_direction[1]**2 + ray_direction[2]**2)**0.5
    if dir_len == 0:
        return (0.0, 0.0, 0.0, 0.0)
    ux, uy, uz = ray_direction[0]/dir_len, ray_direction[1]/dir_len, ray_direction[2]/dir_len
    
    # Ray-box intersection (slab method)
    t_min = 0.0
    t_max = float('inf')
    for i in range(3):
        if ray_direction[i] == 0:
            if ray_origin[i] < volume_bounds[i][0] or ray_origin[i] > volume_bounds[i][1]:
                return (0.0, 0.0, 0.0, 0.0)
        else:
            t1 = (volume_bounds[i][0] - ray_origin[i]) / ray_direction[i]
            t2 = (volume_bounds[i][1] - ray_origin[i]) / ray_direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max:
        return (0.0, 0.0, 0.0, 0.0)
        
    acc_color = (0.0, 0.0, 0.0)
    acc_alpha = 0.0
    t = t_min
    while t <= t_max:
        x = ray_origin[0] + t * ux
        y = ray_origin[1] + t * uy
        z = ray_origin[2] + t * uz
        
        # 1. Get data value
        v = trilinear(volume_data, volume_dims, volume_bounds, x, y, z)
        
        # 2. Get distance to segmented structure
        d = trilinear(distance_data, distance_dims, distance_bounds, x, y, z)
        
        # 3. Query Transfer Function
        color, alpha = tf_lut(v, d)
        
        # 4. Composite
        weight = alpha * (1.0 - acc_alpha)
        acc_color = (acc_color[0] + color[0] * weight,
                     acc_color[1] + color[1] * weight,
                     acc_color[2] + color[2] * weight)
        acc_alpha += weight
        
        if acc_alpha >= 1.0:
            break
            
        t += step_size
        
    return (acc_color[0], acc_color[1], acc_color[2], acc_alpha)

def trilinear(grid, dims, bounds, x, y, z):
    # Clamp to bounds
    x = max(bounds[0][0], min(bounds[0][1], x))
    y = max(bounds[1][0], min(bounds[1][1], y))
    z = max(bounds[2][0], min(bounds[2][1], z))
    # Map to grid coordinates [0, dims-1]
    ix = (x - bounds[0][0]) / (bounds[0][1] - bounds[0][0]) * (dims[0] - 1)
    iy = (y - bounds[1][0]) / (bounds[1][1] - bounds[1][0]) * (dims[1] - 1)
    iz = (z - bounds[2][0]) / (bounds[2][1] - bounds[2][0]) * (dims[2] - 1)
    ix0, iy0, iz0 = int(ix), int(iy), int(iz)
    ix1, iy1, iz1 = min(ix0+1, dims[0]-1), min(iy0+1, dims[1]-1), min(iz0+1, dims[2]-1)
    fx, fy, fz = ix-ix0, iy-iy0, iz-iz0
    # Interpolate
    c000 = grid[ix0][iy0][iz0]
    c100 = grid[ix1][iy0][iz0]
    c010 = grid[ix0][iy1][iz0]
    c110 = grid[ix1][iy1][iz0]
    c001 = grid[ix0][iy0][iz1]
    c101 = grid[ix1][iy0][iz1]
    c011 = grid[ix0][iy1][iz1]
    c111 = grid[ix1][iy1][iz1]
    c00 = c000*(1-fx) + c100*fx
    c10 = c010*(1-fx) + c110*fx
    c01 = c001*(1-fx) + c101*fx
    c11 = c011*(1-fx) + c111*fx
    c0 = c00*(1-fy) + c10*fy
    c1 = c01*(1-fy) + c11*fy
    return c0*(1-fz) + c1*fz
```

**Parameters:**
* **Distance Metric:** Euclidean distance to the surface of the segmented structure [S1].
* **Interpolation:** Trilinear interpolation for the distance volume [S1].

**Edge Cases and Pitfalls:**
* **Segmentation Dependency:** Requires a pre-segmented structure [S1]. This makes the method unfeasible for time-dependent (4D) data where segmentation would need to be recomputed every frame [S1].
* **Preprocessing Cost:** CPU-based distance transform computation can be slow (~20s for $256^3$), though GPU or heuristics mitigate this [S1].
* **Resolution Trade-off:** Using a lower-resolution distance volume saves memory but introduces interpolation artifacts near the surface boundary [S1].

## Subtopics

### [Automated Anatomical ROI (AA-ROI)](21191-automated-anatomical-roi-aa-roi.md)
Automated Anatomical ROI (AA-ROI) is a variant that combines automatic image registration (AIR) of patient data to a generic atlas with dbTFs [5451-distance-based-transfer-function.md]. It sets itself apart from standard dbTFs by deriving the distance metric from a registered atlas rather than patient-specific manual segmentation, and from global transfer functions by localizing opacity modulation to specific anatomical compartments via verification zones. It avoids expensive per-patient segmentation.

### Distance-Based Enhancement
Distance-Based Enhancement is a technique proposed by Rieder et al. for functional data display, lesion detection, and path-to-target exploration [S2]. It sets itself apart by designing individual transfer functions for each imaging modality and using distance metrics to enhance the visibility of functional data and lesions in neurosurgical contexts [S2].

## Operating characteristics
* **Time Complexity:** Rendering is real-time capable, requiring 2 3D texture lookups per sample (one for data, one for distance) [S1]. However, the preprocessing dependency on segmentation makes it unsuitable for dynamic/time-series data [S1]. Preprocessing time depends on the distance transform algorithm (e.g., ~20s for $256^3$ on CPU) [S1].
* **Memory Consumption:** Requires 1 additional volume (the distance volume) during rendering [S1]. This volume does not need to be full resolution if trilinear interpolation is used [S1].
* **Strengths:** Provides contextual information about the neighborhood of segmented structures; allows intuitive differentiation of tissues based on proximity to pathology or anatomy [S1].
* **Limitations:** Requires prior segmentation, which is difficult for time-dependent data or complex, unsegmented structures [S1].
* **When to Use:** When the user needs to highlight features relative to a known anatomical landmark or pathology (e.g., tumor margins) and segmentation is available or easily derivable [S1].
* **When Not to Use:** When segmentation is unavailable or impractical [S1].

## Background
The method is discussed in comprehensive surveys of transfer functions [S1], which reference its original formulation by Tschumperlé et al. [TPD06]. It is part of the family of feature-based transfer functions that extend 1D data-based TFs by incorporating additional geometric metrics [S1]. It is primarily used in medical volume rendering to visualize the relationship between tissue types and specific anatomical structures or pathologies [S1].

## Sources
[S1] A Survey of Transfer Functions Suitable for Volume Rendering, https://doi.org/10.2312/vg/vg10/077-083, fetched 2026-10-26
[S2] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
