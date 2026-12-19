# Mean-Square Error Metric for Scalar Fields

Also called: EMS, Tetrahedral MSE

## Overview
The Mean-Square Error (EMS) metric quantifies the approximation error of a scalar field within a tetrahedron by comparing the original sampled field values to a linearly interpolated approximation [S1, S2]. It is a data-independent error metric used in adaptive mesh refinement to guide subdivision decisions [S1, S2]. Unlike data-dependent metrics, EMS refines regions based solely on field variation, which can lead to unnecessary computation near the viewpoint if the isosurface is absent [S1].

## How it works
**Inputs:**
- A tetrahedron $T$ defined by four vertices [S1, S2].
- The original trivariate scalar field $F$, sampled at discrete locations [S1, S2].
- The scalar values of $F$ at the vertices of $T$ [S1, S2].

**Outputs:**
- A scalar error value $\mathcal{E}_{MS}(T)$ representing the mean squared difference between the original field and the linear interpolation within $T$ [S2].

**Data Structures:**
- The tetrahedron $T$ is represented by an array of 4 vertex positions and 4 scalar values [S1, S2].
- Sample points $\mathbf{x}$ are the discrete locations where $F$ is defined that fall within the volume of $T$ [S1, S2].

**Steps:**
1. Identify all sample points $\mathbf{x}$ of the original field $F$ that lie within the volume of tetrahedron $T$ [S1, S2].
2. For each sample point $\mathbf{x}$, compute the original field value $F(\mathbf{x})$ [S1, S2].
3. Compute the linearly interpolated value $f(\mathbf{x})$ at $\mathbf{x}$ using the scalar values at the four vertices of $T$ [S1, S2].
4. Calculate the squared difference $(F(\mathbf{x}) - f(\mathbf{x}))^2$ for each sample point [S2].
5. Sum these squared differences over all sample points $\mathbf{x} \in T$ [S2].
6. Divide the sum by the volume $|T|$ spanned by the tetrahedron to obtain the mean [S1, S2].

**Formula:**
The mean-square error for a tetrahedron $T$ is defined as [S1, S2]:

$$ \mathcal{E}_{MS}(T) = \frac{1}{|T|} \sum_{\mathbf{x} \in T} (F(\mathbf{x}) - f(\mathbf{x}))^2 $$

Where:
- $|T|$ is the volume spanned by tetrahedron $T$ [S1, S2].
- $F(\mathbf{x})$ is the original scalar field value at sample point $\mathbf{x}$ [S1, S2].
- $f(\mathbf{x})$ is the value at $\mathbf{x}$ linearly interpolated from the values at the vertices of $T$ [S1, S2].
- The sum is over all sample values of $F$ at vertices $\mathbf{x}$ that lie in $T$ [S1, S2].

**Parameters:**
- If a root-mean-square error (RMSE) is preferred instead of mean-square error, the subdivision threshold parameter $\alpha$ should be doubled [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_ems(tet_vertices, tet_scalars, original_field, sample_points):
    """
    Computes the Mean-Square Error for a tetrahedron.
    
    Args:
        tet_vertices: List of 4 numpy arrays (x, y, z) for vertex positions.
        tet_scalars: List of 4 floats for scalar values at each vertex.
        original_field: Callable returning F(x) for any 3D point x.
        sample_points: List of 3D coordinates representing sample points of F.
        
    Returns:
        float: The EMS value for the tetrahedron.
    """
    import numpy as np
    
    v0, v1, v2, v3 = tet_vertices
    s0, s1, s2, s3 = tet_scalars
    
    # 1. Filter sample points that lie inside the tetrahedron
    points_in_tet = []
    for x in sample_points:
        if is_inside_tetrahedron(x, v0, v1, v2, v3):
            points_in_tet.append(x)
            
    if not points_in_tet:
        return 0.0
        
    # 2. Calculate volume of the tetrahedron |T|
    # Volume = |(v1-v0) . ((v2-v0) x (v3-v0))| / 6
    vol = abs(np.dot(v1 - v0, np.cross(v2 - v0, v3 - v0))) / 6.0
    
    sum_squared_diff = 0.0
    
    for x in points_in_tet:
        # 3. Get original field value F(x)
        f_orig = original_field(x)
        
        # 4. Compute linearly interpolated value f(x)
        bary = compute_barycentric_coordinates(x, v0, v1, v2, v3)
        f_interp = bary[0] * s0 + bary[1] * s1 + bary[2] * s2 + bary[3] * s3
        
        # 5. Accumulate squared difference
        diff = f_orig - f_interp
        sum_squared_diff += diff * diff
        
    # 6. Compute Mean Square Error (divide by volume |T|, not point count)
    if vol == 0:
        return 0.0
        
    ems = sum_squared_diff / vol
    return ems

def is_inside_tetrahedron(p, v0, v1, v2, v3):
    """
    Checks if point p is inside tetrahedron defined by v0, v1, v2, v3.
    Uses barycentric coordinates. If all are >= 0, it is inside.
    """
    bary = compute_barycentric_coordinates(p, v0, v1, v2, v3)
    return all(w >= 0.0 for w in bary)

def compute_barycentric_coordinates(p, v0, v1, v2, v3):
    """
    Computes barycentric coordinates of point p relative to tetrahedron v0..v3.
    Returns [w0, w1, w2, w3] such that p = w0*v0 + w1*v1 + w2*v2 + w3*v3.
    """
    import numpy as np
    # Compute volume of tetrahedron
    vol = np.dot(v1 - v0, np.cross(v2 - v0, v3 - v0))
    if vol == 0:
        return [1.0, 0.0, 0.0, 0.0]
        
    # Barycentric coordinates using signed volumes
    w1 = np.dot(p - v0, np.cross(v2 - v0, v3 - v0)) / vol
    w2 = np.dot(v1 - v0, np.cross(p - v0, v3 - v0)) / vol
    w3 = np.dot(v1 - v0, np.cross(v2 - v0, p - v0)) / vol
    w0 = 1.0 - w1 - w2 - w3
    
    return [w0, w1, w2, w3]
```

**Edge Cases and Pitfalls:**
- **Viewpoint Refinement:** Using EMS alone may cause unnecessary refinement near the viewpoint even if the isosurface is not present in that region, leading to wasted computation [S1]. Data-dependent metrics solve this by restricting refinement to regions close to a chosen isovalue [S1].
- **Screen-Space Error:** The metric can be projected onto the screen to obtain a screen-space error, which accounts for view-dependent visual importance [S1, S2].

## Subtopics

### [Field Error Metric](14443-field-error-metric.md)
The Field Error Metric estimates approximation error in simplified meshes by measuring discrepancies in scalar field values between the original and simplified representations. It complements surface boundary error metrics by evaluating internal data variations within the mesh domain.

### Standard Deviation Model (SDM) for Error Quantification
A local measurement model used to quantify the errors introduced into low resolution approximations of the original data set [S3]. The SDM is expressed as:
$$ e = \sqrt{\frac{1}{n}[(V_1 - V)^2 + (V_2 - V)^2 + \cdots + (V_n - V)^2]} $$
where $e$ is a local measurement of the error based on $n$ grid points; $n$ is the number of grid points used to calculate a weighted average of $V$; $V_1, V_2, \cdots, V_n$ are the attribute values resident on those grid points; $V$ is the weighted average value based on $V_1, V_2, \cdots, V_n$ [S3].

### MSE Reconstruction Comparison
A method to compare accuracy of re-sampling functions by sub-sampling an image, re-sampling it back to original size, and calculating the mean square error between original and re-sampled grey-values [S4, unofficial]. Steps include: 1. Sub-sample a 2D image. 2. Re-sample to original size using candidate function. 3. Compare grey-values with original. 4. Calculate mean square error [S4, unofficial]. It is used to evaluate accuracy of re-sampling functions in applications where grey-values must be displayed at higher resolution, details are blown up, or images are transformed [S4, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides a quantitative measure of interpolation error within a tetrahedron [S1, S2].
- **Limitations:** It is data-independent, meaning it does not account for the visual importance of the isosurface or the viewer's position unless projected to screen space [S1]. This can lead to over-refinement in empty regions near the camera [S1].
- **When to use:** When a strict bound on field approximation error is required, or as a baseline for adaptive refinement before applying data-dependent filters [S1].
- **When not to use:** When computational efficiency is critical and the isosurface is sparse, as it may refine empty space unnecessarily [S1].

## Background
The Mean-Square Error metric for scalar fields was introduced in the context of adaptive multi-valued volume data visualization [S1, S2]. It is used to guide the adaptive refinement of tetrahedral meshes during fly-through exploration of data sets [S1]. The metric compares the original scalar field to a downsampled approximation by summing squared difference values at all original sample points within a tetrahedron [S1, S2].

## Sources
[S1] Adaptive Multi-Valued Volume Data Visualization using Data-Dependent Error Metrics, https://doi.org/10.2316/journal.205.2005.2.205-4291, fetched 2026-10-26
[S2] Adaptive Multi-valued Volume Data Visualization Using ..., https://web.cs.ucdavis.edu/~hamann/GrayLinsenHamannJoy2003.pdf, fetched 2026-10-27
[S3] Visualizing uncertainty in multi-resolution volumetric data using marching cubes, https://doi.org/10.1145/2254556.2254649, fetched 2026-11-05
[S4] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
