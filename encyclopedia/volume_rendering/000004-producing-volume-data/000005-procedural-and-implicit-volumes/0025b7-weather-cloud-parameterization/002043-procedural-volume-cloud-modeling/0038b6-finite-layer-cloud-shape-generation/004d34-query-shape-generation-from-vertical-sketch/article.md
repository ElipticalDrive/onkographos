# Query Shape Generation from Vertical Sketch


## Overview
This method generates a 3D query shape for cloud volume retrieval by extruding a user-sketched 2D vertical profile into a volume where every cross-section is an ellipsoid [S1]. It solves the problem of converting a simple 2D artistic sketch into a volumetric representation suitable for similarity matching against a pre-simulated database [S1]. It differs from its sibling [Cumulonimbus and Cumulus Shape Generation](8296-cumulonimbus-and-cumulus-shape-generation.md) by focusing on layer-cloud-like ellipsoidal cross-sections derived from a single vertical curve, rather than complex convective structures [S1]. It serves as the geometric foundation for [Sketch-based Cloud Volume Retrieval via SVD](16210-sketch-based-cloud-volume-retrieval-via-svd.md), which uses this shape for database matching [S1].

## How it works
**Inputs:**
1. User-specified cloud plane height [S1].
2. User-specified horizontal thickness parameter $d$ [S1].
3. User-sketched 2D curve representing the vertical shape of the desired clouds [S1].

**Outputs:**
A 3D query shape defined by its horizontal thickness $T(x, z)$ at any point $(x, 0, z)$ in the local coordinate system [S1].

**Data Structures:**
The method does not explicitly store a voxel grid or mesh in this generation phase; it defines the shape analytically via the thickness function $T(x, z)$ [S1]. The input sketch is treated as a set of points defining the height function $h(x)$ [S1].

**Steps:**
1. **Generate Cloud Plane:** Create a horizontal plane at the user-specified height [S1].
2. **Sketch Input:** The user sketches the vertical shape of the desired clouds as a single continuous curve on the screen [S1].
3. **Project Endpoints:** Identify the start and end points of the sketched curve. Project the line segment connecting these two endpoints onto the cloud plane [S1].
4. **Create Vertical Plane:** Construct a vertical plane that is perpendicular to the cloud plane and contains the projected line segment [S1].
5. **Project Sketch:** Project the user's sketched curve onto this vertical plane [S1].
6. **Define Local Coordinate System:** Establish a local coordinate system $(x, y, z)$ with the following properties [S1]:
   * Origin: Center of the line segment connecting the endpoints of the sketched curve.
   * $x$-axis: Coincides with the direction of the line segment [S1].
   * $z$-axis: Coincides with the normal vector of the cloud plane [S1].
   * $y$-axis: Completes the right-handed system, perpendicular to both $x$ and $z$ [G].
7. **Extract Height Function:** Determine the height of the vertical shape at each $x$ coordinate, denoted as $h(x)$, based on the projected sketch in the local coordinate system [S1].
8. **Compute Thickness:** For each point $(x, 0, z)$ within the bounds of the shape, compute the horizontal thickness $T(x, z)$ using the formula below [S1].

**Formula:**
The horizontal thickness $T(x, z)$ at a point $(x, 0, z)$ is given by:

$$
T(x, z) = \pm d \sqrt{1 - \left(\frac{z}{h(x)}\right)^2} \quad \text{for } 0 < z < h(x)
$$

Where:
* $T(x, z)$ is the horizontal thickness at position $x$ and height $z$ [S1].
* $d$ is the user-specified parameter for horizontal thickness [S1].
* $h(x)$ is the height of the vertical shape at $(x, 0, 0)$ [S1].
* The $\pm$ indicates that the thickness extends symmetrically in the $y$ direction (positive and negative $y$) [S1].

**Parameters:**
* $d$: User-specified parameter used to adjust the horizontal thickness of the query shape [S1]. Typical values for $d$ are not given in the sources. The source notes an experimental value of $\alpha = 0.9$ for the SVD approximation step, but not for $d$ [S1].

**Edge Cases and Pitfalls:**
* **Zero Height:** If $h(x) = 0$ at any point, the term $\frac{z}{h(x)}$ becomes undefined [S1]. Implementers must handle points where the sketch height is zero or negative by excluding them or clamping [G].
* **Boundary Conditions:** The formula applies strictly within the vertical extent of the sketch ($0 < z < h(x)$) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_query_shape(sketch_points, cloud_plane_normal, d):
    """
    Generates a query shape from a vertical sketch.
    
    Args:
        sketch_points: List of 2D tuples (u, v) representing the user's sketch in screen space.
        cloud_plane_normal: 3D vector representing the normal of the cloud plane.
        d: User-specified horizontal thickness parameter.
        
    Returns:
        A callable function get_thickness(x, z) that returns the horizontal thickness.
    """
    if len(sketch_points) < 2:
        raise ValueError("Sketch must have at least two points")

    # Step 1-3: Project endpoints and define line segment
    start = sketch_points[0]
    end = sketch_points[-1]
    dx = end[0] - start[0]
    dz = end[1] - start[1]
    seg_len = math.hypot(dx, dz)
    if seg_len == 0:
        raise ValueError("Start and end points are identical")

    # Step 4-6: Define local coordinate system via rotation
    # Rotate sketch so the segment aligns with the local x-axis
    theta = math.atan2(dz, dx)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    local_points = []
    for p in sketch_points:
        px, pz = p[0] - start[0], p[1] - start[1]
        rx = px * cos_t + pz * sin_t
        rz = -px * sin_t + pz * cos_t
        local_points.append((rx, rz))

    # Shift origin to center of segment
    center_x = seg_len / 2.0
    final_points = [(rx - center_x, rz) for rx, rz in local_points]

    # Step 7: Extract height function h(x)
    final_points.sort(key=lambda p: p[0])
    xs = [p[0] for p in final_points]
    hs = [p[1] for p in final_points]

    def get_h(x):
        if x < xs[0] or x > xs[-1]:
            return 0.0
        for i in range(len(xs) - 1):
            if xs[i] <= x <= xs[i+1]:
                if xs[i+1] == xs[i]:
                    return hs[i]
                t = (x - xs[i]) / (xs[i+1] - xs[i])
                return hs[i] + t * (hs[i+1] - hs[i])
        return 0.0

    # Step 8: Compute thickness T(x, z)
    def get_thickness(x, z):
        h_x = get_h(x)
        if h_x <= 0:
            return 0.0
        if z <= 0 or z >= h_x:
            return 0.0
        term = 1.0 - (z / h_x) ** 2
        if term < 0:
            return 0.0
        return d * math.sqrt(term)

    return get_thickness
```

## Subtopics

### [Sketch-based Cloud Volume Retrieval via SVD](16210-sketch-based-cloud-volume-retrieval-via-svd.md)
Sketch-based Cloud Volume Retrieval via SVD is a method for retrieving realistic 3D cloud volumes from a pre-simulated database by matching a user-sketched 2D shape to 3D data using Singular Value Decomposition (SVD) basis vectors for efficient similarity calculation. It differs from direct voxel comparison by projecting both the query and database volumes into a low-dimensional subspace, reducing the computational cost of similarity search from proportional to the total number of voxels $N$ to proportional to the number of basis vectors $K$. Choose this method when fast database matching is required for layer clouds. It builds on [Query Shape Generation from Vertical Sketch](13408-query-shape-generation-from-vertical-sketch.md) by converting the generated query shape into a volumetric representation suitable for database matching.

## Operating characteristics
**Time and Memory Complexity:**
The generation process scales linearly with the number of sketch points $N$ [G]. The generation phase stores the sketch points and parameter $d$ [S1]. The retrieval database stores basis vectors $u_k$ and coefficients $w_{nk}$ instead of full voxel grids to reduce storage [S1]. The subsequent retrieval process using SVD has a complexity proportional to the number of basis vectors $K$, which is much smaller than the total number of voxels $N$ [S1].

**Measured Performance:**
Specific performance metrics for the shape generation step are not provided in the sources [S1]. However, the SVD-based retrieval process reduces storage cost to 84% of the original and accelerates retrieval [S1].

**Strengths and Limitations:**
* **Strengths:** Simple to implement; allows intuitive user input via sketching; generates smooth ellipsoidal cross-sections suitable for layer clouds [S1].
* **Limitations:** Limited to shapes that can be represented by a single vertical curve; assumes ellipsoidal cross-sections which may not fit all cloud types; requires a pre-simulated database for retrieval [S1].

**When to Use:**
Use this method when the user wants to quickly generate a cloud volume shape for layer clouds (e.g., Stratus, Altostratus) using a simple 2D sketch and intends to retrieve a similar volume from a database [S1].

**When Not to Use:**
Do not use this method for convective clouds (e.g., Cumulonimbus) which require more complex shapes [S1]. Do not use it if a direct volumetric generation without database retrieval is required [S1].

## Background
This method was introduced in the context of a sketch-based system for cloud volume retrieval from simulated datasets for realistic image synthesis [S1]. It is part of a pipeline that allows users to interactively specify cloud shapes and retrieve realistic volumes from a database [S1]. The method relies on the assumption that cloud cross-sections can be approximated by ellipsoids [S1].

## Sources
[S1] A sketch-based system for cloud volume retrieval from simulated dataset for realistic image synthesis, https://doi.org/10.1145/2817675.2817690, fetched 2026-11-05
