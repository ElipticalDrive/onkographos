# Perspective Voxel-Driven Splatting
Also called: Perspective Splatting
## Overview
Perspective Voxel-Driven Splatting is an object-order volume rendering technique that computes the 2D screen-space footprint of a 3D voxel under perspective projection to optimize rasterization [S1]. Unlike orthographic splatting, it handles the non-linear perspective transform by explicitly projecting the footprint polygon vertices to determine the screen bounding box, while retaining incremental arithmetic for the inner pixel-mapping loop [S1]. It is distinguished from sibling methods like [Centralized Conics Approach](1243-centralized-conics-approach.md) by its reliance on a parametric intersection scheme for the inner loop rather than conic section evaluation, and from [Exact Half-Space Clipping](3395-exact-half-space-clipping.md) by its approximation of the footprint orientation relative to off-center rays [S1].
## How it works
### Inputs and Outputs
**Inputs:**
- Voxel center coordinates $v_{x,y,z}$ in object space [S1].
- Eye point position (camera origin) [S1].
- Projection matrix or intrinsic parameters defining the perspective transform [S1].
- Voxel radius or kernel support size $r$ [S1].

**Outputs:**
- Screen-space bounding box coordinates ($Ext_{Left}, Ext_{Right}$) defining the pixel range to process [S1].
- Incremental mapping parameters for the inner loop to map image pixels to footprint table entries [S1].

### Data Structures
- **Footprint Table:** A 2D texture or array storing precomputed kernel values (density/opacity) for the voxel footprint [S1].
- **Plane Coefficients:** Four values $(A, B, C, D)$ defining the plane equation $Ax + By + Cz + D = 0$ for the footprint polygon [G].
- **Basis Vectors:** Two orthogonal 3D vectors $\mathbf{u}$ and $\mathbf{w}$ lying on the footprint plane [G].

### Steps
1. **Coordinate System Fix:** Fix the coordinate system at the eye point [S1].
2. **Center Ray & Plane Equation:** Compute the center ray vector $\mathbf{c} = \text{eye} - v_{x,y,z}$ [S1]. Normalize $\mathbf{c}$ to obtain the normal vector $\mathbf{n}$ [S1]. Compute the plane equation coefficients of the footprint polygon using $\mathbf{n}$ [S1].
3. **Basis Vector Computation:** Compute two orthogonal vectors $\mathbf{u}$ and $\mathbf{w}$ on the plane defined by $\mathbf{n}$ [S1]. Choose $\mathbf{u}$ and $\mathbf{w}$ such that they project onto the two major axes of the image [S1].
4. **Vertex Computation:** Compute the spatial $x,y,z$ positions of the four footprint polygon vertices in object space using $\mathbf{u}$ and $\mathbf{w}$ [S1].
5. **Perspective Projection:** Perspectively project the four vertices onto the image plane to yield the rectangular extent of the footprint image ($Ext_{Right}$ and $Ext_{Left}$) [S1].
6. **Incremental Mapping Setup:** Express the intersections of pixel rays with the footprint polygon parametrically to set up an incremental scheme for mapping image pixels to footprint table entries (inner loop) [S1].

### Formulas
- **Center Ray:** $\mathbf{c} = \text{eye} - v_{x,y,z}$ [S1].
- **Normal Vector:** $\mathbf{n} = \frac{\mathbf{c}}{\|\mathbf{c}\|}$ [S1].
- **Plane Equation:** $Ax + By + Cz + D = 0$, where $(A,B,C) = \mathbf{n}$ and $D = -\mathbf{n} \cdot v_{x,y,z}$ [G].
- **Position Indexing Error:** The error in lookup table indexing due to the angle $\alpha$ between the center ray $\mathbf{r}$ and an off-center ray $\mathbf{r}'$ is given by:
  $$ dr' - dr = dr(1 - \cos\alpha) $$
  where $dr$ is the distance along the center ray and $dr'$ is the distance along the off-center ray [S1].

### Parameters
- **Voxel Radius/Support:** Determines the size of the footprint polygon [S1].
- **View Cone Angle:** Large angles significantly increase the indexing error [S1].

### Edge Cases and Pitfalls
- **Orientation Error:** The footprint polygon is orthogonal to the center ray [S1]. Off-center rays (e.g., $r'$) intersect the polygon at an angle $\alpha$ [S1]. This causes a position indexing error in the lookup table [S1].
- **Magnitude of Error:** The error $dr(1 - \cos\alpha)$ is small for most cases [S1]. It becomes significant only when voxels are close to the image plane and viewed at large view cone angles [S1].
- **Non-Linearity:** Incremental arithmetic cannot be used for mapping the footprint polygon to the image plane due to the non-linearity of the perspective transform [S1]. This requires explicit vertex projection [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def perspective_voxel_splatting(voxel_center, eye_point, voxel_radius, projection_matrix, image_resolution, footprint_table):
    # Step 1: Fix coordinate system at eye point and compute center ray
    center_ray = [eye_point[i] - voxel_center[i] for i in range(3)]  # [S1]
    
    # Step 2: Compute plane equation coefficients using normalized center ray
    norm_c = (center_ray[0]**2 + center_ray[1]**2 + center_ray[2]**2)**0.5  # [S1]
    normal = [c / norm_c for c in center_ray]  # [S1]
    A, B, C = normal
    D = -(normal[0]*voxel_center[0] + normal[1]*voxel_center[1] + normal[2]*voxel_center[2])  # [G]
    
    # Step 3: Compute two orthogonal vectors u and w on the plane
    # Chosen to project onto the two major axes of the image [S1]
    up = [0.0, 1.0, 0.0]
    if abs(normal[0]*up[0] + normal[1]*up[1] + normal[2]*up[2]) > 0.999:
        up = [1.0, 0.0, 0.0]
    u = [normal[1]*up[2] - normal[2]*up[1], normal[2]*up[0] - normal[0]*up[2], normal[0]*up[1] - normal[1]*up[0]]
    u_norm = (u[0]**2 + u[1]**2 + u[2]**2)**0.5
    u = [ui / u_norm for ui in u]
    w = [u[1]*normal[2] - u[2]*normal[1], u[2]*normal[0] - u[0]*normal[2], u[0]*normal[1] - u[1]*normal[0]]  # [G]
    
    # Step 4: Compute spatial x,y,z positions of the four footprint polygon vertices in object space
    v1 = [voxel_center[i] + voxel_radius * u[i] + voxel_radius * w[i] for i in range(3)]
    v2 = [voxel_center[i] - voxel_radius * u[i] + voxel_radius * w[i] for i in range(3)]
    v3 = [voxel_center[i] - voxel_radius * u[i] - voxel_radius * w[i] for i in range(3)]
    v4 = [voxel_center[i] + voxel_radius * u[i] - voxel_radius * w[i] for i in range(3)]
    vertices = [v1, v2, v3, v4]  # [S1]
    
    # Step 5: Perspectively project the four vertices onto the image plane
    screen_vertices = []
    for v in vertices:
        clip = [0.0, 0.0, 0.0, 0.0]
        for i in range(4):
            clip[i] = sum(projection_matrix[i*4 + j] * (v[j] if j < 3 else 1.0) for j in range(4))
        ndc = [c / clip[3] for c in clip[:3]]
        screen = [(ndc[0] + 1.0) * 0.5 * image_resolution[0], (ndc[1] + 1.0) * 0.5 * image_resolution[1]]
        screen_vertices.append(screen)
        
    Ext_Left = min(v[0] for v in screen_vertices)
    Ext_Right = max(v[0] for v in screen_vertices)
    Ext_Top = max(v[1] for v in screen_vertices)
    Ext_Bottom = min(v[1] for v in screen_vertices)  # [S1]
    
    # Step 6: Express intersections of pixel rays with the footprint polygon parametrically
    # Set up an incremental scheme to map image pixels within the bounding box to footprint table entries [S1]
    # The sources do not provide the exact incremental update equations, but the setup uses ray-plane intersection derivatives [G]
    # dx_step, dy_step would be computed here based on the parametric intersection of rays from eye through (x,y,1) with the plane.
    
    return {
        "bounding_box": (Ext_Left, Ext_Right, Ext_Top, Ext_Bottom),
        "incremental_params": "Computed from parametric ray-plane intersection setup"
    }
```
## Operating characteristics
- **Time Complexity:** Mapping the footprint polygon to the screen requires approximately 100 multiplications, additions, divisions, and 2 square roots per voxel [S1]. The inner loop requires 10 additions, multiplications, and divisions per pixel [S1].
- **Memory Complexity:** Requires storage for the footprint table (texture map) and temporary variables for plane coefficients and basis vectors [S1].
- **Measured Performance:** The outer loop mapping footprint polygon to screen is $O(N)$ per voxel, while the inner loop mapping pixels to the footprint table is $O(n)$ for each voxel [S1].
- **Scaling:** Performance scales with the number of voxels $N$ and the number of pixels in the footprint [S1]. Culling can reduce the effective $N$ [S1].
- **Strengths:** Retains the efficiency of incremental arithmetic in the inner loop, which is faster than full perspective division for every pixel [S1]. Accurate line integral for the center ray [S1].
- **Limitations:** Approximately 4 times more expensive than orthographic splatting for X-ray type summation rendering [S1]. Significant error in position indexing for voxels close to the image plane viewed at large angles [S1].
- **When to Use:** When perspective accuracy is required and the performance overhead of the outer loop is acceptable [S1].
- **When Not to Use:** When orthographic projection is sufficient, or when performance is critical and the 4x overhead is prohibitive [S1].
## Background
Perspective Voxel-Driven Splatting was introduced in the context of fast perspective volume rendering [S1]. It addresses the challenge of applying splatting techniques, which are traditionally efficient in orthographic view, to perspective projections [S1]. The method was developed to leverage the efficiency of voxel-driven approaches while handling the non-linearities of perspective transforms [S1].
## Sources
[S1] Fast perspective volume rendering with splatting by utilizing a ray-driven approach, https://doi.org/10.5555/244979.245004, fetched 2026-11-01
