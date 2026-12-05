# Curved Plane Reconstruction

Also called: Curved MPR, Curved Multiplanar Reconstruction, Curved Planar Reformation

## Overview
Curved Plane Reconstruction (CPR) extracts a 2D cross-section of a 3D volume along a user-defined curved path, typically the centerline of a tubular structure such as a blood vessel or nerve canal [S1, S2]. Unlike standard Multiplanar Reconstruction (MPR) which cuts along orthogonal planes, CPR "unrolls" a winding structure into a straightened 2D image, allowing the visualization of its entire length and cross-sectional integrity in a single view [S2]. It is distinct from [2D Volume Cross-Section Rendering](1764-2d-volume-cross-section-rendering.md) because it does not assume a planar geometry; instead, it dynamically defines the sampling surface based on a non-linear trajectory [S1].

## How it works
**Inputs:**
1. **Volume Data ($V$):** A 3D scalar field defined on a regular grid with spacing $(\Delta x, \Delta y, \Delta z)$ [G].
2. **Path Definition ($P$):** A sequence of $N$ control points $\mathbf{p}_i = (x_i, y_i, z_i)$ for $i=0 \dots N-1$, selected by the user along the centerline of the target structure [S1, S2].
3. **Sampling Parameters:**
   * $N_u, N_v$: The resolution of the output 2D image in the longitudinal ($u$) and lateral ($v$) directions [G].
   * $W$: The width of the reformation strip in world units [G].

**Outputs:**
* **Image ($I$):** A 2D array of size $N_u \times N_v$, where each pixel represents the intensity of the volume at a specific location on the curved surface [G].

**Data Structures:**
* **Path Curve ($C(u)$):** A continuous parametric curve derived from the discrete control points $\mathbf{p}_i$ [G].
* **Frenet Frame:** For each point $u$ along the curve, a local coordinate system $(\mathbf{T}(u), \mathbf{N}(u), \mathbf{B}(u))$ is computed, where $\mathbf{T}$ is the tangent, $\mathbf{N}$ is the normal, and $\mathbf{B}$ is the binormal [G].

**Steps:**
1. **Path Interpolation:** Fit a smooth curve $C(u)$ through the control points $\mathbf{p}_i$ [G].
2. **Frame Construction:** For each $u$, compute the tangent vector $\mathbf{T}(u) = \frac{dC}{du} / \| \frac{dC}{du} \|$ [G]. Compute the normal $\mathbf{N}(u)$ and binormal $\mathbf{B}(u)$ to form an orthonormal basis [G].
3. **Output Grid Generation:** Create a 2D grid of coordinates $(u, v)$ where $u \in [0, L]$ and $v \in [-W/2, W/2]$ [G].
4. **3D Coordinate Mapping:** For each pixel $(u, v)$, compute the corresponding 3D position $\mathbf{r}(u, v)$ [G].
5. **Volume Sampling:** For each $\mathbf{r}(u, v)$, sample the volume $V$ using trilinear interpolation [G].
6. **Image Assembly:** Store $I(u, v)$ in the output image array [G].

**Formulas:**
* Curve parameterization: $u \in [0, L]$, where $L$ is the total arc length of the path [G].
* Frame basis: $\mathbf{T}(u) = \frac{dC}{du} / \| \frac{dC}{du} \|$, $\mathbf{B}(u) = \mathbf{T}(u) \times \mathbf{U}$, $\mathbf{N}(u) = \mathbf{B}(u) \times \mathbf{T}(u)$, where $\mathbf{U}$ is a fixed reference vector [G].
* Surface point: $\mathbf{r}(u, v) = C(u) + v \cdot \mathbf{N}(u)$ [G].
* Voxel coordinate: $(x_v, y_v, z_v) = \left( \frac{r_x}{\Delta x}, \frac{r_y}{\Delta y}, \frac{r_z}{\Delta z} \right)$ [G].

**Parameters:**
* Typical values: Not given in the sources [G].

**Edge Cases and Pitfalls:**
* **Distortion:** Structures outside the defined path are geometrically distorted because the plane is forced to follow the vessel curvature [S1].
* **Frame Twist:** If the path has zero curvature or inflection points, the Frenet frame may twist uncontrollably [G].
* **Resolution:** The output resolution must be sufficient to avoid aliasing artifacts when "unrolling" the curve [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def curved_plane_reconstruction(volume, control_points, width, u_res, v_res, spacing):
    """
    volume: 3D list of lists of lists indexed as [z][y][x]
    control_points: list of (x, y, z) tuples in world coordinates
    width: float, lateral width of the strip in world units
    u_res: int, number of pixels along the path
    v_res: int, number of pixels across the width
    spacing: tuple (dx, dy, dz), voxel spacing in world units
    """
    pts = control_points
    n = len(pts)
    if n < 2:
        return []
    
    # 1. Compute arc length and parameterize
    cum_dists = [0.0]
    for i in range(1, n):
        dx = pts[i][0] - pts[i-1][0]
        dy = pts[i][1] - pts[i-1][1]
        dz = pts[i][2] - pts[i-1][2]
        cum_dists.append(cum_dists[-1] + math.sqrt(dx*dx + dy*dy + dz*dz))
    total_length = cum_dists[-1]
    
    # 2. Interpolate curve C(t) and tangent T(t) for t in [0, 1]
    def get_point(t):
        t_scaled = t * total_length
        idx = 0
        while idx < n - 1 and cum_dists[idx+1] < t_scaled:
            idx += 1
        if idx >= n - 1:
            return pts[-1]
        seg_len = cum_dists[idx+1] - cum_dists[idx]
        if seg_len == 0:
            return pts[idx]
        local_t = (t_scaled - cum_dists[idx]) / seg_len
        x = pts[idx][0] + local_t * (pts[idx+1][0] - pts[idx][0])
        y = pts[idx][1] + local_t * (pts[idx+1][1] - pts[idx][1])
        z = pts[idx][2] + local_t * (pts[idx+1][2] - pts[idx][2])
        return (x, y, z)

    def get_tangent(t):
        h = 1e-5
        p1 = get_point(min(t + h, 1.0))
        p2 = get_point(max(t - h, 0.0))
        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        dz = p1[2] - p2[2]
        length = math.sqrt(dx*dx + dy*dy + dz*dz)
        if length < 1e-9:
            return (0.0, 0.0, 1.0)
        return (dx/length, dy/length, dz/length)

    # 3. Generate output image
    image = [[0.0] * v_res for _ in range(u_res)]
    
    # Handle degenerate resolutions
    if u_res < 2:
        t_values = [0.0]
    else:
        t_values = [i / (u_res - 1) for i in range(u_res)]
        
    if v_res < 2:
        v_offsets = [0.0]
    else:
        v_offsets = [width * (j / (v_res - 1) - 0.5) for j in range(v_res)]
        
    up = (0.0, 0.0, 1.0)
    
    for i, t in enumerate(t_values):
        center = get_point(t)
        tangent = get_tangent(t)
        
        # Compute binormal and normal using a fixed reference vector [G]
        bx = tangent[1]*up[2] - tangent[2]*up[1]
        by = tangent[2]*up[0] - tangent[0]*up[2]
        bz = tangent[0]*up[1] - tangent[1]*up[0]
        b_len = math.sqrt(bx*bx + by*by + bz*bz)
        
        if b_len < 1e-9:
            up = (1.0, 0.0, 0.0)
            bx = tangent[1]*up[2] - tangent[2]*up[1]
            by = tangent[2]*up[0] - tangent[0]*up[2]
            bz = tangent[0]*up[1] - tangent[1]*up[0]
            b_len = math.sqrt(bx*bx + by*by + bz*bz)
            
        binormal = (bx/b_len, by/b_len, bz/b_len)
        normal = (tangent[1]*binormal[2] - tangent[2]*binormal[1],
                  tangent[2]*binormal[0] - tangent[0]*binormal[2],
                  tangent[0]*binormal[1] - tangent[1]*binormal[0])
        
        for j, offset in enumerate(v_offsets):
            px = center[0] + offset * normal[0]
            py = center[1] + offset * normal[1]
            pz = center[2] + offset * normal[2]
            
            vx = px / spacing[0]
            vy = py / spacing[1]
            vz = pz / spacing[2]
            
            val = trilinear_interpolate(volume, vx, vy, vz)
            image[i][j] = val
            
    return image

def trilinear_interpolate(volume, x, y, z):
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    z0 = int(math.floor(z))
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1
    
    # Clamp indices to valid voxel ranges [G]
    x0 = max(0, min(x0, len(volume[0][0])-2))
    x1 = max(0, min(x1, len(volume[0][0])-1))
    y0 = max(0, min(y0, len(volume[0])-2))
    y1 = max(0, min(y1, len(volume[0])-1))
    z0 = max(0, min(z0, len(volume)-2))
    z1 = max(0, min(z1, len(volume)-1))
    
    dx = x - x0
    dy = y - y0
    dz = z - z0
    
    c00 = volume[z0][y0][x0] * (1-dx) + volume[z0][y0][x1] * dx
    c01 = volume[z0][y1][x0] * (1-dx) + volume[z0][y1][x1] * dx
    c10 = volume[z1][y0][x0] * (1-dx) + volume[z1][y0][x1] * dx
    c11 = volume[z1][y1][x0] * (1-dx) + volume[z1][y1][x1] * dx
    
    i0 = c00 * (1-dy) + c01 * dy
    i1 = c10 * (1-dy) + c11 * dy
    
    return i0 * (1-dz) + i1 * dz
```

## Operating characteristics
* **Time Complexity:** $O(N_u \cdot N_v)$ for per-pixel volume sampling and frame evaluation [G].
* **Memory Complexity:** $O(N_u \cdot N_v)$ for the output image [G].
* **Strengths:** Allows visualization of the entire length of a tubular structure (e.g., coronary arteries, mandibular canal) in a single 2D image, facilitating the identification of stenoses, dilatations, and defects [S2].
* **Limitations:** Geometric distortion of adjacent structures; dependent on accurate path definition [S1].
* **When to Use:** Preoperative CT staging of pancreatic carcinoma to assess vascular involvement; dental imaging to depict the mandibular canal and roots; vascular imaging to identify defects in winding vessels [S2].
* **When Not to Use:** When precise geometric relationships with non-tubular adjacent structures are required, as these are distorted [S1].

## Background
Curved Plane Reconstruction is a subcategory of Multiplanar Reconstruction (MPR) [S2]. It was developed to address the limitations of standard MPR in visualizing winding anatomical structures [G]. It is particularly prevalent in CT imaging, especially with the advent of Multidetector CT (MDCT), which provides isotropic voxels suitable for such reformatting [S2]. Key applications include the visualization of the right coronary artery [S1] and the mandibular canal in dental CT [S2].

## Sources
[S1] Introduction to the Language of Three-dimensional Imaging with Multidetector CT, https://doi.org/10.1148/rg.255055044, fetched 2026-10-26
[S2] The diagnostic contribution of CT volumetric rendering ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC2890933/, fetched 2026-10-27
