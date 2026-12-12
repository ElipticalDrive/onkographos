# Ray-Mesh Intersection Sampling with Priority Material Assignment

Also called: Mesh-Based Material Assignment, Priority Rule Assignment

## Overview
This method determines the material composition at each sample point along a view ray by intersecting the ray with a set of organ meshes, decomposing the ray into segments between intersections, and assigning materials based on a strict priority hierarchy to resolve overlaps [S1, unofficial]. It differs from voxel-level segmentation approaches by ensuring smooth boundaries between organs, thereby avoiding the "staircase" artifacts common in grid-based segmentation [S1, unofficial].

## How it works
**Inputs:**
- A grid-based MRI scalar volumetric dataset [S1, unofficial].
- A set of triangle meshes representing internal organs and the external skin [S1, unofficial]. The specific dataset consists of 1 skin mesh, 23 bone meshes, 17 muscle meshes, 10 tendon meshes, and 6 ligament capsule meshes [S1, unofficial].
- A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, where $\mathbf{d}$ is typically normalized [G].
- A base step size $\Delta x_0$ for sampling density. Not given in the sources.

**Outputs:**
- For each ray, a sequence of samples with assigned materials, colors ($C$), and opacities ($\alpha$) ready for compositing [S1, unofficial].

**Data Structures:**
- **Meshes:** Triangle meshes for each organ type, storing vertex coordinates and triangle indices [G].
- **Ray Segments:** A list of intervals $[t_{start}, t_{end}]$ along the ray parameter $t$, defined by consecutive sorted intersection points [S1, unofficial].

**Steps:**

1. **Ray Casting:** For each pixel, cast a ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ into the volume [S1, unofficial].
2. **Intersection Computation:** Compute all intersection points between the ray and every mesh in the set (skin, bones, muscles, tendons, ligaments) [S1, unofficial].
3. **Sorting:** Sort the intersection points by their distance from the camera (increasing $t$) [S1, unofficial].
4. **Segmentation:** Decompose the ray into segments between consecutive sorted intersection points. The first intersection defines the start of sampling, and the last intersection defines the end. This ignores empty space outside the hand, accelerating rendering and ignoring MRI noise [S1, unofficial].
5. **Material Assignment:** For each segment, determine which meshes contain the segment's interior. Apply the priority rule to assign a single material to the entire segment. The priority hierarchy is:
   $$ \text{bone} > \text{tendon} > \text{muscle} > \text{ligament} > \text{fat} $$
   "Fat" is defined as locations inside the skin mesh but not inside any other organ mesh (bone, tendon, muscle, or ligament) [S1, unofficial].
6. **Sampling:** Evaluate MRI values at discrete sample positions along the ray. MRI values are obtained by trilinear interpolation from the discrete grid points [S1, unofficial].
7. **Jittering:** Apply stochastic jittering to sample positions to avoid "wood-grain artifacts" caused by equidistant sampling discretization [S1, unofficial].
8. **Opacity Correction:** If stochastic jittering changes the effective sample spacing from $\Delta x_0$ (equidistant) to $\Delta x$, correct the opacity $\alpha$ of the sampled points. If $\alpha_{equidistant}$ is the opacity under equidistant sampling, the corrected opacity is:
   $$ \alpha_{corrected} = \alpha_{equidistant} \frac{\Delta x}{\Delta x_0} $$
   [S1, unofficial].
9. **Transfer Function Application:** Apply the transfer function corresponding to the assigned material to the MRI value to obtain color $C$ and opacity $\alpha$ [S1, unofficial].
10. **Compositing:** Composite the resulting colors and opacities using back-to-front order along the ray [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def ray_triangle_intersect(o, d, v0, v1, v2):
    """Möller–Trumbore ray-triangle intersection. Returns t or None."""
    edge1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    edge2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    h = (d[1]*edge2[2]-d[2]*edge2[1], d[2]*edge2[0]-d[0]*edge2[2], d[0]*edge2[1]-d[1]*edge2[0])
    a = edge1[0]*h[0] + edge1[1]*h[1] + edge1[2]*h[2]
    if -1e-6 < a < 1e-6: return None
    f = 1.0 / a
    s = (o[0]-v0[0], o[1]-v0[1], o[2]-v0[2])
    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
    if u < 0.0 or u > 1.0: return None
    q = (s[1]*edge1[2]-s[2]*edge1[1], s[2]*edge1[0]-s[0]*edge1[2], s[0]*edge1[1]-s[1]*edge1[0])
    v = f * (d[0]*q[0] + d[1]*q[1] + d[2]*q[2])
    if v < 0.0 or u + v > 1.0: return None
    t = f * (edge1[0]*q[0] + edge1[1]*q[1] + edge1[2]*q[2])
    return t if t > 1e-6 else None

def intersect_ray_mesh(o, d, triangles):
    """Returns sorted list of t values where ray intersects mesh triangles."""
    ts = []
    for v0, v1, v2 in triangles:
        t = ray_triangle_intersect(o, d, v0, v1, v2)
        if t is not None: ts.append(t)
    return sorted(ts)

def is_point_inside_mesh(p, triangles):
    """Ray-casting point-in-mesh test. Returns True if inside [G]."""
    inside = False
    for v0, v1, v2 in triangles:
        if (v0[1] > p[1]) != (v2[1] > p[1]) and p[0] < (v2[0]-v0[0])*(p[1]-v0[1])/(v2[1]-v0[1]) + v0[0]:
            inside = not inside
    return inside

def trilinear_interpolate(grid, p, grid_spacing, grid_origin):
    """Trilinear interpolation of scalar value at point p in grid [G]."""
    gx = (p[0] - grid_origin[0]) / grid_spacing[0]
    gy = (p[1] - grid_origin[1]) / grid_spacing[1]
    gz = (p[2] - grid_origin[2]) / grid_spacing[2]
    ix = int(math.floor(gx))
    iy = int(math.floor(gy))
    iz = int(math.floor(gz))
    fx = gx - ix
    fy = gy - iy
    fz = gz - iz
    def val(x, y, z):
        x = max(0, min(x, grid.shape[0]-1))
        y = max(0, min(y, grid.shape[1]-1))
        z = max(0, min(z, grid.shape[2]-1))
        return grid[x, y, z]
    c000 = val(ix, iy, iz)
    c100 = val(ix+1, iy, iz)
    c010 = val(ix, iy+1, iz)
    c110 = val(ix+1, iy+1, iz)
    c001 = val(ix, iy, iz+1)
    c101 = val(ix+1, iy, iz+1)
    c011 = val(ix, iy+1, iz+1)
    c111 = val(ix+1, iy+1, iz+1)
    c00 = c000 * (1-fx) + c100 * fx
    c10 = c010 * (1-fx) + c110 * fx
    c01 = c001 * (1-fx) + c101 * fx
    c11 = c011 * (1-fx) + c111 * fx
    c0 = c00 * (1-fy) + c10 * fy
    c1 = c01 * (1-fy) + c11 * fy
    return c0 * (1-fz) + c1 * fz

def render_ray(o, d, meshes, grid, grid_spacing, grid_origin, step_size, transfer_functions):
    # Step 1 & 2: Compute intersections
    intersections = []
    for mesh in meshes:
        ts = intersect_ray_mesh(o, d, mesh['triangles'])
        intersections.extend(ts)
    
    # Step 3: Sort intersections
    intersections.sort()
    
    if len(intersections) < 2:
        return (0.0, 0.0, 0.0)
    
    # Step 4: Define sampling range
    t_start, t_end = intersections[0], intersections[-1]
    
    # Step 5: Decompose into segments and assign materials
    segments = []
    for i in range(len(intersections) - 1):
        t_s, t_e = intersections[i], intersections[i+1]
        mid = (o[0] + d[0]*(t_s+t_e)/2.0, o[1] + d[1]*(t_s+t_e)/2.0, o[2] + d[2]*(t_s+t_e)/2.0)
        containing = []
        for mesh in meshes:
            if is_point_inside_mesh(mid, mesh['triangles']):
                containing.append(mesh['type'])
        
        # Priority Rule
        if 'bone' in containing: mat = 'bone'
        elif 'tendon' in containing: mat = 'tendon'
        elif 'muscle' in containing: mat = 'muscle'
        elif 'ligament' in containing: mat = 'ligament'
        else: mat = 'fat'
        segments.append((t_s, t_e, mat))
        
    # Step 6, 7, 8, 9, 10: Sample, correct, and composite back-to-front
    color_acc = (0.0, 0.0, 0.0)
    alpha_acc = 0.0
    
    for t_s, t_e, mat in reversed(segments):
        num_samples = max(1, int((t_e - t_s) / step_size))
        for k in range(num_samples):
            jitter = random.uniform(0, step_size)
            t_sample = t_s + (k + jitter / step_size) * step_size
            if t_sample > t_e: break
            
            pos = (o[0] + d[0]*t_sample, o[1] + d[1]*t_sample, o[2] + d[2]*t_sample)
            mri_val = trilinear_interpolate(grid, pos, grid_spacing, grid_origin)
            c_raw, a_raw = transfer_functions[mat](mri_val)
            
            # Opacity correction: α_corrected = α_equidistant * (Δx / Δx_0) [S1, unofficial]
            dx_0 = step_size
            dx = step_size
            a_corr = a_raw * (dx / dx_0)
            
            # Back-to-front compositing accumulation
            alpha_acc = a_corr + alpha_acc * (1.0 - a_corr)
            color_acc = (
                c_raw[0]*a_corr + color_acc[0]*(1.0 - a_corr),
                c_raw[1]*a_corr + color_acc[1]*(1.0 - a_corr),
                c_raw[2]*a_corr + color_acc[2]*(1.0 - a_corr)
            )
            if alpha_acc >= 1.0: break
            
    return color_acc
```

**Parameters:**
- **Step Size ($\Delta x_0$):** Determines sample density along the ray. Not given in the sources.
- **Priority Hierarchy:** `bone > tendon > muscle > ligament > fat` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Mesh Overlaps:** Segmentation errors cause mesh overlaps (e.g., organs inside skin, ligaments intersecting phalanges). The priority rule resolves this ambiguity [S1, unofficial].
- **Wood-Grain Artifacts:** Equidistant sampling leads to artifacts. Stochastic jittering is applied to improve image quality and avoid these artifacts [S1, unofficial].
- **Opacity Correction:** When using jittering, opacity must be corrected to maintain energy conservation and accuracy [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by ray-mesh intersection tests. With $N$ meshes and $T$ triangles per mesh, intersection is $O(N \cdot T)$ per ray. Sorting intersections is $O(K \log K)$ where $K$ is the number of intersections [G].
- **Memory Complexity:** Depends on the storage of the volume grid and mesh data structures [G].
- **Strengths:** Avoids "staircase" artifacts common in voxel-level segmentation by ensuring smooth boundaries between organs. Improves image quality by ignoring MRI noise outside the hand [S1, unofficial].
- **Limitations:** Requires pre-computed, accurate mesh segmentation. Computationally expensive due to numerous ray-mesh intersections [S1, unofficial].
- **When to use:** When high-quality visualization of complex, overlapping anatomical structures is required, and mesh data is available [S1, unofficial].
- **When not to use:** When mesh data is not available, or real-time performance is critical and mesh intersection costs are prohibitive [G].

## Background
This method was described in the context of volume rendering human hand anatomy from MRI data. It was proposed to improve upon voxel-level segmentation techniques by using mesh-based material assignment. The approach was applied to a dataset consisting of 1 skin, 23 bones, 17 muscles, 10 tendons, and 6 ligament capsules [S1, unofficial].

## Sources
[S1] Volume Rendering of Human Hand Anatomy, https://arxiv.org/abs/2411.18630v1, fetched 2026-10-26 (unofficial)
