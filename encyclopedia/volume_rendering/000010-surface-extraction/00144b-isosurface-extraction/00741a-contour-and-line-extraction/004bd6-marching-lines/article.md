# Marching Lines

Also called: Crest Curve Extraction, Crest Lines, variant of Marching Cubes

## Overview
Marching Lines extracts the 1D intersection curves formed by two implicit scalar fields within a 3D volume, generalizing the Marching Cubes algorithm from surface extraction to curve extraction [S2]. It identifies feature curves, such as crest lines (curves of extremum curvature on an isosurface) or view-dependent silhouettes, by locating zero-crossings of both fields and connecting intersection points on voxel faces [S1, unofficial][S2]. Unlike surface tessellation methods that produce 2D meshes, this method produces 1D loops, making it output-sensitive [S2].

## How it works
**Inputs and Outputs**
- **Input**: A 3D scalar field $\phi(\mathbf{x})$ defined on a regular grid, an isosurface threshold $\tau$, and a second implicit function $c(\mathbf{x})$ defining the target feature [S2].
- **Output**: A set of 1D closed loops (sequences of connected line segments) representing the intersection curve $f(\mathbf{x}) = 0 \land c(\mathbf{x}) = 0$, where $f(\mathbf{x}) = \phi(\mathbf{x}) - \tau$ [S2].

**Data Structures**
- **Grid**: A 3D array of scalar values $\phi_{ijk}$ at voxel corners [G].
- **Implicit Fields**: $f(\mathbf{x}) = \phi(\mathbf{x}) - \tau$ and $c(\mathbf{x})$ [S2]. For silhouettes, $c(\mathbf{x}) = -\nabla\phi(\mathbf{x}) \cdot \mathbf{v}$, where $\mathbf{v}$ is the view vector [S2]. For crest lines, $c(\mathbf{x})$ satisfies $\nabla k_i \cdot \mathbf{t}_i = 0$ [S1, unofficial].
- **Voxel State**: Each voxel is classified by the signs of $f$ and $c$ at its 8 corners to determine if it contains an intersection segment [G].

**Algorithm Steps**
1. **Voxel Traversal**: Iterate through all voxels to locate cubes containing zeros of both $f$ and $c$ [S2].
2. **Face Intersection Calculation**: For each relevant voxel, compute the intersection points of the zero-contours of $f$ and $c$ on the 12 faces using linear interpolation based on the eight corner values [S2].
3. **Segment Extraction**: On each face, find the intersection between the $f=0$ line and the $c=0$ line [S2]. The resulting point on the face is connected to adjacent face points to yield contour segments [S2].
4. **Loop Traversal**: Start at a seed voxel and one of its extracted segments [S2]. Move to the adjacent voxel sharing the face containing the segment's endpoint [S2]. In the adjacent voxel, locate the segment sharing that intersection point [S2]. Repeat until the path returns to the seed cell, forming a closed loop [S2]. Voxels containing multiple segments are traversed in an arbitrary but consistent manner to ensure complete loops are formed [S2].
5. **Seed Discovery**: To locate valid seed cells, use a walking strategy that alternates gradients [S2]. From a point $\mathbf{p}$, compute $\mathbf{g} = \nabla\phi(\mathbf{p})$ and walk $\mathbf{v}_{\text{walk}} = \frac{\tau - \phi(\mathbf{p})}{|\mathbf{g}|^2} \mathbf{g}$ to $\mathbf{q} = \mathbf{p} + \mathbf{v}_{\text{walk}}$ [S2]. Repeat alternating between $f$ and $c$ gradients until a valid seed cell is found [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_lines(volume, threshold, compute_c_field, view_vector=None):
    loops = []
    dims = volume.shape
    # Precompute implicit fields
    f_field = volume - threshold
    c_field = compute_c_field(volume, view_vector) # Returns 3D array of c(x)

    # Map local corner coordinates (dx,dy,dz) to flat index 0..7
    def corner_idx(dx, dy, dz):
        return dx * 4 + dy * 2 + dz

    # Find zero-crossing line segment on a unit square face given 4 corner values
    def find_line_on_face(vals):
        corners = [(0,0), (1,0), (1,1), (0,1)]
        edges = [(0,1), (1,2), (2,3), (3,0)]
        pts = []
        for a, b in edges:
            va, vb = vals[a], vals[b]
            if va * vb < 0: # Sign change indicates crossing
                denom = vb - va
                if abs(denom) < 1e-9: continue
                t = -va / denom
                p1, p2 = corners[a], corners[b]
                pts.append(((1-t)*p1[0] + t*p2[0], (1-t)*p1[1] + t*p2[1]))
        if len(pts) == 2:
            return (pts[0], pts[1])
        return None

    # Intersect two 2D line segments
    def intersect_lines_2d(line1, line2):
        (x1,y1), (x2,y2) = line1
        (x3,y3), (x4,y4) = line2
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-9: return None
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        return (x1 + t*(x2-x1), y1 + t*(y2-y1))

    voxel_segments = {}
    # 6 faces per voxel: 0=k=0, 1=k=1, 2=j=0, 3=j=1, 4=i=0, 5=i=1
    face_corners = [
        [(i,j,k), (i+1,j,k), (i+1,j+1,k), (i,j+1,k)],
        [(i,j,k+1), (i+1,j,k+1), (i+1,j+1,k+1), (i,j+1,k+1)],
        [(i,j,k), (i+1,j,k), (i+1,j,k+1), (i,j,k+1)],
        [(i,j+1,k), (i+1,j+1,k), (i+1,j+1,k+1), (i,j+1,k+1)],
        [(i,j,k), (i,j+1,k), (i,j+1,k+1), (i,j,k+1)],
        [(i+1,j,k), (i+1,j+1,k), (i+1,j+1,k+1), (i+1,j,k+1)]
    ]

    # Step 1 & 2: Locate seed voxels and compute face intersections
    for i in range(dims[0]-1):
        for j in range(dims[1]-1):
            for k in range(dims[2]-1):
                voxel = (i, j, k)
                # Gather corner values
                f_vals = [f_field[i+dx, j+dy, k+dz] for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                c_vals = [c_field[i+dx, j+dy, k+dz] for dx in (0,1) for dy in (0,1) for dz in (0,1)]

                segments = []
                for face_idx, face_c in enumerate(face_corners):
                    f_face = [f_vals[corner_idx(cx[0]-i, cx[1]-j, cx[2]-k)] for cx in face_c]
                    c_face = [c_vals[corner_idx(cx[0]-i, cx[1]-j, cx[2]-k)] for cx in face_c]
                    f_line = find_line_on_face(f_face)
                    c_line = find_line_on_face(c_face)
                    if f_line and c_line:
                        pt = intersect_lines_2d(f_line, c_line)
                        if pt is not None:
                            segments.append((pt, face_idx))
                if segments:
                    voxel_segments[voxel] = segments

    # Step 4: Traverse loops
    visited = set()
    for start_voxel, start_segs in voxel_segments.items():
        if start_voxel in visited: continue
        loop = []
        curr_voxel = start_voxel
        curr_seg = start_segs[0] # Pick first segment arbitrarily
        while True:
            loop.append(curr_voxel)
            visited.add(curr_voxel)
            pt, face = curr_seg
            i, j, k = curr_voxel
            # Determine adjacent voxel across the face
            if face == 0: next_v = (i, j, k-1)
            elif face == 1: next_v = (i, j, k+1)
            elif face == 2: next_v = (i, j-1, k)
            elif face == 3: next_v = (i, j+1, k)
            elif face == 4: next_v = (i-1, j, k)
            else: next_v = (i+1, j, k)

            if next_v not in voxel_segments: break
            next_segs = voxel_segments[next_v]
            # Find segment in next voxel that shares the point
            next_seg = None
            for s in next_segs:
                if abs(s[0][0] - pt[0]) < 1e-6 and abs(s[0][1] - pt[1]) < 1e-6:
                    next_seg = s
                    break
            if next_seg is None: break
            if next_v == start_voxel and next_seg == start_segs[0]:
                break
            curr_voxel = next_v
            curr_seg = next_seg
        loops.append(loop)

    return loops
```

**Parameters**
- $\tau$: Isosurface threshold. Typical values depend on the data range [S2].
- $\mathbf{v}$: View vector for silhouette extraction. Must be normalized [S2].
- Grid Resolution: $N^3$. Not given in the sources.

**Edge Cases and Pitfalls**
- **Degenerate Intersections**: If $f$ or $c$ is tangent to a face, linear interpolation may fail or produce ambiguous results. A small epsilon guard is required during interpolation [G].
- **Precision**: Floating-point errors can prevent loops from closing. Use a tolerance when checking for loop closure [G].
- **Seed Discovery**: The walking strategy alternates gradients of $f$ and $c$ to locate valid seed cells [S2].

## Subtopics

### Cutting Plane Intersection
A variant that renders lines for the intersection of the isosurface with six axis-aligned cutting planes (two per axis representing positive and negative bounds) [S2]. It uses the same Marching Lines method for finding loops at the intersection of two surfaces [S2].

## Operating characteristics
- **Time Complexity**: Output-sensitive $O(m)$, where $m$ is the total length of all extracted loops. In typical non-pathological cases, $m$ is $O(n)$ for an $n^3$ volume, making it significantly faster than full surface extraction [S2].
- **Memory Complexity**: $O(n^3)$ to store the input volume [G]. The output size is proportional to $m$.
- **Strengths**: Generalizable to any two implicit functions; output-sensitive performance [S2].
- **Limitations**: Not given in the sources.
- **When to Use**: Extracting feature curves (ridges, valleys, silhouettes) from volumetric data [S2].
- **When Not to Use**: When a dense surface mesh is required [G].

## Background
Marching Lines was introduced as an adaptation of the Marching Cubes algorithm by Lorensen and Cline (1987) to extract crest lines on surfaces [S2]. It was originally presented by Thirion and Gourdon (1996) for extracting curves of extremum curvature [S1, unofficial][S2]. The method generalizes to the intersection of any two implicit functions, enabling applications in view-dependent line drawings and volumetric contour extraction [S2]. Crest curves have been used in image matching and segmentation, particularly when iso-value selection is reliable [S1, unofficial].

## Sources
[S1] Iso-surface Extraction in n-D applied to Tracking Feature Curves across Scale, https://inria.hal.science/inria-00615083v1, fetched 2026-10-27 (unofficial)
[S2] Line drawings from volume data, https://doi.org/10.1145/1073204.1073222, fetched 2026-10-28
