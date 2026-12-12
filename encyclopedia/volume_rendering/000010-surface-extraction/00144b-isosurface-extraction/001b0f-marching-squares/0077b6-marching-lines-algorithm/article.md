# Marching Lines Algorithm

Also called: 3D Iso-surface Intersection Extraction, Marching Squares-like method

## Overview
The Marching Lines Algorithm (MLA) extracts the intersection curves of two iso-surfaces in 3D space, generalizing Marching Cubes to compute curves rather than surfaces [S2, unofficial]. It guarantees manifold properties, producing oriented, complete surfaces without holes (except at grid boundaries) and no self-intersections [S2, unofficial]. Unlike template-based methods, MLA is not template-based and requires specific orientation conventions to resolve apparent cell ambiguities [S1, unofficial]. It is used in visualization software like PyMOL to render electron density meshes as wireframes [S3, unofficial]. It builds on [Marching Squares](918-marching-squares.md) and differs from siblings [Dual Marching Squares](1418-dual-marching-squares.md), [Marching Squares (Isoband)](14185-marching-squares-isoband.md), and [2D Edge-Bisection Isocontour Refinement](24417-2d-edge-bisection-isocontour-refinement.md) by operating on 3D cubic cells to extract 1D intersection curves.

## How it works
**Inputs:**
1. A 3D scalar field $f$ with iso-value $I$ [S2, unofficial].
2. A second 3D scalar field $g$ with iso-value $J$ [S2, unofficial].
3. A 3D grid of voxels [S2, unofficial].

**Outputs:**
1. An oriented iso-surface defined by the interface of $f \geq I$ and $f < I$ [S2, unofficial].
2. Oriented intersection curves (bi-iso-segments) defined by the interface of $g \geq J$ and $g < J$ on the iso-surface of $f$ [S2, unofficial].

**Data Structures:**
* **Voxel Label:** Each voxel is labeled `+` if $f \geq I$ and `-` if $f < I$ [S2, unofficial].
* **Iso-patch Vertex:** A point on a cube edge obtained by linear interpolation [S2, unofficial]. It carries a label (`+` or `-`) inherited from the endpoint of the left-hand oriented edge of the face it belongs to [S2, unofficial].
* **Bi-iso-segment:** A line segment connecting two vertices on an iso-patch where the second field $g$ crosses $J$ [S2, unofficial].

**Formulas:**
* **Interface Definition:** $S = \{ \mathbf{x} \mid f(\mathbf{x}) = I \}$, $T = \{ \mathbf{x} \mid g(\mathbf{x}) = J \}$ [S2, unofficial].
* **Edge Intersection:** For an edge with endpoints $V_1, V_2$ and values $f_1, f_2$, the intersection point is $P = V_1 + t(V_2 - V_1)$ where $t = (I - f_1) / (f_2 - f_1)$ [S2, unofficial].
* **Mean-Value Rule:** For a face with 4 interpolated vertices, compute $\bar{f} = \frac{1}{4}\sum_{k=1}^4 f(V_k)$. If $\bar{f} \geq I$, form two segments to give one positive iso-patch component containing the centre point; otherwise form two components without the centre point [S2, unofficial].

**Steps:**
1. **Identify Active Cells:** Iterate over all 8-cells (cubes formed by 8 adjacent voxels). An 8-cell contains an iso-surface if at least one of its 8 voxel labels differs from the others [S2, unofficial].
2. **Compute Iso-patch Vertices:** For each active 8-cell, compute the intersection points of the iso-surface ($f=I$) with the edges of the cube using linear interpolation [S2, unofficial]. There are 2 or 4 such vertices per face [S2, unofficial].
3. **Orient Faces and Label Vertices:** Orient the surface of each cubic cell toward the outside [S2, unofficial]. On each face, apply the left-hand convention: when following a closed planar curve, the inside is on the left [S2, unofficial]. Label each iso-patch vertex with the label (`+` or `-`) of the endpoint of the left-hand oriented edge of the face [S2, unofficial].
4. **Form Iso-segments:** Join vertices on each face to form iso-segments connecting points labeled `-` to points labeled `+` [S2, unofficial].
5. **Resolve Ambiguity (Mean-Value Rule):** If a face has 4 interpolated vertices (the ambiguous case where labels alternate), apply the mean-value rule [S2, unofficial]: Calculate the mean value of the 4-cell (voxels) [S2, unofficial]. If the mean value is positive ($f \geq I$), form two segments to create one positive iso-patch component containing the center point [S2, unofficial]. Otherwise, form two components without the center point [S2, unofficial].
6. **Organize Iso-patch Cycles:** Organize the vertices of the cubic 8-cell into oriented iso-patch cycles using the orientation and mean-value conventions [S2, unofficial].
7. **Compute Bi-iso-segments (Intersection Curves):** Use the intensity values of the second image $g$ at the iso-patch vertices [S2, unofficial]. Compute bi-iso-segments on the iso-patches using interpolation with iso-value $J$ [S2, unofficial]. To avoid ambiguity at tangent intersections, preset the order of iso-surfaces (e.g., $C(f, g)$ vs $C(g, f)$) to determine how the curve bypasses the tangency region [S2, unofficial].
8. **Resolve Bi-iso-segment Ambiguity:** If more than 2 bi-interpolated points exist on a patch (critical in 4D, but applicable in 3D for robustness), connect consecutive points to ensure segments do not intersect, using the mean-value rule applied to the bi-interpolated points [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_lines_algorithm(field_f, field_g, iso_value_f, iso_value_g, grid_shape):
    """
    Extracts intersection curves of two iso-surfaces using the Marching Lines Algorithm.
    
    Args:
        field_f: 3D numpy array of scalar values for the first surface.
        field_g: 3D numpy array of scalar values for the second surface.
        iso_value_f: Iso-value I for field f.
        iso_value_g: Iso-value J for field g.
        grid_shape: Tuple (nx, ny, nz) of grid size.
        
    Returns:
        list of curves: Each curve is a list of 3D points (x, y, z).
    """
    nx, ny, nz = grid_shape
    curves = []
    
    # Precompute voxel labels for f (1.0 for +, 0.0 for -)
    labels_f = (field_f >= iso_value_f).astype(float)
    
    # Corner indices to coordinates offset relative to cell origin
    corners = [
        (0,0,0), (1,0,0), (1,1,0), (0,1,0),
        (0,0,1), (1,0,1), (1,1,1), (0,1,1)
    ]
    
    # Edges: list of (corner_idx1, corner_idx2)
    edges = [
        (0,1), (1,2), (2,3), (3,0), # Bottom
        (4,5), (5,6), (6,7), (7,4), # Top
        (0,4), (1,5), (2,6), (3,7)  # Vertical
    ]
    
    # Faces: list of 4 corner indices in CCW order (viewed from outside)
    faces = [
        [0,1,2,3], [4,5,6,7], [0,4,5,1], [3,2,6,7], [0,3,7,4], [1,5,6,2]
    ]
    
    # Map face corners to edge indices
    face_edges = [
        [0,1,2,3], [4,5,6,7], [8,9,10,11], [11,10,9,8], [8,11,7,4], [0,9,6,1]
    ]
    
    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                # 1. Identify Active Cells
                cell_vals = []
                for dx in (0,1):
                    for dy in (0,1):
                        for dz in (0,1):
                            cell_vals.append(labels_f[x+dx, y+dy, z+dz])
                if len(set(cell_vals)) == 1:
                    continue
                
                # 2 & 3. Compute Iso-patch Vertices & Label Vertices
                edge_points = {}
                edge_g_vals = {}
                for i, (c1, c2) in enumerate(edges):
                    v1 = (x + corners[c1][0], y + corners[c1][1], z + corners[c1][2])
                    v2 = (x + corners[c2][0], y + corners[c2][1], z + corners[c2][2])
                    f1 = field_f[v1]
                    f2 = field_f[v2]
                    if (f1 - iso_value_f) * (f2 - iso_value_f) < 0:
                        t = (iso_value_f - f1) / (f2 - f1)
                        pt = (v1[0] + t*(v2[0]-v1[0]), v1[1] + t*(v2[1]-v1[1]), v1[2] + t*(v2[2]-v1[2]))
                        edge_points[i] = pt
                        edge_g_vals[i] = (field_g[v1], field_g[v2])
                
                # 4 & 5. Form Iso-segments & Resolve Ambiguity
                for face_idx, face_corners in enumerate(faces):
                    f_edges = face_edges[face_idx]
                    active_edges = [e for e in f_edges if e in edge_points]
                    if len(active_edges) == 0:
                        continue
                    
                    # Determine labels for active edges based on face traversal
                    face_labels = [labels_f[x + corners[edges[e][0]][0], y + corners[edges[e][0]][1], z + corners[edges[e][0]][2]] for e in active_edges]
                    
                    segments = []
                    if len(active_edges) == 2:
                        segments.append((active_edges[0], active_edges[1]))
                    elif len(active_edges) == 4:
                        # Compute mean value of the 4 voxels belonging to this face
                        mean_val = 0.0
                        for e in f_edges:
                            c_idx = edges[e][0]
                            mean_val += labels_f[x + corners[c_idx][0], y + corners[c_idx][1], z + corners[c_idx][2]]
                        mean_val /= 4.0
                            
                        if mean_val >= 0.5:
                            segments.append((active_edges[0], active_edges[2]))
                            segments.append((active_edges[1], active_edges[3]))
                        else:
                            segments.append((active_edges[0], active_edges[1]))
                            segments.append((active_edges[2], active_edges[3]))
                    
                    # 7. Compute Bi-iso-segments
                    for e1, e2 in segments:
                        # Interpolate along edge e1 to find point where g = iso_value_g
                        g1_a, g1_b = edge_g_vals[e1]
                        if abs(g1_b - g1_a) > 1e-9:
                            t_g1 = (iso_value_g - g1_a) / (g1_b - g1_a)
                            c1_idx, c2_idx = edges[e1]
                            v1 = (x + corners[c1_idx][0], y + corners[c1_idx][1], z + corners[c1_idx][2])
                            v2 = (x + corners[c2_idx][0], y + corners[c2_idx][1], z + corners[c2_idx][2])
                            bp1 = (v1[0] + t_g1*(v2[0]-v1[0]), v1[1] + t_g1*(v2[1]-v1[1]), v1[2] + t_g1*(v2[2]-v1[2]))
                        else:
                            bp1 = edge_points[e1]

                        # Interpolate along edge e2
                        g2_a, g2_b = edge_g_vals[e2]
                        if abs(g2_b - g2_a) > 1e-9:
                            t_g2 = (iso_value_g - g2_a) / (g2_b - g2_a)
                            c1_idx, c2_idx = edges[e2]
                            v1 = (x + corners[c1_idx][0], y + corners[c1_idx][1], z + corners[c1_idx][2])
                            v2 = (x + corners[c2_idx][0], y + corners[c2_idx][1], z + corners[c2_idx][2])
                            bp2 = (v1[0] + t_g2*(v2[0]-v1[0]), v1[1] + t_g2*(v2[1]-v1[1]), v1[2] + t_g2*(v2[2]-v1[2]))
                        else:
                            bp2 = edge_points[e2]
                        
                        # 8. Resolve Bi-iso-segment Ambiguity (if needed)
                        # For 3D, standard connection suffices. In 4D, mean-value rule on bi-interpolated points would apply.
                        curves.append([bp1, bp2])
                        
    return curves
```

**Edge Cases and Pitfalls:**
* **Tangent Intersections:** Ambiguity arises when surfaces are tangent. The order of iso-surfaces must be preset to determine how the curve bypasses the tangency region [S2, unofficial].
* **4D Ambiguity:** In 4D, having more than 2 bi-interpolated points can create holes if not resolved deterministically. The mean-value rule applied to bi-interpolated points ensures segments do not intersect [S2, unofficial].
* **Non-Template Based:** MLA is not template-based and requires further processing to resolve apparent cell ambiguities [S1, unofficial].

## Subtopics

### [Cubical Marching Squares](2780-cubical-marching-squares.md)
Cubical Marching Squares (CMS) is an adaptive surface extraction method for volume data that partitions space in a binary fashion using X-Y, Y-Z, and X-Z planes to extract surfaces while preserving sharp features and topology. It extends the 2D marching squares algorithm to 3D by unfolding a cube into six 2D faces, applying marching squares to generate isocurves on each face, and reconnecting these segments in 3D to form components and triangles. This approach eliminates inter-cell dependency and crack patching by sampling sharp features on faces, making it suitable for adaptive multiresolution representations. It is significantly more complicated to implement than Dual Contouring but offers advantages in sharp feature preservation and crack-free guarantees.

### [Multiscale Feature Orbit Extraction via Hyper-iso-surface Intersection](23825-multiscale-feature-orbit-extraction-via-hyper-iso-surface-in.md)
This method extracts the trajectories (orbits) of differential feature curves, such as curvature extrema, across a scale space by computing the intersection of two hyper-iso-surfaces in 4D (3D space plus scale). It differs from standard isosurface extraction by operating in $(d+1)$ dimensions to track feature evolution, and from the parent Marching Lines Algorithm by specifically targeting feature orbits in scale space rather than general curve intersections in 3D.

### Marching Squares on Triangular Meshes
Application of the Marching Squares algorithm to triangular meshes (connected triangles with data at vertices), such as those from Delaunay triangulation of scattered data points [S4]. Since a triangle is a 2-simplex (planar), there is a unique linear interpolant across it and no ambiguous saddle points [S4]. For isolines, 3 binary digits at vertices result in 8 possibilities; for isobands, 3 ternary trits result in 27 possibilities [S4].

### nD Hyper-iso-surface Orientation by Induction
Definition of orientation for nD hypercubes to ensure topological correctness in higher dimensions [S2, unofficial]. A 0D point has no orientation; a 1D segment has an arbitrary direction; an nD hypercube's orientation is defined inductively such that the intersection of two adjacent nD hypercubes (a (n-1)D hypercube) has opposite orientation in the two nD hypercubes [S2, unofficial]. This allows the orientation of the entire nD grid to be determined by fixing the direction of a single line segment in 1D [S2, unofficial].

## Operating characteristics
* **Strengths:** Guarantees manifold properties, oriented complete surfaces without holes (except at grid boundary), and no self-intersections [S2, unofficial]. Suitable for adaptive multiresolution representations (CMS variant) [S2, unofficial].
* **Limitations:** Not template-based, requiring additional processing to resolve ambiguities [S1, unofficial]. More complex to implement than Dual Contouring (CMS variant) [S3, unofficial].
* **When to Use:** When topological correctness and manifold properties are critical, such as in medical visualization (PyMOL) or feature curve extraction [S2, S3, unofficial].

## Background
The Marching Lines Algorithm was introduced as a generalization of Marching Cubes to compute intersection curves of two iso-surfaces [S2, unofficial]. It is based on interface and orientation conventions to resolve singular situations and ensure good topological properties [S2, unofficial]. The algorithm has been extended to nD hyper-iso-surfaces using an inductive orientation strategy [S2, unofficial]. It is used in visualization programs like PyMOL to render electron density meshes [S3, unofficial]. The method is not template-based and requires further processing to resolve apparent cell ambiguities [S1, unofficial].

## Sources
[S1] Volume-Enclosing Surface Extraction, https://arxiv.org/abs/1011.1787v4, fetched 2026-10-26 (unofficial)
[S2] Iso-surface Extraction in n-D applied to Tracking Feature Curves across Scale, https://inria.hal.science/inria-00615083v1, fetched 2026-10-27 (unofficial)
[S3] How do visualization programs generate electron density meshes?, https://physics.stackexchange.com/questions/301715, fetched 2026-10-30 (unofficial)
[S4] Marching squares, https://smunix.github.io/en.wikipedia.org/wiki/Marching_squares.html, fetched 2026-10-30
