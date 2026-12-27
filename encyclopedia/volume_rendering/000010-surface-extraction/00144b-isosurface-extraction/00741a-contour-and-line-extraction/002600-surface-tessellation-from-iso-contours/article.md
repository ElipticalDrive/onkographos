# Surface Tessellation from Iso-Contours

Also called: Contour Reconstruction, Contour based reconstruction, Ribbon surface reconstruction, Triangulation of contours

## Overview
Surface Tessellation from Iso-Contours is a surface extraction method that represents 3D iso-surfaces by generating polygonal meshes from stacks of 2D contours extracted from consecutive parallel slices of a data volume [S1, unofficial][S2]. It solves the problem of visualizing volumetric structures by converting discrete 2D contour sets into a continuous 3D triangular mesh [S1, unofficial]. Unlike voxel-based methods like [Marching Cubes](30-isosurface-extraction.md) which operate directly on the scalar field, this method operates on the extracted boundary curves, differing from [Marching Lines](13118-marching-lines.md) by explicitly constructing a surface ribbon between contours rather than merely detecting lines [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 2D scalar data slices and a threshold or contour extraction method to generate closed curves on each slice [S1, unofficial][S2].
*   **Output:** A triangular mesh representing the 3D surface [S2].

**Data Structures:**
*   **Contour Sets:** For each slice $i$, a set of 2D points defining the contour [S2]. Let $S = \{S_0, S_1, \dots, S_m\}$ be the contour collection of one slice and $P = \{P_0, P_1, \dots, P_n\}$ be the contour collection of the adjacent slice [S2].
*   **Classification Tree:** A directed acyclic graph where layers correspond to slices and nodes correspond to contours [S2]. Edges represent topological/geometrical correspondence between contours in adjacent slices [S2].

**Steps:**
1.  **Data Preparation:** Read data slices into memory [S2]. Interpolate pixels to achieve structured slices and avoid pixilation artifacts [S2].
2.  **Contour Extraction:** Extract 2D contours on consecutive slices [S1, unofficial]. This is performed manually or automatically via thresholding and iso-contour following routines [S1, unofficial].
3.  **Topological Reconstruction:** Build a classification tree where the number of layers equals the number of slices [S2]. Each node on a layer corresponds to a contour in that slice [S2]. Determine edges between nodes by projecting adjacent slices into a plane [S2]. If contours intersect in the projection, an edge exists between the corresponding nodes [S2]. This process does not consider nested contours; for example, if contour $c$ is nested in $b$, the corresponding relation between $a$ and $c$ is ignored [S2].
4.  **Geometric Correspondence:** Determine specific geometric correspondence relations represented by edges using four basic types: pole, cylinder, independent branch, and connected branch [S2]. For a point $S_0$ in contour set $S$, select its two nearest points $P_0$ and $P_1$ from the adjacent contour set $P$ using the rule of geometric correspondence and the classification tree [S2].
5.  **Triangulation:** Form a triangle $S_0 P_0 P_1$ for each point $S_0$ in set $S$ using the selected nearest points [S2]. Repeat for all points to construct triangular patches of the surface [S2]. Alternative approaches include: Keppel's method, which associates all possible triangular tiling arrangements with a directed graph and searches for a minimum cost path corresponding to a surface that maximizes the enclosed volume [S1, unofficial]; Fuchs et al., which minimize the surface area of the tessellated ribbon but only handle simply branching structures [S1, unofficial]; Christiansen and Sederburg, which map contours onto a unit square, select triangulation based on the shortest diagonal, and resolve ambiguous branching by user interaction [S1, unofficial]; and Xu and Lu, which treat surface reconstruction as a functional minimization problem solved by a partial differential equation method, constraining the sum of curvatures to be minimal (maximally smooth) [S1, unofficial].
6.  **Display:** Render the resulting polygons [S1, unofficial]. On vector terminals, use wireframe in perspective with or without hidden lines [S1, unofficial]. On raster terminals, display polygons as opaque tiles with lighting highlights and shadows [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def surface_tessellation_from_iso_contours(contours, z_spacing):
    # contours: list of layers, each layer is a list of contours, each contour is a list of (x, y) points
    # z_spacing: distance between slices
    triangles = []
    classification_tree = []

    # Step 3: Build classification tree
    for i in range(len(contours) - 1):
        layer_edges = []
        for j, contour_s in enumerate(contours[i]):
            next_layer_matches = []
            for k, contour_p in enumerate(contours[i+1]):
                # Project adjacent slices into a plane and check for intersection [S2]
                if polygons_intersect_2d(contour_s, contour_p):
                    next_layer_matches.append(k)
            layer_edges.append(next_layer_matches)
        classification_tree.append(layer_edges)

    # Step 4 & 5: Geometric correspondence and triangulation
    for i in range(len(contours) - 1):
        for j, contour_s in enumerate(contours[i]):
            # Find corresponding contours in the next layer via the tree
            corresponding_indices = classification_tree[i][j]
            for k in corresponding_indices:
                contour_p = contours[i+1][k]
                # Determine geometric correspondence type: pole, cylinder, independent branch, connected branch [S2]
                # (Exact mathematical formulation for each type is not provided in the sources [S2])
                for point_s in contour_s:
                    # Select two nearest points P0, P1 from contour_p using geometric correspondence rules [S2]
                    p0, p1 = find_corresponding_points(point_s, contour_p)
                    if p0 is not None and p1 is not None:
                        triangles.append((point_s, p0, p1))
    return triangles

def polygons_intersect_2d(poly1, poly2):
    # Standard 2D polygon intersection test (e.g., separating axis theorem or winding number) [G]
    # Returns True if boundaries or interiors intersect
    return False # Implementation omitted; standard computational geometry [G]

def find_corresponding_points(point_s, contour_p):
    # Select two nearest points P0, P1 from contour_p to point_s based on geometric correspondence rules [S2]
    # Typically involves sorting contour_p points by angle around point_s or by distance [G]
    if len(contour_p) < 2:
        return None, None
    # Return two closest points as a simplified implementation of the geometric rule [G]
    dists = [(dist(point_s, p), p) for p in contour_p]
    dists.sort(key=lambda x: x[0])
    return dists[0][1], dists[1][1]

def dist(p1, p2):
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5
```

**Parameters:**
*   **Threshold:** The scalar value used to extract contours [S1, unofficial]. Not given in the sources.
*   **Interpolation Method:** Used to avoid pixilation [S2]. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Ambiguities:** Ambiguities arise when determining which contours to connect if more than one contour exists on a slice [S1, unofficial].
*   **Nested Contours:** The edge determination process in the classification tree method does not consider nested contours; for example, if contour $c$ is nested in $b$, the corresponding relation between $a$ and $c$ is ignored [S2].
*   **Branching Structures:** Some algorithms (e.g., Fuchs et al.) are only able to deal with simply branching structures [S1, unofficial].

## Subtopics

### [Contour Spectrum](11703-contour-spectrum.md)
A data-driven technique for volume rendering that assists in transfer function specification by identifying significant isosurfaces within a scalar field. It computes geometric and gradient-based measures for discretized scalar values to highlight structures of high importance, such as separation surfaces. Unlike histogram-based methods that rely on intensity distributions, Contour Spectrum focuses on the topological and geometric properties of the isosurfaces themselves, using a directed acyclic graph to track their evolution.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Measured Performance:** Not given in the sources [S1, unofficial][S2].
*   **Strengths:**
    *   Allows for manual correction of contours, which can be beneficial for noisy data [S1, unofficial].
    *   Can produce smooth surfaces if curvature minimization methods (Xu and Lu) are used [S1, unofficial].
*   **Limitations:**
    *   Ambiguities in connecting contours when multiple contours exist on a slice [S1, unofficial].
    *   Does not handle nested contours well in the classification tree approach [S2].
    *   Limited to simply branching structures in some implementations [S1, unofficial].
    *   Requires pre-processing (contour extraction) which can be sensitive to thresholding [S1, unofficial].
*   **When to use:** When the data has clear, well-defined boundaries that can be easily thresholded or manually outlined, and when interactive correction of contours is desired [S1, unofficial].
*   **When not to use:** When the data contains complex nested topologies that require explicit correspondence handling, or when high-fidelity surface continuity across many slices is required without manual intervention [S1, unofficial][S2].

## Background
The method was one of the first used to represent iso-surfaces, drawing a vector mesh by hand-connecting iso-contours on consecutive slices of parallel planes within the data volume [S1, unofficial]. Algorithms were developed to automatically generate polygonal surfaces from these stacks of 2D contours [S1, unofficial]. Keppel was one of the first to devise a method to reconstruct the ribbon surface defined by two consecutive contours [S1, unofficial]. In 1976, Mazziotta et al. developed the THREA04 system, capable of displaying 3D images from 2D sections using threshold segmentation and automatic boundary detection [S1, unofficial].

## Sources
[S1] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S2] Comparison of Surface Reconstruction Method for CT based on VTK, https://www.atlantis-press.com/proceedings/icaiees-13/10839, fetched 2026-10-28
