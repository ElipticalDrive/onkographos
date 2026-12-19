# Topological Octree Construction

Also called: Adaptive Octree Refinement, Lobello et al. 2012 Method, Lobello et al. 2014 Method

## Overview
Topological Octree Construction is an adaptive octree generation strategy that subdivides volumetric cells based on topological complexity to ensure the extracted surface is manifold (free of non-manifold edges or vertices) [S1, unofficial]. It differs from standard adaptive octrees by using topological criteria (edge and face complexity) to guarantee manifold connectivity [S1, unofficial].

## How it works
**Inputs:**
- A binary volume dataset $V$ representing the interior and exterior of an object [S1, unofficial].
- Minimum tree level $L_{min}$ and maximum tree level $L_{max}$ [S1, unofficial].
- A balance constraint: leaf cells must differ in depth by at most one level [S1, unofficial].

**Outputs:**
- An adaptive octree where leaf nodes are classified as "complex" or "simple" based on topological criteria [S1, unofficial].
- A balanced octree structure suitable for manifold surface extraction [S1, unofficial].

**Data Structures:**
- **Octree Node:** Contains a Morton key (for spatial/hierarchical indexing), depth level, and a boolean flag `is_complex` [S1, unofficial].
- **Face Voxels:** A 2D grid of values representing the intersection of the implicit surface $\partial V$ with a specific octree face [S1, unofficial].

**Algorithm Steps:**

1. **Initialization:**
   - Create a regular octree subdivision of the volume up to level $L_{min}$ [S1, unofficial].
   - Mark all nodes at levels $< L_{min}$ as internal (non-leaf) [G].

2. **Complexity Detection (Iterative Refinement):**
   - Iterate through all leaf cells $C$ at the current maximum level [S1, unofficial].
   - For each leaf cell $C$, determine if it is **complex**.
     - A cell $C$ is complex if at least one of its 12 edges or 6 faces is complex [S1, unofficial].
     - **Edge Complexity:** An edge is complex if it is intercepted by $\partial V$ more than once [S1, unofficial]. This is detected by traversing the voxels along the edge and counting sign changes (or $1 \to 0$ and $0 \to 1$ transitions) [G]. If the count $> 1$, the edge is complex.
     - **Face Complexity:** A face is complex if it is intercepted by $\partial V$ but contains no complex edges, yet has an isolated connected component crossing it [S1, unofficial].
       - To detect this, apply the **Hoshen-Kopelman algorithm** on the voxels of the face [S1, unofficial].
       - Traverse face voxels. If an internal voxel has no label and no labeled neighbors, create a new label [S1, unofficial].
       - If it has a labeled neighbor, assign that neighbor's label [S1, unofficial].
       - After labeling, check for connected components. If a connected component exists where no voxel belongs to a face edge, the face is complex [S1, unofficial].
   - If $C$ is complex, subdivide it into 8 children (if depth $< L_{max}$) [S1, unofficial].
   - **Variant Note:** In the "Regular Construction" (Lobello et al. 2012), an additional rule applies: subdivide any **non-homogeneous** cell (a cell with at least one corner of different value than the others) in addition to complex cells [S1, unofficial]. In the "Adaptive Construction" (Lobello et al. 2014), only the complex cell rule is used [S1, unofficial].

3. **Balancing:**
   - After refinement, enforce the 2:1 balance constraint so that leaf cells differ in depth by at most one level [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def topological_octree_construction(volume, L_min, L_max, method='adaptive'):
    """
    volume: 3D array of binary values (0 or 1)
    L_min: minimum depth level
    L_max: maximum depth level
    method: 'regular' (Lobello 2012) or 'adaptive' (Lobello 2014)
    """
    octree = {}
    # 1. Initialization: regular subdivision up to L_min (not detailed in sources)
    for key in generate_regular_keys(volume.shape, L_min):
        octree[key] = {'depth': L_min, 'is_complex': False, 'children': None}

    changed = True
    while changed:
        changed = False
        leaves = [k for k, v in octree.items() if v['children'] is None]

        for leaf_key in leaves:
            node = octree[leaf_key]
            if node['depth'] >= L_max:
                continue

            is_complex = False

            # 2. Complexity Detection
            # Check edges: complex if intercepted by ∂V more than once
            for edge in get_cell_edges(leaf_key, node['depth']):
                transitions = 0
                prev_val = volume[edge[0]]
                for i in range(1, len(edge)):
                    curr_val = volume[edge[i]]
                    if curr_val != prev_val:
                        transitions += 1
                        if transitions > 1:
                            is_complex = True
                            break
                    prev_val = curr_val
                if is_complex: break

            if not is_complex:
                # Check faces: complex if intercepted by ∂V, no complex edges, but has isolated component
                for face in get_cell_faces(leaf_key, node['depth']):
                    labels = {}
                    label_counter = 0
                    label_map = {}
                    is_face_complex_flag = False

                    for voxel in face:
                        neighbors = get_face_neighbors(voxel, face)
                        labeled_neighbors = [n for n in neighbors if n in labels]

                        if not labeled_neighbors:
                            label_counter += 1
                            labels[voxel] = label_counter
                            label_map[label_counter] = {voxel}
                        else:
                            min_label = min(labels[n] for n in labeled_neighbors)
                            for n in labeled_neighbors:
                                old_label = labels[n]
                                if old_label != min_label:
                                    label_map[min_label].update(label_map[old_label])
                                    for v in label_map[old_label]:
                                        labels[v] = min_label
                                    del label_map[old_label]
                            labels[voxel] = min_label
                            label_map[min_label].add(voxel)

                    for label_id, voxels in label_map.items():
                        is_isolated = True
                        for v in voxels:
                            if is_on_face_edge(v, face):
                                is_isolated = False
                                break
                        if is_isolated and len(voxels) > 0:
                            is_face_complex_flag = True
                            break
                    if is_face_complex_flag:
                        is_complex = True
                        break

            # Variant rule for Regular Construction (2012)
            if method == 'regular' and not is_complex:
                corners = get_cell_corners(leaf_key, node['depth'])
                values = [volume[c] for c in corners]
                if len(set(values)) > 1:
                    is_complex = True

            if is_complex:
                octree[leaf_key]['children'] = [None] * 8
                octree[leaf_key]['is_complex'] = True
                changed = True

    # 3. Balancing: ensure leaf depth difference <= 1 (not detailed in sources)
    return octree
```

## Subtopics

### [Topology-Adapted Octree Construction](19929-topology-adapted-octree-construction.md)
This method constructs an adaptive octree for approximating the offset surface of a triangle mesh, guaranteeing that the discretized offset never misses the exact offset surface up to floating-point precision. It differs from standard adaptive octrees by using topological criteria (specifically the Disk Criterion) to halt subdivision in regions where the offset surface has simple topology, thereby reducing computational overhead and output complexity. It serves as the spatial data structure for Dual Contouring to generate closed, manifold offset meshes.

### [Regular Octree Construction](21144-regular-octree-construction.md)
Regular octree construction is a method for building adaptive hierarchical grids by recursively subdividing nodes based on a mass threshold criterion, using the geometric center of each node as the subdivision point. It solves the problem of efficiently discretizing non-uniform density distributions (such as dusty media) for numerical simulations, ensuring that no single cell contains more than a specified fraction of the total system mass. It is distinguished from its sibling [Topology-Adapted Octree Construction](19929-topology-adapted-octree-construction.md) by its reliance on geometric symmetry rather than topological constraints to determine subdivision, and from [Barycentric Octree Construction](21144-regular-octree-construction.md) by its use of the geometric center instead of the mass-weighted center.

### Octree Face Connection Strategy
This strategy connects vertices on octree faces to ensure further subdivision does not change isotopy, assuming a vertical parametrizable direction [S2]. For top and bottom faces (perpendicular to the parametrizable direction), vertices are connected arbitrarily; changing connections corresponds to moving a saddle point through the surface without affecting isotopy in the union of adjacent cubes [S2]. For side faces, the $\pi/2$ bound on the gradient restricted to the face does not hold, so the intersection curve can pierce two opposite edges, preventing unique topology determination [S2]. A change in topology corresponds to moving the surface sideways, which does not affect the topology of the surface itself [S2]. To construct an isotopic approximation, newly created vertices on the boundary of an octree face are examined [S2]. If the configuration could correspond to a parametrizable intersection curve, vertices are connected such that the piecewise linear approximation is parametrizable [S2]. For other vertex configurations, vertices are connected pairwise starting at an arbitrary vertex [S2].

## Operating characteristics
**Time Complexity:** Not given in the sources. The complexity depends on the number of complex cells and the cost of the Hoshen-Kopelman algorithm on faces [G].
**Memory Complexity:** Not given in the sources. Depends on the depth of the octree and the number of leaf nodes [G].
**Measured Performance:** Not given in the sources [G].
**Strengths:** Guarantees manifold surfaces; reduces computational overhead by avoiding unnecessary subdivision in topologically simple regions; ensures 2:1 balance for better surface quality [S1, unofficial][G].
**Limitations:** Requires careful implementation of topological checks (edge and face complexity) [G].

## Background
Topological Octree Construction was introduced by Lobello et al. in 2012 and 2014 [S1, unofficial]. The 2012 method (Regular Construction) used both complex cell and non-homogeneous cell rules, resulting in all surface-intersecting cells being at the maximum refinement level [S1, unofficial]. The 2014 method (Adaptive Construction) used only the complex cell rule, allowing surface-intersecting cells to exist at various refinement levels [S1, unofficial]. The method is used for extracting surfaces from massive binary volumes, such as salt domes [S1, unofficial].

## Sources
[S1] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
[S2] Isotopic approximation of implicit curves and surfaces, https://doi.org/10.1145/1057432.1057465, fetched 2026-10-29
