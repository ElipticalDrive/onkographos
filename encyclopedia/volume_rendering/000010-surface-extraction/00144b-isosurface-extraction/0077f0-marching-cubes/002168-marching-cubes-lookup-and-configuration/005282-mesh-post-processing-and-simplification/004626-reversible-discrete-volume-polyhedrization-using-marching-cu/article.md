# Reversible Discrete Volume Polyhedrization using Marching Cubes Simplification

Also called: MC simplification using DPS, Marching Cubes Simplification with Digital Plane Segmentation, RDP-MC, Reversible MC Simplification, Reversible discrete volume polyhedrization using MC simplification

## Overview
This method constructs a reversible and topologically correct polyhedron from a binary 3D discrete volume by simplifying a Marching Cubes (MC) surface using Digital Plane Segmentation (DPS) information [S1]. It reduces the facet count of the initial MC mesh while strictly preserving the Object Boundary Quantization (OBQ) digitization property, ensuring the final polyhedron reconstructs the exact input voxel set [S1]. Unlike standard simplification methods that may alter topology or reversibility, this approach restricts reconstruction to the cells defined by the original MC surface, allowing reversibility to be ensured via local analysis [S1]. It is chosen when exact reversibility to the binary input is required alongside significant mesh simplification [S1].

## How it works
**Inputs:** A binary 3D discrete volume $V$ where $V(x,y,z) \in \{0, 1\}$, and an iso-level $I \in ]0, 1[$ [S1].
**Outputs:** A simplified polyhedron $P$ consisting of coplanar facets (polygons) and a set of non-homogeneous triangles connecting them, which is reversible to $V$ [S1].

**Data Structures:**
1.  **MC Surface:** Generated via standard Marching Cubes. Vertices $v$ map one-to-one to surfels $\{p, q\}$, where $p$ is a voxel in the object ($V=1$) and $q$ is a voxel in the background ($V=0$). Each vertex lies on the open segment $]pq[$ [S1].
2.  **Digital Plane Segment (DPS):** A set of voxels $V_{seg}$ that is coplanar. Defined by parameters $(\alpha, \beta, \gamma) \in [0, 1]^2 \times [0, 1[$ such that $V_{seg} \subset P = \{(x, y, z) \in \mathbb{Z}^3 \mid 0 \le \alpha x + \beta y + \gamma + z < 1\}$ [S1].
3.  **Preimage:** The set of Euclidean plane parameters $(\alpha, \beta, \gamma)$ satisfying the DPS condition for a given set of voxels [S1]. For a direction $d \in D = \{(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)\}$, the directional preimage is the set of planes crossing all segments $[pq[$ where $p \in V_{seg}$ and $q = p + d$ [S1].
4.  **Triangle Classification:**
    *   **Homogeneous (H):** An MC triangle where all three vertices are associated with surfels belonging to the same DPS label [S1].
    *   **Non-Homogeneous (NH):** An MC triangle where vertices belong to surfels of different DPS labels. Classified as 2-NH (2 distinct segments) or 3-NH (3 distinct segments) [S1].

**Algorithm Steps:**

1.  **MC Extraction:** Generate the initial triangular mesh $M$ from $V$ using Marching Cubes with iso-level $I \in ]0, 1[$ [S1].
2.  **DPS Decomposition:** Label every surfel of the object's surface with a DPS label and compute its associated preimage. The decomposition ensures that for a surfel $s=\{p, q\}$ labeled with $P$, all Euclidean planes in the preimage of $P$ in direction $d$ (where $q=p+d$) cross the segment $[pq[$ [S1].
3.  **Homogeneous Triangle Simplification:**
    *   Identify connected sets $S$ of H-triangles sharing the same DPS label [S1].
    *   Extract an Euclidean plane $P$ from the DPS preimage associated with $S$ [S1].
    *   Project all vertices $v$ of $S$ onto $P$ along the direction $pq$ (where $v$ is associated with surfel $\{p, q\}$). This projection preserves reversibility [S1].
    *   Convert connected sets of H-triangles into single coplanar facets [S1].
4.  **Non-Homogeneous Triangle Optimization:**
    *   **Constraint:** To ensure reversibility and avoid self-crossings, the algorithm restricts modifications to the MC cell associated with the triangle. This allows topology to be ensured via local analysis [S1].
    *   **Dimension Limit:** The linear programming problem for constraint solving is bounded to dimension 3 to limit computational cost [S1].
    *   **Complexity Exclusion:** Complex MC configurations (those with two or three surface patches, i.e., not in set $\{1, 2, 5, 8, 9, 11\}$) are excluded from optimization in the global step because defining sufficient conditions to avoid self-crossings using constraints in dimension 3 would be too restrictive [S1].
    *   **Step 1: Global Simplification:**
        *   Process an unsorted list of all NH triangles.
        *   For 2-NH triangles, arbitrarily remove an edge by adding linear constraints over the two associated preimages $P_1$ and $P_2$ [S1].
        *   **Edge Removal Condition:** An edge $e$ with preimages $P_1$ and $P_2$ can be removed if for all $P_1 \in P_1$ and $P_2 \in P_2$, the intersection of $P_1$ and $P_2$ belongs to the MC cell face associated with $e$ [S1].
        *   **Sufficient Conditions for Intersection Inside Face ABCD:**
            *   *Case 1 (1 voxel A in face ABCD):* Plane $P_1$ (associated to surfel $\{A,B\}$) crosses segment $CD$, and $P_2$ (associated to surfel $\{A,D\}$) crosses segment $BC$ [S1].
            *   *Case 2 (2 voxels in face ABCD):* No interesting linear constraints are generated [S1].
            *   *Case 3 (1 voxel C NOT in face ABCD):* Plane $P_1$ (associated to surfel $\{D,C\}$) crosses segment $AB$, and $P_2$ (associated to surfel $\{B,C\}$) crosses segment $AD$ [S1].
        *   If a constraint makes a preimage empty, remove the constraints and handle the removal in the next optimization step [S1].
        *   Skip 3-NH triangles in this step [S1].
    *   **Step 2: Greedy Simplification:**
        *   Arbitrarily choose a 2-NH triangle and fix one of its planes $P_1$ with the barycenter of its preimage [S1].
        *   Add constraints over the second plane $P_2$ to remove the triangle if possible. The intersection point $I$ of $P_1$ and $P_2$ must be inside the square face $ABCD$. This yields linear constraints:
            $$ x_A < x_I < x_A + 1 $$
            $$ y_A < y_I < y_A + 1 $$
            Since $x_A, y_A$ are constants and $x_I, y_I$ depend on $P_2$ parameters, these are linear constraints [S1].
        *   Move to an adjacent triangle and repeat. If a 3-NH is encountered, skip it until two of its planes are fixed. For 3-NH, ensure intersection of 3 planes is inside MC cell:
            $$ x_A < x_I < x_A + 1 $$
            $$ y_A < y_I < y_A + 1 $$
            $$ z_A < z_I < z_A + 1 $$
            This requires 2 of the 3 associated planes to be fixed [S1].
        *   If a triangle cannot be removed and the adjacent list is empty, choose a new 2-NH triangle [S1].
5.  **Finalization:**
    *   Displace all vertices to the intersection of their Euclidean plane and their $]pq[$ segment [S1].
    *   Group coplanar triangles into polygons [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reversible_mc_simplification(volume, iso_level):
    # 1. MC Extraction
    # iso_level must be in ]0, 1[ for reversibility
    mesh = marching_cubes(volume, iso_level)
    
    # 2. DPS Decomposition
    # Label surfels and compute preimages for each direction d in D
    surfel_labels, preimages = digital_plane_segmentation(mesh)
    
    # Classify triangles
    h_triangles = []
    nh_triangles = []
    for tri in mesh.triangles:
        labels = [surfel_labels[v] for v in tri.vertices]
        unique_labels = set(labels)
        if len(unique_labels) == 1:
            h_triangles.append(tri)
        else:
            nh_triangles.append(tri)
            
    # 3. Homogeneous Triangle Simplification
    connected_h_sets = group_connected_triangles(h_triangles, key='label')
    for s in connected_h_sets:
        label = s[0].label
        # Extract plane P from preimage of label
        plane_p = extract_plane_from_preimage(preimages[label])
        # Project vertices onto P along pq direction
        for tri in s:
            for v in tri.vertices:
                p, q = surfel_to_voxels(v)
                direction = q - p
                v.position = project_onto_plane(v.position, plane_p, direction)
        # Mark triangles for polygon grouping
        for tri in s:
            tri.facet_id = label
            tri.status = 'removed'
            
    # 4. Non-Homogeneous Triangle Optimization
    # Exclude complex MC configurations (not in {1, 2, 5, 8, 9, 11})
    valid_nh = [t for t in nh_triangles if is_simple_mc_config(t)]
    
    # Step 1: Global Simplification
    for tri in valid_nh:
        if tri.type == '2-NH':
            # Arbitrarily remove an edge
            edge = tri.edges[0]
            p1_preimage = preimages[tri.label1]
            p2_preimage = preimages[tri.label2]
            
            # Check sufficient conditions for edge removal
            # Case 1: 1 voxel A in face ABCD
            # P1 crosses CD, P2 crosses BC
            # Case 3: 1 voxel C NOT in face ABCD
            # P1 crosses AB, P2 crosses AD
            # Case 2: 2 voxels -> no constraints
            
            constraints = get_sufficient_constraints(edge, p1_preimage, p2_preimage)
            
            # Add constraints to preimages
            if add_constraints(p1_preimage, constraints) and add_constraints(p2_preimage, constraints):
                remove_edge_from_triangle(tri, edge)
            else:
                # If preimage becomes empty, constraints are removed
                # Handled in next step
                pass
        # 3-NH triangles are skipped in global step
        
    # Step 2: Greedy Simplification
    remaining_nh = [t for t in valid_nh if not is_removed(t)]
    while remaining_nh:
        tri = remaining_nh[0]
        if tri.type == '2-NH':
            # Fix one plane with barycenter of preimage
            p1_preimage = preimages[tri.label1]
            fixed_plane_p1 = barycenter(p1_preimage)
            
            # Add constraints over second plane to remove triangle
            p2_preimage = preimages[tri.label2]
            constraints = get_intersection_constraints(fixed_plane_p1, p2_preimage, tri.face)
            
            if add_constraints(p2_preimage, constraints):
                remove_triangle(tri)
                # Propagate to adjacent triangles
                propagate_fix(tri, fixed_plane_p1)
            else:
                # Cannot remove, move to adjacent or new triangle
                pass
        elif tri.type == '3-NH':
            # Skip until two planes are fixed
            if is_two_planes_fixed(tri):
                # Apply constraints for 3-NH intersection inside cell
                constraints = get_3nh_constraints(tri)
                # ... solve and remove if possible
                pass
        remaining_nh = [t for t in remaining_nh if not is_removed(t)]
        
    # 5. Finalization
    for v in mesh.vertices:
        p, q = surfel_to_voxels(v)
        direction = q - p
        # Displace vertex to intersection of Euclidean plane and ]pq[
        plane = get_plane_for_vertex(v)
        v.position = intersect_plane_segment(plane, p, q, direction)
        
    # Group coplanar triangles into polygons
    polygons = group_coplanar_triangles(mesh)
    return polygons
```

## Operating characteristics
**Time and Memory Complexity:** The computational cost is highly dependent on the size of the DPS preimages [S1]. A bound on preimage size allows for bounded costs in DPS decomposition and linear programming solver efficiency [S1]. Large volumes require rational arithmetic for exact DPS recognition, causing the arithmetical size of internal rational numbers to quickly increase, creating a bottleneck [S1].
**Measured Performance:**
*   Pyramid object ($4^3$): 512 MC triangles, 342 H triangles, 170 NH triangles. NH removal rate 62%, Global removal rate 87% [S1].
*   Cube object ($7^3$): 2024 MC triangles, 1720 H triangles, 304 NH triangles. NH removal rate 89%, Global removal rate 98% [S1].
*   Cube object ($10^3$): 3656 MC triangles, 2200 H triangles, 1456 NH triangles. NH removal rate 37%, Global removal rate 75% [S1].
*   Global removal rate is always greater than 75% in presented experiments [S1]. NH triangle removal shows an improvement of at least 30% and up to 60% compared to the initial algorithm [S1].
**Strengths and Limitations:**
*   **Strengths:** Guarantees reversibility to the binary input (OBQ digitization) and preserves topology [S1]. High simplification rates for objects with large planar regions [S1].
*   **Limitations:** Visual quality varies as multiple polygons may satisfy reversibility; the algorithm restricts reconstruction to MC cells to ensure local analysis suffices [S1]. Complex MC configurations are excluded from optimization [S1]. Performance degrades with large volumes due to rational arithmetic overhead [S1].
**When to use:** When exact reversibility to a binary volume is required and the object contains significant planar surfaces.
**When not to use:** For large volumes where rational arithmetic overhead is prohibitive, or for objects with complex topologies not covered by the simple MC configurations $\{1, 2, 5, 8, 9, 11\}$ [S1].

## Background
This method was proposed by Coeurjolly, Dupont, and Sivignon from LIRIS, CNRS, France [S1]. It is based on the Object Boundary Quantization (OBQ) model, where the Marching-Cubes surface with an iso-level in $]0, 1[$ is a reversible polyhedrization of a binary object [S1]. The approach combines MC surface extraction with Digital Plane Segmentation (DPS) and linear programming optimization to simplify the mesh while maintaining the reversibility property defined in [S1].

## Sources
[S1] Optimization schemes for the reversible discrete volume polyhedrization using Marching Cubes simplification, https://doi.org/10.1007/11907350_35, fetched 2026-10-26
