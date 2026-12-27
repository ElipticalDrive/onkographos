# XMPVO
Also called: EMVO, Extended Monotone Polygon Visibility Ordering

## Overview
XMPVO is a visibility sorting algorithm for cell projection volume rendering that extends Monotone Polygon Visibility Ordering (MPVO) to handle general acyclic meshes that are not strictly convex [S1][S2][S3, unofficial][S4, unofficial]. While MPVO relies on the intrinsic connectivity of convex cells to determine order in linear time, XMPVO handles meshes where exterior faces occlude each other, requiring explicit visibility discovery [S1][S3, unofficial]. It achieves this by using ray shooting queries to discover exterior face relations, thereby improving upon the $O(n^2)$ complexity of earlier methods like Stein et al.'s approach [S3, unofficial]. XMPVO is distinguished from its sibling [SXMPVO](944-exact-visibility-ordering-for-cell-projection-volume-renderi.md) by performing these queries in object-precision rather than image-space, which introduces specific robustness and performance challenges [S1][S3, unofficial].

## How it works
XMPVO augments the MPVO algorithm by explicitly computing visibility relationships between exterior faces that are not connected by the mesh's internal topology [S1][S4, unofficial]. The method assumes the input mesh is acyclic but may contain non-convex cells or complex exterior boundaries where one exterior face occludes another [S2][S3, unofficial].

**Inputs and Outputs**
*   **Input:** A general acyclic unstructured grid mesh consisting of $n$ cells. The mesh may be non-convex. [S1][S2]
*   **Output:** A total ordering of all cells suitable for back-to-front volume rendering. [S1][S2]

**Data Structures**
*   **Visibility Graph:** A directed graph where nodes represent cells and edges represent visibility relations (cell A is behind cell B) [G].
*   **Exterior Faces:** The set of faces belonging to the boundary of the mesh. Let $b$ be the number of exterior faces (or boundary cells) [S1][S3, unofficial].

**Algorithm Steps**
1.  **Construct Projection Complex:** Project the 3D mesh edges onto the 2D image plane. Identify all intersection points of these projected edges and all projected vertices [S1][S3, unofficial][S4, unofficial].
2.  **Ray Shooting Queries:** Perform ray shooting queries to discover exterior face relations. Rays are cast from the viewpoint through each edge intersection and vertex of the projection complex [S1][S3, unofficial][S4, unofficial]. These queries determine which exterior faces occlude others. Specifically, if a ray from the viewpoint intersects exterior face $F_1$ before $F_2$, then $F_1$ is behind $F_2$ (the farther face is occluded by the closer face) [S1][S3, unofficial]. The queries are performed in **object-precision** (3D space) [S1][S3, unofficial].
3.  **Build Visibility Relations:** Combine the visibility relations derived from the mesh connectivity (as in MPVO) with the newly discovered exterior face relations from the ray shooting queries [S1][S4, unofficial].
4.  **Topological Sort:** Perform a topological sort on the combined visibility graph to generate the final cell ordering [S1][S2][S4, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def xmpvo_sort(mesh, viewpoint, image_plane_origin, image_plane_u, image_plane_v):
    """
    Sorts cells of a general acyclic mesh for volume rendering.
    mesh: Object containing cells, faces, vertices, edges, and connectivity.
    viewpoint: 3D vector (camera position).
    image_plane_origin, image_plane_u, image_plane_v: Define the 2D projection plane.
    Returns: List of cell indices in back-to-front order.
    """
    def normalize(v):
        l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
        return (v[0]/l, v[1]/l, v[2]/l)

    def project_point_to_2d(p3d):
        v = (p3d[0]-viewpoint[0], p3d[1]-viewpoint[1], p3d[2]-viewpoint[2])
        return (v[0]*image_plane_u[0] + v[1]*image_plane_u[1] + v[2]*image_plane_u[2],
                v[0]*image_plane_v[0] + v[1]*image_plane_v[1] + v[2]*image_plane_v[2])

    def intersect_segments_2d(seg1, seg2):
        p1, p2 = seg1
        p3, p4 = seg2
        denom = (p1[0]-p2[0])*(p3[1]-p4[1]) - (p1[1]-p2[1])*(p3[0]-p4[0])
        if abs(denom) < 1e-9: return None
        t = ((p1[0]-p3[0])*(p3[1]-p4[1]) - (p1[1]-p3[1])*(p3[0]-p4[0])) / denom
        u = -((p1[0]-p2[0])*(p1[1]-p3[1]) - (p1[1]-p2[1])*(p1[0]-p3[0])) / denom
        if 0 <= t <= 1 and 0 <= u <= 1:
            return (p1[0] + t*(p2[0]-p1[0]), p1[1] + t*(p2[1]-p1[1]))
        return None

    def ray_shoot_3d(ray_origin, ray_direction):
        hits = []
        for face in mesh.exterior_faces:
            # Standard triangle-plane intersection [G]
            t = ray_triangle_intersect(ray_origin, ray_direction, face)
            if t > 1e-6: hits.append((t, face))
        hits.sort(key=lambda x: x[0])
        return hits

    def topological_sort(relations, nodes):
        in_degree = {node: 0 for node in nodes}
        adj = {node: [] for node in nodes}
        for u, v in relations:
            adj[u].append(v)
            in_degree[v] += 1
        queue = [node for node in nodes if in_degree[node] == 0]
        order = []
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)
        return order

    # Step 1: Project mesh edges to 2D image plane
    projected_edges = []
    for edge in mesh.edges:
        p1_2d = project_point_to_2d(edge.p1)
        p2_2d = project_point_to_2d(edge.p2)
        projected_edges.append((p1_2d, p2_2d))

    # Step 2: Find projection complex points (projected vertices + intersections)
    complex_points = set()
    for vertex in mesh.vertices:
        complex_points.add(project_point_to_2d(vertex))
    for i in range(len(projected_edges)):
        for j in range(i + 1, len(projected_edges)):
            inter = intersect_segments_2d(projected_edges[i], projected_edges[j])
            if inter is not None:
                complex_points.add(inter)

    # Step 3: Perform ray shooting queries in object-precision
    exterior_relations = set()
    for pt_2d in complex_points:
        pt_3d = (image_plane_origin[0] + pt_2d[0]*image_plane_u[0] + pt_2d[1]*image_plane_v[0],
                 image_plane_origin[1] + pt_2d[0]*image_plane_u[1] + pt_2d[1]*image_plane_v[1],
                 image_plane_origin[2] + pt_2d[0]*image_plane_u[2] + pt_2d[1]*image_plane_v[2])
        ray_dir = normalize((pt_3d[0]-viewpoint[0], pt_3d[1]-viewpoint[1], pt_3d[2]-viewpoint[2]))
        
        hits = ray_shoot_3d(viewpoint, ray_dir)
        
        for k in range(len(hits) - 1):
            farther_face = hits[k][1]
            closer_face = hits[k+1][1]
            exterior_relations.add((farther_face, closer_face))

    # Step 4: Combine with MPVO relations (from mesh connectivity)
    mpvo_relations = get_mpvo_relations(mesh)
    all_relations = mpvo_relations.union(exterior_relations)

    # Step 5: Topological Sort
    return topological_sort(all_relations, mesh.cells)
```

**Parameters**
*   $n$: Total number of cells. [S1][S2][S3, unofficial][S4, unofficial]
*   $b$: Number of exterior faces (or boundary cells). [S1][S2][S3, unofficial][S4, unofficial]
*   Viewpoint: Camera position. [S1][S3, unofficial]

**Edge Cases and Pitfalls**
*   **Redundant Queries:** Because queries are performed in object-precision, it is hard to avoid redundant ray shooting queries [S1][S3, unofficial].
*   **Robustness:** Robustly computing intersections of projected edges is difficult and may require exact arithmetic packages, which slows performance [S1][S3, unofficial][S4, unofficial].
*   **Precision:** Object-precision queries are expensive and prone to numerical instability if not handled with exact arithmetic [S1][S3, unofficial].

## Subtopics

### [Kraus and Ertl Method](1378-kraus-and-ertl-method.md)
Handles visibility cycles in convex meshes during cell projection volume rendering. It addresses cases where a global topological sort is impossible due to cyclic visibility dependencies, while a local sort still exists for each pixel center.

## Operating characteristics
*   **Time Complexity:** $O(n + b^2)$, where $n$ is the number of cells and $b$ is the number of exterior faces (or boundary cells) [S1][S2][S3, unofficial][S4, unofficial]. This is an improvement over the $O(n^2)$ complexity of Stein et al.'s method [S3, unofficial].
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Handles general acyclic meshes, not just convex ones. More efficient than brute-force $O(n^2)$ approaches for large datasets [S3, unofficial].
*   **Limitations:** Requires robust geometric computations (exact arithmetic) for edge intersections, which can be slow. Object-precision ray shooting is expensive and prone to redundancy [S1][S3, unofficial][S4, unofficial]. Not suitable for meshes with visibility cycles (global topological sort impossible) [S1].
*   **When to use:** When rendering general acyclic unstructured grids that are not strictly convex, and where MPVO fails due to exterior face occlusions [S2][S3, unofficial].
*   **When not to use:** When the mesh contains visibility cycles (requires cycle-breaking methods like [Kraus and Ertl Method](1378-kraus-and-ertl-method.md)) [S1]. When performance is critical and exact arithmetic is too slow (consider [SXMPVO](944-exact-visibility-ordering-for-cell-projection-volume-renderi.md)) [S1][S3, unofficial].

## Background
XMPVO was developed by Silva et al. as an extension of MPVO to handle general acyclic meshes [S1][S2][S3, unofficial][S4, unofficial]. It was introduced to address the limitations of MPVO, which only works well for well-behaved (acyclic and convex) meshes [S2]. The algorithm improves upon the $O(n^2)$ runtime of earlier methods by Stein et al. by focusing ray shooting queries only on exterior face interactions [S3, unofficial]. It was later improved by Comba et al. with BSP-XMPVO, which achieved $O(n + bp)$ complexity [S2].

## Sources
[S1] Image-space visibility ordering for cell projection volume rendering of unstructured data, https://doi.org/10.1109/tvcg.2004.45, fetched 2026-10-25
[S2] A Hardware-Assisted Visibility-Ordering Algorithm With Applications To Volume Rendering, https://doi.org/10.2312/vissym/vissym01/235-242, fetched 2026-10-24
[S3] (PDF) Image-space visibility ordering for cell projection volume ..., https://www.researchgate.net/publication/8193687_Image-space_visibility_ordering_for_cell_projection_volume_rendering_of_unstructured_data, fetched 2026-10-29 (unofficial)
[S4] PDF 0078-0903-2 1..13, https://sci.utah.edu/~csilva/papers/tvcg2004cr.pdf, fetched 2026-10-28 (unofficial)
