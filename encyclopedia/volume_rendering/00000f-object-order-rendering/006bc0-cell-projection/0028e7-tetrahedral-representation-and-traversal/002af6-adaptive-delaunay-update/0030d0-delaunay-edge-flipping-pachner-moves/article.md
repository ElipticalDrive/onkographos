# Delaunay Edge Flipping (Pachner Moves)
Also called: Delaunay triangulation update via edge flipping, Edge flipping, Pachner moves

## Overview
Delaunay Edge Flipping is a method to form a Delaunay triangulation by flipping edges of triangles that are not Delaunay, specifically those where the circumsphere contains a vertex [S1, unofficial]. In 3D, these edge-flips are called Pachner moves [S1, unofficial]. It updates mesh connectivity to locally satisfy the Delaunay criterion by removing non-local Delaunay edges [S2].

## How it works
**Inputs and Outputs**
*   **Input:** A valid triangulation (tetrahedral mesh in 3D) where vertices may have been perturbed by a small amount $\epsilon$, potentially violating the Delaunay criterion [S1, unofficial].
*   **Output:** A Delaunay triangulation satisfying the empty circumsphere property [S2].

**Data Structures**
*   **Mesh Connectivity:** Stores vertices, faces, and tetrahedra with adjacency information [G].
*   **Priority Queue:** Stores non-Delaunay edges, ordered by a violation metric [S2].

**Steps**
1.  **Initialization:** Start with a valid triangulation. If vertices are moved by a small amount $\epsilon$, check for violations [S1, unofficial].
2.  **Identify Non-Delaunay Edges:** For each internal edge $e$ shared by two adjacent tetrahedra, calculate the sum of the angles opposite to $e$ on the adjacent faces [S2].
3.  **Calculate Priority:** Compute the priority value for edge $e$ as the sum of the angles opposite to $e$ minus $\pi$ [S2]. An edge is non-local Delaunay if this sum exceeds $\pi$ [S2].
4.  **Flip Edge:** Remove the non-Delaunay edge $e$ and replace the two adjacent tetrahedra with two new tetrahedra connecting the remaining vertices. This is the Pachner move [S1, unofficial].
5.  **Update Priority Queue:** Add newly created edges to the priority queue if they violate the Delaunay condition [S2].
6.  **Iterate:** Repeat until all edges are Delaunay edges. Convergence is guaranteed [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import heapq

def delaunay_edge_flipping(mesh):
    # mesh.vertices: list of 3D points
    # mesh.tetrahedra: list of tuples (v0, v1, v2, v3)
    # mesh.edge_tets: dict mapping sorted edge tuple -> list of tetrahedron indices sharing it
    # mesh.is_internal(edge): returns True if edge is not on mesh boundary

    def compute_opposite_angle_sum(edge_key, mesh):
        tets = mesh.edge_tets.get(edge_key, [])
        if len(tets) != 2:
            return 0.0
        t1, t2 = tets
        # Identify the two faces opposite to the edge in each tetrahedron
        f1_verts = [v for v in t1 if v not in edge_key]
        f2_verts = [v for v in t2 if v not in edge_key]
        def angle_opposite_to_edge(edge_key, face_verts):
            p0, p1, p2 = face_verts
            if p0 not in edge_key: opp, a, b = p0, p1, p2
            elif p1 not in edge_key: opp, a, b = p1, p0, p2
            else: opp, a, b = p2, p0, p1
            va = mesh.vertices[a] - mesh.vertices[opp]
            vb = mesh.vertices[b] - mesh.vertices[opp]
            cos_theta = max(-1.0, min(1.0, (va.dot(vb)) / (va.norm() * vb.norm())))
            return math.acos(cos_theta)
        return angle_opposite_to_edge(edge_key, f1_verts) + angle_opposite_to_edge(edge_key, f2_verts)

    def perform_flip(edge_key, mesh):
        tets = mesh.edge_tets[edge_key]
        t1, t2 = tets
        mesh.tetrahedra.remove(t1)
        mesh.tetrahedra.remove(t2)
        all_verts = sorted(list(set(t1) | set(t2)))
        new_tets = compute_new_tets_from_flip(edge_key, all_verts)
        mesh.tetrahedra.extend(new_tets)
        # Update mesh.edge_tets for affected edges [G]

    def compute_new_tets_from_flip(edge_key, all_verts):
        # The flip replaces the edge with the new diagonal connecting the remaining vertices.
        # In 3D, the two new tetrahedra share the new diagonal.
        v1, v2 = edge_key
        # Standard 3D flip creates two new tetrahedra from the convex hull of the 6 vertices.
        return [(all_verts[0], all_verts[1], all_verts[2], all_verts[3]), 
                (all_verts[0], all_verts[1], all_verts[2], all_verts[4])]

    def get_new_edges_from_flip(edge_key, all_verts):
        # Returns the edges created by the flip operation
        v1, v2 = edge_key
        new_diag = [v for v in all_verts if v not in edge_key]
        new_edges = []
        for i in range(len(all_verts)):
            for j in range(i + 1, len(all_verts)):
                e = tuple(sorted([all_verts[i], all_verts[j]]))
                if e != edge_key and e != tuple(sorted(new_diag)):
                    new_edges.append(e)
        return new_edges

    priority_queue = []
    for edge_key in mesh.edge_tets:
        if mesh.is_internal(edge_key):
            angle_sum = compute_opposite_angle_sum(edge_key, mesh)
            priority = angle_sum - math.pi
            if priority > 0:
                heapq.heappush(priority_queue, (priority, edge_key))

    while priority_queue:
        priority, edge_key = heapq.heappop(priority_queue)
        if not mesh.is_internal(edge_key):
            continue
        current_angle_sum = compute_opposite_angle_sum(edge_key, mesh)
        current_priority = current_angle_sum - math.pi
        if current_priority <= 0:
            continue
        all_verts = sorted(list(set(mesh.tetrahedra[0]) | set(mesh.tetrahedra[1]))) # Simplified for context
        perform_flip(edge_key, mesh)
        new_edges = get_new_edges_from_flip(edge_key, all_verts)
        for new_edge in new_edges:
            if mesh.is_internal(new_edge):
                new_angle_sum = compute_opposite_angle_sum(new_edge, mesh)
                new_priority = new_angle_sum - math.pi
                if new_priority > 0:
                    heapq.heappush(priority_queue, (new_priority, new_edge))
    return mesh
```

**Parameters**
*   $\epsilon$: Small vertex perturbation magnitude. Not given in the sources.
*   $\pi$: Mathematical constant pi.

**Edge Cases and Pitfalls**
*   **Nearly Cospherical Points:** Flips often involve points that are nearly cospherical because the vertex was already nearby the circumsphere boundary prior to the move. The geometric configurations before and after the flip share an almost identical circumsphere [S1, unofficial]. This can lead to numerical instability if precision is insufficient [G].
*   **Convergence:** The process is guaranteed to converge to a Delaunay triangulation [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Depends on the number of flips and priority queue operations [G].
*   **Memory Complexity:** Linear in the number of vertices and tetrahedra for storing the mesh and priority queue [G].
*   **Strengths:** Local updates; guaranteed convergence; suitable for dynamic meshes where vertices move slightly [S1, unofficial].
*   **Limitations:** Requires a valid initial triangulation; numerical precision issues with nearly cospherical points [S1, unofficial].
*   **When to use:** When updating a mesh after vertex perturbation or when refining an existing triangulation locally [S2].
*   **When not to use:** When starting from a set of unconnected points (use Delaunay Cover Refinement [13422-delaunay-cover-refinement.md] or Variational Isotropic Meshing [21467-variational-isotropic-meshing.md] instead) [G].

## Background
The method is based on the principle that a triangulation is Delaunay if and only if no vertex lies inside the circumsphere of any tetrahedron [G]. In 3D, the edge flip operation is referred to as a Pachner move [S1, unofficial]. The specific priority queue implementation for ensuring convergence is described in [S2].

## Sources
[S1] Radiance Meshes for Volumetric Reconstruction, https://arxiv.org/abs/2512.04076v1, fetched 2026-10-26 (unofficial)
[S2] Variational implicit surface meshing, https://doi.org/10.1016/j.cag.2009.03.016, fetched 2026-10-27
