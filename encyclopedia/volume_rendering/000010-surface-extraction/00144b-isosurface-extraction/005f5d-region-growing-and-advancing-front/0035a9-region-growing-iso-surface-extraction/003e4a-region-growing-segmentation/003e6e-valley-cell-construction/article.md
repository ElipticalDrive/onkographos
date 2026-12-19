# Valley Cell Construction

Also called: Region growing from maxima, Valley cell decomposition

## Overview
Valley Cell Construction decomposes a feature space (typically a 2D density plot or 3D scalar field) into non-overlapping "valley cells," where each cell contains exactly one isolated local maximum [S1]. It solves the problem of segmenting complex scalar fields into semantic regions based on gradient flow from maxima to minima, enabling clustering and transfer function design [S1]. Unlike [Watershed-based Morse-Smale Approximation](10474-watershed-based-morse-smale-approximation.md) which explicitly constructs the full Morse-Smale complex including ridges, this method focuses on the dual decomposition: partitioning the domain into cells bounded by valley lines [S1].

## How it works
**Inputs:** A discretized scalar field represented as a triangular mesh (2D) or tetrahedral mesh (3D), where vertex values approximate the density function [S1].
**Outputs:** A set of valley cells, each associated with a unique local maximum, and a map of saddle correspondences and boundary persistences [S1].

**Data Structures:**
1. **Mesh:** A set of vertices $V$, edges $E$, and faces (triangles) $T$ representing the tessellated feature space [S1]. Each vertex $v \in V$ has a scalar value $f(v)$ [S1].
2. **Maxima Set $M$:** The set of local maxima identified in the mesh [S1].
3. **Saddle Set $S$:** The set of saddle points [S1].
4. **Cell Map:** A mapping from each cell $C_i$ to its associated maximum $m_i \in M$ [S1].
5. **Saddle Correspondence:** For each saddle $s$, a set of associated maxima $M_s \subseteq M$ [S1].

**Algorithm Steps:**

1. **Identify Critical Points:** Identify local maxima, minima, and saddle points on the mesh based on the relative values of vertices in their star (neighborhood) [S1].
2. **Region Growing from Maxima:** Initialize a set of active regions, one for each maximum $m \in M$ [S1]. For each maximum $m$, add the triangles incident to $m$ to the region $R_m$ [S1]. Recursively add neighboring triangles to $R_m$ if they share an edge with an already included triangle in $R_m$ [S1]. Stop growing $R_m$ when the boundary of the region hits a valley line or a triangle whose vertices are all minima [S1]. Valley lines are traced by following the path of steepest descent from a saddle towards minima [S1]. If a path ends at a saddle or a junction (where multiple valley lines meet), special handling is required [S1].
3. **Saddle Update and Correspondence:** After region growing, determine the set of maxima associated with each saddle $s$ [S1]. A saddle $s$ is associated with a maximum $m$ if $s$ lies on the boundary between the region growing from $m$ and another region [S1]. Calculate the persistence of each saddle $s$ associated with a maximum $m$ as the smaller difference between the saddle and the maxima: $p(s, m) = f(m) - f(s)$ [S1]. The persistence of the saddle $s$ is defined as the minimum difference between the saddle value and its associated maximum values: $p(s) = \min_{m \in M_s} (f(m) - f(s))$ [S1].
4. **Handle Degeneracies (Saddle Duplication):** In degenerate cases (e.g., multi-fold saddles or junctions), a single saddle $s$ may belong to the boundaries of $k > 2$ cells (associated with $k$ maxima) [S1]. To resolve this, duplicate the saddle node $k-1$ times [S1]. Replace the original saddle $s$ with $k$ distinct saddle nodes $s_1, s_2, \dots, s_k$, where each $s_i$ is associated with exactly one maximum $m_i$ [S1]. This is analogous to unfolding a $k$-fold saddle [S1]. If a valley line path ends at a junction $J$ (where multiple paths meet), treat $J$ as an artificial saddle to ensure every boundary element is associated with at least one saddle [S1].
5. **Calculate Boundary Persistence:** For each boundary between two adjacent valley cells $C_i$ and $C_j$, identify the set of saddles $S_{ij}$ lying on that boundary [S1]. The boundary persistence $P_{ij}$ is defined as the minimum persistence of its associated saddles: $P_{ij} = \min_{s \in S_{ij}} p(s)$ [S1]. This value determines the "lifetime" of the boundary during subsequent simplification or merging steps [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def valley_cell_construction(mesh):
    # mesh: object with vertices, triangles, and scalar values
    # Step 1: Identify Critical Points (Standard operation [G])
    maxima = [v for v in mesh.vertices if all(mesh.f(v) > mesh.f(n) for n in mesh.neighbors(v))]
    saddles = [v for v in mesh.vertices if not (all(mesh.f(v) > mesh.f(n) for n in mesh.neighbors(v)) or all(mesh.f(v) < mesh.f(n) for n in mesh.neighbors(v)))]
    
    # Step 2: Region Growing from Maxima
    cells = {}  # Map: max_id -> set of triangle_ids
    saddle_max_map = {}  # Map: saddle_id -> set of max_ids
    
    for m in maxima:
        cell_id = m.id
        cells[cell_id] = set()
        stack = [m]
        visited_triangles = set()
        
        while stack:
            current = stack.pop()
            # Add triangles incident to current vertex
            for tri in mesh.triangles_incident_to(current):
                if tri.id not in visited_triangles:
                    # Check stopping condition: 
                    # Stop if boundary hits valley line or min-triangle
                    if is_valley_boundary(mesh, tri) or is_min_triangle(mesh, tri):
                        continue
                    
                    visited_triangles.add(tri.id)
                    cells[cell_id].add(tri.id)
                    
                    # Add neighbors to stack
                    for neighbor in mesh.triangle_neighbors(tri):
                        if neighbor.id not in visited_triangles:
                            stack.append(neighbor)
                            
    # Step 3 & 4: Saddle Update and Duplication
    # Identify which maxima are adjacent to each saddle
    for s in saddles:
        adjacent_maxima = set()
        for tri in mesh.triangles_incident_to(s):
            for m in maxima:
                if m.id in cells and tri.id in cells[m.id]:
                    adjacent_maxima.add(m.id)
        saddle_max_map[s.id] = adjacent_maxima
        
    # Duplicate saddles if associated with > 1 maximum
    unique_saddles = []
    for s in saddles:
        k = len(saddle_max_map[s.id])
        if k > 1:
            # Create k copies
            for i in range(k):
                new_s = copy_saddle(s)
                new_s.id = f"{s.id}_{i}"
                new_s.associated_max = list(saddle_max_map[s.id])[i]
                unique_saddles.append(new_s)
        else:
            unique_saddles.append(s)
            
    # Step 5: Boundary Persistence
    boundaries = {}
    cell_ids = list(cells.keys())
    for i in range(len(cell_ids)):
        for j in range(i + 1, len(cell_ids)):
            c1_id, c2_id = cell_ids[i], cell_ids[j]
            shared_saddles = []
            for s in unique_saddles:
                # Check if saddle lies on boundary between c1 and c2
                if s.id in saddle_max_map and len(saddle_max_map[s.id]) > 1:
                    # Simplified boundary check: shared triangles or adjacent cells
                    if any(t in cells[c1_id] and any(n.id in cells[c2_id] for n in mesh.triangle_neighbors(t)) for t in cells[c1_id]):
                        shared_saddles.append(s)
            if shared_saddles:
                min_persistence = min(
                    mesh.vertices[s.id].max_val - mesh.vertices[s.id].val 
                    for s in shared_saddles
                )
                boundaries[(c1_id, c2_id)] = min_persistence
                
    return cells, unique_saddles, boundaries

def is_valley_boundary(mesh, tri):
    # Valley line tracing logic not provided in sources [G]
    return False

def is_min_triangle(mesh, tri):
    return all(mesh.f(v) < mesh.f(n) for v in tri.vertices for n in mesh.neighbors(v))

def copy_saddle(s):
    return type(s)(id=s.id, val=s.val, max_val=s.max_val)
```

## Subtopics

### [Valley Surface Extraction via Point Seeding and Convergence](10401-valley-surface-extraction-via-point-seeding-and-convergence.md)
A mesh-free algorithm that extracts adaptive, non-manifold valley and ridge surfaces by decoupling surface extraction from triangulation. It grows a connected skeleton directly by seeding points on adaptive ellipsoids and converging them to the valley surface, whereas Valley Cell Construction decomposes the space into cells.

### [Largest Contour Segmentation](23802-largest-contour-segmentation.md)
Extracts maximal contours containing exactly one local maximum. It differs by constraining each contour to a single maximum and generating smaller surfaces if the isosurface splits, whereas Valley Cell Construction defines regions via the full connectivity of maxima through saddles.

## Operating characteristics
**Time Complexity:** Dominated by the region growing step, which is proportional to the number of triangles in the mesh $O(|T|)$ in the worst case, assuming efficient neighbor lookups [S1]. Saddle duplication and boundary calculation are linear in the number of saddles [S1].
**Memory Complexity:** Not given in the sources.
**Strengths:** Provides a robust decomposition of complex scalar fields into semantic regions based on gradient flow. The boundary persistence metric allows for effective noise removal and simplification [S1].
**Limitations:** Sensitive to discretization artifacts and noise, which can create a large number of small, noisy cells requiring simplification [S1]. Degenerate cases (multi-fold saddles) require explicit handling via duplication [S1].
**When to use:** When the goal is to cluster transfer functions or segment volume data based on the connectivity of local maxima and their associated gradient basins [S1].
**When not to use:** Not given in the sources.

## Background
The method was introduced by Y. Wang et al. in 2012 in the paper "Automating Transfer Function Design with Valley Cell-Based Clustering of 2D Density Plots" [S1]. It is inspired by the Morse complex construction scheme described in [EHZ03] (Edelsbrunner, Harer, Zomorodian) [S1]. The technique is used in volume exploration and transfer function design to reveal semantic features in volume data by clustering density plot values [S1].

## Sources
[S1] Automating Transfer Function Design with Valley Cell‐Based Clustering of 2D Density Plots, https://doi.org/10.1111/j.1467-8659.2012.03122.x, fetched 2026-11-01
