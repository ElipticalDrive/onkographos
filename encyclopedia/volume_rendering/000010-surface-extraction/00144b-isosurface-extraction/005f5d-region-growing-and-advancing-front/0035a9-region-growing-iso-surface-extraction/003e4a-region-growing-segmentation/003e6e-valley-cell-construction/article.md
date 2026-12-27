# Valley Cell Construction

Also called: Region growing from maxima, Valley cell decomposition

## Overview
Valley Cell Construction decomposes a feature space into non-overlapping valley cells, where each cell contains exactly one isolated local maximum [S1]. It segments scalar fields into semantic regions to enable clustering and transfer function design [S1]. Unlike [Watershed-based Morse-Smale Approximation](10474-watershed-based-morse-smale-approximation.md) which explicitly constructs the full Morse-Smale complex including ridges, this method focuses on partitioning the domain into cells bounded by valley lines [S1].

## How it works
**Inputs:** A discretized scalar field represented as a triangular mesh, where vertex values approximate the density function [S1].
**Outputs:** A set of valley cells, each associated with a unique local maximum, and a map of saddle correspondences and boundary persistences [S1].

**Data Structures:**
1. **Mesh:** A set of vertices $V$, edges $E$, and faces (triangles) $T$ representing the tessellated feature space [S1]. Each vertex $v \in V$ has a scalar value $f(v)$ [S1].
2. **Maxima Set $M$:** The set of local maxima identified in the mesh [S1].
3. **Saddle Set $S$:** The set of saddle points [S1].
4. **Cell Map:** A mapping from each cell $C_i$ to its associated maximum $m_i \in M$ [S1].
5. **Saddle Correspondence:** For each saddle $s$, a set of associated maxima $M_s \subseteq M$ [S1].

**Algorithm Steps:**

1. **Identify Critical Points:** Classify mesh vertices as maxima, minima, or saddles by comparing each vertex's scalar value to its neighbors in the star [S1].
2. **Region Growing from Maxima:** Initialize a region for each maximum $m \in M$ [S1]. Recursively add neighboring triangles to the region [S1]. Stop growing when the region boundary hits a valley line or a triangle whose vertices are all minima [S1].
3. **Saddle Update and Correspondence:** After region growing, associate each saddle $s$ with the set of maxima $M_s$ whose cells it borders [S1]. Calculate the persistence of each saddle-maximum pair as $p(s, m) = f(m) - f(s)$ [S1]. The saddle's overall persistence is $p(s) = \min_{m \in M_s} (f(m) - f(s))$ [S1].
4. **Handle Degeneracies (Saddle Duplication):** If a saddle $s$ borders $k > 2$ cells (associated with $k$ maxima), duplicate it into $k$ distinct nodes $s_1, \dots, s_k$, each linked to exactly one maximum [S1]. Junctions where valley lines meet are treated as artificial saddles to ensure every boundary element is associated with at least one saddle [S1].
5. **Calculate Boundary Persistence:** For each boundary between adjacent cells $C_i$ and $C_j$, collect the saddles $S_{ij}$ on that boundary [S1]. Compute boundary persistence as $P_{ij} = \min_{s \in S_{ij}} p(s)$ [S1]. This metric determines the lifetime of the boundary during subsequent simplification or merging steps [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def valley_cell_construction(vertices, triangles, maxima_ids):
    # vertices: list of dicts {'id': int, 'val': float, 'neighbors': [int]}
    # triangles: list of dicts {'id': int, 'verts': [int, int, int]}
    # maxima_ids: list of vertex ids identified as local maxima
    
    # Build fast lookup for triangles
    tri_lookup = {t['id']: t for t in triangles}
    
    # Step 1: Identify minima
    minima_ids = {v['id'] for v in vertices if all(v['val'] < vertices[n]['val'] for n in v['neighbors'])}
    saddle_ids = {v['id'] for v in vertices if v['id'] not in maxima_ids and v['id'] not in minima_ids}
    
    # Step 2: Region Growing from Maxima
    cells = {m: set() for m in maxima_ids}
    # Valley line tracing logic is not specified in the sources [G]
    # Growth stops at valley lines or triangles where all vertices are minima.
    
    for m in maxima_ids:
        stack = [m]
        visited_verts = {m}
        while stack:
            curr = stack.pop()
            for tri in triangles:
                if curr in tri['verts'] and tri['id'] not in cells[m]:
                    if all(v in minima_ids for v in tri['verts']):
                        continue
                    cells[m].add(tri['id'])
                    for v in tri['verts']:
                        if v not in visited_verts:
                            visited_verts.add(v)
                            stack.append(v)
                            
    # Step 3: Saddle Update & Persistence
    saddle_max_map = {s: set() for s in saddle_ids}
    for s in saddle_ids:
        for tri in triangles:
            if s in tri['verts']:
                for m in maxima_ids:
                    if tri['id'] in cells[m]:
                        saddle_max_map[s].add(m)
                            
    saddle_persistence = {}
    for s, ms in saddle_max_map.items():
        if ms:
            saddle_persistence[s] = min(tri_lookup[tri['id']]['verts'][0] for tri in triangles if s in tri['verts']) # Placeholder fix: use vertex lookup directly
            # Corrected persistence calculation:
            saddle_persistence[s] = min(vertices[m]['val'] - vertices[s]['val'] for m in ms)
        else:
            saddle_persistence[s] = 0.0
                
    # Step 4: Saddle Duplication
    unique_saddles = []
    for s, ms in saddle_max_map.items():
        k = len(ms)
        if k > 1:
            for i, m in enumerate(ms):
                unique_saddles.append({'id': f"{s}_dup_{i}", 'val': vertices[s]['val'], 'associated_max': m})
        else:
            unique_saddles.append({'id': s, 'val': vertices[s]['val'], 'associated_max': list(ms)[0]})
                
    # Step 5: Boundary Persistence
    boundaries = {}
    cell_ids = list(cells.keys())
    for i in range(len(cell_ids)):
        for j in range(i + 1, len(cell_ids)):
            c1, c2 = cell_ids[i], cell_ids[j]
            shared_saddles = set()
            for t1_id in cells[c1]:
                t1 = tri_lookup[t1_id]
                for t2_id in cells[c2]:
                    t2 = tri_lookup[t2_id]
                    shared_verts = set(t1['verts']) & set(t2['verts'])
                    if len(shared_verts) == 2:
                        for s in saddle_ids:
                            if s in shared_verts:
                                shared_saddles.add(s)
            if shared_saddles:
                boundaries[(c1, c2)] = min(saddle_persistence[s] for s in shared_saddles)
                    
    return cells, unique_saddles, boundaries
```

## Subtopics

### [Valley Surface Extraction via Point Seeding and Convergence](10401-valley-surface-extraction-via-point-seeding-and-convergence.md)
A mesh-free algorithm that extracts adaptive, non-manifold valley and ridge surfaces by decoupling surface extraction from triangulation. It grows a connected skeleton directly by seeding points on adaptive ellipsoids and converging them to the valley surface, whereas Valley Cell Construction decomposes the space into cells.

### [Largest Contour Segmentation](23802-largest-contour-segmentation.md)
Extracts maximal contours containing exactly one local maximum. It differs by constraining each contour to a single maximum and generating smaller surfaces if the isosurface splits, whereas Valley Cell Construction defines regions via the full connectivity of maxima through saddles.

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Strengths:** Provides a robust decomposition of complex scalar fields into semantic regions [S1]. The boundary persistence metric allows for effective noise removal and simplification [S1].
**Limitations:** Sensitive to discretization artifacts and noise, which can create a large number of small, noisy cells requiring simplification [S1]. Degenerate cases (multi-fold saddles) require explicit handling via duplication [S1].
**When to use:** When the goal is to cluster transfer functions or segment volume data based on the connectivity of local maxima and their associated gradient basins [S1].
**When not to use:** Not given in the sources.

## Background
The method was introduced by Y. Wang et al. in 2012 in the paper "Automating Transfer Function Design with Valley Cell-Based Clustering of 2D Density Plots" [S1]. It is inspired by the Morse complex construction scheme described in [EHZ03] (Edelsbrunner, Harer, Zomorodian) [S1]. The technique is used in volume exploration and transfer function design to reveal semantic features in volume data by clustering density plot values [S1].

## Sources
[S1] Automating Transfer Function Design with Valley Cell‐Based Clustering of 2D Density Plots, https://doi.org/10.1111/j.1467-8659.2012.03122.x, fetched 2026-11-01
