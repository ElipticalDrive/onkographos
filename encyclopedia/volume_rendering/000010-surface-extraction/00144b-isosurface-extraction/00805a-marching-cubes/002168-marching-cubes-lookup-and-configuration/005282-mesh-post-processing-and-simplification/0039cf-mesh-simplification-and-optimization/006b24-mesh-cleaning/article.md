# Mesh Cleaning

Also called: Mesh Post-processing, Topology Repair

## Overview
Mesh Cleaning processes the isosurface mesh $M$ to remove invalid geometry and artifacts [S1, unofficial]. It focuses on structural integrity, such as repairing non-manifold topology, removing duplicates, and eliminating unreferenced data, rather than visual fidelity [S1, unofficial]. It is typically applied after Marching Cubes extraction [G].

## How it works
**Inputs:** A triangle mesh $M$ with vertices $V$, faces $F$, and optional boolean flags for repair and remeshing [S1, unofficial].
**Outputs:** A cleaned mesh $M'$ with valid topology [S1, unofficial].

**Data Structures:**
- $V$: List of vertex positions $\mathbf{p}_i \in \mathbb{R}^3$ [S1, unofficial].
- $F$: List of face indices $(i, j, k)$ referencing $V$ [S1, unofficial].
- $B_{diag}$: Diagonal length of the mesh bounding box, computed as $\sqrt{\sum_{d=0}^{2} (\max_d - \min_d)^2}$ where $\max_d$ and $\min_d$ are the maximum and minimum coordinates along dimension $d$ [S1, unofficial].

**Parameters:**
- $v\_pct$: Vertex merge threshold as a fraction of $B_{diag}$ [S1, unofficial]. Default: Not given in the sources. [S1, unofficial]
- $min\_d$: Minimum connected component diameter [S1, unofficial]. If $>0$, components smaller than this are removed [S1, unofficial]. Default: Not given in the sources. [S1, unofficial]
- $min\_f$: Minimum connected component face count [S1, unofficial]. If $>0$, components with fewer faces are removed [S1, unofficial]. Default: Not given in the sources. [S1, unofficial]
- $repair$: Boolean flag [S1, unofficial]. If True, repair non-manifold edges and non-manifold vertices [S1, unofficial]. Default: Not given in the sources. [S1, unofficial]
- $remesh$: Boolean flag [S1, unofficial]. If True, apply isotropic explicit remeshing [S1, unofficial]. Default: Not given in the sources. [S1, unofficial]
- $remesh\_size$: Target edge length for remeshing (AbsoluteValue) [S1, unofficial]. Default: Not given in the sources. [S1, unofficial]
- $iterations$: Number of remeshing iterations [S1, unofficial]. Default: 3 [S1, unofficial].

**Steps:**
1. Remove unreferenced vertices (verts not refed by any faces) [S1, unofficial].
2. If $v\_pct > 0$, merge close vertices with threshold set to $v\_pct$ percentage of bounding box diagonal [S1, unofficial].
3. Remove duplicate faces (faces defined by the same verts) [S1, unofficial].
4. Remove null faces (faces with area == 0) [S1, unofficial].
5. If $min\_d > 0$, remove connected components by diameter (mincomponentdiag) [S1, unofficial].
6. If $min\_f > 0$, remove connected components by face number (mincomponentsize) [S1, unofficial].
7. If $repair$ is True, repair non-manifold edges and non-manifold vertices [S1, unofficial].
8. If $remesh$ is True, apply isotropic explicit remeshing with $iterations=3$ and $targetlen=remesh\_size$ (AbsoluteValue) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mesh_cleaning(V, F, v_pct=0.0, min_d=0.0, min_f=0, repair=True, remesh=False, remesh_size=0.0, iterations=3):
    # 1. Remove unreferenced vertices
    ref_verts = set()
    for f in F:
        ref_verts.update(f)
    sorted_ref = sorted(ref_verts)
    vert_map = {v: i for i, v in enumerate(sorted_ref)}
    V = [V[v] for v in sorted_ref]
    F = [[vert_map[i] for i in f] for f in F]

    # 2. Merge close vertices
    if v_pct > 0:
        bbox_min = [min(p[d] for p in V) for d in range(3)]
        bbox_max = [max(p[d] for p in V) for d in range(3)]
        diag = sum((a - b) ** 2 for a, b in zip(bbox_max, bbox_min)) ** 0.5
        threshold = v_pct * diag
        new_V, new_vert_map = [], {}
        for i, p in enumerate(V):
            merged = False
            for j, q in enumerate(new_V):
                if sum((a - b) ** 2 for a, b in zip(p, q)) ** 0.5 < threshold:
                    new_vert_map[i] = j
                    merged = True
                    break
            if not merged:
                new_vert_map[i] = len(new_V)
                new_V.append(p)
        V = new_V
        F = [[new_vert_map[i] for i in f] for f in F]

    # 3. Remove duplicate faces
    seen, unique_F = set(), []
    for f in F:
        key = tuple(sorted(f))
        if key not in seen:
            seen.add(key)
            unique_F.append(f)
    F = unique_F

    # 4. Remove null faces
    valid_F = []
    for f in F:
        p0, p1, p2 = V[f[0]], V[f[1]], V[f[2]]
        v1 = [p1[d] - p0[d] for d in range(3)]
        v2 = [p2[d] - p0[d] for d in range(3)]
        cross = [v1[1]*v2[2]-v1[2]*v2[1], v1[2]*v2[0]-v1[0]*v2[2], v1[0]*v2[1]-v1[1]*v2[0]]
        area = (sum(c**2 for c in cross)**0.5) / 2.0
        if area > 1e-9:
            valid_F.append(f)
    F = valid_F

    # 5 & 6. Remove small components
    if min_d > 0 or min_f > 0:
        adj = {i: set() for i in range(len(V))}
        for f in F:
            adj[f[0]].update([f[1], f[2]])
            adj[f[1]].update([f[0], f[2]])
            adj[f[2]].update([f[0], f[1]])
        visited, components = set(), []
        for i in range(len(V)):
            if i not in visited:
                comp, stack = [], [i]
                while stack:
                    u = stack.pop()
                    if u in visited: continue
                    visited.add(u)
                    comp.append(u)
                    stack.extend(adj[u] - visited)
                components.append(comp)
        valid_faces = set()
        for comp in components:
            comp_faces = [i for i, f in enumerate(F) if set(f).issubset(comp)]
            if min_f > 0 and len(comp_faces) < min_f: continue
            if min_d > 0:
                comp_verts = [V[v] for v in comp]
                comp_min = [min(v[d] for v in comp_verts) for d in range(3)]
                comp_max = [max(v[d] for v in comp_verts) for d in range(3)]
                comp_diag = sum((a-b)**2 for a,b in zip(comp_max, comp_min))**0.5
                if comp_diag < min_d: continue
            valid_faces.update(comp_faces)
        F = [F[i] for i in valid_faces]

    # 7. Repair non-manifold geometry
    if repair:
        # Repair non-manifold edges and vertices [G]
        pass

    # 8. Remesh
    if remesh:
        # Apply isotropic explicit remeshing with iterations=3 and targetlen=remesh_size [S1, unofficial]
        pass

    return V, F
```

## Subtopics

### Masked Mesh Decimation and Refinement
Decimates faces marked with mask value 1 and remeshes faces marked with mask value 2, while repairing non-manifold geometry [S2, unofficial]. It allows selective processing based on a face scalar array [S2, unofficial].
- **Steps:**
  1. Create Mesh with face scalar array for mask [S2, unofficial].
  2. Add mesh to MeshSet [S2, unofficial].
  3. Clear selections and repair non-manifold edges and vertices [S2, unofficial].
  4. Select faces where face quality (fq) equals 1 [S2, unofficial].
  5. If `decimate_ratio` > 0, decimate selected faces to target count [S2, unofficial].
  6. If `refine_remesh_size` > 0, remesh selected faces with absolute target length [S2, unofficial].
  7. Clear selections and repair non-manifold edges and vertices again [S2, unofficial].
  8. If `refine_size` > 0, apply refinement (code truncated in source) [S2, unofficial].
- **Parameters:**
  - `decimate_ratio`: Ratio of faces to remove from marked faces, default 0.1 [S2, unofficial].
  - `refine_size`: Target edge length for refinement, default 0.01 [S2, unofficial].
  - `refine_remesh_size`: Target edge length for remeshing, default 0.02 [S2, unofficial].

## Operating characteristics
Time and memory complexity: Not given in the sources. [S1, unofficial]
Measured performance, scaling, strengths, limitations, and usage guidelines: Not given in the sources. [S1, unofficial]

## Background
Origin, history, development, and usage: Not given in the sources. [S1, unofficial]

## Sources
[S1] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S2] zachzhang07/vosh, https://github.com/zachzhang07/vosh, fetched 2026-11-08 (unofficial)
