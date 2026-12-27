# Local Surface Construction
## Overview
Local Surface Construction is the geometric assembly phase of Subgrid Marching Tetrahedra that converts local edge intersection data into a manifold triangle soup [S1, unofficial]. It solves the problem of constructing surfaces from ambiguous tetrahedral configurations by classifying intersection curves into open, scoop, and normal types, and assembling them locally [S1, unofficial].
## How it works
**Inputs:** Tetrahedron positions and indices (`TETS`), global edge intersection counts (`global_counts`) and t-values (`global_ts`) derived from the parent Subgrid Marching Tetrahedra step, and configuration options (`opts.scoop_mid_vertices`, `opts.scoop_bulge`, `use_comb_merge`, `rng_seed`, `use_random_ts`) [S1, unofficial].
**Outputs:** A `TriangleSoup` object containing the final set of triangles [S1, unofficial].
**Data Structures:** `EdgeKey` (unique identifier for a grid edge, typically a sorted pair of vertex indices), `CombFace` (a face object representing a polygonal segment of an intersection curve used to track connectivity during assembly), and `TriangleSoup` (a container holding the final list of triangles) [S1, unofficial].
**Steps:**
1. **Global Count Aggregation:** Compute `global_counts` for each edge, representing the number of intersection points on that edge across all tetrahedra [S1, unofficial].
2. **Global T-Value Assignment:** Generate `global_ts` for each edge. If `use_random_ts` is true, perturb t-values using `rng_seed` to break symmetries; otherwise, use deterministic spacing $t_k = \frac{k+1}{n+1}$ for $k=0 \dots n-1$ [S1, unofficial].
3. **Local Tetrahedron Processing:** Iterate through each tetrahedron $ti$ in the current local group (typically 4 tetrahedra sharing a vertex or cell):
    a. **Local Edge Mapping:** Map the 6 global edges of the tetrahedron to a local 6-edge frame using `ALL_TET_PAIRS`. Retrieve `local_counts` and `local_ts` for each local edge $ei$ [S1, unofficial].
    b. **Curve Classification:** Classify the intersection pattern on the tetrahedron into one of three curve types: open, scoop, or normal [S1, unofficial].
    c. **Local Assembly:** Construct local `CombFace` objects for each curve type. For scoop curves, apply `opts.scoop_mid_vertices` and `opts.scoop_bulge` to determine vertex positions and geometry [S1, unofficial].
    d. **Combining:** If `use_comb_merge` is true, merge adjacent faces to reduce triangle count and improve manifold properties [S1, unofficial].
4. **Validation:** Check the even-sum condition. If `non_even_tets > 0`, the mesh may be non-orientable or contain holes [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def local_surface_construction(tets, global_counts, global_ts, opts):
    class TriangleSoup:
        def __init__(self):
            self.triangles = []
            self.COMB_MERGE = False
        def add_faces(self, faces):
            for f in faces:
                self.triangles.extend(f.to_triangles())
    class CombFace:
        def __init__(self, verts):
            self.verts = verts
        def to_triangles(self):
            tris = []
            for i in range(1, len(self.verts)-1):
                tris.append((self.verts[0], self.verts[i], self.verts[i+1]))
            return tris
    ALL_TET_PAIRS = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
    def make_edge(v0, v1):
        return (min(v0, v1), max(v0, v1))
    def classify_curve(counts):
        total = sum(counts)
        if total == 0: return "none"
        if total == 2: return "open"
        if total == 4: return "scoop"
        return "normal"
    def generate_faces(counts, ts, curve_type, opts):
        faces = []
        verts = []
        for ei in range(6):
            if counts[ei] > 0:
                # Exact vertex interpolation from t-values is implementation-specific [G]
                t = ts[ei][0] if ts[ei] else 0.5
                verts.append(t)
        if not verts: return []
        if curve_type == "open":
            faces.append(CombFace(verts[:2]))
        else:
            faces.append(CombFace(verts))
        return faces
    def merge_faces(faces):
        # Exact merge logic not provided in sources [G]
        return faces
    combined_soup = TriangleSoup()
    combined_soup.COMB_MERGE = opts.use_comb_merge
    for tet in tets:
        local_counts = [0] * 6
        local_ts = [[] for _ in range(6)]
        for ei in range(6):
            li, lj = ALL_TET_PAIRS[ei]
            ge = make_edge(tet.idx[li], tet.idx[lj])
            local_counts[ei] = global_counts.get(ge, 0)
            local_ts[ei] = global_ts.get(ge, [])
        curve_type = classify_curve(local_counts)
        faces = generate_faces(local_counts, local_ts, curve_type, opts)
        if opts.use_comb_merge:
            faces = merge_faces(faces)
        combined_soup.add_faces(faces)
    return combined_soup
```
**Parameters:**
- `opts.scoop_mid_vertices`: Controls the placement of mid-vertices for scoop curves. Default: Not given in the sources.
- `opts.scoop_bulge`: Controls the bulging parameter for scoop curves. Default: Not given in the sources.
- `use_comb_merge`: Boolean flag to enable face merging. Default: Not given in the sources.
- `rng_seed`: Random seed for t-value perturbation. Default: Not given in the sources.
- `use_random_ts`: Boolean flag to enable random t-values. Default: Not given in the sources.
**Edge Cases and Pitfalls:**
- If the even-sum condition is not satisfied (tracked via `non_even_tets > 0`), the output mesh might not be orientable and may contain open holes. This typically indicates a non-watertight input or a grid edge-intersection issue [S1, unofficial].
## Subtopics

### [Primal Reconstruction Algorithm](10073-primal-reconstruction-algorithm.md)
A surface reconstruction method that recursively subdivides tetrahedra to construct piecewise linear surfaces, guaranteeing global embedding (no self-intersections) in $\mathbb{R}^3$. It distinguishes itself from standard marching tetrahedra by explicitly handling non-normal curves via smeared polygons, contraction, and recursive subdivision to resolve ambiguous configurations that would otherwise produce self-intersecting or invalid meshes.

### [Subgrid Mod 2 Algorithm](23444-subgrid-mod-2-algorithm.md)
An ablation of Subgrid Marching Tetrahedra that restricts output to at most one intersection per edge, mimicking the connectivity of classic Marching Tetrahedra while utilizing exact input intersection locations to improve the accuracy of primal vertex positions. It solves the problem of vertex placement in isosurface extraction by averaging multiple true intersection points along an edge, thereby reducing geometric error compared to classic methods, though it cannot resolve complex topologies like multiple discs per tetrahedron.

## Operating characteristics
Not given in the sources.
## Background
Local Surface Construction is part of the Subgrid Marching Tetrahedra framework, developed by H. Baktash et al. [S1, unofficial].
## Sources
[S1] hbaktash/subgrid-marching, https://github.com/hbaktash/subgrid-marching, fetched 2026-10-27 (unofficial)
