# Digital Surface Extraction via Khalimsky Space

Also called: Digital Surface Extraction via Khalimsky Space and Surfel Adjacency

## Overview
Digital Surface Extraction via Khalimsky Space constructs a boundary surface separating interior voxels (object) from exterior voxels (background) in a volumetric image by defining the interface as a set of surfels (surface elements) [S1, unofficial][S2]. Unlike [Marching Cubes](1234-marching-cubes.md), which scans the image volume, this method tracks connected surfels starting from an initialized element, making it significantly faster for extracting surface components [S1, unofficial]. It differs from [Isosurface Extraction with Topological Optimization](2132-isosurface-extraction-with-topological-optimization.md) by prioritizing topological consistency in digital space over geometric error optimization, though the resulting raw digital surface is generally not a 2-manifold in $\mathbb{R}^3$ [S1, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric image $I$ with domain $D$, a minimum threshold $minThreshold$, a maximum threshold $maxThreshold$, and a boolean flag $intAdjacency$ determining connectivity rules [S2][S3, unofficial].
*   **Output:** A digital surface (set of surfels) or a converted polygonal/triangulated mesh [S2][S3, unofficial].

**Data Structures:**
*   **Khalimsky Space ($ks$):** A topological space constructed from the image domain bounds [S2][S3, unofficial]. It provides the combinatorial structure for defining adjacency.
*   **DigitalSet:** A set of voxels belonging to the shape. A voxel $v$ belongs to the set if its intensity $I(v)$ satisfies $minThreshold < I(v) \le maxThreshold$ [S2].
*   **Surfel:** Defined as the intersection of two 6-adjacent voxels [S1, unofficial]. It has a natural embedding in continuous space as a quadrilateral at the intersection of the two voxel blocks forming it [S1, unofficial].
*   **SetOfSurfels:** A container holding the extracted surfels, initialized with the Khalimsky space and an adjacency relation [S2][S3, unofficial].
*   **DigitalSurface:** An object representing the connected component of surfels [S2][S3, unofficial].

**Adjacency Definition:**
Two surfels $s_1 = (u, u')$ and $s_2 = (v, v')$ are $\kappa\lambda$-adjacent if one of the following conditions is met [S1, unofficial]:
1.  $u = v$, and either $\lambda(u', v')$ holds or the voxel $w$ such that $\neg 6(u', w)$ and $\neg 6(w, v')$ is a 0-voxel [S1, unofficial].
2.  $u' = v'$, and either $\kappa(u, v)$ holds or the voxel $w$ such that $\neg 6(u, w)$ and $\neg 6(w, v)$ is a 1-voxel [S1, unofficial].
3.  $\neg 6(u, v)$ and $\neg 6(u', v')$ [S1, unofficial].
4.  $u$ is strictly $\kappa$-adjacent to $v$, $u'$ is strictly $\lambda$-adjacent to $v'$, and the 8-cube containing them forms a 26-strict configuration [S1, unofficial].

**Algorithm Steps:**
1.  **Read Image:** Import the volume file into an image structure [S2][S3, unofficial].
2.  **Threshold:** Create a `DigitalSet` by appending voxels where intensity falls within the threshold range [S2][S3, unofficial].
3.  **Initialize Khalimsky Space:** Construct $ks$ from the image domain's lower and upper bounds [S2][S3, unofficial].
4.  **Initialize Adjacency:** Create a `SurfelAdjacency` object. If $intAdjacency$ is true, use interior adjacency (connects based on interior voxels); otherwise, use exterior adjacency [S2][S3, unofficial].
5.  **Extract Boundary:** Call `sMakeBoundary` on the `SetOfSurfels` using the Khalimsky space, the digital set, and domain bounds. This scans the space to identify surfels [S2][S3, unofficial].
6.  **Convert (Optional):**
    *   To **Polygonal Mesh:** Use `digitalSurface2DualPolygonalSurface` with a cell embedder offset by $minThreshold + 0.5$ to avoid passing through voxel centers [S3, unofficial].
    *   To **Triangulated Mesh:** Use `digitalSurface2DualTriangulatedSurface` with the same embedder logic [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_digital_surface(volume, domain, min_threshold, max_threshold, use_interior_adjacency):
    # 1. Read image and threshold to create a digital set of interior voxels
    digital_set = set()
    for v in domain:
        if min_threshold < volume[v] <= max_threshold:
            digital_set.add(v)

    # 2. Initialize Khalimsky space from domain bounds
    ks = KhalimskySpace(domain.lower_bound, domain.upper_bound)

    # 3. Define surfel adjacency rules
    surf_adj = SurfelAdjacency(ks.dimension, use_interior_adjacency)

    # 4. Extract boundary surfels by scanning the space
    set_of_surfels = SetOfSurfels(ks, surf_adj)
    for v in digital_set:
        for neighbor in get_6_adjacent_neighbors(v, domain):
            if neighbor not in digital_set:
                surf = Surfel(v, neighbor)
                set_of_surfels.add(surf)

    digital_surface = DigitalSurface(set_of_surfels)
    return digital_surface

def get_6_adjacent_neighbors(v, domain):
    neighbors = []
    for axis in range(len(v)):
        for direction in [-1, 1]:
            n = list(v)
            n[axis] += direction
            n = tuple(n)
            if n in domain:
                neighbors.append(n)
    return neighbors

def convert_to_polygonal_mesh(digital_surface, volume, min_threshold):
    # Initialize embedder with offset to avoid voxel center ambiguity
    trivial_embedder = CanonicEmbedder()
    cell_embedder = ImageLinearCellEmbedder(
        ks=digital_surface.ks,
        volume=volume,
        embedder=trivial_embedder,
        iso_level=min_threshold + 0.5
    )

    polygon_mesh = PolygonalSurface()
    vertex_map = {}

    # Convert digital surface to dual polygonal surface
    for surf in digital_surface:
        vertices = cell_embedder.embed(surf)
        polygon_mesh.add_face(vertices)
        vertex_map[surf] = len(vertices)

    return polygon_mesh

# Helper definitions for self-containment
class KhalimskySpace:
    def __init__(self, lower, upper):
        self.lower_bound = lower
        self.upper_bound = upper
        self.dimension = len(lower)

class SurfelAdjacency:
    def __init__(self, dim, use_interior):
        self.dimension = dim
        self.use_interior = use_interior

class Surfel:
    def __init__(self, u, v):
        self.u = u
        self.v = v

class SetOfSurfels:
    def __init__(self, ks, adj):
        self.ks = ks
        self.adj = adj
        self.surfels = set()
    def add(self, surf):
        self.surfels.add(surf)
    def __iter__(self):
        return iter(self.surfels)

class DigitalSurface:
    def __init__(self, set_of_surfels):
        self.ks = set_of_surfels.ks
        self.surfels = set_of_surfels.surfels
    def __iter__(self):
        return iter(self.surfels)

class CanonicEmbedder:
    def embed(self, point):
        return [float(c) for c in point]

class ImageLinearCellEmbedder:
    def __init__(self, ks, volume, embedder, iso_level):
        self.ks = ks
        self.volume = volume
        self.embedder = embedder
        self.iso_level = iso_level
    def embed(self, surf):
        p1 = self.embedder.embed(surf.u)
        p2 = self.embedder.embed(surf.v)
        return [p1, p2]

class PolygonalSurface:
    def __init__(self):
        self.faces = []
    def add_face(self, vertices):
        self.faces.append(vertices)
```

**Parameters:**
*   `minThreshold`: Minimum voxel intensity for inclusion. Type: `unsigned int`. Typical: Command line argument [S3, unofficial].
*   `maxThreshold`: Maximum voxel intensity for inclusion. Type: `unsigned int`. Typical: 255 if not specified [S2][S3, unofficial].
*   `intAdjacency`: Boolean flag. `0` indicates interior adjacency (default); `1` indicates exterior adjacency [S2][S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-Manifold Geometry:** The extracted digital surface is generally not a 2-manifold in $\mathbb{R}^3$, making direct calculation of normals or curvatures difficult for post-processing [S1, unofficial].
*   **Voxel Center Ambiguity:** For binary volumes, if the isosurface level equals an integer voxel value, the surface may pass exactly through voxel centers. This is handled by adding 0.5 to the threshold during embedder initialization [S2][S3, unofficial].
*   **Gradient-Based Variants:** Algorithms using gradient information (e.g., Liu) do not necessarily provide a closed surface [S1, unofficial].

## Subtopics

### [Genus Computation from Digital Surface](11761-genus-computation-from-digital-surface.md)
Computes the genus $g$ of a digital surface $\partial O_\alpha$ derived from Majority Interpolation reconstruction. It calculates the topological invariant directly from local neighbor counts of surface points, avoiding global connectivity analysis. It differs from general mesh-based genus algorithms by relying on the combinatorial properties of the Khalimsky space and the manifold guarantee of the MI reconstruction. See [Genus Computation from Digital Surface](11761-genus-computation-from-digital-surface.md).

### Dual Triangulated Surface Generation
Converts a digital surface (set of surfels) into a dual triangulated mesh using an embedder to map digital cells to real coordinates [S2]. It uses `CanonicEmbedder` for integer-to-real mapping and `ImageLinearCellEmbedder` with an iso-surface level offset of $minThreshold + 0.5$ to prevent geometric ambiguity [S2]. Pitfall: If the iso-surface level equals an integer voxel value without offset, the surface may pass through voxel centers, causing degeneracy [S2].

## Operating characteristics
*   **Time Complexity:** Faster than iso-surface extraction methods like Marching Cubes because it tracks connected surfels rather than scanning the entire image volume [S1, unofficial].
*   **Memory Complexity:** Depends on the number of surfels in the boundary [S3, unofficial].
*   **Measured Performance:** On a lobster.vol dataset (160,660 surfels), extraction took 2757.2 ms, and mesh conversion took 2380.92 ms [S3, unofficial]. The resulting polygonal surface had 160,660 vertices, 321,320 edges, 160,524 faces, and an Euler characteristic of -136 [S3, unofficial].
*   **Strengths:** Extremely rapid extraction of surface components; satisfies digital Jordan theorems regarding connectivity, separating object and background components in digital space ($\mathbb{Z}^3$) [S1, unofficial].
*   **Limitations:** Surfaces are not 2-manifolds in $\mathbb{R}^3$, complicating geometric post-processing [S1, unofficial].

## Background
Originated in digital topology for reconstructing interfaces from binary images [S1, unofficial]. Artzy et al. proposed an algorithm tracking surfels in three propagation directions [S1, unofficial]. Herman and Webster validated the closed nature of the surface and its adherence to the digital Jordan theorem [S1, unofficial]. Gordon and Udupa improved it by showing that tracking in two directions suffices [S1, unofficial]. The method is implemented in libraries such as DGtal [S2][S3, unofficial].

## Sources
[S1] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
[S2] shapes/viewMarchingCubes.cpp, https://www.dgtal.org/doc/1.4/shapes_2viewMarchingCubes_8cpp-example.html, fetched 2026-10-28
[S3] shapes/viewPolygonalMarchingCubes.cpp, https://www.dgtal.org/doc/1.4/shapes_2viewPolygonalMarchingCubes_8cpp-example.html, fetched 2026-10-28 (unofficial)
