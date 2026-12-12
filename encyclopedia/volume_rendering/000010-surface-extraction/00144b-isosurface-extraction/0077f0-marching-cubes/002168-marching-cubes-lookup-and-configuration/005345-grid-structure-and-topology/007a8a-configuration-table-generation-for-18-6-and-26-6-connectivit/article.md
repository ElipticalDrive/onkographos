# Configuration Table Generation for 18/6 and 26/6 Connectivity

Also called: Local Configuration Calculation, Marching Cubes Table Construction

## Overview
This method pre-computes the combinatorial structure (arcs and loops) for all 256 possible voxel configurations within an 8-cube to ensure topological correctness (no holes) in iso-surface extraction [S1, unofficial]. It specifically generates lookup tables for the connectivity pairs $(18, 6)$ and $(26, 6)$, allowing standard Marching Cubes algorithms to operate without modification [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A binary voxel configuration $C$ (256 possible states for an 8-cube) and a connectivity pair $(\tau, \mu)$, specifically $(18, 6)$ or $(26, 6)$ [S1, unofficial].
*   **Output:** A combinatorial object $M$ containing the vertices, arcs, and loops that define the local iso-surface subdivision for configuration $C$ [S1, unofficial].

**Data Structures:**
*   **Configuration $C$:** A set of 8 voxels, each binary (0 or 1) [S1, unofficial].
*   **Combinatorial Object $E$:** Stores arcs computed from 4-faces [S1, unofficial].
*   **Combinatorial Object $M$:** Stores the final loops and vertices [S1, unofficial].
*   **Volume $H$:** The closed convex hull of the vertices of $M$ and the 1-voxels of $C$ [S1, unofficial].

**Algorithm Steps:**
1.  Iterate through all 256 possible binary voxel configurations $C$ for an 8-cube [S1, unofficial].
2.  For each configuration $C$, initialize an empty combinatorial object $E$ and an empty combinatorial object $M$ [S1, unofficial].
3.  For every 4-face $F$ of the configuration $C$, compute the arcs $E$ using the connectivity pair $(\tau, 6)$ [S1, unofficial].
4.  Construct the loops in $M$ from $E$ [S1, unofficial].
5.  Construct the closed convex hull $H$ of the vertices of $M$ and the 1-voxels of $C$ [S1, unofficial].
6.  While $M$ contains a loop of length greater than 3, remove that loop $L$ (an ordered list of vertices $a_1 \dots a_k$) from $M$ [S1, unofficial].
7.  Determine if the segment $a_i a_j$ is locally convex or concave to decide if it is part of the subdivision by checking if the segment lies on the boundary of the convex hull $H$ [S1, unofficial].
8.  Subdivide the loop $L$ by inserting the chord $a_i a_j$ into $M$, creating two new loops: $(a_1 \dots a_i a_j \dots a_k)$ and $(a_i \dots a_j)$ [S1, unofficial].
9.  If $C$ is a 26-strict configuration and $\tau = 26$, construct 0-arcs and loops in $M$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_configuration_table(connectivity_pair):
    """
    Generates the lookup table for a specific connectivity pair.
    connectivity_pair: tuple (tau, mu), e.g., (18, 6) or (26, 6).
    Returns: A dictionary mapping configuration index (0-255) to combinatorial object M.
    """
    table = {}
    for config_index in range(256):
        C = decode_configuration(config_index)
        E = CombinatorialObject()
        M = CombinatorialObject()
        
        # Compute arcs for every 4-face using (tau, 6) connectivity
        for F in C.get_4_faces():
            E = E.union(F.calcule_arcs(connectivity_pair[0], 6))
            
        # Compute loops from arcs
        M = E.union(E.calcule_boucles())
        
        # Construct closed convex hull H of M's vertices and C's 1-voxels
        H = compute_closed_convex_hull(M.get_vertices() + C.get_1_voxel_vertices())
        
        # Subdivide loops longer than 3
        while M.has_loop_length_greater_than(3):
            L = M.remove_loop_length_greater_than(3)
            k = len(L)
            exit_flag = False
            i = 0
            j = 2
            while not exit_flag:
                if segment_on_boundary(L[i], L[j % k], H):
                    exit_flag = True
                else:
                    j += 1
                    if j == k:
                        i += 1
                        j = i + 2
            # Insert subdivided loops
            M.insert_loop(L[:i+1] + L[j:])
            M.insert_loop(L[i:j+1])
            
        # Handle 26-strict configurations
        if C.is_26_strict() and connectivity_pair[0] == 26:
            M.construct_0_arcs_and_loops()
            
        table[config_index] = M
    return table

def decode_configuration(index):
    """Converts 0-255 index to a list of 8 binary voxel values."""
    return [(index >> bit) & 1 for bit in range(8)]

class CombinatorialObject:
    def __init__(self):
        self.vertices = []
        self.arcs = []
        self.loops = []
    def union(self, other):
        self.vertices.extend(other.vertices)
        self.arcs.extend(other.arcs)
        self.loops.extend(other.loops)
        return self
    def get_vertices(self):
        return self.vertices
    def has_loop_length_greater_than(self, n):
        return any(len(loop) > n for loop in self.loops)
    def remove_loop_length_greater_than(self, n):
        for loop in self.loops:
            if len(loop) > n:
                self.loops.remove(loop)
                return loop
        return None
    def insert_loop(self, loop):
        self.loops.append(loop)
    def construct_0_arcs_and_loops(self):
        # [G] Standard topological refinement for 26-strict cases
        pass

def segment_on_boundary(vertex_a, vertex_b, convex_hull):
    """Checks if the segment between vertex_a and vertex_b lies on the boundary of the convex hull."""
    midpoint = ((vertex_a[0] + vertex_b[0]) / 2.0, (vertex_a[1] + vertex_b[1]) / 2.0, (vertex_a[2] + vertex_b[2]) / 2.0)
    return convex_hull.is_on_boundary(midpoint)

def compute_closed_convex_hull(vertices):
    """[G] Standard computational geometry operation to compute the closed convex hull of a point set."""
    pass
```

**Parameters:**
*   **Connectivity Pair $(\tau, \mu)$:** The method calculates tables for $(18, 6)$ and $(26, 6)$; the other two valid pairs $(6, 18)$ and $(6, 26)$ are derived using property (ii) of iso-surfaces [S1, unofficial].
*   **Iso-application $g$:** The subdivision relies on an iso-application $g$ that sends surfels to the middle of the corresponding segment; this midpoint iso-application is sufficient for all valid iso-applications in practice [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Convex Hull Construction:** The convex hull must be constructed on the vertices of the loops and the 1-voxels of $C$ [S1, unofficial].
*   **26-Strict Configurations:** Special handling is required for 26-strict configurations when $\tau = 26$ to construct 0-arcs and loops [S1, unofficial].
*   **Loop Subdivision:** The subdivision logic relies on determining if a segment is locally convex or concave; using the midpoint iso-application is sufficient, but the convex hull construction must be accurate [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Pre-computation processes a fixed set of 256 configurations, making it $O(1)$ relative to dataset size [S1, unofficial]. Lookup during extraction is $O(1)$ per voxel [G].
*   **Memory Complexity:** Requires storing 256 combinatorial objects, with size depending on the maximum number of arcs and loops per configuration [S1, unofficial].
*   **Strengths:** Ensures topological correctness (no holes) without modifying the core Marching Cubes algorithm, allowing standard optimizations to remain compatible [S1, unofficial].
*   **Limitations:** Pre-computation involves non-trivial convex hull calculations and loop subdivisions; the method is specific to the chosen connectivity pairs [S1, unofficial].
*   **When to Use:** When topological correctness is critical and the standard Marching Cubes algorithm is to be used without modification [S1, unofficial].
*   **When Not to Use:** When memory is extremely constrained and the overhead of storing 256 tables is prohibitive, or when non-manifold geometries are expected [G].

## Background
The method originates from the work on discrete iso-surface reconstruction, specifically from the thesis "Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable" [S1, unofficial]. It addresses the topological inconsistencies of the original Marching Cubes algorithm by pre-computing correct local configurations for specific connectivity pairs [S1, unofficial].

## Sources
[S1] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
