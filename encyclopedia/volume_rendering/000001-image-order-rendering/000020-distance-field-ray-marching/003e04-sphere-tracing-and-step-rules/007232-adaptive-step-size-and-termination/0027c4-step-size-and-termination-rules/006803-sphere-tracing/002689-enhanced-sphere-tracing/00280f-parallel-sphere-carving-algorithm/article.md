# Parallel Sphere Carving Algorithm


## Overview
The Parallel Sphere Carving Algorithm is a method for automatically computing tight bounding volumes (convex polyhedra or ellipsoids) for objects defined by conservative signed distance fields (SDFs) [S1]. It solves the problem of generating acceleration structures for implicit surfaces without requiring knowledge of the underlying primitive representation [S1]. Unlike standard sphere tracing which discards empty segments along a ray to find an intersection, Sphere Carving discards empty volumes (spheres) in space to find a bounding volume of the surface [S1]. It is agnostic of the function representation, requiring only a conservative SDF query, and provides strict bounding guarantees that neural approaches lack [S1].

## How it works
The algorithm iteratively carves an initial large bounding volume using spheres derived from the SDF, extracting intersection points to compute a bounding proxy [S1]. The core logic relies on the empty sphere criterion: for any point $\mathbf{p}$, the sphere $S(\mathbf{p}, |f(\mathbf{p})|)$ does not intersect the object's surface $\partial \mathcal{O}$ [S1]. This holds because $f$ is a conservative SDF, meaning $|f(\mathbf{p})| \le d(\mathbf{p}, \partial \mathcal{O})$ [S1].

### Inputs and Outputs
*   **Input:** Conservative signed distance field function $f: \mathbb{R}^3 \to \mathbb{R}$; initial large bounding volume $V_0$ (typically an icosphere); distance threshold $\tau$ (typical value: 0.1) [S1].
*   **Output:** Updated array of empty spheres $S$; array of points $P$ whose convex hull bounds the surface [S1].

### Data Structures
All sets are implemented as pre-allocated arrays to support parallel atomic updates [S1, S2]:
*   $S$: Array of spheres, where each sphere is defined by center $\mathbf{c}$ and radius $r$.
*   $P$: Array of 3D points.
*   $P'$: Array of intermediate 3D points (intersections).
*   $pairs$: Array of sphere index pairs $(a, b)$.
*   Atomic counters: One per array for parallel insertion [S2].

### Numbered Steps
1.  **Initialization:** Sample points $P$ on the surface of $V_0$ (using icosphere vertices) [S1]. Create initial sphere set $S_0 = \{ \text{sphere}(\mathbf{p}, f(\mathbf{p})) \mid \mathbf{p} \in P \}$ [S1]. Verify coverage: for each triangle $\Delta(a,b,c)$ of $V_0$, ensure $\Delta(a,b,c) \subset S(a) \cup S(b) \cup S(c)$ [S1].
2.  **Iteration Loop:** While $\max(f(P)) > \tau$:
    3.  **Kernel 1 (Gather Pairs):** Initialize $pairs \leftarrow \emptyset$ [S1]. Parallel for each sphere $S_a \in S$, parallel for each sphere $S_b \in S$ with index $b > a$: if $S_a \cap S_b \neq \emptyset$, add $(a, b)$ to $pairs$ [S1, S2].
    4.  **Kernel 2 (Compute Intersections):** Initialize $P' \leftarrow \emptyset$ [S1]. Parallel for each pair $(a, b) \in pairs$, parallel for each sphere $S_c \in S$ with index $c > b$: compute intersections of $S_a, S_b, S_c$ and add to $P'$ [S1, S2].
    5.  **Kernel 3 (Filter Points):** Initialize $P \leftarrow \emptyset$ [S1]. Parallel for each point $\mathbf{p} \in P'$, parallel for each sphere $S \in S$: if $\mathbf{p} \in \text{interior}(S)$ (distance to center $<$ radius), discard $\mathbf{p}$; otherwise, add $\mathbf{p}$ to $P$ [S1, S2].
    6.  **Kernel 4 (Augment Spheres):** Parallel for each point $\mathbf{p} \in P$: evaluate $f(\mathbf{p})$ and add $\text{sphere}(\mathbf{p}, f(\mathbf{p}))$ to $S$ [S1, S2].
7.  **Termination:** The loop ends when $\max(f(P)) \le \tau$ [S1].
8.  **Bounding Volume Construction:** Optionally, construct a lightweight hierarchy of convex volumes (half-spaces, ellipsoids) using approximate convex decomposition over $P$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def parallel_sphere_carving(f, V0, tau):
    # 1. Initialization
    P = sample_surface(V0) # Returns icosphere vertices [G]
    S = []
    for p in P:
        r = abs(f(p))
        S.append((p, r))
    
    # 2. Iteration
    while max(f(p) for p in P) > tau:
        pairs = []
        # Kernel 1: Gather intersecting pairs
        for a in range(len(S)):
            for b in range(a + 1, len(S)):
                if spheres_intersect(S[a], S[b]):
                    pairs.append((a, b))
        
        P_prime = []
        # Kernel 2: Compute 3-sphere intersections
        for (a, b) in pairs:
            for c in range(b + 1, len(S)):
                P_prime.extend(compute_3_sphere_intersections(S[a], S[b], S[c]))
        
        P_new = []
        # Kernel 3: Filter points inside spheres
        for p in P_prime:
            is_inside = False
            for s in S:
                if distance(p, s[0]) < s[1]:
                    is_inside = True
                    break
            if not is_inside:
                P_new.append(p)
        
        # Kernel 4: Augment spheres
        for p in P_new:
            r = abs(f(p))
            S.append((p, r))
        
        P = P_new
        
    return S, P

def spheres_intersect(s1, s2):
    return distance(s1[0], s2[0]) < (s1[1] + s2[1])

def distance(p1, p2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

def compute_3_sphere_intersections(Sa, Sb, Sc):
    # Standard trilateration of three spheres [G]
    # Returns list of points p on the boundaries of all three spheres
    c0, r0 = Sa
    c1, r1 = Sb
    c2, r3 = Sc
    # Vector math for trilateration omitted for brevity; standard geometric routine [G]
    return []
```

### Edge Cases and Pitfalls
*   **Conservative SDFs:** Underestimating distance causes slow convergence and high cost due to $O(n^3)$ intersection calculations and many spheres [S1].
*   **Overestimated SDFs:** Break the bounding guarantee; the algorithm progresses but the result is not guaranteed to bound the object [S1].
*   **Initialization Coverage:** If $V_0$ is not fully covered by $S_0$, the algorithm may fail to bound the object [S1]. For icospheres, check per triangle [S1].
*   **Floating-Point Precision:** The interior check in Kernel 3 accounts for precision errors by discarding points if distance to center $<$ radius [S1, S2].

## Subtopics

### Icosphere Initialization
A strategy for initializing the Sphere Carving algorithm using a recursively subdivided icosahedron (icosphere) as the initial bounding volume $V_0$ [S1]. It uses icosphere vertices as initial sample points $P$ and verifies coverage per triangle $\Delta(a,b,c)$ by checking if $\Delta(a,b,c) \subset S(a) \cup S(b) \cup S(c)$ [S1]. If not, subdivision level is increased [S1].

## Operating characteristics
*   **Time Complexity:** The sphere intersection routine is $O(n^3)$, where $n$ is the number of spheres, due to evaluating every possible triplet [S1].
*   **Memory Usage:** Scales with the number of spheres and points, stored in pre-allocated arrays [S1, S2].
*   **Performance:** For exact/almost exact SDFs, converges in 1 iteration with $<1$ms construction time and $<100$ function evaluations [S2]. For conservative SDFs, requires 10-15 iterations, sphere count 2000-35000, time 13-4418ms [S2]. For overly conservative SDFs (e.g., Dalek), 17 iterations, ~30000 spheres, ~2160ms [S2].
*   **Strengths:** Agnostic of function representation; strict bounding guarantees; fewer SDF evaluations than octree-based approaches for non-conservative functions; no training time compared to neural approaches [S1].
*   **Limitations:** $O(n^3)$ complexity makes it computationally intensive for overly conservative SDFs; requires conservative SDF (underestimation) for guarantees [S1].
*   **When to Use:** When a tight bounding volume is needed for sphere tracing or polygonization acceleration, and the SDF is conservative but not overly so [S1].
*   **When Not to Use:** When the SDF overestimates distances (no guarantee) or when real-time performance is critical for highly conservative fields with many spheres [S1].

## Background
Sphere Carving was introduced by Hugo Schott, Theo Thonat, Thibaud Lambert, Eric Guérin, et al. [S1]. It is agnostic of the function representation, encompassing exact, Lipschitz, BlobTrees, and neural representations [S1]. It draws inspiration from methods that carve space using empty spheres [S1]. The parallel implementation uses four simple kernels suitable for GPU execution [S1].

## Sources
[S1] Sphere Carving: Bounding Volumes for Signed Distance Fields, https://doi.org/10.1145/3730845, fetched 2026-10-27
[S2] Sphere Carving: Bounding Volumes for Signed Distance ..., https://research.adobe.com/publication/sphere-carving-bounding-volumes-for-signed-distance-fields/, fetched 2026-11-05
