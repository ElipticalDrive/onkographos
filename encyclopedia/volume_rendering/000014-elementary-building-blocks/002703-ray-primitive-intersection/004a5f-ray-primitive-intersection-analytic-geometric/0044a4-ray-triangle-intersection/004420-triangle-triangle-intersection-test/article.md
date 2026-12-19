# Triangle-Triangle Intersection Test

Also called: SAT Triangle Intersection, SAT Triangle-Triangle Intersection, Separating Axis Theorem (SAT) for triangles, Triangle Intersection via Separating Axes and Constructive Decisions, testIntersection

## Overview
The Triangle-Triangle Intersection Test determines whether two triangles in 3D space intersect (share any common points, including boundaries) [S5]. It solves the problem of pairwise collision detection for triangle meshes by using the Separating Axis Theorem (SAT) to efficiently prove disjointness [S4]. Unlike [Ray-Triangle Intersection](11312-ray-triangle-intersection.md), which tests a ray against a single primitive, this method tests two planar primitives against each other [S2, unofficial]. It is distinct from [Point-Triangle Distance](2776-point-triangle-distance.md) and [Triangle-Point Intersection Test](23660-triangle-point-intersection-test.md) as it handles two extended 2D shapes [S4].

## How it works
The method relies on the Separating Axis Theorem: two convex objects are disjoint if and only if there exists an axis onto which their projections do not overlap [S2, unofficial]. For two triangles, the potential separating axes are the face normals of both triangles and the cross products of every edge from one triangle with every edge from the other [S1, S3, unofficial]. If the triangles are co-planar, additional axes derived from the edge normals are tested [S1, S3, unofficial]. If no separating axis is found, the triangles intersect [S2, unofficial].

### Inputs and Outputs
- **Input**: Two triangles, $T_1$ and $T_2$. Each triangle is defined by three vertices in 3D space [G].
- **Output**: A boolean value: `true` if the triangles intersect (including touching at edges or vertices), `false` otherwise [S2, unofficial].

### Data Structures
The triangles are represented by their vertex coordinates. A standard layout is:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
Triangle = {
    vt: [[float, float, float], [float, float, float], [float, float, float]]  # 3 vertices, each a 3D float array
}
``` [S3, unofficial].

### Numbered Steps

1.  **Compute Edge Vectors**:
    For triangle $T_1$ with vertices $P_1, P_2, P_3$, compute the three edge vectors:
    $$e_1 = P_2 - P_1$$
    $$e_2 = P_3 - P_2$$
    $$e_3 = P_1 - P_3$$
    For triangle $T_2$ with vertices $Q_1, Q_2, Q_3$, compute:
    $$f_1 = Q_2 - Q_1$$
    $$f_2 = Q_3 - Q_2$$
    $$f_3 = Q_1 - Q_3$$ [S1, S3, unofficial].

2.  **Compute Face Normals**:
    Calculate the unnormalized face normals for both triangles:
    $$n_1 = e_1 \times e_2$$
    $$n_2 = f_1 \times f_2$$ [S1, S3, unofficial].

3.  **Check for Co-planarity**:
    Compute the cross product of the two face normals:
    $$n = n_1 \times n_2$$ [S1, S3, unofficial].
    Check if $n$ is the zero vector.
    -   **If $n$ is zero (Co-planar case)**: Proceed to Step 4a. [S1, S3, unofficial]
    -   **If $n$ is non-zero (Non-co-planar case)**: Proceed to Step 4b. [S1, S3, unofficial]

4.  **Test Separating Axes**:
    
    **4a. Co-planar Case**:
    First, verify the triangles lie in the same plane. [S3, unofficial] Project a vertex from $T_1$ (e.g., $P_1$) and a vertex from $T_2$ (e.g., $Q_1$) onto $n_1$. [S3, unofficial] If $|n_1 \cdot P_1 - n_1 \cdot Q_1| > \epsilon$, the planes are distinct and the triangles do not intersect [S3, unofficial].
    
    If they are in the same plane, test the following 6 axes:
    -   $n_1 \times e_i$ for $i \in \{1, 2, 3\}$ [S1, S3, unofficial]
    -   $n_2 \times f_j$ for $j \in \{1, 2, 3\}$ [S1, S3, unofficial].
    
    For each axis $A$, project both triangles onto $A$ and check for interval overlap. [S2, unofficial] If any axis separates them, return `false`. [S3, unofficial]
    
    **4b. Non-co-planar Case**:
    Test the following 11 axes:
    -   $n_1$ [S1, S3, unofficial]
    -   $n_2$ [S1, S3, unofficial]
    -   $e_i \times f_j$ for all $i \in \{1, 2, 3\}$ and $j \in \{1, 2, 3\}$ (9 axes total) [S1, S3, unofficial].
    
    For each axis $A$, project both triangles onto $A$ and check for interval overlap. [S2, unofficial] If any axis separates them, return `false`. [S3, unofficial]

5.  **Projection and Interval Check**:
    For a given axis $A$, the projection of a triangle onto $A$ is the interval $[min, max]$. [S2, unofficial]
    -   Compute dot products of all three vertices of $T_1$ with $A$: $d_{1,k} = A \cdot P_k$ for $k=1,2,3$. [S2, unofficial]
    -   $min_1 = \min(d_{1,1}, d_{1,2}, d_{1,3})$ [S2, unofficial]
    -   $max_1 = \max(d_{1,1}, d_{1,2}, d_{1,3})$ [S2, unofficial]
    -   Compute dot products of all three vertices of $T_2$ with $A$: $d_{2,k} = A \cdot Q_k$ for $k=1,2,3$. [S2, unofficial]
    -   $min_2 = \min(d_{2,1}, d_{2,2}, d_{2,3})$ [S2, unofficial]
    -   $max_2 = \max(d_{2,1}, d_{2,2}, d_{2,3})$ [S2, unofficial]
    
    The intervals overlap if and only if:
    $$min_1 \le max_2 \quad \text{and} \quad min_2 \le max_1$$ [S2, unofficial]
    
    To handle floating-point inaccuracies, a small epsilon $\epsilon$ is often added to the separation condition. [S2, S3, unofficial] The triangles are separated if:
    $$min_1 > max_2 + \epsilon \quad \text{or} \quad min_2 > max_1 + \epsilon$$ [S2, S3, unofficial]
    If separated, return `false`.

6.  **Result**:
    If all tested axes show overlapping intervals, the triangles intersect. [S2, unofficial] Return `true` [S2, unofficial].

### Pseudocode
```python
def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def cross(v1, v2):
    return [
        v1[1]*v2[2] - v1[2]*v2[1],
        v1[2]*v2[0] - v1[0]*v2[2],
        v1[0]*v2[1] - v1[1]*v2[0]
    ]

def project_interval(axis, p1, p2, p3):
    d1 = dot(axis, p1)
    d2 = dot(axis, p2)
    d3 = dot(axis, p3)
    min_val = min(d1, d2, d3)
    max_val = max(d1, d2, d3)
    return min_val, max_val

def triangles_intersect(p1, p2, p3, q1, q2, q3, epsilon=1e-5):
    # 1. Edge vectors for T1
    e1 = [p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]]
    e2 = [p3[0]-p2[0], p3[1]-p2[1], p3[2]-p2[2]]
    e3 = [p1[0]-p3[0], p1[1]-p3[1], p1[2]-p3[2]]
    
    # 2. Edge vectors for T2
    f1 = [q2[0]-q1[0], q2[1]-q1[1], q2[2]-q1[2]]
    f2 = [q3[0]-q2[0], q3[1]-q2[1], q3[2]-q2[2]]
    f3 = [q1[0]-q3[0], q1[1]-q3[1], q1[2]-q3[2]]
    
    # 3. Face normals
    n1 = cross(e1, e2)
    n2 = cross(f1, f2)
    
    # 4. Check co-planarity
    n = cross(n1, n2)
    is_coplanar = (abs(n[0]) < epsilon and abs(n[1]) < epsilon and abs(n[2]) < epsilon)
    
    if is_coplanar:
        # Check if in same plane
        dist = dot(n1, [q1[0]-p1[0], q1[1]-p1[1], q1[2]-p1[2]])
        if abs(dist) > epsilon:
            return False
        
        # Test 6 axes: n1 x ei and n2 x fj
        axes = []
        for e in [e1, e2, e3]:
            axes.append(cross(n1, e))
        for f in [f1, f2, f3]:
            axes.append(cross(n2, f))
            
        for axis in axes:
            min1, max1 = project_interval(axis, p1, p2, p3)
            min2, max2 = project_interval(axis, q1, q2, q3)
            
            if min1 > max2 + epsilon or min2 > max1 + epsilon:
                return False
    else:
        # Non-co-planar: Test 11 axes
        axes = []
        axes.append(n1)
        axes.append(n2)
        for e in [e1, e2, e3]:
            for f in [f1, f2, f3]:
                axes.append(cross(e, f))
                
        for axis in axes:
            min1, max1 = project_interval(axis, p1, p2, p3)
            min2, max2 = project_interval(axis, q1, q2, q3)
            
            if min1 > max2 + epsilon or min2 > max1 + epsilon:
                return False
                
    return True
```

### Parameters
-   **Epsilon ($\epsilon$)**: A small floating-point tolerance used to handle numerical precision issues. A typical value is $10^{-5}$ or machine epsilon scaled by the magnitude of the coordinates. Some implementations use a fixed value like `0.00001f` [S2, S3, unofficial].

### Edge Cases and Pitfalls
-   **Co-planar Triangles**: This is the most complex case. If the face normals are parallel, the cross product $n_1 \times n_2$ is zero. The algorithm must explicitly check if the triangles lie in the same plane. If they are in different parallel planes, they do not intersect. If they are in the same plane, the standard 11 axes are insufficient; additional axes ($n_1 \times e_i$ and $n_2 \times f_j$) are required [S1, S3, unofficial]. Some simplified implementations with bounding boxes may treat all co-planar triangles as non-intersecting as a hack [S1, S3, unofficial].
-   **Degenerate Triangles**: Triangles with zero area (collinear vertices) result in zero-length normals or edge vectors. The method handles degenerate triangles correctly [S4].
-   **Numerical Stability**: The separation check `min1 > max2 + epsilon` is critical. Without epsilon, touching triangles might be incorrectly classified as disjoint due to floating-point rounding errors [S2, S3, unofficial].

## Subtopics

### Constructive Intersection
When SAT fails to separate triangles (i.e., they intersect), constructive methods can compute the intersection polygon or distance. This involves edge crossings and vertex-triangle distances [S4].

### Bounding Box Pre-check
In spatial queries, AABBs of triangles are often tested first. If AABBs do not overlap, triangles do not intersect. This is an $O(1)$ early-out [S2, unofficial].

## Operating characteristics
-   **Time Complexity**: $O(1)$ per pair of triangles. The algorithm tests a fixed number of axes (11 for non-co-planar, up to 6 for co-planar after plane check) [S2, unofficial].
-   **Memory Complexity**: $O(1)$. Only a few temporary vectors and scalars are needed [G].
-   **Strengths**: Simple to implement, robust for non-co-planar cases, no need for complex geometric predicates beyond dot/cross products [G].
-   **Limitations**: The co-planar case is computationally heavier and prone to numerical instability if not handled with epsilon [G].
-   **When to use**: Ideal for pairwise collision detection in rigid body dynamics or mesh intersection tests [G].
-   **When not to use**: Not suitable for ray-triangle intersection (use [Ray-Triangle Intersection](11312-ray-triangle-intersection.md)) or point-in-triangle tests (use [Triangle-Point Intersection Test](23660-triangle-point-intersection-test.md)) [G].

## Background
The Separating Axis Theorem for triangles is a standard technique in computational geometry and collision detection. It is widely used in physics engines and graphics applications. The specific implementation following FCL's approach is cited in recent literature [S5]. The method ensures that correctness does not depend on the completeness of the axis set, as constructive methods can handle remaining cases, and degenerate triangles are handled [S4].

## Sources
[S1] aewallin/dualcontouring, https://github.com/aewallin/dualcontouring, fetched 2026-10-26 (unofficial)
[S2] jbayardo/tao-ju-dual-contouring, https://github.com/jbayardo/tao-ju-dual-contouring, fetched 2026-10-26 (unofficial)
[S3] ChessQian/DualContouring, https://github.com/ChessQian/DualContouring, fetched 2026-10-26 (unofficial)
[S4] Stage 10: Scene intelligence and spatial queries (v0.10.0), https://github.com/Murisixz/Aether3D/pull/11, fetched 2026-10-29
[S5] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
