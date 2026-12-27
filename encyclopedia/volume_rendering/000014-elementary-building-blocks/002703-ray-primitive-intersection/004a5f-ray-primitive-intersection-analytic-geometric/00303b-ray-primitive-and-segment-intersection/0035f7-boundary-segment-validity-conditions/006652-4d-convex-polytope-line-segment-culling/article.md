# 4D Convex Polytope Line Segment Culling

Also called: 4D Line Clipping, 4D Line Culling, 4D Wireframe Occlusion Culling, Block4d Algorithm, Hyperplane Clipping for 4D

## Overview
This algorithm culls wireframe line segments in 4D space that are occluded by the faces of a convex 4D polytope when the camera is located outside the polytope [S1, unofficial]. It solves the occlusion detection problem in non-rasterized 4D rendering where a depth buffer is unavailable by constructing an occlusion cone from the polytope's front-facing hyperplanes to determine which parts of a line segment remain visible [S1, unofficial]. It sets itself apart from sibling methods by explicitly handling 4D geometric topology (identifying turning edges and conical occlusion regions) rather than relying on coordinate-aligned simplifications or integration variable changes [S1, unofficial].

## How it works
**Inputs:**
*   A 4D line segment defined by endpoints $A$ and $B$, parameterized by $t \in [0, 1]$ [S1, unofficial].
*   A convex 4D polytope defined by its $(n-1)$-dimensional faces (hyperplanes) and their outward-pointing normals [S1, unofficial].
*   Camera position $C$ [S1, unofficial].

**Outputs:**
*   A list of valid sub-segments representing the visible portions of the input segment [S1, unofficial].

**Data Structures:**
*   **Hyperplane Array $P$**: An array of hyperplanes forming the occlusion cone [S1, unofficial]. Each hyperplane $p$ is defined by a normal vector $\mathbf{n}_p$ and a scalar $d_p$ such that a point $\mathbf{x}$ is inside (unoccluded side) if $\mathbf{n}_p \cdot \mathbf{x} + d_p \ge 0$ [S1, unofficial].
*   **Occluded Interval $[a, b]$**: A pair of floats representing the parameter range $[a, b] \subseteq [0, 1]$ that is currently known to be occluded [S1, unofficial]. The visible regions are the complementary intervals $[0, a]$ and $[b, 1]$ [S1, unofficial].

**Steps:**

1.  **Identify Front-Facing Faces:** For each $(n-1)$-dimensional face of the 4D convex polytope, determine if it is front-facing relative to the camera using its normal vector [S1, unofficial].
2.  **Construct Occlusion Cone:** Identify "turning edges" ($n-2$ dimensional edges, i.e., 2D faces in 4D) where a front-facing face meets a back-facing face [S1, unofficial]. These edges define the boundary of the occlusion region [S1, unofficial]. Collect all hyperplanes corresponding to front-facing faces into the array $P$ [S1, unofficial].
3.  **Initialize Occluded Interval:** Set $a = 0$ and $b = 1$ [S1, unofficial]. This represents that the entire segment is initially considered occluded [S1, unofficial].
4.  **Iterate Hyperplanes:** Loop through each hyperplane $p$ in array $P$ [S1, unofficial].
    *   Calculate the signed distance of endpoints $A$ and $B$ from hyperplane $p$: $val_A = \mathbf{n}_p \cdot A + d_p$ and $val_B = \mathbf{n}_p \cdot B + d_p$ [S1, unofficial].
    *   **Case 1: Both endpoints outside.** If both $A$ and $B$ are on the outside (occluded) side ($val_A < 0$ and $val_B < 0$), the entire segment is occluded by this hyperplane [S1, unofficial]. Terminate the algorithm immediately [S1, unofficial].
    *   **Case 2: A outside, B inside.** If $A$ is outside ($val_A < 0$) and $B$ is inside ($val_B \ge 0$), calculate the intersection parameter $t_{int} = \frac{-val_A}{val_B - val_A}$ [S1, unofficial]. If $t_{int} > a$, update $a = t_{int}$ to shrink the occluded region from the left [S1, unofficial].
    *   **Case 3: B outside, A inside.** If $B$ is outside ($val_B < 0$) and $A$ is inside ($val_A \ge 0$), calculate $t_{int} = \frac{-val_A}{val_B - val_A}$ [S1, unofficial]. If $t_{int} < b$, update $b = t_{int}$ to shrink the occluded region from the right [S1, unofficial].
    *   **Case 4: Both inside.** If both $A$ and $B$ are inside ($val_A \ge 0$ and $val_B \ge 0$), no occlusion information is gained from this hyperplane [S1, unofficial]. Continue to the next hyperplane [S1, unofficial].
5.  **Handle Multiple Objects:** If the scene contains multiple polytopes, apply this culling iteratively on the remaining segments [S1, unofficial]. If the final result satisfies $0 < a < b < 1$, the segment is split into two parts: $[0, a]$ and $[b, 1]$ [S1, unofficial]. These two resulting segments are treated as separate segments for subsequent culling against other cells [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cull_segment_4d_outside(A, B, hyperplanes_P, epsilon=1e-6):
    """
    Culls a 4D line segment against a convex polytope when the camera is outside.
    
    Args:
        A: 4D vector, start point (t=0)
        B: 4D vector, end point (t=1)
        hyperplanes_P: List of tuples (normal: 4D vector, dist: float)
                       Normals point OUTWARD. Inside is dot(n, x) + d >= 0.
        epsilon: Small value to inset faces and prevent floating-point errors [S1, unofficial]
        
    Returns:
        List of tuples (t_start, t_end) representing visible sub-segments.
    """
    # Initialize occluded interval [a, b] to [0, 1] (fully occluded)
    a = 0.0
    b = 1.0
    
    for (normal, dist) in hyperplanes_P:
        # Calculate signed distances
        val_A = dot(normal, A) + dist
        val_B = dot(normal, B) + dist
        
        # Apply epsilon inset to handle floating-point precision [S1, unofficial]
        is_A_inside = val_A >= -epsilon
        is_B_inside = val_B >= -epsilon
        
        if not is_A_inside and not is_B_inside:
            # Case 1: Both endpoints outside -> Entire segment occluded
            return []
        
        if is_A_inside and is_B_inside:
            # Case 4: Both endpoints inside -> No change to occluded interval
            continue
        
        if not is_A_inside and is_B_inside:
            # Case 2: A outside, B inside
            denom = val_B - val_A
            if abs(denom) < 1e-9:
                continue # Degenerate case
            t_int = -val_A / denom
            if t_int > a:
                a = t_int
                
        if is_A_inside and not is_B_inside:
            # Case 3: B outside, A inside
            denom = val_B - val_A
            if abs(denom) < 1e-9:
                continue
            t_int = -val_A / denom
            if t_int < b:
                b = t_int

    # After processing all hyperplanes, return visible sub-segments
    if a < b:
        return [(0.0, a), (b, 1.0)]
    else:
        return []
```

**Edge Cases and Pitfalls:**
*   **Camera Inside:** If the camera is inside the polytope, the occlusion logic reverses [S1, unofficial]. The region outside the hyperplanes is occluded, and the algorithm must be adjusted to initialize $[a, b] = [0, 1]$ as fully safe and shrink it [S1, unofficial]. See [4D Convex Polytope Line Segment Culling (Camera Inside)](#4d-convex-polytope-line-segment-culling-camera-inside).
*   **Floating-Point Errors:** Floating-point errors may cause edges to be incorrectly culled [S1, unofficial]. To prevent this, shrink the faces of the polytope inward by a small epsilon value before calculating occlusion [S1, unofficial].
*   **Endpoints on Hyperplane:** If both endpoints of the line segment lie exactly on a hyperplane, no valid information is gained [S1, unofficial]. The algorithm does nothing for this case and continues to the next hyperplane [S1, unofficial].
*   **Multiple Objects:** The algorithm must be applied iteratively [S1, unofficial]. A segment may be split into two parts ($[0, a]$ and $[b, 1]$) if $0 < a < b < 1$ [S1, unofficial]. These parts are then processed against subsequent polytopes [S1, unofficial].

## Subtopics

### 4D Convex Polytope Line Segment Culling (Camera Inside)
A variant of the culling algorithm used when the camera is inside the polytope [S1, unofficial]. In this case, the hyperplane array $P$ is empty for the outside logic, and the culling logic is inverted [S1, unofficial]. The clipped regions become the outside (occluded) regions, and the middle region becomes the safe (unoccluded) area [S1, unofficial]. The safe interval $[a, b]$ is initialized to $[0, 1]$ (fully unoccluded) and is compressed from both ends as hyperplanes are processed [S1, unofficial]. The structure is: Left Endpoint $A(0)$ -- Occluded -- $a$ -- Safe -- $b$ -- Occluded -- Right Endpoint $B(1)$ [S1, unofficial]. For each hyperplane, if both endpoints are outside, the line is occluded [S1, unofficial]. If one is inside and one outside, the intersection $x$ is calculated, and $a$ or $b$ is updated to shrink the safe interval based on which side is being occluded [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of front-facing hyperplanes in the occlusion cone [S1, unofficial]. For each segment, it iterates through the array $P$ [S1, unofficial].
*   **Memory Complexity:** Linear with respect to the number of hyperplanes in the occlusion cone [S1, unofficial].
*   **Performance:** The complex culling logic for wireframe rendering is easy to implement on the CPU but difficult to port to the GPU [S1, unofficial]. No parallelized algorithm has been found for this specific logic [S1, unofficial].
*   **Strengths:** Provides exact analytic occlusion culling for 4D wireframes without a depth buffer [S1, unofficial].
*   **Limitations:** Difficult to parallelize on GPU [S1, unofficial]. Limited optimizations can be made using hierarchical data structures like bounding boxes [S1, unofficial]. Arbitrary 2D face culling (in 3D projections) is complex, though coordinate-aligned hypercubes simplify it [S1, unofficial].
*   **When to use:** When rendering 4D wireframes in a non-rasterized environment where depth buffering is not available or feasible [S1, unofficial].
*   **When not to use:** When high-performance GPU parallelization is required, or when the scene consists of arbitrary 2D faces in 3D (which is described as complex) [S1, unofficial].

## Background
The algorithm originates from the implementation 'dearsip' in the context of 4D computer graphics, specifically for rendering 4D polytopes (like hypercubes) [S1, unofficial]. The implementation achieved 3D cell-to-2D face occlusion culling, which was possible because the scene mostly consisted of hypercubes aligned with coordinate axes, making 2D face culling easier [S1, unofficial]. Arbitrary 2D face culling is described as complex [S1, unofficial]. The method was developed to solve the problem of occlusion in 4D wireframe rendering where traditional rasterization techniques (like depth buffers) are not applicable [S1, unofficial].

## Sources
[S1] 四维计算机图形学：渲染篇, https://wxyhly.github.io/archives/cg4d/, fetched 2026-10-30 (unofficial)
