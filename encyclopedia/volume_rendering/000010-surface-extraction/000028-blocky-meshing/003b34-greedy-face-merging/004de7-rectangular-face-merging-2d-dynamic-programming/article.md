# Rectangular Face Merging (2D Dynamic Programming)
Also called: Dynamic Programming Face Merging, Greedy Meshing with 2D DP

## Overview
Rectangular Face Merging is a greedy meshing technique that minimizes triangle count by identifying and merging exposed triangular faces into large rectangular quads [S1, unofficial]. It operates on 2D slices of voxel data, extracting faces in the same geometric plane with identical color, representing them as a binary grid, and using dynamic programming to find the largest rectangle of occupied cells [S1, unofficial]. This approach yields a significant reduction in primitive count compared to naive face culling, though the resulting mesh contains T-junctions that can be problematic [S1, unofficial].

## How it works
**Inputs:** A set of exposed voxel faces, grouped by their geometric plane and color [S1, unofficial].
**Outputs:** A list of rectangular quads (each rendered as two triangles) representing the merged faces [S1, unofficial].

**Data Structures:**
1. **Face Group:** A collection of faces sharing the same plane normal and color [S1, unofficial].
2. **2D Binary Grid:** A 2D array `grid[H][W]` where `H` and `W` are the dimensions of the projection. `grid[y][x] = 1` if a face exists at that projected coordinate, `0` otherwise [S1, unofficial].

**Steps:**
1. **Group Faces:** Partition all exposed faces into groups based on their plane normal and color [S1, unofficial].
2. **Project to 2D:** For each group, project the 3D face coordinates onto the 2D plane defined by the normal [S1, unofficial].
3. **Find Largest Rectangle:** Use a dynamic programming algorithm to find the largest rectangle of `1`s in the current grid [S1, unofficial].
4. **Emit and Remove:** Render the identified rectangle as two triangles [S1, unofficial]. Remove those faces from the grid, and repeat until all faces in this color-plane are accounted for [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rectangular_face_merging(faces):
    # faces: list of (x, y, z, normal, color)
    groups = {}
    for face in faces:
        key = (face[3], face[4])
        if key not in groups:
            groups[key] = []
        groups[key].append(face)

    all_quads = []

    for key, group_faces in groups.items():
        if not group_faces:
            continue
        xs = [f[0] for f in group_faces]
        ys = [f[1] for f in group_faces]
        width = max(xs) - min(xs) + 1
        height = max(ys) - min(ys) + 1
        grid = [[0] * width for _ in range(height)]
        for f in group_faces:
            grid[f[1] - min(ys)][f[0] - min(xs)] = 1

        while True:
            rect = find_largest_rectangle_dp(grid)
            if rect is None:
                break
            x, y, w, h = rect
            all_quads.append(((x, y, w, h), key))
            for dy in range(h):
                for dx in range(w):
                    grid[y + dy][x + dx] = 0

    return all_quads

def find_largest_rectangle_dp(grid):
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    max_area = 0
    best_rect = None
    heights = [0] * cols

    for r in range(rows):
        for c in range(cols):
            heights[c] = heights[c] + 1 if grid[r][c] == 1 else 0

        area, rect = largest_rectangle_in_histogram(heights)
        if area > max_area:
            max_area = area
            best_rect = (rect[0], r - rect[1] + 1, rect[2], rect[1])

    return best_rect

def largest_rectangle_in_histogram(heights):
    # Standard maximal rectangle in binary matrix algorithm [G]
    stack = []
    max_area = 0
    best_rect = None
    index = 0

    while index < len(heights):
        if not stack or heights[index] >= heights[stack[-1]]:
            stack.append(index)
            index += 1
        else:
            top_of_stack = stack.pop()
            height = heights[top_of_stack]
            width = index if not stack else index - stack[-1] - 1
            area = height * width
            if area > max_area:
                max_area = area
                best_rect = (index - width, height, width)

    while stack:
        top_of_stack = stack.pop()
        height = heights[top_of_stack]
        width = index if not stack else index - stack[-1] - 1
        area = height * width
        if area > max_area:
            max_area = area
            best_rect = (index - width, height, width)

    return max_area, best_rect
```

**Parameters:**
*   None explicitly defined [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **T-junctions:** The resulting mesh contains T-junctions which can be problematic [S1, unofficial].
*   **Precision:** Floating-point precision issues may arise when projecting 3D coordinates to 2D grid indices [G].
*   **Degenerate Input:** Empty groups or grids with no `1`s should be handled gracefully [G].

## Subtopics

### [Greedy Meshing for Side Faces](24536-greedy-meshing-for-side-faces.md)
Greedy Meshing for Side Faces is a blocky meshing algorithm that merges exposed side faces (X+, X-, Z+, Z-) of voxels into larger rectangular quads to minimize triangle count. It operates on 2D slices of the voxel data, processing each of the four side orientations separately. It builds on [Rectangular Face Merging (2D Dynamic Programming)](13629-rectangular-face-merging-2d-dynamic-programming.md) by applying similar greedy expansion logic specifically to the vertical side surfaces of a voxel chunk, distinct from the top/bottom face merging.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Applied to 577 color-planes, the model uses 2,966 triangles (1,483 rectangular faces), a 1,000-fold improvement over naive and 2% of the exposed-faces approach [S1, unofficial].
*   **Strengths:** Significant reduction in triangle count [S1, unofficial].
*   **Limitations:** Introduces T-junctions [S1, unofficial]. Increased mesh generation time compared to simple face culling [G].
*   **When to use:** When minimizing triangle count is critical and T-junctions are acceptable or can be resolved [G].
*   **When not to use:** When T-junctions cause rendering artifacts and cannot be resolved [G].

## Background
The method was described in a Medium article titled "Voxel Rendering Techniques" [S1, unofficial]. It builds on the principle of greedy expansion on 2D projections of the 3D voxel volume [G].

## Sources
[S1] Voxel Rendering Techniques - Medium, https://medium.com/@fogleman/voxel-rendering-techniques-fa8d869457ca, fetched 2026-10-27 (unofficial)
