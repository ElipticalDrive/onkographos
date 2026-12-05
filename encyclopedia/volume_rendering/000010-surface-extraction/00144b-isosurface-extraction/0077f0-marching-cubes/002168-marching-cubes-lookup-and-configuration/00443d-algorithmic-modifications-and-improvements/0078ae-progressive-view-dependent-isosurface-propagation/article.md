# Progressive View-Dependent Isosurface Propagation

Also called: PVDIP

## Overview
Progressive View-Dependent Isosurface Propagation (PVDIP) is a hybrid isosurface extraction algorithm that generates an approximate surface quickly and refines it progressively over time, scaling with display resolution [S1]. It solves the problem of efficiently extracting visible portions of an isosurface from large structured datasets by combining ray casting to identify visible "seed" cells with a queue-based propagation that expands the surface into neighboring cells [S1]. Unlike static methods that process the entire volume, PVDIP is view-dependent and incremental, allowing for early visual feedback and adaptive resolution [S1]. It sets itself apart from siblings like [Snap Marching Cubes](2181-snap-marching-cubes.md) by using a hierarchical octree for ray casting and a curvature-aware propagation criteria, and from [Multiresolution and Level-of-Detail](24022-multiresolution-and-level-of-detail.md) by dynamically adjusting resolution based on screen-space projection size rather than a fixed hierarchy [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured rectilinear 3D dataset with scalar values $V$ at integer grid coordinates $(x,y,z)$, a threshold value $v$, and camera parameters (eye position, view matrix, screen resolution) [S1].
*   **Output:** A triangle mesh representing the isosurface $V=v$, rendered to the screen [S1].

**Data Structures:**
1.  **Branch-on-Need Octree (BONO):** Preprocessed from the dataset with an $O(\log D)$ level hierarchy, where $D$ is the size of the longest side of the dataset [S1].
2.  **Visited Hash Table:** Records cells that have already been processed to avoid redundant work [S1].
3.  **Propagation Queue:** Stores active cells to be triangulated and propagated [S1].
4.  **Distance Threshold Array $D$:** Precomputed array where $D[i]$ is the distance from the eye at which a meta-cell of size $2^i \times 2^i \times 2^i$ projects to less than one pixel on the screen [S1].

**Definitions:**
*   **Active Cell:** A voxel cell where vertices have different signs relative to threshold $v$. Sign is '+' if $V > v$, '-' if $V < v$. Assumes no vertex equals $v$ exactly [S1].
*   **Distance Angle:** The angle between the cast ray and the vector from the eye to a cell, used to detect if the isosurface folds back [S1].
*   **Cut-off Angle:** The maximum allowed distance angle for propagation; propagation stops when this angle is reached [S1].

**Algorithm Steps:**

1.  **Preprocessing:**
    *   Build the BONO from the input dataset [S1].
    *   Compute the distance threshold array $D$ based on eye position, screen resolution, and projection geometry [S1].

2.  **Ray Casting (Seed Generation):**
    *   Cast rays from the eye through screen pixels progressively, starting with sparse distribution (e.g., center, then quads) and increasing density [S1].
    *   For each ray:
        *   Map eye and screen coordinates to object space using the model-view matrix [S1].
        *   Recursively traverse the BONO in front-to-back order to find the first active cell intersected by the ray [S1].
        *   **Crucial Check:** Verify if the isosurface triangulation *inside* that active cell actually intersects the ray. The first active cell intersected by the ray may not contain the visible surface, so the algorithm must continue searching until one is found or the ray exits the dataset [S1].
        *   If a valid seed cell is found and it is not in the Visited Hash Table, mark it as visited and add it to the Propagation Queue [S1].

3.  **Propagation:**
    *   While the Propagation Queue is not empty:
        *   Dequeue a cell $C_{curr}$ [S1].
        *   Send $C_{curr}$ to Triangulation (Step 4) [S1].
        *   Identify all 6 face-sharing neighbors of $C_{curr}$ [S1].
        *   For each neighbor $C_{next}$:
            *   Check if $C_{next}$ is an active cell [S1].
            *   Check if $C_{next}$ is not in the Visited Hash Table [S1].
            *   **Propagation Criteria:**
                *   **Cut-off Angle:** Calculate the angle $\theta$ between the original cast ray and the vector from the eye to $C_{next}$. If $\theta > \text{Cut-off Angle}$, do not add $C_{next}$ [S1].
                *   **Curvature/Folding Detection:** Calculate the distance angle for $C_{next}$. Let $\alpha_{pred}$ be the largest distance angle among all (indirect) predecessors of $C_{next}$. Let $\alpha_{curr}$ be the distance angle for $C_{next}$. If $\alpha_{curr} < \alpha_{pred} - \epsilon$ (where $\epsilon$ is a small tolerance for bumpy surfaces), discard $C_{next}$ as the surface is folding back [S1].
                *   **Adaptive Resolution:** If the distance from the eye to $C_{next}$ is greater than $D[i]$ (where $i$ is the meta-cell level), treat $C_{next}$ as a single coarse cell or stop propagation at the resolution boundary. Cracks between resolutions are accepted as they are sub-pixel [S1].
            *   If all criteria are met, mark $C_{next}$ as visited and enqueue it [S1].

4.  **Triangulation:**
    *   For every cell in the Visited Hash Table (or those sent from the queue):
        *   Determine the case number based on the signs of the 8 vertices relative to $v$ [S1].
        *   Generate triangle vertices using the standard Marching Cubes lookup table [S1].
        *   Render the triangles. Each pixel covered by the isosurface is rendered using the ray through the triangle's center [S1].

5.  **Progressive Refinement:**
    *   Repeat Ray Casting and Propagation steps, increasing ray density until every pixel has a ray or the user interrupts [S1].
    *   If the user changes the threshold or viewpoint, abort current calculations and restart [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from collections import deque

def ray_box_intersect(origin, direction, min_pt, max_pt):
    # Standard axis-aligned box intersection test [G]
    t_min = max((min_pt[i] - origin[i]) / direction[i] if direction[i] != 0 else float('inf') for i in range(3))
    t_max = min((max_pt[i] - origin[i]) / direction[i] if direction[i] != 0 else float('-inf') for i in range(3))
    return t_min <= t_max and t_max >= 0

def get_cell_signs(data, x, y, z, threshold):
    signs = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                val = data[x+dx, y+dy, z+dz]
                signs.append(1 if val > threshold else (-1 if val < threshold else 0))
    return signs

def is_active(signs):
    return min(signs) < 0 and max(signs) > 0

class PVDIP:
    def __init__(self, data, threshold, eye_pos, screen_res, cutoff_angle_deg=1.81):
        self.data = data
        self.threshold = threshold
        self.eye_pos = eye_pos
        self.screen_res = screen_res
        self.cutoff_angle = math.radians(cutoff_angle_deg)
        self.visited = set()
        self.queue = deque()
        self.triangles = []
        self.D = [0.0] * 10  # Precomputed distance thresholds [G]

    def screen_to_ray(self, sx, sy):
        # Map screen pixel to object-space ray using model-view matrix [G]
        return (self.eye_pos, (1.0, 0.0, 0.0))

    def find_visible_seed(self, origin, direction):
        # Recursively traverse BONO front-to-back to find first active cell
        # whose isosurface triangulation intersects the ray [S1].
        # [G] Standard octree traversal with ray-box tests.
        cell_min, cell_max = (0,0,0), (1,1,1)
        if not ray_box_intersect(origin, direction, cell_min, cell_max):
            return None
        signs = get_cell_signs(self.data, 0, 0, 0, self.threshold)
        if not is_active(signs):
            return None
        # Check if the MC triangles in this cell actually intersect the ray [S1]
        # [G] Ray-triangle intersection against generated MC triangles.
        return (0, 0, 0)

    def check_propagation_criteria(self, curr_cell, next_cell, ray_dir, max_pred_angle):
        # 1. Cut-off angle: angle between ray and eye-to-cell vector [S1]
        vec = tuple(next_cell[i] - self.eye_pos[i] for i in range(3))
        norm = math.sqrt(sum(c*c for c in vec))
        if norm == 0: return False
        vec = tuple(c/norm for c in vec)
        dot = sum(a*b for a, b in zip(ray_dir, vec))
        angle = math.acos(max(-1.0, min(1.0, dot)))
        if angle > self.cutoff_angle:
            return False

        # 2. Curvature/Folding detection: distance angle decrement [S1]
        # Tolerance for bumpy surfaces [S1]
        tolerance = 0.01
        if angle < max_pred_angle - tolerance:
            return False

        # 3. Adaptive resolution: check against D[i] [S1]
        dist = norm
        # [G] Determine meta-cell level i and compare with D[i].
        return True

    def propagate(self, ray_dir, max_pred_angle):
        while self.queue:
            cell, current_max_pred = self.queue.popleft()
            self.triangulate(cell)
            neighbors = [(cell[0]+dx, cell[1]+dy, cell[2]+dz)
                         for dx in (-1,1) for dy in (-1,1) for dz in (-1,1)
                         if abs(dx)+abs(dy)+abs(dz)==1]
            for n in neighbors:
                if n in self.visited: continue
                signs = get_cell_signs(self.data, n[0], n[1], n[2], self.threshold)
                if not is_active(signs): continue
                if self.check_propagation_criteria(cell, n, ray_dir, current_max_pred):
                    self.visited.add(n)
                    # Track largest predecessor angle for curvature detection [S1]
                    vec = tuple(n[i] - self.eye_pos[i] for i in range(3))
                    norm = math.sqrt(sum(c*c for c in vec))
                    vec_n = tuple(c/norm for c in vec)
                    dot_n = sum(a*b for a, b in zip(ray_dir, vec_n))
                    angle_n = math.acos(max(-1.0, min(1.0, dot_n)))
                    new_max_pred = max(current_max_pred, angle_n)
                    self.queue.append((n, new_max_pred))

    def triangulate(self, cell):
        # Generate case number from vertex signs, lookup MC table, add triangles [S1]
        pass # [G] Standard Marching Cubes implementation

    def run(self, ray_generator):
        for sx, sy in ray_generator(self.screen_res):
            origin, direction = self.screen_to_ray(sx, sy)
            seed = self.find_visible_seed(origin, direction)
            if seed and seed not in self.visited:
                self.visited.add(seed)
                self.queue.append((seed, 0.0))
                self.propagate(direction, 0.0)
```

**Parameters:**
*   **Cut-off Angle:** 1.81 degrees was used in experiments [S1].
*   **Tolerance:** A small value for curvature detection to handle bumpy surfaces [S1]. Exact value not given.

**Edge Cases and Pitfalls:**
*   **First Active Cell Misidentification:** The first active cell a ray intersects may not have an isosurface triangulation that intersects the ray. The algorithm must continue searching to guarantee the pixel has the correct color [S1].
*   **Occlusion:** Propagation may traverse occluded cells if criteria are too loose. Expanding out of screen space or to the back-faced side is undesirable [S1].
*   **Sub-pixel Waste:** Far-away active cells may project to less than one pixel. The algorithm reduces resolution or stops propagation to avoid wasting resources [S1].
*   **Cracks:** Adaptive resolution causes cracks between different resolution levels. These are accepted as they are sub-pixel size [S1].

## Operating characteristics
*   **Time Complexity:** The ray casting step uses a BONO with $O(\log D)$ levels, where $D$ is the dataset size [S1]. Propagation is limited by the cut-off angle and curvature, avoiding inactive cells [S1].
*   **Memory Complexity:** Requires storage for the BONO, visited hash table, and queue. The BONO uses more space than a 3-level hierarchy but speeds up intersection [S1].
*   **Measured Performance:** On a 512x512x209 Visible Woman CT dataset (Pentium III 933MHz, GeForce 256):
    *   Skin extraction: 85% of isosurface in 1.1s (240 rays); 99.5% in 2.4s (0.8% rays); 100% in 16.2s [S1].
    *   Bone extraction: 85% in 2.2s; 99.5% in 4.3s; 100% in 18.4s [S1].
    *   Compared to WISE (Livnat and Hansen), PVDIP extracts more triangles (1,289,904 vs 344,628) but is faster (4.3s vs 35.8s) on comparable hardware [S1].
    *   Compared to SAGE, PVDIP extracts more triangles but provides good approximation quickly (85% correctness at 0.9s) [S1].
*   **Scaling:** The algorithm scales well with high-resolution displays. Increasing pixels from 262,144 to 1,920,000 delayed key progress points by only 20% and 10% respectively [S1].
*   **Strengths:** Progressive refinement allows early visual feedback. View-dependent visibility tests reduce unnecessary computation. Adaptive resolution handles large datasets efficiently [S1].
*   **Limitations:** Conservative visibility tests may extract more triangles than necessary (e.g., compared to SAGE). Cracks may appear at resolution boundaries (though sub-pixel) [S1].

## Background
*   **Origin:** Proposed by Zhiyan Liu, Adam Finkelstein, and Kai Li from Princeton University [S1].
*   **History:** Published in 2001 as part of the VIS Symposium [S1]. It extends previous propagation methods [5] and compares against WISE [9] and SAGE [10] by Livnat and Hansen [S1].
*   **Usage:** Designed for high-resolution displays and adapted for tiled displays in the Princeton Display Wall Project [S1]. Suitable for interactive visualization of large volumetric datasets like CT scans [S1].

## Sources
[S1] Progressive View-Dependent Isosurface Propagation, https://doi.org/10.2312/vissym/vissym01/223-233, fetched 2026-10-26
