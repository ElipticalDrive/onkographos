# Polyhedron Compositing

Also called: Cell Compositing, Tetrahedral subdivision compositing, Tetrahedron Compositing, Volume cell compositing

## Overview
Polyhedron Compositing is a direct volume ray casting method that combines contour surface rendering with ray integration by subdividing volume cells at contour surfaces into polyhedral pieces (typically tetrahedra), which are then composited in back-to-front order [S2, unofficial]. Unlike standard ray casting that samples a continuous scalar field, this method allows color and opacity to change discontinuously across surfaces and correctly sorts multiple transparent surfaces [S2, unofficial]. It sets itself apart from its siblings by replacing per-pixel ray marching with closed-form analytic integration over geometric primitives, leveraging graphics hardware scan conversion [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume defined on a grid of cells. Each cell vertex stores $C = c/\alpha$ (RGB emission/color vector) and $a = \alpha \rho$ (scalar absorption density product) [S2, unofficial]. The viewer position and projection matrix (orthographic or perspective) are required [G].
*   **Output:** The final frame buffer color $F_{out}$.

**Data Structures:**
1.  **Subdivided Cells:** Volume cells crossed by contour surfaces are divided into tetrahedra; tetrahedra crossed by discontinuity surfaces are sliced into two parts [S2, unofficial].
2.  **Face Graph:** A directed graph where edges correspond to cell faces, directed from the cell on the viewpoint side to the cell on the opposite side [S1, unofficial].
3.  **Temporary Buffers:** The face sorting variant uses one set of temporary arrays sized for the whole image to store interpolated $z$, $C$, and $a$ values [S2, unofficial]. The cell sorting variant uses buffers sized for a single scan line [S2, unofficial].

**Numbered Steps:**

1.  **Subdivision:** Divide any volume cell crossed by a contour surface into tetrahedra. Slice each tetrahedron crossed by a contour surface into two parts to handle discontinuous color and opacity [S2, unofficial].
2.  **Sorting:** Perform a global topological sort of the directed face graph to determine a back-to-front order of cells (possible if the volume is convex without holes) [S1, unofficial]. Alternatively, sort the resulting polyhedral pieces and surface polygons back-to-front; duplicate faces with discontinuities into front-marked and unmarked copies with distinct $C$ and $a$ values [S2, unofficial].
3.  **Scan Conversion:** Divide the screen projection of a cell into polygons bounded by projected cell edges. Each polygon represents a prismatic region bounded by a single front-facing and a single back-facing cell face [S1, unofficial].
4.  **Interpolation:** Interpolate $z$, $C$, and $a$ linearly across screen-space polygons. For orthographic projection, interpolate $z$ directly. For perspective projection, the quantity to interpolate is $1/z$ [S2, unofficial].
5.  **Compositing:** Calculate the contribution of each polygon to the frame buffer using the closed-form analytic integral [S2, unofficial].

**Formulas:**

The basic compositing equation for a segment with transparency $T$ and added colored intensity $I$ is [S2, unofficial]:
$$
F_{new} = T \cdot F_{old} + I
$$

For a volume cell segment of length $L$, with average absorption density product $a$ and average emission color $C$:
$$
T = \exp(-L \cdot a)
$$
$$
I = C \cdot (1 - T)
$$

The accumulated values for a pixel $(i, j)$ within a cell's projection are computed as the average of the front and back face values [S2, unofficial]:
$$
L = z_{back}(i, j) - z_{front}(i, j)
$$
$$
a = \frac{a_{back}(i, j) + a_{front}(i, j)}{2}
$$
$$
C = \frac{C_{back}(i, j) + C_{front}(i, j)}{2}
$$

**Perspective Projection Adjustment:**
For perspective projection, the quantity to interpolate is $1/z$. The effective length $L$ is calculated as [S2, unofficial]:
$$
L = \left( \frac{1}{z_{front}(i, j)} - \frac{1}{z_{back}(i, j)} \right) \cdot \sqrt{1 + x^2 + y^2}
$$
where $x$ and $y$ are the coordinates where the ray from the eye through pixel $(i, j)$ intersects the plane $z=1$ [S2, unofficial].

**Pseudocode (Face Sorting Variant):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def barycentric_interpolate(vertices, values, px, py):
    """Interpolate values at (px, py) using barycentric coordinates [G]."""
    x0, y0 = vertices[0]
    x1, y1 = vertices[1]
    x2, y2 = vertices[2]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if denom == 0: return values[0]
    l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
    l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
    l2 = 1.0 - l0 - l1
    if l0 < 0 or l1 < 0 or l2 < 0: return None
    if isinstance(values[0], tuple):
        return tuple(sum(l * v for l, v in zip([l0, l1, l2], vals)) for vals in zip(*values))
    return l0 * values[0] + l1 * values[1] + l2 * values[2]

def polyhedron_compositing_face_sort(sorted_polygons, F, ztemp, Ctemp, atemp, is_perspective):
    for polygon in sorted_polygons:
        is_front = polygon.is_front_face
        x_min, y_min = polygon.bounding_box.min
        x_max, y_max = polygon.bounding_box.max
        
        for j in range(y_min, y_max + 1):
            for i in range(x_min, x_max + 1):
                # Point-in-polygon test
                inside = False
                n = len(polygon.vertices)
                for k in range(n):
                    x1, y1 = polygon.vertices[k]
                    x2, y2 = polygon.vertices[(k + 1) % n]
                    if ((y1 > j) != (y2 > j)) and (i < (x2 - x1) * (j - y1) / (y2 - y1) + x1):
                        inside = not inside
                if not inside: continue
                
                z_new = barycentric_interpolate(polygon.vertices, polygon.z_vals, i, j)
                C_new = barycentric_interpolate(polygon.vertices, polygon.C_vals, i, j)
                a_new = barycentric_interpolate(polygon.vertices, polygon.a_vals, i, j)
                
                if is_front:
                    if is_perspective:
                        inv_z_front = ztemp[i, j]
                        inv_z_new = z_new
                        L = (inv_z_front - inv_z_new) * math.sqrt(1.0 + polygon.x_ray**2 + polygon.y_ray**2)
                    else:
                        L = ztemp[i, j] - z_new
                    
                    a_avg = (atemp[i, j] + a_new) / 2.0
                    C_avg = (Ctemp[i, j] + C_new) / 2.0
                    
                    T = math.exp(-L * a_avg)
                    I = C_avg * (1.0 - T)
                    
                    F[i, j] = T * F[i, j] + I
                    
                    ztemp[i, j] = z_new
                    Ctemp[i, j] = C_new
                    atemp[i, j] = a_new
```

**Edge Cases and Pitfalls:**
*   **Convexity:** The method requires each ray to intersect the volume cell in a single segment (single front and back entry). This is guaranteed if the cell is convex [S2, unofficial].
*   **Sorting Validity:** The face sorting variant requires a valid sort order for polygons, which is not always possible for arbitrary non-convex geometries [S2, unofficial].
*   **Discontinuities:** If a face has a discontinuity in opacity or color, it must be split into two copies (one marked front, one unmarked) with their own $C$ and $a$ values [S2, unofficial].
*   **Perspective Distortion:** Using linear interpolation of $z$ in perspective projection leads to errors. One must interpolate $1/z$ and compute $L$ using the derived formula [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The method eliminates the need for per-pixel sampling along the ray by using closed-form analytic integration. It relies on scan conversion and sorting. Sorting is $O(N \log N)$ where $N$ is the number of polygons [G]. Scan conversion uses incremental methods across scan lines to avoid per-pixel interpolation overhead [S2, unofficial].
*   **Memory Complexity:** The face sorting variant requires temporary buffers sized for the whole image ($O(W \times H)$) for $z$, $C$, and $a$ [S2, unofficial]. The cell sorting variant can use incremental methods requiring only $O(W)$ memory per scan line [S2, unofficial].
*   **Strengths:** Correctly handles discontinuous opacity and color changes across contour surfaces. Allows multiple transparent surfaces to be composited in the correct order. Leverages hardware scan conversion and texture mapping for efficiency [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires subdivision of cells, which can increase the number of primitives. Sorting can be complex or impossible for non-convex shapes. The assumption of linear variation of density and color within cells may introduce approximation errors [S1, unofficial][S2, unofficial].
*   **When to use:** When accurate rendering of discontinuous features (e.g., isosurfaces) within a volume is required, and the volume can be decomposed into convex polyhedra [S2, unofficial].
*   **When not to use:** For highly non-convex volumes where sorting is intractable, or when continuous smooth shading is preferred over discrete cell-based compositing [S2, unofficial].

## Background
Polyhedron Compositing was introduced by Max, Hanrahan, and Crawfis as a technique to combine contour surface rendering with ray integration [S2, unofficial]. It builds on the idea of compositing polyhedra joining data points, where the integral is integrated separately along viewing ray segments within each polyhedron [S1, unofficial]. The method utilizes topological information for cell sorting (Garrity [11]) and directed graphs for back-to-front sorting (Edelsbrunner [14]) [S1, unofficial].

## Sources
[S1] Applications of texture mapping to volume and flow visualization, https://digital.library.unt.edu/ark:/67531/metadc626633/?q=volume splatting, fetched 2026-10-28 (unofficial)
[S2] New techniques in 3D scalar and vector field visualization, https://digital.library.unt.edu/ark:/67531/metadc1384657/?q=volume splatting, fetched 2026-10-28 (unofficial)
