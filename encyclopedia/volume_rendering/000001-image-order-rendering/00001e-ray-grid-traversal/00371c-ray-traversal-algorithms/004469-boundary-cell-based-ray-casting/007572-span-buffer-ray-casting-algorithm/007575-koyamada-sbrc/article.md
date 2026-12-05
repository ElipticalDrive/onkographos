# Koyamada-SBRC

Also called: K-SBRC, K-SBRCBBA, K-SBRCEA

## Overview
Koyamada-SBRC is a hybrid volume rendering algorithm that blends the Span-Buffer Ray-Casting (SBRC) approach with Koyamada’s efficient image-space algorithm to exploit the best features of both hybrid and image-space methods [S1]. It specifically addresses the overhead of scan conversion for cells with small projection areas by dynamically selecting the traversal method per cell [S1]. Unlike its parent SBRC, which activates cells based on image-space coherency, K-SBRC reduces space complexity by not activating each cell hit by a ray when the cost of activation outweighs the benefit of coherency [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Unstructured grid dataset (e.g., tetrahedral cells), camera parameters, volume data [S1].
*   **Output:** Rendered image [S1].

**Data Structures:**
*   **Cell Projection Area ($a_c$):** Estimated area of the cell's projection in pixels [S1].
*   **Cell Projection Height ($h_c$):** Number of spans (height) of the cell's projection in the Normalized Projection Coordinate System [S1].
*   **Bias Parameters:** Constants $a_{IT}$, $a_{CA}$, $a_{SC}$, $a_{I'}$ representing the relative computational costs of intersection tests, cell activation, span initialization, and intersection computation respectively [S1].

**Decision Logic:**
For each cell $c$ intersected by at least one ray, the algorithm estimates the execution cost for both Koyamada’s algorithm ($t_{cKoy}$) and SBRC ($t_{cSBRC}$) [S1]. The algorithm with the smaller estimated cost is selected [S1].

The cost formulas are:
$$ t_{cKoy} = a_{IT} i_{Tc} \approx 2 a_{IT} a_c $$
$$ t_{cSBRC} = a_{CA} + a_{SC} h_c + a_{I'} a_c $$

Where:
*   $i_{Tc}$ is the expected number of intersection tests for cell $c$ in Koyamada’s algorithm [S1]. It is approximated as $2 a_c$ because Koyamada’s algorithm performs 2 intersection tests per intersection on average ($IT \approx 2I$) [S1].
*   $a_{CA}$ is the cost of cell activation in SBRC [S1].
*   $a_{SC}$ is the cost of initializing the scan-conversion process per span in SBRC [S1].
*   $h_c$ is the height of the projection (number of spans) [S1].
*   $a_{I'}$ is the cost of ray-face intersection computation per pixel area in SBRC [S1].

**Bias Computation:**
The components $T_{NT}$ (transform nodes), $T_R$ (generate ray-segments), and $T_S$ (sampling/composition) are ignored in the bias computation because the same routines are employed in both algorithms for the shared parts of the pipeline [S1].

**Selection Rule:**
If $2 a_{IT} a_c < a_{CA} + a_{SC} h_c + a_{I'} a_c$, use Koyamada’s algorithm; otherwise, use SBRC [S1].

**Estimation Schemes for $a_c$ and $h_c$:**
Two schemes are provided to estimate $a_c$ and $h_c$ efficiently [S1]:

1.  **Exact Area Scheme (K-SBRCEA):**
    *   Calculate the areas of all faces of the cell in the Normalized Projection Coordinate System [S1].
    *   Sum these areas [S1].
    *   Divide the sum by two, because the original coverage area is half the sum (both front and back faces are used in the projection calculation) [S1].
    *   Compute $h_c$ exactly by finding the height of the projection in the Normalized Projection Coordinate System [S1].

2.  **Bounding Box Area Scheme (K-SBRCBBA):**
    *   Determine the bounding box of the cell's projection in the Normalized Projection Coordinate System [S1].
    *   Use half the area of this bounding box as the approximation for $a_c$ [S1].
    *   Compute $h_c$ exactly by finding the height of the projection in the Normalized Projection Coordinate System [S1].
    *   Note: For tetrahedral cells, the projection is either a triangle or a quad, making the bounding box easy to calculate [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def koyamada_sbrc_render(cell_vertices, camera, params):
    # 1. Transform vertices from World Coordinate System to Normalized Projection Coordinate System (NPCS)
    projected = [transform_to_npcs(v, camera) for v in cell_vertices]

    # 2. Estimate projection area (a_c) and height (h_c)
    # Using Bounding Box Area scheme: half the area of the bounding box
    xs = [p.x for p in projected]
    ys = [p.y for p in projected]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    a_c = 0.5 * (max_x - min_x) * (max_y - min_y)
    h_c = max_y - min_y

    # 3. Compute execution costs
    a_IT = params['a_IT']
    a_CA = params['a_CA']
    a_SC = params['a_SC']
    a_I_prime = params['a_I_prime']

    # Koyamada cost: ~2 intersection tests per intersection on average
    cost_koy = 2 * a_IT * a_c
    # SBRC cost: cell activation + span initialization + intersection computation
    cost_sbrc = a_CA + (a_SC * h_c) + (a_I_prime * a_c)

    # 4. Select algorithm based on bias
    if cost_koy < cost_sbrc:
        # Koyamada's algorithm: image-space traversal
        for pixel in projected_pixels(a_c):
            ray = camera.get_ray(pixel)
            intersections = compute_ray_face_intersections(projected, ray)
            if intersections:
                return compose_volume(intersections)
        return None
    else:
        # SBRC: hybrid traversal
        activate_cell()
        spans = scan_convert_front_faces(projected)
        for span in spans:
            init_span(span)
            intersections = compute_span_intersections(span)
            return sample_and_compose(span, intersections)
        return None

# Standard graphics operations [G]
def transform_to_npcs(v, camera):
    return v.transform(camera.projection_matrix)

def projected_pixels(area):
    return range(int(area))

def compute_ray_face_intersections(vertices, ray):
    return [intersect_face(v, ray) for v in vertices if ray.hits(v)]

def compose_volume(intersections):
    return standard_volume_composition(intersections)

def activate_cell():
    pass  # Mark cell as active in span buffer

def scan_convert_front_faces(vertices):
    return standard_scan_conversion(vertices)

def init_span(span):
    pass  # Initialize span data structures

def compute_span_intersections(span):
    return standard_span_intersection(span)

def sample_and_compose(span, intersections):
    return standard_sample_and_compose(span, intersections)
```

**Edge Cases and Pitfalls:**
*   **Exact Area Cost:** Exact Area is more accurate but computationally expensive compared to Bounding Box Area [S1].
*   **Bounding Box Overestimation:** Bounding Box Area overestimates $a_c$, which favors SBRC when the difference between the actual projection area and the bounding box area is large [S1].
*   **Resolution Dependency:** At low resolutions, errors from Bounding Box Area do not exaggerate cell projection areas enough to cause erroneous bias toward SBRC [S1]. At high resolutions, these errors cause the bias to select SBRC for cells that should be processed by Koyamada’s approach, resulting in worse performance [S1].
*   **Overhead:** The algorithm introduces an overhead of taking a decision on the algorithm to be employed for each cell [S1]. If the bias chooses Koyamada’s algorithm for all cells, the result is a larger execution time than Koyamada’s algorithm alone [S1]. If it chooses SBRC for all cells, the result is a larger execution time than SBRC alone [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   The algorithm reduces the space complexity of SBRC by not activating each cell hit by a ray when Koyamada’s method is selected [S1].
*   Time complexity depends on the selected algorithm per cell [S1]. Koyamada’s algorithm is generally slower for large cells due to lack of image-space coherency benefits, while SBRC is slower for small cells due to activation overhead [S1].

**Measured Performance:**
*   On overall average across datasets and resolutions, K-SBRC yields the best performance among proposed algorithms [S1].
*   **Low Resolution (300x300):** K-SBRC based on Bounding Box Area (K-SBRCBBA) achieves the best runtime performance in all datasets except Combustion Chamber (where CP is best) [S1].
*   **Medium Resolution (600x600):** K-SBRCBBA outperforms CP in datasets with large variation in cell projection areas (Oxygen Post, Delta Wing) [S1]. CP is best for Blunt Fin and Combustion Chamber [S1].
*   **High Resolution (900x900):** CP outperforms SBRC and K-SBRC in Blunt Fin and Combustion Chamber [S1]. K-SBRCEA outperforms CP in Oxygen Post, and both SBRC and K-SBRCEA outperform CP in Delta Wing [S1].
*   **Dataset Sensitivity:** K-SBRC performs considerably better than SBRC at 300x300 and 600x600 resolutions for datasets with large variation in cell projection areas (Oxygen Post, Delta Wing) [S1]. It performs worse than SBRC for datasets with almost equally sized large cells (Combustion Chamber) due to bias-computation overhead [S1].

**Strengths and Limitations:**
*   **Strengths:** Exploits the best features of hybrid and image-space methods [S1]. Handles acyclic non-convex meshes and generates images of high accuracy [S1]. Supports early ray termination and cyclic meshes (when using SBRC path) [S1].
*   **Limitations:** Decision overhead [S1]. Performance degrades if the bias is inaccurate (e.g., high resolution with Bounding Box Area) [S1]. Not ideal for datasets with uniformly large cells [S1].

## Background
**Origin:**
*   The Koyamada-SBRC algorithm was proposed by H. Berk et al. in 2003 [S1].
*   It emerged from the observation that the benefit of using image-space coherency for cells with small projection areas might be suppressed by the overhead of the scan conversion process in SBRC [S1].

**History and Development:**
*   The algorithm is part of a broader investigation into fast direct volume rendering of unstructured grids, comparing image-space, object-space, and hybrid methods [S1].
*   It was implemented and experimented in a common framework for relative performance analysis alongside SBRC, Koyamada’s algorithm, and the Cell Projection (CP) algorithm [S1].

**Usage:**
*   Used in direct volume rendering of unstructured grids, particularly where cell projection areas vary significantly [S1].

## Sources
[S1] Direct volume rendering of unstructured grids, https://doi.org/10.1016/s0097-8493(03)00034-7, fetched 2026-10-24
