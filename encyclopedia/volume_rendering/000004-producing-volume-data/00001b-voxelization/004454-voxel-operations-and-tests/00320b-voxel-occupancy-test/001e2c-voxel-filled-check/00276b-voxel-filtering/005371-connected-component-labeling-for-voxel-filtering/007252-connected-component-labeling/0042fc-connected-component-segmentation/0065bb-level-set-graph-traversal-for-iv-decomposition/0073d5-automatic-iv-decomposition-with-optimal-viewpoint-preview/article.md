# Automatic IV Decomposition with Optimal Viewpoint Preview

Also called: Interval Volume (IV) Decomposition, Volume Peeling Preview

## Overview
This method generates an interactive animation scenario that peels off Interval Volumes (IVs) from the exterior to the interior of a dataset according to a predefined decomposition order, while simultaneously optimizing and smoothly interpolating the camera viewpoint to minimize occlusions between the remaining feature subvolumes [S1, book]. It distinguishes itself from static decomposition methods by coupling the topological removal of nested volumes with a dynamic camera path that tracks optimal viewing angles for each intermediate state of the decomposition [S1, book].

## How it works
**Inputs and Outputs**
*   **Input:** A level-set graph constructed from the volume data, where each link represents an Interval Volume (IV) [S1, book]. The graph defines the inclusion relationships and decomposition order (from outside to inside) [S1, book].
*   **Output:** A sequence of visualization frames comprising: a snapshot of the volume decomposition preview, an associated map of viewpoint entropy, and a central graph displaying the corresponding interval volume structure [S1, book].

**Data Structures**
*   **Level-Set Graph:** A graph where nodes represent isosurface components and links represent the Interval Volumes (IVs) between them [S1, book]. Each IV corresponds to a specific link in this graph [S1, book].
*   **Viewpoint Path:** A sequence of 3D positions and orientations stored as quaternions, computed to minimize occlusions for each step of the decomposition [S1, book].

**Algorithm Steps**
1.  **Construct Level-Set Graph:** Identify feature subvolumes by tracking the topological transitions of the isosurface to build the level-set graph [S1, book].
2.  **Determine Decomposition Order:** Establish the order in which IVs are removed, starting from the outermost IV to the innermost, based on the inclusion relationships in the level-set graph [S1, book].
3.  **Compute Optimal Viewpoints:** For each step in the decomposition sequence, locate the optimal viewpoint that minimizes occlusions between the remaining feature IVs [S1, book]. This calculation accounts for the characteristic combinations of IVs inherited from the level-set graph [S1, book].
4.  **Generate Viewpoint Path:** Create a continuous path through the computed optimal viewpoints [S1, book]. The path tracks positions scattered across the viewing sphere, moving around to provide side and top views as outer layers are removed [S1, book].
5.  **Interpolate Viewpoint:** Smoothly transition the viewpoint between the previous best viewpoint and the next best viewpoint using spherical linear interpolation (slerp) computed from quaternion representations [S1, book].
6.  **Render Decomposition Animation:** Iterate through the decomposition steps [S1, book]. Gradually remove decomposed IVs one by one in the specified order by tracking the constructed level-set graph [S1, book]. Simultaneously increase the transparency of the removed IVs [S1, book]. As IVs become transparent, their silhouettes become increasingly conspicuous to aid structural understanding [S1, book]. Update the viewpoint position along the pre-computed path that follows the optimal positions for the current state of remaining IVs [S1, book]. Project the remaining feature subvolumes onto the 2D screen, ensuring their spatial arrangement minimizes occlusions given the current viewpoint [S1, book].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Quaternion:
    def __init__(self, x, y, z, w):
        self.x, self.y, self.z, self.w = x, y, z, w

class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

def get_decomposition_order(level_set_graph):
    # [G] Standard traversal returns IV links from exterior to interior
    return level_set_graph.get_links_outside_to_inside()

def compute_optimal_viewpoint(remaining_ivs, volume_data):
    # Sample viewpoints uniformly on a unit sphere
    candidates = sample_viewpoints_on_sphere(num_samples=100)
    best_viewpoint = None
    min_occlusion = float('inf')
    
    for viewpoint in candidates:
        occlusion = calculate_occlusion(viewpoint, remaining_ivs, volume_data)
        if occlusion < min_occlusion:
            min_occlusion = occlusion
            best_viewpoint = viewpoint
            
    return best_viewpoint

def sample_viewpoints_on_sphere(num_samples):
    # [G] Fibonacci sphere sampling for uniform distribution
    points = []
    golden_angle = math.pi * (3 - math.sqrt(5))
    for i in range(num_samples):
        y = 1 - (i / (num_samples - 1)) * 2
        radius = math.sqrt(1 - y * y)
        theta = golden_angle * i
        points.append(Vector3(math.cos(theta) * radius, y, math.sin(theta) * radius))
    return points

def calculate_occlusion(viewpoint, remaining_ivs, volume_data):
    # [G] Project IVs onto screen and compute pairwise overlap area
    projections = [project_onto_screen(iv, viewpoint, volume_data) for iv in remaining_ivs]
    occlusion = 0
    for i in range(len(projections)):
        for j in range(i + 1, len(projections)):
            occlusion += overlap_area(projections[i], projections[j])
    return occlusion

def project_onto_screen(iv, viewpoint, volume_data):
    # [G] Standard orthographic projection of IV bounding box
    return {"center": Vector3(0, 0, 0), "radius": 1.0}

def overlap_area(proj1, proj2):
    # [G] Simple 2D circle overlap metric
    dist = math.sqrt((proj1["center"].x - proj2["center"].x)**2 + (proj1["center"].y - proj2["center"].y)**2)
    r1, r2 = proj1["radius"], proj2["radius"]
    if dist >= r1 + r2:
        return 0
    if dist <= abs(r1 - r2):
        return math.pi * min(r1, r2)**2
    return r1**2 * math.acos((dist**2 + r1**2 - r2**2) / (2 * dist * r1)) + \
           r2**2 * math.acos((dist**2 + r2**2 - r1**2) / (2 * dist * r2)) - \
           0.5 * math.sqrt((-dist + r1 + r2) * (dist + r1 - r2) * (dist - r1 + r2) * (dist + r1 + r2))

def get_transparency_map(step, decomposition_order):
    # [G] Standard transparency gradient: 0 for removed, 1 for current, 1 for remaining
    return {iv: 0.0 if decomposition_order.index(iv) < step else 1.0 for iv in decomposition_order}

def render_volume(volume_data, viewpoint, transparency_map):
    # [G] Standard volume rendering call
    return {"type": "snapshot", "data": "rendered_image"}

def compute_viewpoint_entropy(viewpoint, remaining_ivs):
    # [G] Standard entropy map computation
    return {"type": "entropy_map", "data": "entropy_grid"}

def render_graph(graph, remaining_ivs):
    # [G] Standard graph rendering call
    return {"type": "structure_graph", "data": "graph_nodes"}

def slerp_quaternions(q1, q2, t):
    dot = q1.x * q2.x + q1.y * q2.y + q1.z * q2.z + q1.w * q2.w
    if dot < 0:
        q2 = Quaternion(-q2.x, -q2.y, -q2.z, -q2.w)
        dot = -dot
    if dot > 0.9995:
        return normalize(Quaternion(q1.x + t * (q2.x - q1.x), q1.y + t * (q2.y - q1.y), q1.z + t * (q2.z - q1.z), q1.w + t * (q2.w - q1.w)))
    theta_0 = math.acos(dot)
    theta = theta_0 * t
    sin_theta_0 = math.sin(theta_0)
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return Quaternion(q1.x * s0 + q2.x * s1, q1.y * s0 + q2.y * s1, q1.z * s0 + q2.z * s1, q1.w * s0 + q2.w * s1)

def normalize(q):
    mag = math.sqrt(q.x**2 + q.y**2 + q.z**2 + q.w**2)
    return Quaternion(q.x / mag, q.y / mag, q.z / mag, q.w / mag)

def generate_iv_decomposition_preview(level_set_graph, volume_data):
    decomposition_order = get_decomposition_order(level_set_graph)
    optimal_viewpoints = []
    remaining_ivs = list(decomposition_order)
    
    for step in range(len(decomposition_order) + 1):
        opt_view = compute_optimal_viewpoint(remaining_ivs, volume_data)
        optimal_viewpoints.append(opt_view)
        if step < len(decomposition_order):
            remaining_ivs.pop(0)
            
    frames = []
    num_steps = len(decomposition_order)
    
    for step in range(num_steps):
        prev_viewpoint = optimal_viewpoints[step]
        next_viewpoint = optimal_viewpoints[step + 1]
        current_viewpoint = slerp_quaternions(prev_viewpoint, next_viewpoint, t=0.5)
        transparency_map = get_transparency_map(step, decomposition_order)
        volume_snapshot = render_volume(volume_data, current_viewpoint, transparency_map)
        entropy_map = compute_viewpoint_entropy(current_viewpoint, remaining_ivs)
        structure_graph = render_graph(level_set_graph, remaining_ivs)
        frames.append({
            "snapshot": volume_snapshot,
            "entropy_map": entropy_map,
            "structure_graph": structure_graph,
            "viewpoint": current_viewpoint
        })
        
    return frames
```

**Parameters**
*   **Decomposition Order:** Determined by the level-set graph traversal [S1, book].
*   **Interpolation Factor:** The slerp parameter $t$ varies smoothly between 0 and 1 during the animation [G].
*   **Transparency Gradient:** Gradually increases for decomposed IVs [S1, book].

**Edge Cases and Pitfalls**
*   The optimal viewpoint calculation must account for the characteristic combinations of IVs inherited from the level-set graph [S1, book].
*   The path must smoothly track optimal positions scattered across the viewing sphere [S1, book].
*   As IVs become transparent, their silhouettes become increasingly conspicuous to aid structural understanding [S1, book].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Tested on a sheep heart volume dataset with dimensions $177 \times 177 \times 177$ [S1, book]. Tested on a simulated nucleon two-body distribution probability dataset with dimensions $41 \times 41 \times 41$, containing a two-fold nested IV structure [S1, book]. Tested on a simulated antiproton-hydrogen atom collision dataset with dimensions $129 \times 129 \times 129$, containing a four-fold nested IV structure [S1, book].
*   **Strengths:** Provides a systematic process of decomposing nested structures, even for complex anatomical volumes [S1, book]. Smoothly changes the viewpoint, allowing users to fully understand multi-layered inner structures [S1, book]. Effectively tracks best views for associated decomposition steps while moving around through optimal viewpoint positions scattered over the viewing sphere [S1, book].
*   **Limitations:** Currently uses a single view frustum [S1, book]. Future extensions aim to provide multiple views to effectively cover the entire 3D domain [S1, book].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** The method was presented by S. Takahashi, I. Fujishiro, Y. Takeshima, and C. Bi in the paper "Previewing Volume Decomposition Through Optimal Viewpoints" [S1, book].
*   **History and Development:** The approach builds on the concept of Interval Volumes (IVs) and level-set graphs for volume decomposition [S1, book]. It extends previous work by integrating an algorithm for locating optimal viewpoints that minimize occlusions, thereby enhancing the visual understanding of nested structures [S1, book].
*   **Applications:** Demonstrated on anatomical volumes (sheep heart) and scientific simulation data (nucleon distribution, antiproton-hydrogen collision) [S1, book].

## Sources
[S1] Previewing Volume Decomposition Through Optimal Viewpoints, https://doi.org/10.4230/dfu.vol2.sciviz.2011.346, fetched 2026-10-26 (book)
