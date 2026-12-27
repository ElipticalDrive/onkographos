# Adaptive Subdivision for Unsteady Flows

## Overview
This method extends tetrahedral mesh subdivision to unsteady flow volumes by handling adaptation in both spatial (cross-sectional) and temporal (time-direction) domains [S1, unofficial]. Unlike static flow methods that only subdivide at the flow front, this approach allows subdivision and deletion anywhere in the volume to maintain constant spacing between particle layers [S1, unofficial]. It trades absolute accuracy for real-time performance by avoiding the costly re-interpolation of Shaffer et al. [S1, unofficial].

## How it works
**Inputs:** Unsteady flow field data; initial particle layers at time steps $t_0, t_1, \dots$; spatial tolerance $\tau_{\text{space}}$; temporal tolerance $\tau_{\text{time}}$; maximum subdivision depth $D_{\text{max}}$ [S1, unofficial].
**Outputs:** A tetrahedral mesh representing the flow volume with adaptive vertex density [S1, unofficial].

**Data Structures:**
*   **Particle Layers:** A list of layers, where each layer contains vertices advected to a specific time $t$ [S1, unofficial].
*   **Segments:** Implicit connections between corresponding vertices in adjacent layers [S1, unofficial].
*   **Midpoint List:** A maintained list of midpoints for every segment in the volume, allowing insertion without re-advecting from $t_0$ [S1, unofficial].

**Steps:**
1.  **Initialize Subdivision Depth:** Set the subdivision depth to $D_{\text{max}}$ immediately for all layers [S1, unofficial]. This prevents missing features at the base of turbulent flows, which often reach maximum subdivision requirements instantly [S1, unofficial].
2.  **Spatial Subdivision (Cross-Sectional):** For each segment in the current time step, calculate the length [S1, unofficial]. If the length exceeds $\tau_{\text{space}}$, insert a new vertex at the midpoint of the segment [S1, unofficial]. The new vertex is advected from its current position rather than from $t_0$ [S1, unofficial].
3.  **Temporal Subdivision (Deletion/Insertion):** For each pair of adjacent time layers $t_i$ and $t_{i+1}$:
    *   Calculate the average distance $d_{\text{avg}}$ between all paired points (corresponding vertices) in the two layers [S1, unofficial].
    *   If $d_{\text{avg}} > \tau_{\text{time}}$ and no intermediate layer exists, insert a new layer of vertices at the midpoint time $t_{\text{mid}} = (t_i + t_{i+1})/2$ [S1, unofficial]. These vertices are advected from the current layer to $t_{\text{mid}}$ [S1, unofficial].
    *   If $d_{\text{avg}} < \tau_{\text{time}}$, delete the intermediate layer of points (if one exists) and replace the two levels of tetrahedra with one having double the density [S1, unofficial].
4.  **Re-tessellation:** Reconstruct the tetrahedral mesh connecting the vertices in adjacent layers [G].

**Formulas:**
*   Midpoint insertion: $v_{\text{mid}} = \frac{v_1 + v_2}{2}$, where $v_1, v_2$ are endpoints of a segment exceeding $\tau_{\text{space}}$ [S1, unofficial].
*   Temporal average distance: $d_{\text{avg}} = \frac{1}{N} \sum_{i=1}^{N} \text{dist}(v_i^{(t)}, v_i^{(t+1)})$, where $N$ is the number of vertices per layer and $\text{dist}(\cdot)$ is Euclidean distance [S1, unofficial].

**Parameters:**
*   $\tau_{\text{space}}$: Spatial tolerance for segment length. Not given in the sources.
*   $\tau_{\text{time}}$: Temporal tolerance for average distance between paired points. Not given in the sources.
*   $D_{\text{max}}$: Maximum subdivision depth. Fixed at start [S1, unofficial].

**Pitfalls:**
*   **Vertex Deletion Instability:** Deleting vertices may cause remaining neighbors to spread apart in future time steps, requiring re-subdivision [S1, unofficial]. It is theoretically impossible to determine future field behavior to prevent this [S1, unofficial]. However, deletion is allowed to prevent prohibitively many vertices [S1, unofficial].
*   **Accuracy Loss:** Vertices inserted at midpoints are not true streaklines because they are not advected from $t_0$ [S1, unofficial]. They provide a far better approximation than never advecting the midpoint [S1, unofficial].
*   **Feature Missing:** Without fixing subdivision to $D_{\text{max}}$ at the start, features at the base of the flow may be missed [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vertex:
    def __init__(self, pos, time):
        self.pos = pos
        self.time = time
    def advect_to(self, target_time, field):
        # Standard advection from current time to target_time [G]
        return Vertex(self.pos, target_time)

class Layer:
    def __init__(self, time):
        self.time = time
        self.vertices = []

def distance(p1, p2):
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)**0.5

def adapt_unsteady_flow(layers, tau_space, tau_time, d_max, field):
    # Step 1: Fix max subdivision depth immediately [S1, unofficial]
    for layer in layers:
        layer.subdivision_depth = d_max

    # Step 2: Spatial Subdivision (Cross-Sectional) [S1, unofficial]
    for t in range(len(layers)):
        curr = layers[t]
        if t < len(layers) - 1:
            nxt = layers[t + 1]
            new_verts = []
            for i in range(len(curr.vertices)):
                seg_len = distance(curr.vertices[i].pos, nxt.vertices[i].pos)
                if seg_len > tau_space:
                    mid_pos = (curr.vertices[i].pos + nxt.vertices[i].pos) / 2.0
                    # Advect from current position, not t0 [S1, unofficial]
                    mid_v = Vertex(mid_pos, curr.time)
                    new_verts.append(mid_v)
            curr.vertices.extend(new_verts)

    # Step 3: Temporal Subdivision (Deletion/Insertion) [S1, unofficial]
    t = 0
    while t < len(layers) - 1:
        curr = layers[t]
        nxt = layers[t + 1]
        if len(curr.vertices) == len(nxt.vertices):
            distances = [distance(curr.vertices[i].pos, nxt.vertices[i].pos) for i in range(len(curr.vertices))]
            avg_dist = sum(distances) / len(distances) if distances else 0

            if avg_dist > tau_time:
                # Insert intermediate layer at midpoint time [S1, unofficial]
                mid_time = (curr.time + nxt.time) / 2.0
                new_layer = Layer(mid_time)
                for v in curr.vertices:
                    new_layer.vertices.append(v.advect_to(mid_time, field))
                layers.insert(t + 1, new_layer)
                t += 1 # Skip the newly inserted layer
            elif avg_dist < tau_time:
                # Delete intermediate layer if it exists between curr and nxt [S1, unofficial]
                # Replace two levels of tetrahedra with one having double density
                layers.pop(t + 1)
                # Do not increment t, check new pair
        else:
            t += 1 # Skip mismatched layers

    # Step 4: Re-tessellation [G]
    for t in range(len(layers) - 1):
        # Reconstruct tetrahedra connecting vertices in adjacent layers [G]
        pass
```

## Subtopics

### Longest Edge Bisection (LEB) Tetrahedral Hierarchy
A spatial subdivision method for static volumes [G]. Sets it apart by using longest-edge bisection rules [G]. Choose when only spatial adaptation is needed [G]. [2486-longest-edge-bisection-leb-tetrahedral-hierarchy.md]

### Slow Growing Subdivision Connectivity
A connectivity-preserving subdivision scheme [G]. Sets it apart by maintaining strict mesh connectivity constraints [G]. Choose when maintaining mesh connectivity is critical [G]. [7646-slow-growing-subdivision-connectivity.md]

### fi-subdivision scheme
A general volume subdivision algorithm [G]. Sets it apart by its specific interpolation and refinement rules [G]. Choose for general volume subdivision [G]. [19089-fi-subdivision-scheme.md]

## Operating characteristics
*   **Time Complexity:** Real-time capable, but slower than static methods [S1, unofficial]. Less time-consuming than Shaffer et al.'s re-interpolation method [S1, unofficial].
*   **Memory Complexity:** Can grow prohibitively large if deletion is not allowed [S1, unofficial].
*   **Accuracy:** Less accurate than Shaffer et al. [14] because vertices are not advected from $t_0$ [S1, unofficial]. Less accurate than a full preprocess Nn [S1, unofficial].
*   **Strengths:** Allows real-time operation; handles unsteady flows by adapting in time and space [S1, unofficial].
*   **Limitations:** Approximate streaklines; potential instability from vertex deletion; may miss features if max subdivision is not fixed at start [S1, unofficial].

## Background
Originated in the context of unsteady flow volume rendering, extending the static subdivision scheme of [1] or [13] [S1, unofficial]. It addresses the difficulty of extending static schemes to unsteady flows where adaptation is required anywhere in the volume, not just at the front [S1, unofficial].

## Sources
[S1] Unsteady flow volumes, https://digital.library.unt.edu/ark:/67531/metadc628169/?q=flow visualization volume rendering, fetched 2026-10-29 (unofficial)
