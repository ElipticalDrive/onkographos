# Multi-Isosurface Visualization

Also called: Multi-surface-structure Visualization

## Overview
Multi-Isosurface Visualization is the rendering phase that recombines multiple extracted isosurface segments into a single scene for display [S1, unofficial]. It solves the problem of correctly blending several isosurfaces, each potentially having different opacities, by processing corresponding planes across all layers concurrently [S2, unofficial]. It sets itself apart from single-isosurface methods by maintaining a separate Matryoshka layer per isosurface and using a unified auxiliary buffer to enforce global front-to-back ordering across all structures [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of isosurface layers, where each layer contains surface structures extracted from a specific isovalue. Each layer is associated with a specific opacity value [S2, unofficial].
*   **Outputs:** A composite image where all isosurfaces are rendered with correct depth ordering and opacity blending [S1, S2, unofficial].

**Data Structures:**
*   **Matryoshka Layers:** One layer per isosurface. All layers are processed concurrently using the same set of corresponding planes [S2, unofficial].
*   **Auxiliary Buffer:** A single 2D buffer matching the screen resolution, used to mark cells as "drawable" across all layers simultaneously [S2, unofficial].

**Steps:**
1.  **Recombination:** Recombine surface structures extracted from different isosurfaces into a single scene [S1, unofficial].
2.  **Plane Synchronization:** Identify the set of corresponding planes for all isosurfaces. These planes are processed concurrently [S2, unofficial].
3.  **Marking Drawability:** For the current set of corresponding planes, mark all active cells from all layers as drawable in the single auxiliary buffer [S2, unofficial].
4.  **Ordered Processing:** Process the auxiliary buffer following an order dependent on the viewing camera to ensure correct front-to-back ordering across all isosurfaces and within each layer [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def normalize(v):
    mag = max(1e-8, (sum(x*x for x in v))**0.5)
    return [x / mag for x in v]

def render_multi_isosurface(layers, camera):
    w, h = camera['screen_res']
    image = [[0.0, 0.0, 0.0, 0.0] for _ in range(h)]
    aux_buffer = [[False] * w for _ in range(h)]
    cam_dir = normalize(camera['direction'])
    cam_origin = camera['origin']

    plane_indices = sorted(set(p for layer in layers for p in layer['cells'].keys()))

    for p in plane_indices:
        for layer in layers:
            for cell in layer['cells'].get(p, []):
                sx, sy = cell['screen_x'], cell['screen_y']
                if 0 <= sx < w and 0 <= sy < h:
                    aux_buffer[sy][sx] = True

        marked_cells = []
        for sy in range(h):
            for sx in range(w):
                if aux_buffer[sy][sx]:
                    for layer in layers:
                        for cell in layer['cells'].get(p, []):
                            if cell['screen_x'] == sx and cell['screen_y'] == sy:
                                cell_pos = cell['world_pos']
                                depth = dot([cell_pos[i] - cam_origin[i] for i in range(3)], cam_dir)
                                marked_cells.append((sx, sy, depth, layer, cell))
        marked_cells.sort(key=lambda item: item[2])

        for sx, sy, _, layer, cell in marked_cells:
            color = cell['color']
            alpha = layer['opacity']
            alpha_factor = alpha * (1.0 - image[sy][sx][3])
            image[sy][sx][0] += color[0] * alpha_factor
            image[sy][sx][1] += color[1] * alpha_factor
            image[sy][sx][2] += color[2] * alpha_factor
            image[sy][sx][3] += alpha_factor

        for sy in range(h):
            for sx in range(w):
                aux_buffer[sy][sx] = False
    return image
```

**Parameters:**
*   **Opacity:** Each isosurface layer has an associated opacity value. Typical value: 100% (fully opaque) [S2, unofficial].
*   **Screen Resolution:** Tests were conducted at 512×512 [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.
*   **Degenerate Input:** Not given in the sources.

## Subtopics

### Isosurface Segmentation
A technique to extract specific structures from isosurfaces using seed voxels and selection-based coloring [S1, unofficial]. It sets itself apart by allowing intuitive user-driven extraction [S1, unofficial]. Choose it when you need to isolate specific anatomical or physical structures [S1, unofficial].

### Matryoshka Algorithm
A speed-up technique for isosurfacing using layered plane processing [S2, unofficial]. It sets itself apart by processing corresponding planes across all layers together [S2, unofficial]. Choose it when concurrent plane processing is required [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Tests were run on an Intel Pentium IV 3.0GHz desktop processor with 512MB of RAM and no hardware acceleration (no GPU or SIMD) [S2, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Allows concurrent visualization of multiple structures with different opacities; efficient recombination of segmented structures [S1, S2, unofficial].
*   **Limitations:** Performance tested on outdated hardware without acceleration; requires careful management of auxiliary buffers for correct ordering [S2, unofficial].
*   **When to use:** When visualizing multiple distinct structures from the same volume data simultaneously [S1, S2, unofficial].
*   **When not:** Not given in the sources.

## Background
Multi-Isosurface Visualization recombines surface structures extracted from different isosurfaces into a single scene for display [S1, unofficial]. It utilizes the Matryoshka Algorithm's layered plane processing to render multiple isosurfaces concurrently with correct front-to-back ordering [S2, unofficial]. The technique allows for the intuitive extraction of structures via user-selected seed voxels and their subsequent recombination into a single scene [S1, unofficial].

## Sources
[S1] Efficient and Effective Volume Visualization with Enhanced Isosurface Rendering, https://doi.org/10.48550/arxiv.1202.5360, fetched 2026-10-26 (unofficial)
[S2] Speeding Up Isosurfacing: The Matryoshka Algorithm, https://doi.org/10.2312/localchapterevents/tpcg/tpcg07/097-105, fetched 2026-10-26 (unofficial)
