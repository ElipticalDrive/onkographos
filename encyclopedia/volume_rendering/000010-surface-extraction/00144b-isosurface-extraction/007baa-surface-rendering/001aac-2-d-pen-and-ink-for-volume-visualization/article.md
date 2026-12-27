# 2+D Pen-and-Ink for Volume Visualization

Also called: 2+D Pen-and-Ink Rendering, 3D Pen-and-Ink Rendering, Treavett and Chen 2+D method, Treavett and Chen method

## Overview
2+D Pen-and-Ink Rendering is a non-photorealistic volume visualization technique that generates 2D strokes based on 3D geometric information associated with the original volume data [S1, S2, unofficial]. It treats isosurfaces as opaque objects to generate intermediate image buffers (G-buffers) containing properties such as depth, normals, and curvature, which are then processed by image-space filters to synthesize a final pen-and-ink style image [S1, S2, unofficial]. Unlike pure 3D stroke methods that project volumetric textures, this approach decouples the geometric analysis from the stylistic rendering, allowing for complex sketch-like effects like outlines and interior hatching [S2, unofficial]. It is distinguished from its siblings by its reliance on post-processing image buffers rather than direct texture mapping or ray-marching for stroke generation [S1, S2, unofficial].

## How it works
The method operates in two distinct phases: Object Space (buffer generation) and Image Space (filter application) [S2, unofficial].

### Inputs and Outputs
*   **Input:** A scalar volume dataset $V$ and a target isovalue $I$ (threshold for surface extraction) [S1, S2, unofficial].
*   **Output:** A 2D raster image representing the volume in a pen-and-ink style.

### Data Structures
1.  **Isosurface Mesh:** A polygonal mesh $M$ extracted from $V$ using an isosurface extraction algorithm [S1, unofficial].
2.  **Image Buffers (G-Buffers):** A set of 2D arrays aligned with the image plane, storing per-pixel values:
    *   $D(x,y)$: Depth (distance from image plane).
    *   $N(x,y)$: Surface normal vector.
    *   $H(x,y)$: Horizontal curvature.
    *   $V(x,y)$: Vertical curvature.
    *   $L(x,y)$: Lighting intensity [S2, unofficial].

### Parameters
*   **Isovalue $I$:** Threshold for surface extraction.
*   **Noise Level:** Amplitude of pre-computed noise lattices added to stroke parameters to reduce artificial perfection [S2, unofficial].
*   **Stroke Density/Width:** Controlled by texture parameters or filter thresholds [S2, unofficial].

### Steps
1.  **Isosurface Extraction:** Extract the isosurface mesh $M$ from the volume dataset $V$ at isovalue $I$ [S1, unofficial].
2.  **Object Space Rendering (Buffer Generation):** Render the mesh $M$ as an opaque object to populate the image buffers [S1, S2, unofficial]. For each pixel $(x,y)$ in the image plane, determine the visible surface point $p$ on $M$, compute depth $D(x,y)$ from the camera to $p$, compute normal $N(x,y)$ at $p$, compute horizontal curvature $H(x,y)$ and vertical curvature $V(x,y)$ at $p$, and compute lighting intensity $L(x,y)$ at $p$ using a traditional illumination model [S2, unofficial]. Pass all necessary 3D information relevant to image synthesis into these image buffers [S2, unofficial].
3.  **Image Space Filtering:** Apply pen-and-ink filters to the image buffers to synthesize the NPR image [S2, unofficial].
    *   **Outline Filter:** Determines pixel values according to distance information from the depth buffer [S2, unofficial].
    *   **Interior Shading Filter:** Generates sketch drawings inside the boundary [S2, unofficial].
    *   **Noise Integration:** To avoid unnatural effects from dense textures and lower the degree of artificial perfection, add noise. Use pre-computed noise lattices instead of run-time random number generators to maintain coherence in animations [S2, unofficial].
    *   **Final Composition:** Combine the outputs of the outline and interior filters into a final image [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_2d_pen_and_ink(volume, isovalue, camera, light_source):
    # Step 1: Extract Isosurface
    # [G] Standard isosurface extraction (e.g., Marching Cubes)
    mesh = extract_isosurface(volume, isovalue)
    
    # Step 2: Generate Image Buffers (Object Space)
    width, height = camera.resolution
    depth_buffer = [[0.0] * width for _ in range(height)]
    normal_buffer = [[[0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    h_curv_buffer = [[0.0] * width for _ in range(height)]
    v_curv_buffer = [[0.0] * width for _ in range(height)]
    lighting_buffer = [[0.0] * width for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            ray = camera.generate_ray(x, y)
            hit = mesh.ray_intersect(ray)
            if hit is not None:
                p, normal, h_curv, v_curv = hit.point, hit.normal, hit.h_curvature, hit.v_curvature
                depth_buffer[y][x] = hit.distance
                normal_buffer[y][x] = normal
                h_curv_buffer[y][x] = h_curv
                v_curv_buffer[y][x] = v_curv
                lighting_buffer[y][x] = compute_phong_lighting(p, normal, light_source, camera)
            else:
                depth_buffer[y][x] = float('inf')

    # Step 3: Apply Pen-and-Ink Filters (Image Space)
    final_image = [[[0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    noise_lattice = generate_noise_lattice(width, height)
    
    for y in range(height):
        for x in range(width):
            if depth_buffer[y][x] == float('inf'):
                final_image[y][x] = [1.0, 1.0, 1.0]
                continue
            is_outline = check_outline(depth_buffer, x, y)
            shading = compute_shading(h_curv_buffer[y][x], v_curv_buffer[y][x], lighting_buffer[y][x], noise_lattice[y][x])
            if is_outline:
                final_image[y][x] = [0.0, 0.0, 0.0]
            elif shading > 0.5:
                final_image[y][x] = [0.0, 0.0, 0.0] * shading
            else:
                final_image[y][x] = [1.0, 1.0, 1.0]
    return final_image

def extract_isosurface(volume, isovalue):
    # [G] Standard Marching Cubes algorithm
    return Mesh()

def compute_phong_lighting(p, normal, light_source, camera):
    # [G] Standard Phong illumination model
    return 1.0

def generate_noise_lattice(width, height):
    # [G] Pre-computed noise lattice for animation coherence
    return [[0.0] * width for _ in range(height)]

def check_outline(depth_buffer, x, y):
    # [G] Compare depth with neighbors for discontinuity
    depth = depth_buffer[y][x]
    if depth == float('inf'): return False
    neighbors = [
        depth_buffer[y][x+1] if x+1 < len(depth_buffer[y]) else float('inf'),
        depth_buffer[y][x-1] if x-1 >= 0 else float('inf'),
        depth_buffer[y+1][x] if y+1 < len(depth_buffer) else float('inf'),
        depth_buffer[y-1][x] if y-1 >= 0 else float('inf')
    ]
    for n in neighbors:
        if n != float('inf') and abs(depth - n) > 0.1:
            return True
    return False

def compute_shading(h_curv, v_curv, lighting, noise):
    # [G] Combine curvature, lighting, and noise
    intensity = lighting * (1.0 + h_curv + v_curv) + noise
    return max(0.0, min(1.0, intensity))
```

### Edge Cases and Pitfalls
*   **Aliasing:** Hard transitions in textures (e.g., binary black/white rings) can lead to aliasing. Mitigate by adding grayscale to reduce intensity gradually along edges [S2, unofficial].
*   **Artificial Perfection:** Dense, regular textures can look unnatural. Add noise to lower the degree of artificial perfection [S2, unofficial].
*   **Animation Coherence:** Using run-time random number generators for noise can cause flickering. Use pre-computed noise lattices to maintain coherence [S2, unofficial].
*   **Parameter Tuning:** Tunable parameters often depend heavily on the exact voxel intensity values, requiring prior knowledge of the dataset [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Produces high-quality, artistic illustrations resembling hand-drawn sketches. Flexible control over style via image-space filters, as more information passed to buffers increases flexibility [S2, unofficial]. The paper shows compelling examples on datasets with complex geometry, though the authors' strong assertions regarding quality and cost-effectiveness lack supporting evidence [S1, unofficial].
*   **Limitations:** Lacks detailed specification on exact stroke generation algorithms, making reproducibility difficult [S1, unofficial]. Parameter tuning can be dataset-specific and non-trivial [S1, unofficial]. Not a true volume visualization technique in the sense of showing internal structure, but rather a surface-based artistic representation [S2, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The method was introduced by Treavett and Chen in 2000 [S1, S2, unofficial]. It is cited as the first application of pen-and-ink methods to volume visualization [S1, unofficial]. The approach is based on Non-Photorealistic Rendering (NPR) textures defined in 3D, which are then projected or filtered in image space [S2, unofficial]. It builds on the concept of G-buffers (image buffers storing geometric properties) popularized by Saito and Takahashi [S1, unofficial]. The technique has been applied to datasets such as CT scans to demonstrate its ability to produce compelling graphical illustrations [S1, S2, unofficial].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
