# Parallax Occlusion Mapping

Also called: POM, Voxel Displacement Renderer

## Overview
Parallax Occlusion Mapping (POM) is a technique performed after rasterizing brick bounding boxes to reveal Signed Distance Field (SDF) iso-surfaces within each brick, providing depth detail without the computational cost of full raymarching [S1, unofficial]. In the context of the Voxel Displacement Renderer, it is a real-time rendering method that applies voxel-scale surface details to conventional low-poly triangle meshes using displacement maps, producing a retro 3D aesthetic without converting the entire scene into a voxel grid [S2, unofficial]. Unlike conventional displacement mapping, which struggles with hard edges and requires high polygon counts, this method produces voxel-like results even along sharp edges of the original mesh [S2, unofficial]. It differs from standard POM by physically changing the silhouette and geometry, thereby avoiding the illusion breakdown at object edges that plagues texture-based parallax techniques [S2, unofficial]. It also avoids the high-curvature struggles of shell mapping [S2, unofficial] and the hard-edge limitations of multiple flat shaded opaque isosurfaces [1498-multiple-flat-shaded-opaque-isosurfaces.md].

## How it works
The method operates in two distinct phases: a CPU-based pre-processing stage and a GPU-based rendering stage.

### Inputs and Outputs
**Inputs:**
*   Conventional low-poly triangle meshes with shading normals [S2, unofficial].
*   Albedo maps and displacement maps (height fields) [S2, unofficial].
*   SDF brick data [S1, unofficial].

**Outputs:**
*   Rasterized geometry with voxel-scale displacement [S2, unofficial].
*   Anti-aliased SDF iso-surface representation [S1, unofficial].

### Data Structures
1.  **Displacement Map:** A texture where rescaled height values represent the number of voxels inward or outward to move the surface [S2, unofficial].
2.  **Normal Map:** Generated from the exact (non-quantized) height values of the displacement map to allow features less than a voxel tall to affect lighting [S2, unofficial].
3.  **Geometry Data:** Pre-processed mesh data loaded onto the GPU, including information about sharp edges and smooth surfaces derived from shading normals [S2, unofficial].
4.  **Bounding Boxes:** For SDF bricks, bounding boxes are adjusted to maintain a constant screen-space size [S1, unofficial].

### Steps
1.  **Pre-processing (CPU):**
    *   Convert triangle meshes and displacement map information into geometry data for the GPU [S2, unofficial].
    *   This conversion process can be baked to disk [S2, unofficial].
    *   Generate normal maps from the displacement textures [S2, unofficial].
    *   This generation step is computationally slow and should be baked [S2, unofficial].
    *   Identify sharp edges and smooth regions using the input mesh's shading normals [S2, unofficial].
2.  **Rendering (GPU):**
    *   Draw the voxel-displacement geometry using the pre-processed mesh and texture state [S2, unofficial].
    *   For SDF bricks, rasterize the bounding boxes of the bricks [S1, unofficial].
    *   Displace vertices to the nearest whole number of voxels based on the displacement map [S2, unofficial].
    *   Use the pre-computed normal maps for shading [S2, unofficial].
    *   The renderer performs extra work for sharp edges to ensure correct lighting transitions [S2, unofficial].
    *   If used with SDF bricks, perform parallax occlusion mapping after rasterization to reveal the iso-surface within each brick [S1, unofficial].

### Formulas
The displacement magnitude $d$ in voxels is calculated from the exact height $h$ and a scale factor $s$:
$$d = \text{round}(h \cdot s)$$
The normal map $\mathbf{n}$ is computed directly from the exact height field without quantization to preserve sub-voxel lighting detail [S2, unofficial].

### Parameters
*   **Bounding Box Dimensions:** Adjusted to maintain a constant screen-space size to ensure appropriate filtering of distance field data for anti-aliasing [S1, unofficial].
*   **Displacement Units:** The rescaled height values in the displacement map define the magnitude of displacement in voxel units [S2, unofficial].
*   **Mesh Normals:** Input meshes must include shading normals to distinguish between smoothly curving surfaces and sharp edges [S2, unofficial].

### Edge Cases and Pitfalls
*   **Sharp Edges:** The renderer must handle sharp edges differently from smooth surfaces to maintain visual fidelity [S2, unofficial].
*   **Precision:** While geometry is quantized to whole voxels, lighting relies on exact height values, requiring high-precision normal map generation [S2, unofficial].
*   **Performance:** Normal map generation is computationally expensive and must be pre-computed [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_mesh(mesh, displacement_map):
    """CPU pre-processing phase."""
    normal_map = compute_gradient_normals(displacement_map)
    sharp_edges = detect_sharp_edges(mesh.shading_normals)
    return {
        'vertices': mesh.vertices,
        'indices': mesh.indices,
        'normal_map': normal_map,
        'sharp_edges': sharp_edges,
        'scale': 1.0
    }

def compute_gradient_normals(height_field):
    """[G] Standard gradient computation for normal maps."""
    h = height_field
    rows, cols = len(h), len(h[0])
    normals = [[None]*cols for _ in range(rows)]
    for y in range(rows):
        for x in range(cols):
            dx = h[y][x+1] - h[y][x-1] if 0 < x < cols-1 else 0.0
            dy = h[y+1][x] - h[y-1][x] if 0 < y < rows-1 else 0.0
            normals[y][x] = normalize((-dx, -dy, 2.0))
    return normals

def normalize(v):
    """[G] Standard vector normalization."""
    l = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/l, v[1]/l, v[2]/l)

def detect_sharp_edges(normals, threshold=0.9):
    """[G] Standard sharp edge detection based on normal divergence."""
    sharp = set()
    for i in range(len(normals)-1):
        if dot(normals[i], normals[i+1]) < threshold:
            sharp.add(i)
    return sharp

def dot(a, b):
    """[G] Standard dot product."""
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def render(geometry_data, albedo_map, camera):
    """GPU rendering phase."""
    framebuffer = [[None for _ in range(camera.width)] for _ in range(camera.height)]
    pixels = rasterize(geometry_data['vertices'], geometry_data['indices'])
    for pixel in pixels:
        height = sample_texture(geometry_data['displacement_map'], pixel.uv)
        voxel_disp = round(height * geometry_data['scale'])
        displaced_pos = pixel.position + voxel_disp * pixel.normal
        normal = sample_texture(geometry_data['normal_map'], pixel.uv)
        if pixel.index in geometry_data['sharp_edges']:
            # Sources do not specify implementation details.
            normal = correct_sharp_normal(normal, geometry_data)
        color = shade(displaced_pos, normal, albedo_map, camera)
        framebuffer[pixel.y][pixel.x] = color
    return framebuffer

def rasterize(vertices, indices):
    """Sources do not specify implementation details."""
    return []

def sample_texture(tex, uv):
    """Sources do not specify implementation details."""
    return 0.0

def correct_sharp_normal(n, data):
    """Sources do not specify implementation details."""
    return n

def shade(pos, n, albedo, cam):
    """Sources do not specify implementation details."""
    return (1.0, 1.0, 1.0)
```

## Subtopics

### SDF Brick Rendering
Uses POM to reveal SDF iso-surfaces within rasterized bricks, avoiding raymarching [S1, unofficial].

### Voxel Displacement Renderer
Applies voxel-scale details to low-poly meshes, handling sharp edges better than conventional displacement mapping [S2, unofficial].

## Operating characteristics
*   **Performance:** On a Radeon RX 5700 XT, the demo renders at 1440p with frame times of 4 to 9 ms (250 to 110 FPS) [S2, unofficial]. On a Steam Deck OLED at native 800p, the sequence stays above 60 FPS, with many areas locked at 90 FPS [S2, unofficial].
*   **Pre-processing Time:** Converting the entire demo scene on a single thread takes half a second [S2, unofficial].
*   **Strengths:** Produces voxel-like results with sharp edges; avoids illusion breakdown at object edges; real-time performance on modern hardware [S2, unofficial].
*   **Limitations:** Requires pre-processing (baking) of normal maps and geometry; displacement is quantized to whole voxels for geometry, though lighting uses exact heights [S2, unofficial].
*   **When to Use:** When a retro 3D voxel aesthetic is desired from low-poly assets, or when SDF bricks need efficient depth rendering without raymarching [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When dynamic, per-frame normal map generation is required, as the sources state this is a slow pre-processing phase that must be baked [S2, unofficial].

## Background
The technique was used in the game *Dreams* (Evans, 2015) for rendering SDF bricks [S1, unofficial]. A standalone implementation, the Voxel Displacement Renderer, was developed by Daniel Schroeder and documented in May 2024 [S2, unofficial]. It is implemented as a C++/Vulkan project, with assets authored as albedo and displacement maps, and meshes exported as OBJ files from Blender [S2, unofficial].

## Sources
[S1] Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
[S2] Voxel Displacement Renderer — Modernizing the Retro 3D ..., https://blog.danielschroeder.me/blog/voxel-displacement-modernizing-retro-3d/, fetched 2026-10-29 (unofficial)
