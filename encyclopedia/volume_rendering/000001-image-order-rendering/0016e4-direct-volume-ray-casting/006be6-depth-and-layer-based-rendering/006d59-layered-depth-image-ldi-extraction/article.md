# Layered Depth Image (LDI) extraction

Also called: LDI extraction, Layered Depth Image (LDI)

## Overview
Layered Depth Image (LDI) extraction is a view-dependent method that reduces the traversal number to the scene depth complexity [S1, unofficial]. It achieves this by storing a sequence of RGB-D images along the line of sight originating from each spatial coordinate [S2]. It records the first front-facing surface intersecting the line of sight, the second intersection, and so forth until a maximum hit count is met [S2]. Unlike standard depth buffers, it decouples depth resolution from the number of layers and records occluded points, making it data-efficient and CNN-friendly [S2].

## How it works
**Inputs:**
- A 3D scene (meshes or volumes) [G].
- Camera parameters (position, orientation, intrinsics) [G].
- Maximum layer count $L_{max}$ (typically small, e.g., 5, for holographic applications [S2]).

**Outputs:**
- A stack of $L_{max}$ images, where each image $I_l$ at layer index $l$ contains the RGB color and depth $d_l$ of the $l$-th front-facing surface intersection for each pixel [S2].

**Data Structures:**
- **LDI Stack**: A 3D texture or array of 2D textures with dimensions $W \times H \times L_{max}$ [G].
- **Layer Index**: An integer $l \in [1, L_{max}]$ identifying the depth order [G].

**Steps:**
1. **Ray Casting**: For each pixel $(u, v)$ in the image plane, cast a ray $R(u,v)$ into the scene [G].
2. **Intersection Search**: Find all front-facing surface intersections along $R(u,v)$ [S2].
3. **Layer Assignment**: Sort the intersection distances as $d_1 < d_2 < \dots < d_k$ [G]. For each intersection $i$ where $1 \le i \le \min(k, L_{max})$, store the color $C_i$ and depth $d_i$ in the image at layer $i$ [S2]. If $k < L_{max}$, mark subsequent layers for this pixel as invalid or empty [G].
4. **Depth Peeling (Implementation Variant)**: Render the scene iteratively [S2]. In pass $l$, render only the surfaces that were not occluded by layers $1 \dots l-1$ [S2]. This iterative occlusion culling efficiently produces the LDI layers [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_ldi(scene, camera, L_max):
    W, H = camera.resolution
    ldi_stack = [None] * (L_max + 1)  # 1-indexed
    for l in range(1, L_max + 1):
        ldi_stack[l] = np.zeros((H, W, 4), dtype=np.float32)  # RGBA
    for v in range(H):
        for u in range(W):
            ray_dir = camera.unproject(u, v)
            intersections = scene.cast_ray(ray_dir)  # Returns list of (depth, color)
            intersections.sort(key=lambda x: x[0])
            for i, (d, c) in enumerate(intersections, start=1):
                if i > L_max:
                    break
                ldi_stack[i][v, u] = np.array([*c, d], dtype=np.float32)
    return ldi_stack
```

**Formulas:**
- Ray equation: $R(t) = O + t \cdot D$, where $O$ is the camera origin and $D$ is the direction [G].
- Depth storage: $I_l(u,v) = (C_{(u,v),l}, d_{(u,v),l})$ if an intersection exists at layer $l$; otherwise, undefined or null [G].

**Parameters:**
- $L_{max}$: Maximum number of layers. Sources suggest 5 layers are sufficient for close-to-ground-truth holograms [S2].

**Edge Cases and Pitfalls:**
- **Efficiency**: Requires downloading depth images from video memory and resorting depth lists pixel-by-pixel on the CPU, affecting efficiency based on volume resolution [S1, unofficial].
- **Valid Pixels**: The number of valid pixels rapidly decreases as the layer index increases, as fewer rays penetrate deep into the scene [S2].
- **Occlusion**: Unlike RGB-D images, LDI records occluded points, but unlike light fields, it avoids double-counting points across views without duplication detection [S2].

## Subtopics

### [Volumetric Depth Sprite (VDS)](23422-volumetric-depth-sprite-vds.md)
Volumetric Depth Sprite (VDS) is an image-based representation of a solid shape's volume, designed to enable fast, real-time point-in-volume tests and ray-marching operations on arbitrary 3D solids. It extends the Layered Depth Image (LDI) concept by storing depth values along viewing rays aligned to the negative z-axis within a 3D texture, effectively capturing layers of unique depth complexity. Unlike standard LDI extraction which focuses on view-dependent rendering, VDS is optimized for volumetric parity testing, allowing a point to be classified as inside or outside a volume by counting depth layer crossings.

## Operating characteristics
- **Time Complexity**: Depends on the number of intersections per ray and the implementation; depth peeling requires $L_{max}$ passes over the scene [G].
- **Memory Complexity**: $O(W \cdot H \cdot L_{max})$ for storing the LDI stack [G].
- **Performance**: Efficient for holographic rendering where a few layers suffice [S2]. However, CPU-side resorting of depth lists can be a bottleneck [S1, unofficial].
- **Strengths**: Fixed feature length independent of scene complexity (CNN-friendly) [S2]; exact depth recording decoupled from layer count [S2]; data-efficient [S2].
- **Limitations**: View-dependent; sensitive to model complexity; requires CPU-side processing for depth list resorting [S1, unofficial].

## Background
LDI is a classical image-based rendering technique originally developed for novel view synthesis [S2]. It has been adapted for holographic rendering applications [S2] and explored as an alternative to slicing-based voxelization [S1, unofficial].

## Sources
[S1] (PDF) Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
[S2] End-to-end learning of 3D phase-only holograms for holographic display, https://www.nature.com/articles/s41377-022-00894-6, fetched 2026-10-29
