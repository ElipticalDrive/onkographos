# PND3D Octree Rendering

Also called: PND3D

## Overview
PND3D is a volume rendering method that uses a standard 8-way octree with non-leaf nodes containing child and solid masks, visited in front-to-back depth-first order to enable occlusion culling [S1, unofficial]. It distinguishes itself by splitting the screen into large rectangular tiles determined by 3 vanishing points of the voxel grid projected to screen coordinates, allowing each tile to be rendered as an independent job starting from the root of the octree [S1, unofficial]. This approach facilitates multithread optimization and specific hardware-accelerated occlusion queries using bit arrays [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: a sparse voxel octree where non-leaf nodes are 64-bit structures, screen resolution, and camera parameters [S1, unofficial].
- Output: a rendered image [S1, unofficial].
- Intermediate Output: a 64-bit pixel buffer containing position and leaf node index [S1, unofficial].

**Data Structures:**
Non-leaf nodes are packed 64-bit structures with the following layout [S1, unofficial]:
- `chi` (char): child byte mask (1=has children, 0=pure air/solid) [S1, unofficial].
- `sol` (char): solid byte mask (1=pure solid, 0=not pure solid) [S1, unofficial].
- `mrk` (char): alignment padding [S1, unofficial].
- `mrk2` (char): alignment padding [S1, unofficial].
- `ind` (int): index pointer to the first child [S1, unofficial].

**Numbered Steps:**
1. **Tile Division:** Divide the screen into large rectangular tiles determined by 3 vanishing points of the voxel grid projected to screen coordinates [S1, unofficial].
2. **Bounding Box Calculation:** For each tile, calculate the bounding box of the cubes more quickly by using only 4 of the 8 vertices of a cube, which are known in advance based on the tile's position relative to the vanishing points [S1, unofficial].
3. **Tile Rendering Job:** Render each tile as an independent job, clipped to the tile like a viewport, starting from the root of the octree, allowing for multithread optimization [S1, unofficial].
4. **Occlusion Query:** For every non-leaf node containing some solid, perform an occlusion query on its projected bounding box [S1, unofficial].
   - If the width is larger than 32 pixels, assume it is visible and visit its children [S1, unofficial].
   - If the bounding box width is 32 pixels or less, use a bit array (cover buffer) with 1 bit per pixel to test if the region is fully occluded using an 'and' instruction [S1, unofficial].
   - If fully occluded, skip the node and its children [S1, unofficial].
5. **Leaf Node Processing:** For leaf nodes (solid surface voxels), visit each pixel of the bounding rectangle and perform 6 dot products in the inner loop using 2 'addps' and 2 'movmskps' instructions to determine if the pixel falls inside the projected cube (a 4- or 6-sided convex polygon) [S1, unofficial].
6. **First Pass (CPU):** Write a 64-bit pixel to the screen containing 12 bits x, 12 bits y, 12 bits z, and a 28-bit index to the leaf node holding surface voxel information [S1, unofficial].
7. **Second Pass (GPU):** The GPU receives the voxel position and a pointer to its surface structure, raytraces to the known cube, determines the face, and performs texture mapping with filters like bilinear and mip mapping [S1, unofficial].

**Formulas:**
- Pixel packing formula: $P = (x \ \& \ 0xFFF) \ | \ ((y \ \& \ 0xFFF) \ll 12) \ | \ ((z \ \& \ 0xFFF) \ll 24) \ | \ ((idx \ \& \ 0xFFFFFFF) \ll 36)$, where $x, y, z$ are 12-bit coordinates and $idx$ is the 28-bit leaf index [S1, unofficial].

**Parameters:**
- Occlusion query threshold: 32 pixels width [S1, unofficial].
- Nodes with projected bounding box width larger than this are assumed visible [S1, unofficial].
- Tile count: typically 16-48 tiles per screen [S1, unofficial].

**Edge Cases and Pitfalls:**
- Older ATI or Intel video cards may require overriding the default rendering mode with `/arbasm` for full GPU acceleration or `/cpu` for CPU-based emulation, which lacks trilinear filtering [S1, unofficial].
- Precision limits are imposed by the 12-bit coordinate storage in the 64-bit pixel format [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_tile(tile_id, screen_width, screen_height, root_node):
    # Divide screen into large rectangular tiles determined by 3 vanishing points projected to screen coordinates [S1, unofficial]
    tile_bounds = compute_tile_bounds(tile_id, screen_width, screen_height)
    # Calculate bounding box using 4 known vertices based on tile position relative to vanishing points [S1, unofficial]
    bbox = compute_bbox_4_vertices(tile_bounds)
    traverse_node(root_node, tile_bounds, bbox)

def traverse_node(node, tile_bounds, bbox):
    if not node.is_solid():
        return
    # Occlusion query on projected bounding box [S1, unofficial]
    if bbox.width > 32:
        visit_children(node, tile_bounds)
    else:
        # Use bit array (cover buffer) with 1 bit per pixel, test with 'and' instruction [S1, unofficial]
        if is_fully_occluded(tile_bounds, bbox):
            return
        visit_children(node, tile_bounds)

def visit_children(node, tile_bounds):
    for child in node.children:
        child_bbox = compute_child_bbox(child, tile_bounds)
        traverse_node(child, tile_bounds, child_bbox)

def process_leaf_node(leaf, tile_bounds):
    # Visit each pixel of the bounding rectangle [S1, unofficial]
    for pixel in leaf.bounding_rectangle_pixels:
        # Perform 6 dot products using 2 'addps' and 2 'movmskps' to check if pixel inside projected cube [S1, unofficial]
        if is_pixel_inside_cube(pixel, leaf):
            write_pixel(pixel.x, pixel.y, leaf.x, leaf.y, leaf.z, leaf.index)

def is_fully_occluded(tile_bounds, bbox):
    # Allocate cover buffer with 1 bit per pixel [S1, unofficial]
    cover_buffer = allocate_cover_buffer(tile_bounds)
    # Test if region is fully occluded using 'and' instruction [S1, unofficial]
    return cover_buffer.is_fully_zero()

def compute_tile_bounds(tile_id, screen_width, screen_height):
    # Not given in the sources. Implementation requires projecting 3 vanishing points to screen coordinates.
    return {"x": 0, "y": 0, "w": screen_width, "h": screen_height}

def compute_bbox_4_vertices(bounds):
    # Not given in the sources. Implementation requires selecting 4 cube vertices based on tile position relative to vanishing points.
    return {"x": bounds["x"], "y": bounds["y"], "w": bounds["w"], "h": bounds["h"]}

def compute_child_bbox(child, tile_bounds):
    # Not given in the sources. Implementation requires projecting child node bounds to screen space.
    return {"x": 0, "y": 0, "w": 16, "h": 16}

def is_pixel_inside_cube(pixel, leaf):
    # Not given in the sources. Implementation requires 6 dot products and 2 'addps'/'movmskps' instructions for convex polygon test.
    return True

def allocate_cover_buffer(bounds):
    # Not given in the sources. Implementation requires allocating a bit array with 1 bit per pixel.
    return {"is_fully_zero": lambda: False}

def write_pixel(px, py, x, y, z, index):
    pixel_val = (x & 0xFFF) | ((y & 0xFFF) << 12) | ((z & 0xFFF) << 24) | ((index & 0xFFFFFFF) << 36)
    return pixel_val
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Multithread optimization through independent tile rendering; efficient occlusion culling using bit arrays for small bounding boxes; fast bounding box calculation using 4 vertices [S1, unofficial].
- **Limitations:** Leaf node processing uses specific hardware instructions ('addps', 'movmskps') for the inner loop dot products; older ATI or Intel video cards may require overriding the default rendering mode [S1, unofficial].
- **When to use:** When multithread optimization is desired and hardware supports the required instructions [G].
- **When not to use:** When using older ATI or Intel video cards without override, or when highest quality texture-mapping (trilinear filtering) is required on CPU-based emulation [S1, unofficial].

## Background
PND3D was developed by Ken Silverman [S1, unofficial]. It is used for volume rendering with sparse voxel octrees [S1, unofficial]. The engine is available under a non-commercial license [S1, unofficial].

## Sources
[S1] gpdaniels/pnd3d, https://github.com/gpdaniels/pnd3d, fetched 2026-10-27 (unofficial)
