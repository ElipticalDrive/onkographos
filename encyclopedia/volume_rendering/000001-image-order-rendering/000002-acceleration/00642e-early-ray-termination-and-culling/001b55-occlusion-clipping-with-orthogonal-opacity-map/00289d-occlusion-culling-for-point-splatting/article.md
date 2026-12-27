# Occlusion Culling for Point Splatting

Also called: Lee '00 Occlusion Culling, Mueller '00 Occlusion Culling

## Overview
Occlusion culling for point splatting is a technique to save time by culling points that are occluded by opaque volume material in front of their footprint [S1, unofficial]. It builds on [Occlusion Clipping with Orthogonal Opacity Map](990-occlusion-clipping-with-orthogonal-opacity-map.md) by operating directly on the splatted point primitives rather than voxel sub-volumes [G]. It distinguishes itself from its siblings by using screen-space opacity accumulation (Mueller) or hierarchical spatial structures (Lee) to determine visibility, whereas [Hidden Volume Removal using Hierarchical Occlusion Maps](2624-hidden-volume-removal-using-hierarchical-occlusion-maps.md) and [Fine-Scale Occlusion Map Culling](13697-fine-scale-occlusion-map-culling.md) operate on voxel hierarchies or finer-scale maps [G].

## How it works
**Inputs and Outputs:**
*   Input: A set of volume points (or octree nodes containing points), camera parameters, and an initial opacity/visibility map [S1, unofficial].
*   Output: A subset of points to be rasterized (splatted) and an updated opacity/visibility map [S1, unofficial].

**Data Structures:**
*   **Opacity Map:** A 2D array of size $W \times H$ (image resolution), storing accumulated opacity values [S1, unofficial].
*   **Octree:** A hierarchical structure organizing points in 3D space, where each node has a bounding box and a list of child nodes or leaf points [S1, unofficial].
*   **Visibility Map (Quadtree):** A hierarchical structure corresponding to the opacity map, used for fast hierarchical culling [S1, unofficial].

**Method Steps:**

1.  **Front-to-Back Rendering Setup:** Ensure points are sorted or rendered in front-to-back order to correctly accumulate opacity in the occlusion map [S1, unofficial].
2.  **Visibility Test (Mueller '00):** After compositing a point, convolve the current opacity image with a box filter sized to the projected footprint [S1, unofficial]. To check if a new point is occluded, check only the pixel in the convolved opacity map nearest to the projected center of the point's footprint [S1, unofficial]. If the value at this pixel is greater than a threshold, the entire footprint neighborhood is considered occluded, and the point is culled [S1, unofficial].
3.  **Visibility Test (Lee '00):** Maintain the points in an octree and maintain a visibility map in the form of a quadtree [S1, unofficial]. Check the projection of an octree node against the corresponding level of the visibility map quadtree [S1, unofficial]. Cull occluded octree nodes; subdivide if not occluded; rasterize points that fail the occlusion test [S1, unofficial]. Update the visibility map after rasterization [S1, unofficial].

**Pseudocode (Mueller '00 Variant):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_point_to_screen(position, image_width, image_height):
    # [G] Simplified perspective projection to normalized screen coordinates
    x, y, z = position
    if z <= 0: return None
    cx, cy = x / z, y / z
    return int(cx), int(cy)

def convolve_2d(image, kernel):
    # [G] Standard 2D convolution
    h, w = len(image), len(image[0])
    kh, kw = len(kernel), len(kernel[0])
    out = [[0.0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            val = 0.0
            for ki in range(kh):
                for kj in range(kw):
                    ni, nj = i - kh // 2 + ki, j - kw // 2 + kj
                    if 0 <= ni < h and 0 <= nj < w:
                        val += image[ni][nj] * kernel[ki][kj]
            out[i][j] = val
    return out

def occlusion_culling_mueller(points, image_width, image_height, footprint_radius, opacity_threshold):
    # Initialize opacity map
    opacity_map = [[0.0] * image_width for _ in range(image_height)]
    
    # Box filter kernel matching the projected footprint size
    kernel_size = 2 * footprint_radius + 1
    kernel = [[1.0 / (kernel_size ** 2)] * kernel_size for _ in range(kernel_size)]
    
    visible_points = []
    
    for point in points:
        # Project point center to screen coordinates
        coords = project_point_to_screen(point.position, image_width, image_height)
        if coords is None: continue
        cx, cy = coords
        
        # Check bounds
        if not (0 <= cx < image_width and 0 <= cy < image_height):
            continue
            
        # Check occlusion: Mueller's method uses a convolved opacity map.
        # If the pixel value in the convolved map at the projected center > threshold,
        # the entire footprint neighborhood is > threshold, so cull.
        if opacity_map[cy][cx] >= opacity_threshold:
            continue # Cull point
            
        # Point is visible: rasterize it
        visible_points.append(point)
        # Compositing: add point's opacity to the map
        for dy in range(-footprint_radius, footprint_radius + 1):
            for dx in range(-footprint_radius, footprint_radius + 1):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < image_height and 0 <= nx < image_width:
                    opacity_map[ny][nx] += point.opacity * point.weight # [G] Standard splat accumulation
        
        # After compositing, convolve the opacity image with a box filter sized to the projected footprint
        # [G] Full convolution is O(W*H*K^2), but here we update incrementally for pseudocode clarity.
        # In practice, this step is optimized or applied periodically.
        opacity_map = convolve_2d(opacity_map, kernel)
            
    return visible_points
```

**Pseudocode (Lee '00 Variant):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_bbox_to_screen(bbox):
    # [G] Project 3D bounding box corners to 2D screen coordinates and compute bounding rectangle
    corners = [
        (bbox.min_x / bbox.min_z, bbox.min_y / bbox.min_z),
        (bbox.max_x / bbox.max_z, bbox.max_y / bbox.max_z)
    ]
    return (min(c[0] for c in corners), min(c[1] for c in corners), 
            max(c[0] for c in corners), max(c[1] for c in corners))

def is_fully_occluded(screen_bbox, quad_node):
    # [G] Check if screen_bbox is completely covered by opaque regions in quad_node
    # Quadtree nodes store accumulated opacity or occlusion flags
    return screen_bbox[0] >= quad_node.occlusion_x and \
           screen_bbox[1] >= quad_node.occlusion_y and \
           screen_bbox[2] <= quad_node.occlusion_x + quad_node.width and \
           screen_bbox[3] <= quad_node.occlusion_y + quad_node.height and \
           quad_node.is_fully_occluded

def rasterize_point(point, opacity_map, footprint_radius):
    cx, cy = point.position[0] / point.position[2], point.position[1] / point.position[2] # [G] Simplified projection
    for dy in range(-footprint_radius, footprint_radius + 1):
        for dx in range(-footprint_radius, footprint_radius + 1):
            ny, nx = int(cy) + dy, int(cx) + dx
            if 0 <= ny < len(opacity_map) and 0 <= nx < len(opacity_map[0]):
                opacity_map[ny][nx] += point.opacity * point.weight

def update_visibility_map(screen_bbox, quad_node):
    # [G] Mark quadtree node as fully occluded if screen_bbox is covered
    quad_node.is_fully_occluded = True

def occlusion_culling_lee(octree, visibility_quadtree, image_width, image_height):
    visible_points = []
    
    def traverse_node(node, quad_node):
        screen_bbox = project_bbox_to_screen(node.bounding_box)
        
        if is_fully_occluded(screen_bbox, quad_node):
            return # Cull entire node
            
        if node.is_leaf():
            for point in node.points:
                visible_points.append(point)
                # Rasterize point (update opacity/visibility map)
                rasterize_point(point, visibility_quadtree.opacity_map, 1) # [G] Footprint radius assumed 1 for brevity
            # Update visibility map
            update_visibility_map(screen_bbox, quad_node)
        else:
            for child, child_quad in zip(node.children, quad_node.children):
                traverse_node(child, child_quad)
                
    traverse_node(octree.root, visibility_quadtree.root)
    return visible_points
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point errors in projection or opacity accumulation can lead to incorrect culling [G].
*   **Boundaries:** Points near the edge of the screen or volume may have partial footprints outside the image bounds [G].
*   **Threshold Selection:** The opacity threshold for culling must be chosen carefully to balance performance and visual quality [G]. Too high a threshold may cull visible points; too low may fail to cull occluded ones [G].
*   **Convolution Cost:** The Mueller method requires convolution, which can be expensive if not optimized [G].

## Subtopics

### [Hidden Surface Rejection and Hole Filling](21218-hidden-surface-rejection-and-hole-filling.md)
Hidden Surface Rejection and Hole Filling is a post-processing technique applied to point-splatted volume renderings to improve visual quality by removing occluded points and filling the resulting gaps with surviving data. It distinguishes itself from standard alpha blending by explicitly discarding points deemed occluded by closer neighbors in screen space, followed by a recursive expansion of valid pixels to eliminate holes, thereby creating a solid appearance from sparse point clouds.

### Z-buffer Occlusion Culling
Z-buffer Occlusion Culling is a visibility approximation technique to avoid updating descriptors of occluded points, reducing computational cost and improving training efficiency [S2]. It constructs a Z-buffer using the nearest rasterization scheme, reserving only the points with the lowest Z-value at each pixel position [S2].

## Operating characteristics
*   **Time Complexity:** Depends on the variant. Mueller's method is $O(N)$ for culling checks if convolution is optimized, but convolution itself is $O(W \cdot H \cdot K^2)$ where $K$ is footprint size [G]. Lee's method is $O(N)$ in the best case (all culled) but can be $O(N \log N)$ or worse depending on tree depth and subdivision [G].
*   **Memory Complexity:** $O(W \cdot H)$ for the opacity map [G]. Lee's method requires additional memory for the octree and quadtree structures [G].
*   **Performance:** Significant speedup when a large portion of the volume is occluded. Performance degrades when the volume is sparse or transparent [G].
*   **Strengths:** Simple to implement (Mueller), hierarchical culling is efficient for large datasets (Lee) [G].
*   **Limitations:** Approximate culling may lead to visual artifacts if not handled carefully. Convolution can be costly [G].

## Background
The technique was introduced by Mueller et al. in 2000 and Lee et al. in 2000 for accelerating point-based volume rendering [S1, unofficial]. It addresses the computational bottleneck of rasterizing large numbers of points, many of which are occluded [S1, unofficial].

## Sources
[S1] Volumetric Points - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/teaching/cse616/volPts.pdf, fetched 2026-10-29 (unofficial)
[S2] READ: Large-Scale Neural Scene Rendering for Autonomous Driving, https://doi.org/10.1609/aaai.v37i2.25238, fetched 2026-10-29
