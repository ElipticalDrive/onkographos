# Template-Based Volume Viewing


## Overview
Template-Based Volume Viewing is a ray-grid traversal technique for parallel projection that exploits inter-ray coherence by precomputing a single sequence of voxel increments (a template) and reusing it for all rays, thereby avoiding per-ray line algorithm activation [S1]. It solves the discretization errors and performance overhead inherent in naive per-ray traversal, where varying initial positions cause voxels to be skipped or visited multiple times [S1]. Unlike siblings that recompute traversal logic per ray, this method ensures all rays share the same form regardless of length, distributing discretization error uniformly [S1].

## How it works
**Inputs and Outputs**
*   **Input:** Volume data (typically binary for the discrete line approach [S1]), camera parameters defining a parallel projection, and the volume bounding box [S1].
*   **Output:** A rendered image where each pixel is computed by tracing a ray through the volume using the precomputed template [S1].

**Data Structures**
*   **Ray Template:** A fixed sequence of integer increments $(\Delta x, \Delta y, \Delta z)$ representing the path through the voxel grid [S1].
*   **Base Plane:** A 2D grid parallel to one of the volume faces, used to map screen pixels to the template indices [S1].

**Algorithm Steps**
1.  **Determine the Base Plane:** Select a plane parallel to one of the volume faces to serve as the template placement surface, guaranteeing a complete and uniform tessellation of the volume [S1].
2.  **Compute Projection Extent:** Calculate the size of the projection plane required to cover the volume from the parallel projection viewpoint [S1].
3.  **Compute Parallel Ray Template:** Generate a single 3D line-voxelization path using either a 6-line or 26-line algorithm [S1]. The 6-line algorithm visits more voxels (up to twice as many as the 26-line maximum) [S1]. The 26-line algorithm visits fewer voxels and uniformly samples the space [S1]. Store the sequence of voxel increments for this path [S1].
4.  **Ray Casting:** For each pixel, map the pixel coordinate to the corresponding position on the Base Plane [S1]. Retrieve the precomputed Ray Template [S1]. Traverse the volume by applying the template increments sequentially to the current voxel index [S1]. Accumulate color/opacity along the path [G].
5.  **2D Mapping:** Map the results from the Base Plane coordinates to the final screen plane coordinates [S1].

**Formulas and Parameters**
*   **Discrete vs. Continuous Line:** The method supports discrete line tracing (constant interpolation) and continuous line tracing (multiple samples per voxel, higher-order interpolation) [S1].
*   **Data Type Constraint:** The discrete line approach is valid only for binary data; using synthetic object voxelization with the continuous approach may yield incorrect results [S1].
*   **Round Error Handling:** A critical pitfall is that the entry point to the volume is calculated in floating point, but the discrete line algorithm is activated from the initial integer point of the grid [S1]. The template-based approach mitigates this by ensuring all rays follow the same integer-based increment sequence, eliminating the need to reactivate the line algorithm for every ray [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def template_based_volume_rendering(volume, camera_params):
    # Step 1: Determine Base Plane
    # Select a face parallel to the projection direction (e.g., z=0)
    base_plane_z = 0
    
    # Step 2: Compute Projection Extent
    # Determine the bounding box of the volume in the base plane's coordinate system
    min_x, max_x = volume.bounding_box.min.x, volume.bounding_box.max.x
    min_y, max_y = volume.bounding_box.min.y, volume.bounding_box.max.y
    min_z, max_z = volume.bounding_box.min.z, volume.bounding_box.max.z
    
    # Step 3: Compute Parallel Ray Template
    # Choose between 6-line or 26-line algorithm
    # 26-line is preferred for fewer voxel visits and uniform sampling
    traversal_algorithm = "26-line"
    template = generate_line_voxelization_template(traversal_algorithm)
    
    # Step 4: Ray Casting
    image = create_empty_image(camera_params.image_width, camera_params.image_height)
    
    for y in range(camera_params.image_height):
        for x in range(camera_params.image_width):
            # Map pixel to base plane
            base_pos = map_pixel_to_base_plane(x, y, base_plane_z, min_x, max_x, min_y, max_y, camera_params)
            
            # Initialize ray state
            current_voxel = base_pos
            accumulated_color = (0.0, 0.0, 0.0, 0.0)
            
            # Trace using precomputed template
            for dx, dy, dz in template:
                # Apply increment
                current_voxel = (current_voxel[0] + dx, 
                                 current_voxel[1] + dy, 
                                 current_voxel[2] + dz)
                
                # Check if voxel is within volume bounds
                if not is_inside_volume(current_voxel, min_x, max_x, min_y, max_y, min_z, max_z):
                    break
                
                # Sample volume data
                density = volume.sample(current_voxel)
                
                # Accumulate (simplified constant interpolation for discrete case)
                accumulated_color = accumulate_color(accumulated_color, density)
            
            image.set_pixel(x, y, accumulated_color)
            
    return image

def generate_line_voxelization_template(algorithm):
    # Returns a list of (dx, dy, dz) increments based on the chosen algorithm
    if algorithm == "26-line":
        steps = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    steps.append((dx, dy, dz))
        return steps
    elif algorithm == "6-line":
        return [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    return []

def map_pixel_to_base_plane(x, y, z, min_x, max_x, min_y, max_y, camera_params):
    # Maps screen coordinates to volume grid coordinates on the base plane
    voxel_x = min_x + int(x * (max_x - min_x) / camera_params.image_width)
    voxel_y = min_y + int(y * (max_y - min_y) / camera_params.image_height)
    return (voxel_x, voxel_y, z)

def is_inside_volume(voxel, min_x, max_x, min_y, max_y, min_z, max_z):
    return min_x <= voxel[0] <= max_x and min_y <= voxel[1] <= max_y and min_z <= voxel[2] <= max_z

def accumulate_color(color, density):
    # Front-to-back compositing with constant interpolation
    alpha = density
    new_color = (color[0] + (1 - color[3]) * density * 255,
                 color[1] + (1 - color[3]) * density * 255,
                 color[2] + (1 - color[3]) * density * 255,
                 color[3] + (1 - color[3]) * density)
    return new_color

def create_empty_image(width, height):
    return [[(0.0, 0.0, 0.0, 0.0) for _ in range(height)] for _ in range(width)]
```

## Subtopics

### Integer-based Amanatides and Woo Voxel Traversal
Uses integer arithmetic to avoid floating-point division per step but still computes traversal per ray [G]. Choose when per-ray precision is needed without template overhead [G]. [Link](4246-integer-based-amanatides-and-woo-voxel-traversal.md)

### Voxel Traversal with Rounding Error Correction
Addresses precision issues in standard DDA [G]. Choose when floating-point errors in entry points are critical [G]. [Link](6207-voxel-traversal-with-rounding-error-correction.md)

### Liu Extension of Bresenham
An extension of Bresenham's algorithm for 3D [G]. Choose for specific line-drawing optimizations [G]. [Link](12811-liu-extension-of-bresenham.md)

### Zalik et al. Algorithm
Optimized voxel traversal [G]. Choose for general-purpose high-performance traversal [G]. [Link](12816-zalik-et-al-algorithm.md)

### BCC/FCC Ray Tracing
Uses Body-Centered Cubic or Face-Centered Cubic lattices [G]. Choose for better isotropic sampling [G]. [Link](13311-bcc-fcc-ray-tracing.md)

## Operating characteristics
*   **Time Complexity:** $O(N \cdot L)$, where $N$ is the number of rays (pixels) and $L$ is the length of the ray template (volume depth) [G]. The per-ray cost is reduced to simple addition and lookup [G].
*   **Memory Complexity:** $O(L)$ for storing the ray template [G]. The base plane requires $O(W \cdot H)$ memory [G].
*   **Performance:** On average, this method is 2 times faster than using a standard 26-line algorithm [S1]. The performance gain grows with the number of rays traced [S1].
*   **Strengths:** Eliminates per-ray algorithm activation overhead; ensures uniform discretization error distribution; avoids skipping or double-visiting voxels caused by naive per-ray traversal [S1].
*   **Limitations:** Only applicable to parallel projection; discrete line approach is restricted to binary data [S1]; requires precomputation of the template [S1].
*   **When to Use:** Parallel projection volume rendering with large images where inter-ray coherence is high [S1].
*   **When Not to Use:** Perspective projection (rays are not parallel); non-binary data requiring continuous interpolation with the discrete line method (may yield wrong results) [S1].

## Background
Template-Based Volume Viewing was developed by A. Kaeli et al. (noted as YaKa in source) and presented in 1998 as part of research on inter-ray coherency in volume rendering [S1]. It addresses the inefficiencies of naive ray casting by leveraging the redundancy in parallel ray paths [S1]. The method is a foundational technique in image-order rendering for parallel projections, preceding more advanced fast volume rendering techniques [S1].

## Sources
[S1] Template-Based Volume Viewing [#YaKa##1#], https://cg.tuwien.ac.at/studentwork/VisFoSe98/ak/FoSe_Notes/node45.html, fetched 2026-10-24
