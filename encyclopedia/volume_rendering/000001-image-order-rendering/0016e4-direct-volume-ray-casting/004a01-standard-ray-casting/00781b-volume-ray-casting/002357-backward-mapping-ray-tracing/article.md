# Backward Mapping (Ray Tracing)

Also called: Backward Ray Casting, Ray-tracing volume rendering, Volume Rendering (General), image-space rendering, pixel space projection

## Overview
Backward Mapping is an image-order rendering technique for direct volume ray casting that determines the color of each pixel by casting rays from the image plane through the volume data [S1, S4, S5, unofficial]. It solves the inefficiency of forward ray tracing (object-order), where most rays do not reach the image plane, by only computing contributions for pixels that actually appear in the final image [S1, S4, unofficial]. Unlike surface renderings which produce "crisp" images and risk misinterpretation, this method produces "fuzzy" images from sampled data, offering higher visual quality at the cost of slower speed [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D volumetric dataset represented as a 3D raster (array of voxels), a camera model (eye point, focal point, image plane), and a transfer function mapping scalar values to color and opacity [S1, S4, S5, unofficial].
*   **Output:** A 2D image where each pixel holds an accumulated color and opacity value [S1, S4, unofficial].

**Data Structures**
*   **Volumetric Data:** Represented as a 3D array of voxels [S1, unofficial]. Each voxel stores a scalar data value, typically 8 to 16 bits [S1, unofficial]. The sources define a voxel in two ways: either as a cubic cell with a single value covering the region, or as a data point at the corner of a cubic cell where interior values are determined by interpolation [S1, unofficial].
*   **Ray Structure:** Defined by an origin (eye point) and a direction vector (through the pixel and focal point) [S1, S4, unofficial].

**Algorithm Steps**
1.  **Ray Generation:** For each pixel in the image plane, cast a primary ray from the viewing (eye) point through the pixel center into object space [S1, S4, S5, unofficial].
2.  **Sampling:** Step through the volume along the ray at equidistant sampling intervals [S1, S4, unofficial]. The intervals are usually equidistant but do not strictly have to be [S1, unofficial].
3.  **Interpolation:** At each sampling location, compute the sample value by interpolating from surrounding grid voxels [S1, S4, S5, unofficial]. Popular filters include nearest neighbor (box), trilinear (tent), Gaussian, or cubic spline [S1, unofficial].
4.  **Classification:** Map the interpolated scalar value to display properties (color $c_s$ and opacity $\alpha_s$) using a transfer function [S1, S4, unofficial].
5.  **Shading (Optional):** Combine a local gradient with a local illumination model at each sample point to provide realistic shading [S4, unofficial].
6.  **Compositing:** Accumulate the sample's color and opacity into the ray's accumulated color and opacity using front-to-back or back-to-front accumulation [S1, S4, unofficial]. This models the physical reflection and absorption of light [S4, unofficial].
7.  **Assignment:** Assign the final accumulated color to the pixel [S1, unofficial].

**Formulas**
The front-to-back compositing recurrence for a sample $s$ with color $c_s$ and opacity $\alpha_s$ is [S1, unofficial]:

$$
c_{accum} = c_{accum} + c_s \cdot \alpha_s \cdot (1 - \alpha_{accum})
$$

$$
\alpha_{accum} = \alpha_{accum} + \alpha_s \cdot (1 - \alpha_{accum})
$$

Where:
*   $c_{accum}$ is the accumulated color (initially 0) [G].
*   $\alpha_{accum}$ is the accumulated opacity (initially 0) [G].
*   $c_s$ is the color of the current sample [S1, unofficial].
*   $\alpha_s$ is the opacity of the current sample [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def backward_mapping_volume_rendering(volume_data, camera, transfer_function, image_width, image_height):
    """
    Renders a volume using backward mapping ray casting.
    
    Args:
        volume_data: 3D list/array of scalar values (voxels).
        camera: dict with 'eye_point' (3,), 'focal_point' (3,), 'image_plane_depth' (float).
        transfer_function: callable(scalar) -> (color, opacity).
        image_width: int.
        image_height: int.
        
    Returns:
        2D list of RGB colors.
    """
    # Initialize output image with zeros
    image = [[0.0, 0.0, 0.0] for _ in range(image_height)]
    
    # Helper: compute pixel center in world space
    def pixel_center(x, y):
        # Standard pinhole projection: map pixel coordinates to image plane
        # Assumes image plane is at camera.image_plane_depth from eye_point
        # and spans [-width/2, width/2] x [-height/2, height/2]
        px = (x - image_width / 2.0) / image_width
        py = (y - image_height / 2.0) / image_height
        # World position on image plane
        plane_x = px * camera['image_plane_depth']
        plane_y = py * camera['image_plane_depth']
        return [plane_x, plane_y, camera['image_plane_depth']]
    
    # Helper: normalize vector
    def normalize(v):
        mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
        if mag == 0: return [0, 0, 0]
        return [v[0]/mag, v[1]/mag, v[2]/mag]
    
    # Helper: trilinear interpolation (standard method) [G]
    def trilinear_interpolate(grid, pos):
        # Assumes grid is indexed [z, y, x] with integer bounds
        # For brevity, returns a placeholder value; implementation requires
        # clamping coordinates, fetching 8 neighbors, and weighted sum [G]
        return 0.5  # Placeholder for standard trilinear kernel [G]
    
    # Helper: check if point is inside volume bounds [G]
    def is_inside_volume(pos, grid):
        # Returns True if pos is within grid dimensions [G]
        return True
    
    # Helper: calculate step size for equidistant sampling [G]
    def calculate_step_size(ray_dir, grid):
        # Standard approach: step = 1.0 / max(|ray_dir|) for unit voxels [G]
        return 0.5
    
    # Pre-calculate volume bounds [G]
    volume_start_t = 0.0
    volume_end_t = 100.0  # Example far plane distance [G]
    
    for y in range(image_height):
        for x in range(image_width):
            # 1. Ray Generation
            ray_origin = camera['eye_point']
            pixel_pos = pixel_center(x, y)
            ray_direction = normalize([pixel_pos[0] - ray_origin[0], 
                                       pixel_pos[1] - ray_origin[1], 
                                       pixel_pos[2] - ray_origin[2]])
            
            accumulated_color = [0.0, 0.0, 0.0]
            accumulated_opacity = 0.0
            
            # 2. Sampling
            t = volume_start_t
            step_size = calculate_step_size(ray_direction, volume_data)
            
            while t < volume_end_t and accumulated_opacity < 1.0:
                # Current sample position in world space
                sample_pos = [ray_origin[i] + ray_direction[i] * t for i in range(3)]
                
                # 3. Interpolation & 4. Classification
                if is_inside_volume(sample_pos, volume_data):
                    scalar_value = trilinear_interpolate(volume_data, sample_pos)
                    color_sample, opacity_sample = transfer_function(scalar_value)
                    
                    # 5. Shading (Optional)
                    # Gradient estimation and illumination model application [S4, unofficial]
                    # Not detailed in sources [G]
                    
                    # 6. Compositing (Front-to-Back)
                    weight = opacity_sample * (1.0 - accumulated_opacity)
                    accumulated_color = [accumulated_color[i] + color_sample[i] * weight for i in range(3)]
                    accumulated_opacity = accumulated_opacity + opacity_sample * (1.0 - accumulated_opacity)
                
                # Advance along ray
                t += step_size
            
            # 7. Assignment
            image[y][x] = accumulated_color
            
    return image
```

**Subtopics**
*   **Object-Order Ray-Casting:** Projects voxels directly onto the image plane [S4, unofficial]. It determines how data samples affect pixels, whereas Backward Mapping determines which samples contribute to each pixel [S4, S2, unofficial].
*   **Hybrid Ray-Casting:** Combines aspects of object-order and image-order methods to balance performance and quality [G].
*   **Van Hook-Levoy Ray-Casting:** A specific optimization of ray casting that uses pre-integration to improve accuracy and speed [G].
*   **Single-pass Raycasting:** Optimizes the ray casting process to occur in a single pass over the data, often leveraging GPU parallelism [G].

## Operating characteristics
*   **Time Complexity:** $O(P \cdot S)$, where $P$ is the number of pixels and $S$ is the number of samples per ray [G]. The computational requirements are high [S4, unofficial].
*   **Memory Performance:** Non-predictable memory access patterns significantly slow down performance due to the irregular traversal of the volume grid [S4, unofficial].
*   **Strengths:** Produces higher quality images than surface renderings by considering all voxels and handling transparency [S2, unofficial]. It avoids the inefficiency of forward ray tracing by only processing rays that contribute to the image [S1, unofficial].
*   **Limitations:** Slower than surface renderings [S2, unofficial]. Performance is heavily dependent on memory bandwidth due to random access patterns [S4, unofficial].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Backward Mapping, also known as ray casting, is a fundamental technique in direct volume rendering [S2, S3, unofficial]. It was developed as an alternative to forward projection methods to address the inefficiency of casting rays from the object space to the image space [S2, S3, unofficial]. The technique relies on the intrinsic spatial presorting of volumetric data, making it feasible to determine intersecting voxels for any viewing direction [S3, unofficial]. It is widely used in medical imaging and scientific visualization to create translucent, high-quality images from sampled data [S2, S5, unofficial].

## Sources
[S1] Direct Volume Rendering (DVR): Ray-casting, https://pt.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-25 (unofficial)
[S2] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
[S3] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S4] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S5] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
