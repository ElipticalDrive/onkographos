# Multi-constraints-based projective texture mapping

Also called: 2.5D texture engine, Continuous space mapping for volume texturing, Multi-Image-Based Texture Mapping, Multi-constraint-based forward projection, Projective Texture Mapping for Volume Animation, Three-part texture mapping

## Overview
Multi-constraints-based projective texture mapping is a method for placing textures on iso-surfaces of volume datasets by projecting the surface onto a 2D intermediate template using a plenoptic surface, warping a texture image to align with user-defined key points, and rendering via ray-casting [S1]. It controls texture positions in 2D images or 3D space using a spatial transfer function, allowing different texture images to be mapped to different parts of a volume object [S2, unofficial]. Unlike traditional mesh-based mapping, it does not require filling topological holes, as regions with artefacts receive the same texture as their radial neighborhood [S1].

## How it works
The method operates in three distinct phases: template generation and texture warping (forward projection), rendering setup (inverse projection to plenoptic surface), and texture sampling (inverse projection to warped texture image) [S1].

### Inputs and Outputs
*   **Inputs**:
    *   Volume dataset $V$ [S1].
    *   Iso-surface $S$ identified within $V$ [S1].
    *   Source texture image(s) $I_{tex}$ [S1].
    *   Bounding shape $P$ (sphere, cylinder, or box) enclosing the volume [S1].
    *   Key points on the intermediate template $T$ and corresponding points on $I_{tex}$ [S1].
    *   Spatial transfer function $F_{trans}$ for controlling texture positions [S2, unofficial].
*   **Outputs**:
    *   Warped texture image $I_{warped}$ [S1].
    *   Ray-casted image with texture applied to $S$ [S1].

### Data Structures
*   **Intermediate Template $T$**: A 2D rectangular image of resolution $x_d \times y_d$ [S1].
*   **Plenoptic Surface $P$**: An implicit or explicit representation of the bounding shape (sphere, cylinder, box) [S1].
*   **Warped Texture Image $I_{warped}$**: A 2D image of the same resolution as $T$, containing the warped source texture [S1].
*   **Key Points**: A set of pairs $(t_i, i_i)$ where $t_i$ is a coordinate on $T$ and $i_i$ is a coordinate on $I_{tex}$ [S1].

### Parameters
*   **Projection Shape $P$**: Chosen heuristically to match the general shape of the object [S1].
*   **Template Resolution**: Chosen to be large enough for user interaction during key point identification [S1].
*   **Spatial Transfer Function**: Controls which voxels/positions are projected into the morphed texture image [S2, unofficial].

### Steps

1.  **Identify Surface**: Identify the iso-surface $S$ to be textured [S1].
2.  **Choose Projection**: Select the projection type (spherical, cylindrical, or cubical) based on the bounding shape $P$ [S1].
3.  **Generate Template**: Project the surface $S$ onto a 2D intermediate template $T$ using the chosen projection. The center of projection is located within the volume data, projecting outwards onto the interior of $P$ [S1].
4.  **Identify Key Points**: Manually identify key points on $T$ and corresponding points on the source texture image $I_{tex}$ [S1].
5.  **Warp Texture**: Warp $I_{tex}$ to create $I_{warped}$ such that the corresponding key points align [S1]. This step uses multi-constraint-based forward projection [S1].
6.  **Render Volume**: For each pixel in the output image, cast a ray through the output image plane to intersect the iso-surface $S$ at point $s$ [S1].
7.  **Map to Plenoptic Surface**: Construct a direction from the center of the texture projection through $s$. Follow this direction to determine where it hits the plenoptic surface $P$. This yields continuous coordinates $(u, v)$ on $P$ [S1].
8.  **Sample Texture**: Map the continuous coordinates from $P$ onto the warped texture image $I_{warped}$ to retrieve a color. Interpolate the discrete pixels of $I_{warped}$ around the intersection to estimate the color at $s$ [S1].
9.  **Lighting**: Apply usual lighting calculations to the estimated color [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_constraints_projective_texture_mapping(volume, iso_surface, texture_image, 
                                                 bounding_shape, key_points_template, 
                                                 key_points_texture, transfer_function,
                                                 img_width, img_height, camera_origin, cam_u, cam_v):
    # Phase 1: Forward Projection and Texture Warping
    # Steps 1-3: Generate Intermediate Template T
    # [G] Standard projection of iso-surface S onto 2D plane T using bounding shape P
    T = generate_template(iso_surface, bounding_shape, img_width, img_height)
    
    # Steps 4-5: Warp Texture Image
    # [G] Standard image warping using key points to align T and I_tex
    I_warped = warp_texture(texture_image, key_points_template, key_points_texture, img_width, img_height)
    
    # Phase 2 & 3: Rendering and Inverse Projection
    output_image = [0.0] * (img_height * img_width * 3)
    
    for y in range(img_height):
        for x in range(img_width):
            # Step 6: Ray-cast to iso-surface S
            ray_origin = camera_origin
            # [G] Standard pinhole camera ray generation
            ray_direction = normalize(cam_u * (x / img_width - 0.5) + cam_v * (y / img_height - 0.5))
            # [G] Standard ray-surface intersection for iso-surface S
            intersection_s = intersect_ray_surface(ray_origin, ray_direction, iso_surface)
            
            if intersection_s is None:
                continue
                
            # Step 7: Map intersection s to plenoptic surface P
            center_of_projection = bounding_shape.center # [G] Center of bounding shape P
            direction = normalize(subtract(intersection_s, center_of_projection))
            # [G] Standard ray-surface intersection for bounding shape P (e.g., sphere)
            coords_on_P = intersect_ray_surface(center_of_projection, direction, bounding_shape)
            
            if coords_on_P is None:
                continue
                
            # Step 8: Map coordinates from P to warped texture image and interpolate
            # [G] Standard unwrapping of P to 2D coordinates (u, v)
            u, v = unwrap_plenoptic_surface(coords_on_P, bounding_shape)
            # [G] Standard bilinear interpolation on I_warped at (u, v)
            color = sample_texture(I_warped, u, v)
            
            # Step 9: Apply lighting
            # [G] Standard lighting model (e.g., Phong)
            final_color = apply_lighting(color, intersection_s, ray_direction)
            
            # Apply spatial transfer function constraints
            if transfer_function(intersection_s):
                idx = (y * img_width + x) * 3
                output_image[idx] = final_color[0]
                output_image[idx+1] = final_color[1]
                output_image[idx+2] = final_color[2]
            else:
                idx = (y * img_width + x) * 3
                output_image[idx] = 0.0
                output_image[idx+1] = 0.0
                output_image[idx+2] = 0.0
            
    return output_image

def normalize(v):
    mag = sum(c**2 for c in v)**0.5
    return [c / mag for c in v] if mag > 0 else [0.0, 0.0, 0.0]

def subtract(a, b):
    return [a[i] - b[i] for i in range(len(a))]

def generate_template(iso_surface, bounding_shape, w, h):
    # [G] Standard projection implementation
    pass

def warp_texture(tex, kp_t, kp_i, w, h):
    # [G] Standard warping implementation
    pass

def intersect_ray_surface(origin, direction, surface):
    # [G] Standard intersection implementation
    pass

def unwrap_plenoptic_surface(point, shape):
    # [G] Standard coordinate unwrapping
    pass

def sample_texture(img, u, v):
    # [G] Standard bilinear interpolation
    pass

def apply_lighting(color, point, ray_dir):
    # [G] Standard lighting calculation
    pass
```

### Edge Cases and Pitfalls
*   **Texture Stretching**: When the underlying surface differs greatly in slope from the plenoptic surface, a single texel may stretch across a significant area, causing a soft, smeared effect. The use of key points allows adjustment of the texture warp to ensure sufficient texels cover the area [S1].
*   **Topological Artefacts**: Unlike mesh-based methods, this method does not degrade visual effects if topological artefacts exist. Regions with artefacts receive the same texture as their radial neighborhood [S1].

## Operating characteristics
*   **Time Complexity**: Not given in the sources. [S1]
*   **Memory Complexity**: Not given in the sources. [S1]
*   **Measured Performance**: Not given in the sources. [S1]
*   **Strengths**:
    *   Allows texture alignment with user-supplied key points, enabling animation while maintaining texture alignment [S1].
    *   Does not require filling holes in mesh models, making it robust to topological artefacts [S1].
    *   Synthesizes detail to match local data and surface geometry using key points, rather than just reconstructing existing detail [S1].
    *   Spatial transfer functions facilitate control of texture positions from the data itself [S1].
*   **Limitations**:
    *   Requires manual identification of key points for texture warping [S1].
    *   Texture stretching can occur if the surface slope differs greatly from the plenoptic surface, though this can be mitigated by key point adjustment [S1].
    *   The method is designed for iso-surfaces; texturing the entire volume requires additional handling (e.g., making voxels transparent) [S1].
*   **When to Use**:
    *   When texturing volume characters for animation where texture alignment with features is critical [S1].
    *   When the volume data has topological artefacts that would complicate mesh-based texture mapping [S1].
    *   When different textures need to be applied to different regions of the volume using spatial constraints [S2, unofficial].
*   **When Not to Use**:
    *   When automatic texture placement without user interaction is required, as the method explicitly relies on manual key point identification [S1].

## Background
The method was introduced by Wang and Mueller in their paper "Texture for volume character animation" [S1]. It builds on Winter's method for projective texture mapping [S1]. The method is also discussed in the context of texture mapping volume objects by Shen and Willis [S2, unofficial].

## Sources
[S1] Texture for volume character animation, https://doi.org/10.1145/1101389.1101438, fetched 2026-11-02
[S2] Texture Mapping Volume Objects, https://doi.org/10.2312/vvg.20051006, fetched 2026-10-30 (unofficial)
