# Plane Composing Algorithms

Also called: Slicing Method

## Overview
Plane Composing Algorithms are a category of direct volume rendering methods that operate by dividing a volumetric model into a series of slices (planes) and compositing them to produce the final image [S1, S2, S3, unofficial]. They differ from image-order methods like Ray Casting by compositing pre-generated slices rather than intersecting rays per pixel [S1, S2, unofficial]. This family is most effective when the view plane is fixed parallel to the volume edges, allowing efficient voxel access as planar slices [S1, S2, S3, unofficial].

## Shared principles
The core mechanism involves slicing the 3D volume into $N$ parallel planes and compositing these planes to generate the 2D output image [S1, S2, S3, unofficial].

**Slicing and Sampling:**
The volume is divided into slices [S3, unofficial].
*   **Optimal Case:** The method works best when the view-plane is parallel to the volume edges [S3, unofficial]. In this configuration, voxels can be accessed easily as distinct planes [S2, S3, unofficial].
*   **General Case:** If the view-plane is not parallel to the volume, a more complicated sampling algorithm is required [S3, unofficial].
*   **Filtering:** Because a single voxel is not projected onto exactly one pixel (and vice versa), filtering must be applied during sampling/composition to handle aliasing and interpolation [S3, unofficial].

**Composition Order:**
Planes are composited either from rear to front or front to back [S3, unofficial].
*   **Rear to Front:** Accumulation starts with initial values of zero color and zero opacity [G]. The standard back-to-front compositing equations apply [G]:
    $$C_{out} = C_{plane} \cdot \alpha_{plane} + C_{out} \cdot (1 - \alpha_{plane})$$
    $$\alpha_{out} = \alpha_{plane} + \alpha_{out} \cdot (1 - \alpha_{plane})$$
*   **Front to Back:** The standard ray-casting accumulation equations remain valid [S3, unofficial]:
    $$C_{out} = C_{in} + (1 - \alpha_{in}) C_{plane} \alpha_{plane}$$
    $$\alpha_{out} = \alpha_{in} + (1 - \alpha_{in}) \alpha_{plane}$$

**Performance and Complexity:**
*   **Computational Complexity:** The basic complexity is relative to the volume size [S1, S2, S3, unofficial].
*   **Optimization:** Shear-Warp factorization can be used to enhance performance by applying a shearing transformation to exploit spatial coherency, reducing complexity for arbitrary viewing angles [S1, S2, unofficial]. Hardware accelerators can be used to send volume planes as transparent textures [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_plane_composing(volume, transfer_function, num_planes, view_direction, image_width, image_height):
    # 1. Initialize output buffer with zero color and zero opacity
    image = np.zeros((image_height, image_width, 4))
    
    # 2. Determine plane positions along the view direction
    # Not given in the sources: Calculate start and end points of the volume along view_direction
    # to define the range for slicing.
    plane_positions = np.linspace(start, end, num_planes)
    
    # 3. Sort planes from back to front (highest depth first)
    sorted_indices = np.argsort(plane_positions)[::-1]
    
    for idx in sorted_indices:
        z_pos = plane_positions[idx]
        
        # 4. Extract slice and apply transfer function
        # Not given in the sources: Extract slice from volume at z_pos
        # Apply transfer function to each vertex/voxel in the slice
        slice_data = volume[:, :, int(z_pos)]
        colors = np.array([transfer_function(val) for val in slice_data.flatten()])
        colors = colors.reshape(slice_data.shape + (4,))
        
        # 5. Rasterize and blend plane to image
        # Not given in the sources: Rasterize plane_vertices onto image
        # Use blending equation:
        # C_out = C_plane * alpha_plane + C_out * (1 - alpha_plane)
        # alpha_out = alpha_plane + alpha_out * (1 - alpha_plane)
        for y in range(image_height):
            for x in range(image_width):
                c_plane, a_plane = colors[y, x, :3], colors[y, x, 3]
                c_out, a_out = image[y, x, :3], image[y, x, 3]
                image[y, x, :3] = c_plane * a_plane + c_out * (1 - a_plane)
                image[y, x, 3] = a_plane + a_out * (1 - a_plane)
                
    return image
```

## Subtopics

### [Transparent Planes](8190-transparent-planes.md)
An object-order strategy that slices the volume, applies a transfer function for per-vertex color/opacity, and composites planes back-to-front. It is chosen when the view is parallel to volume edges for efficient planar access.

## Background
Plane Composing Algorithms are one of the two main categories of direct volume rendering algorithms, the other being Ray Casting [S1, S2, unofficial]. The method was described in early introductions to volume rendering [S3, unofficial]. It is particularly suited for parallel projection scenarios where the volume orientation aligns with the view plane [S3, unofficial].

## Sources
[S1] Volume Ray Casting Techniques and Applications using ..., https://halogenica.net/bin/graphics/volume-rendering-using-gpgpu/Thesis.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume ray casting techniques and applications using general purpose computations on graphics processing units, https://repository.rit.edu/cgi/viewcontent.cgi?article=6466&context=theses, fetched 2026-10-28 (unofficial)
[S3] Introduction to volume rendering, https://slidetodoc.com/introduction-to-volume-rendering-presented-by-zvi-devir/, fetched 2026-10-29 (unofficial)
