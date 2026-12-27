# Tensor Field Ray Bending (Visualization Method)

Also called: Lens Simulation, Photon Distribution

## Overview
Tensor Field Ray Bending (Visualization Method) is a rendering technique that visualizes the internal convergent and divergent properties of a tensor volume by treating the volume as an optical element (lens or prism) that distorts light rays [S1]. It solves the problem of visual clutter inherent in glyph-based methods by projecting the integrated effects of the tensor field onto a 2D receiving plane, revealing spatially continuous deformation patterns [S1]. Unlike path tracing which renders 1D line glyphs, this method uses image distortion or photon distribution to show 2D features and continuous changes through image deformation [S1].

## How it works
The method operates by tracing rays through a tensor volume using a specific bending rule derived from the local tensor values [S1]. It manifests in two primary variants: **Photon Distribution** (forward tracing) and **Lens Simulation** (backward tracing) [S1]. Both variants rely on the same underlying ray bending mechanics but differ in ray direction, source, and output interpretation [S1].

### Inputs and Outputs
*   **Input:** A 3D tensor field $T(\mathbf{x})$ defined over a volume; a receiving plane positioned relative to the volume; for Lens Simulation, an original source image $I_{src}$; for Photon Distribution, a light source emitting white light [S1].
*   **Output:** A 2D image on the receiving plane [S1]. In Photon Distribution, this is a distribution pattern of photon deposits representing convergence/divergence [S1]. In Lens Simulation, this is a distorted version of $I_{src}$ [S1].

### Data Structures
*   **Tensor Field:** Stored as a 3D grid or sparse structure where each cell contains a tensor value (e.g., a $3 \times 3$ matrix) [G]. The exact layout depends on the underlying volume representation (e.g., regular grid, unstructured tetrahedra) [G].
*   **Ray State:** A ray is defined by origin $\mathbf{o}$, direction $\mathbf{d}$, and current position $\mathbf{x}$ [G].
*   **Receiving Plane:** A 2D buffer or image array where ray intersections are recorded [G].
*   **Photon Deposit (Photon Distribution):** A data structure accumulating ray hits on the receiving plane, weighted by color components (R, G, B) [S1].

### Ray Bending Rule
The core mechanism is the alteration of ray direction $\mathbf{d}$ as it traverses the tensor field [S1]. The bending force is derived from the local tensor value $T(\mathbf{x})$ [S1]. The path of a ray is the integral of these bending forces along the path [S1]. The specific mathematical formula for the bending force is not given in the sources [G].

### Steps: Photon Distribution
This variant simulates the tensor volume as a prism dispersing white light [S1].

1.  **Setup:** Position the tensor volume between a light source and a receiving plane [S1].
2.  **Light Emission:** Shoot beams of white light toward the tensor field [S1]. White light is represented as having equal amounts of red, green, and blue components [S1].
3.  **Ray Tracing:** Trace rays through the tensor volume [S1]. Different wavelengths have different indices of refraction, causing their bent paths to differ slightly [S1]. Apply the bending rule at each step within the volume to update the ray direction [S1].
4.  **Photon Deposit:** When rays exit the tensor field, record their intersections on the receiving plane [S1]. Rays of different wavelengths originating from the same direction and position will land at different positions on the receiving plane [S1]. These intersections act as photon deposits, forming a distribution pattern similar to photon mapping [S1].
5.  **Image Generation:** Combine the distribution patterns from different wavelengths (colors) to generate the final image [S1]. The resulting image represents the converging and diverging properties of the tensor field [S1].

### Steps: Lens Simulation
This variant simulates the tensor volume as a lens distorting an image [S1].

1.  **Setup:** Position the tensor volume between an original image $I_{src}$ and a receiving plane (viewer) [S1].
2.  **Ray Casting:** Cast a set of parallel rays from the pixels of $I_{src}$ toward the viewer, passing through the tensor volume [S1]. This is analogous to backward ray tracing [S1].
3.  **Ray Bending:** While rays are within the tensor field, alter their directions using the bending force defined by the local tensors [S1].
4.  **Intersection:** Let rays leave the field in different locations and orientations [S1]. Record where they hit the receiving plane [S1].
5.  **Image Reconstruction:** Generate a distorted image on the receiving plane [S1]. Color each pixel on the receiving plane according to the color of the corresponding pixel from the original image $I_{src}$ [S1]. Assign texture coordinates of each hit point to the original pixel, preserving neighborhood information [S1].

### Parameters and Typical Values
*   **Ray Flexibility:** The sensitivity of the ray paths to the bending rule parameters [S1]. Changing ray flexibility results in different paths [S1].
*   **Wavelengths:** For Photon Distribution, at least three wavelengths (Red, Green, Blue) are used to simulate white light dispersion [S1].
*   **Viewing Angles:** Multiple images from different angles are recommended to determine local tensor properties, as each ray represents an integrated sum of effects [S1].

### Edge Cases and Pitfalls
*   **Sensitivity to Parameters:** The algorithm is sensitive to the parameters used in the bending rule [S1]. Paths differ when ray flexibility changes [S1].
*   **Interpretation Difficulty:** Each ray represents the integrated sum of tensor effects along its entire path [S1]. It is difficult to determine local tensor properties from a single image [S1]. Multiple images from different angles are required for accurate local analysis [S1].
*   **Visual Clutter:** The lens simulation algorithm does not have the problem of visual clutter [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tensor_field_ray_bending(tensor_field, method, receiving_plane, original_image=None):
    """Visualize tensor field effects using ray bending."""
    if method == 'photon_distribution':
        return photon_distribution_algorithm(tensor_field, receiving_plane)
    elif method == 'lens_simulation':
        if original_image is None:
            raise ValueError("Original image required for lens simulation")
        return lens_simulation_algorithm(tensor_field, receiving_plane, original_image)
    else:
        raise ValueError("Unknown method")

def photon_distribution_algorithm(tensor_field, receiving_plane):
    """Simulates tensor volume as a prism dispersing white light."""
    # Initialize receiving plane buffers for R, G, B components
    buffer_R = [[0.0] * receiving_plane.width for _ in range(receiving_plane.height)]
    buffer_G = [[0.0] * receiving_plane.width for _ in range(receiving_plane.height)]
    buffer_B = [[0.0] * receiving_plane.width for _ in range(receiving_plane.height)]

    # Define wavelengths for white light dispersion
    # Not given in the sources [G]
    wavelengths = [
        {'color': 'R', 'ior': 1.0},
        {'color': 'G', 'ior': 1.0},
        {'color': 'B', 'ior': 1.0}
    ]

    # Shoot beams of white light (equal components, traced separately for dispersion)
    # Not given in the sources [G]
    source_points = generate_source_points()

    for wl in wavelengths:
        for src in source_points:
            # Ray origin is on the light source plane
            ray_origin = src.position
            # Ray direction is toward the tensor volume
            ray_direction = src.direction

            current_pos = ray_origin
            current_dir = ray_direction

            # Trace through tensor volume
            while current_pos.is_inside(tensor_field):
                # Apply bending force based on local tensor T(x)
                # Formula for bending force not given in sources [G]
                tensor_val = tensor_field.get_tensor(current_pos)
                bending_force = compute_bending_force(tensor_val, wl['ior'])

                # Update direction and advance ray
                current_dir = normalize(current_dir + bending_force * dt)
                current_pos = current_pos + current_dir * dt

            # Record intersection on receiving plane
            hit = current_pos.intersect(receiving_plane)
            if hit is not None:
                if wl['color'] == 'R':
                    buffer_R[hit.y][hit.x] += 1.0
                elif wl['color'] == 'G':
                    buffer_G[hit.y][hit.x] += 1.0
                elif wl['color'] == 'B':
                    buffer_B[hit.y][hit.x] += 1.0

    # Combine distribution patterns
    final_image = [[0.0, 0.0, 0.0] for _ in range(receiving_plane.height)]
    for y in range(receiving_plane.height):
        for x in range(receiving_plane.width):
            final_image[y][x] = [buffer_R[y][x], buffer_G[y][x], buffer_B[y][x]]
    return final_image

def lens_simulation_algorithm(tensor_field, receiving_plane, original_image):
    """Simulates tensor volume as a lens distorting an image. Uses backward ray tracing."""
    distorted_image = [[None] * receiving_plane.width for _ in range(receiving_plane.height)]

    # Cast parallel rays from original image toward viewer
    for y in range(original_image.height):
        for x in range(original_image.width):
            # Ray origin is on the original image plane
            ray_origin = get_pixel_position(original_image, x, y)
            # Ray direction is toward the viewer
            ray_direction = vector_to_viewer

            current_pos = ray_origin
            current_dir = ray_direction

            # Trace through tensor volume
            while current_pos.is_inside(tensor_field):
                # Alter ray direction using bending force defined on tensors
                # Formula for bending force not given in sources [G]
                tensor_val = tensor_field.get_tensor(current_pos)
                bending_force = compute_bending_force(tensor_val)

                # Update direction and advance ray
                current_dir = normalize(current_dir + bending_force * dt)
                current_pos = current_pos + current_dir * dt

            # Ray leaves field, hits receiving plane
            hit = current_pos.intersect(receiving_plane)

            if hit is not None:
                # Color pixel according to original image pixel
                # Assign texture coordinates to preserve neighborhood info
                distorted_image[hit.y][hit.x] = original_image[y][x]

    return distorted_image

# Standard helper definitions for self-contained pseudocode
def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return [v[0]/mag, v[1]/mag, v[2]/mag] if mag > 0 else v

def generate_source_points():
    # Not given in the sources [G]
    return []

def get_pixel_position(image, x, y):
    # Not given in the sources [G]
    return [x, y, 0]

vector_to_viewer = [0, 0, -1]
dt = 0.01

def compute_bending_force(tensor_val, ior=1.0):
    # Formula for bending force not given in sources [G]
    return [0, 0, 0]
```

## Subtopics

### Path Tracing (Tensor Field)
Renders 1D line glyphs along bent ray paths. Prone to visual clutter. [Link](23804-tensor-field-ray-bending.md)

### Photon Distribution
Forward tracing variant. Treats volume as a prism. Good for showing convergence/divergence via color dispersion. [Link](23804-tensor-field-ray-bending.md)

### Lens Simulation
Backward tracing variant. Treats volume as a lens. Good for showing spatially continuous deformation of an image. [Link](23804-tensor-field-ray-bending.md)

## Operating characteristics
*   **Time Complexity:** Depends on the number of rays and the number of steps per ray within the tensor volume [G]. Complexity is proportional to $N_{rays} \times N_{steps}$ [G].
*   **Memory Complexity:** Proportional to the size of the tensor field and the receiving plane buffer [G]. For Photon Distribution, buffers for R, G, B components are needed [G].
*   **Strengths:** Reveals 2D features and spatially continuous depiction of tensor properties [S1]. Shows continuous changes through image deformation [S1]. Can work directly with non-symmetric tensor fields without decomposition [S1]. Lens Simulation avoids the visual clutter of path tracing [S1].
*   **Limitations:** Interpretation difficulty: Rays represent integrated effects, making local analysis hard without multiple views [S1]. Sensitive to bending rule parameters (ray flexibility) [S1].
*   **When to Use:** When the goal is to visualize the global convergent/divergent nature of a tensor field or to see how it distorts an image, rather than tracking individual streamlines [S1].
*   **When Not to Use:** When local tensor properties need to be determined from a single view, or when high precision in ray path tracking is required without parameter tuning [S1].

## Background
The method was introduced in the paper "Interaction of Light and Tensor Fields" by the authors of the VISSYM 2003 proceedings [S1]. It is part of a suite of three new techniques (Path Tracing, Photon Distribution, Lens Simulation) designed to analyze complex tensor fields [S1]. The approach is inspired by optical phenomena such as caustics, photon mapping, and lens distortion [S1]. It allows for the visualization of non-symmetric tensor fields and leverages the continuity of ray paths to reveal internal properties [S1].

## Sources
[S1] Interaction of Light and Tensor Fields, https://doi.org/10.2312/vissym/vissym03/157-166, fetched 2026-10-26
