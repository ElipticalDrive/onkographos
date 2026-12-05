# V-Buffer image order ray casting

Also called: V-Buffer, V-Buffer cell-by-cell processing

## Overview
V-Buffer image order ray casting is a volume rendering technique that generates an interpretable representation of volumetric data for scientific and engineering analysis rather than a photorealistic image [S1, unofficial]. It distinguishes itself from standard ray casting by processing volume cells in a strict front-to-back, plane-by-plane order, determining which pixels are affected by each cell before compositing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset defined on a grid of cells; camera parameters (viewpoint, projection); transfer functions for scalar-to-color/opacity mapping; shading and depth cuing parameters [S1, unofficial][G].
*   **Output:** A 2D image where each pixel stores accumulated color and opacity [S1, unofficial].

**Data Structures:**
*   **Volume:** A grid of cells. The method processes these cells in a specific order: front-to-back, plane-by-plane, and within each plane, by increasing distance from the viewpoint [S1, unofficial]. Field layout, data sizes, and bit packing are Not given in the sources.
*   **Pixel Buffer:** Stores the accumulated color $\mathbf{C}_{acc}$ and accumulated opacity $\alpha_{acc}$ for each pixel [S1, unofficial][G].
*   **Ray State:** For each pixel, the ray origin $\mathbf{o}$ and direction $\mathbf{d}$ are defined [G].

**Algorithm Steps:**
1.  **Initialize:** Set accumulated color $\mathbf{C}_{acc} = (0, 0, 0)$ and accumulated opacity $\alpha_{acc} = 0$ for all pixels [G].
2.  **Iterate Cells:** Process each cell in the volume in front-to-back order [S1, unofficial].
    a.  **Identify Affected Pixels:** For the current cell, determine which pixels in the image plane are intersected by the cell's projection [S1, unofficial].
    b.  **Ray Intersection:** For each affected pixel, determine the entry point of the ray into the current cell [S1, unofficial].
    c.  **Step Through Cell:** Step the ray along the segment inside the current cell [S1, unofficial].
    d.  **Sample and Compute:** At each stepping point within the cell:
        i.  Determine the scalar value $V$ at the sample position [S1, unofficial].
        ii. Map $V$ to color $\mathbf{c}$ and opacity $\alpha$ using transfer functions [S1, unofficial].
        iii. Apply shading and depth cuing calculations [S1, unofficial].
    e.  **Composite:** Update the pixel's accumulated color and opacity using the front-to-back compositing equation [S1, unofficial][S2]:
        $$
        \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c} \cdot \alpha
        $$
        $$
        \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha
        $$
    f.  **Termination Check:** Stop processing further cells for this pixel when the ray exits the volume or the accumulated opacity reaches unity [S1, unofficial].
3.  **Store Result:** After all cells are processed or opacity reaches unity, store the final $\mathbf{C}_{acc}$ and $\alpha_{acc}$ for the pixel [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def v_buffer_image_order_ray_casting(volume, camera, transfer_function, shading_model, step_size):
    # Initialize pixel buffers to zero [G]
    num_pixels = camera.width * camera.height
    pixel_colors = [(0.0, 0.0, 0.0) for _ in range(num_pixels)]
    pixel_opacities = [0.0 for _ in range(num_pixels)]

    # Process cells in front-to-back, plane-by-plane order [S1, unofficial]
    for cell in volume.cells:
        # Determine which pixels are affected by this cell [S1, unofficial]
        affected_pixels = [p for p in range(num_pixels) if cell_intersects_pixel(cell, camera, p)]

        for pixel_idx in affected_pixels:
            # Early termination if pixel is fully opaque [S1, unofficial]
            if pixel_opacities[pixel_idx] >= 1.0:
                continue

            # Get ray for pixel [G]
            ray_o = camera.origin[pixel_idx]
            ray_d = camera.direction[pixel_idx]

            # Find intersection of ray with current cell [S1, unofficial]
            t_entry, t_exit = intersect_ray(ray_o, ray_d, cell.min, cell.max)
            if t_entry is None:
                continue

            # Step through the cell [S1, unofficial]
            t = t_entry
            while t < t_exit:
                # Sample position
                pos = (ray_o[0] + t * ray_d[0], ray_o[1] + t * ray_d[1], ray_o[2] + t * ray_d[2])

                # Get scalar value at stepping point [S1, unofficial]
                scalar_val = volume.sample_at(pos)

                # Transfer function mapping [S1, unofficial]
                color, alpha = transfer_function(scalar_val)

                # Shading and depth cuing [S1, unofficial]
                color = shading_model(color, pos, scalar_val)

                # Front-to-back compositing [S1, unofficial][S2]
                pixel_colors[pixel_idx] = (
                    pixel_colors[pixel_idx][0] + (1.0 - pixel_opacities[pixel_idx]) * color[0] * alpha,
                    pixel_colors[pixel_idx][1] + (1.0 - pixel_opacities[pixel_idx]) * color[1] * alpha,
                    pixel_colors[pixel_idx][2] + (1.0 - pixel_opacities[pixel_idx]) * color[2] * alpha
                )
                pixel_opacities[pixel_idx] += (1.0 - pixel_opacities[pixel_idx]) * alpha

                # Advance step
                t += step_size

                # Check termination condition [S1, unofficial]
                if pixel_opacities[pixel_idx] >= 1.0:
                    break

    return pixel_colors, pixel_opacities

def intersect_ray(ray_o, ray_d, cell_min, cell_max):
    # Standard axis-aligned bounding box intersection [G]
    t_min = float('-inf')
    t_max = float('inf')
    for i in range(3):
        if ray_d[i] == 0:
            if ray_o[i] < cell_min[i] or ray_o[i] > cell_max[i]:
                return None, None
        else:
            t1 = (cell_min[i] - ray_o[i]) / ray_d[i]
            t2 = (cell_max[i] - ray_o[i]) / ray_d[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < t_min or t_min < 0:
        return None, None
    return t_min, t_max

def cell_intersects_pixel(cell, camera, pixel_idx):
    # Check if pixel's ray intersects the cell's bounding box [G]
    ray_o = camera.origin[pixel_idx]
    ray_d = camera.direction[pixel_idx]
    t_entry, _ = intersect_ray(ray_o, ray_d, cell.min, cell.max)
    return t_entry is not None
```

**Parameters:**
*   **Step Size:** The distance between sampling points within a cell [G].
*   **Transfer Function:** Maps scalar values to color and opacity [S1, unofficial].
*   **Shading Model:** Computes base color based on local gradients [G].

**Edge Cases and Pitfalls:**
*   **Opacity Unity:** If accumulated opacity reaches 1.0, further cells do not contribute to the pixel color [S1, unofficial].
*   **Cell Order:** Processing order is critical for correct front-to-back compositing [S1, unofficial].
*   **Precision and Boundaries:** Not given in the sources [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Proportional to the number of cells times the average number of pixels affected per cell, times the number of steps per cell [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of pixels for the color and opacity buffers [S1, unofficial].
*   **Strengths:** Provides interpretable representations for scientific analysis [S1, unofficial]. Explicit cell-by-cell processing allows for detailed control over shading and depth cuing [S1, unofficial].
*   **Limitations:** Not designed for photorealism [S1, unofficial]. Performance may be impacted by the overhead of determining affected pixels for each cell [S1, unofficial].
*   **When to Use:** When interpretability for scientists/engineers is the primary goal [S1, unofficial].
*   **When Not to Use:** When photorealistic rendering is required [S1, unofficial].

## Background
The V-Buffer image order ray casting method was introduced as an alternative to standard ray casting techniques, focusing on interpretability rather than photorealism [S1, unofficial]. It builds on the principles of ray casting where rays are traversed from the eye point through each pixel into the volume [S2]. The method processes cells in a front-to-back order, beginning on the plane closest to the viewpoint and progressing plane-by-plane [S1, unofficial].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] graphXDoses/VolumeInspector, https://github.com/graphXDoses/VolumeInspector, fetched 2026-10-28
