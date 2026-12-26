# Pre-classification Shading Pipeline

Also called: Pre-DVRI, Pre-shaded DVR, Pre-shaded DVRI

## Overview
The Pre-classification Shading Pipeline (also known as Pre-DVRI) is a volume rendering method where voxel values are mapped to optical properties (color and opacity) and shaded before ray sample interpolation occurs [S2, unofficial][S3, unofficial]. It classifies and shades the discrete grid samples, then interpolates the results to sample positions along the ray [S1, unofficial][S3, unofficial]. Pre-classification is particularly important in medical imaging to handle segmented anatomical parts and mitigate partial voluming errors [S3, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A scalar volume grid $V$ where each voxel $v$ has a scalar value $s_v$, optionally augmented with material indices and probabilities from a segmentation process [S2, unofficial][S3, unofficial].
*   **Output:** A 2D image where each pixel represents the integrated light $I_\lambda(x, r)$ along the viewing ray $r$ [S4].

### Data Structures
The core data structure for a pre-classified voxel is a vector of four components: $(R\alpha, G\alpha, B\alpha, \alpha)$ [S3, unofficial]. This is called associated color or opacity-weighted color [S3, unofficial]. Let $\tilde{C}$ denote the associated color vector, defined as $\tilde{C} = C\alpha$ where $C$ is the original color and $\alpha$ is the opacity [S3, unofficial].

### Steps
1.  **Classification and Shading (Pre-processing):** Apply transfer functions to voxels to compute color $C$ and opacity $\alpha$ [S1, unofficial]. If segmentation is available, use material indices and probabilities to resolve partial voluming [S3, unofficial].
2.  **Pre-multiplication:** Pre-multiply the color of each voxel with its opacity before interpolation to form the associated color $\tilde{C} = C\alpha$ [S3, unofficial].
3.  **Interpolation:** Interpolate the pre-multiplied associated color $\tilde{C}$ and opacity $\alpha$ from the grid to sample positions $s_i$ along the ray [S3, unofficial].
4.  **Compositing:** Composite the samples along the ray using the discretized volume rendering integral [S4].

### Formula
$$ I_\lambda(x,r) = \sum_{i=0}^{L/\Delta s} \tilde{C}_\lambda(s_i) \prod_{j=0}^{i-1} (1 - \alpha(s_j)) $$
Where:
*   $L$ is the length of ray $r$ [S4].
*   $\Delta s$ is the step size [S4].
*   $\tilde{C}_\lambda(s_i)$ is the associated color at sample $i$ [S4].
*   $\alpha(s_j)$ is the opacity at sample $j$ [S4].
*   The term $\prod_{j=0}^{i-1} (1 - \alpha(s_j))$ represents the transmittance from the ray start to sample $i$ [S4].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pre_classification_shading_pipeline(volume_grid, transfer_function, ray_origin, ray_direction, image_width, image_height, step_size, ray_length, grid_width, grid_height, grid_depth):
    # Pre-processing: Classify and shade the entire volume grid
    # Each voxel becomes a dict with 'associated_color' (RGB*alpha) and 'opacity'
    pre_classified_volume = []
    for voxel in volume_grid:
        scalar_value = voxel.value
        color, opacity = transfer_function(scalar_value)
        associated_color = [color[0]*opacity, color[1]*opacity, color[2]*opacity]
        pre_classified_volume.append({'associated_color': associated_color, 'opacity': opacity})

    image = [[0.0, 0.0, 0.0, 0.0] for _ in range(image_height)]

    for y in range(image_height):
        for x in range(image_width):
            # Ray generation for pixel (x, y)
            pixel_offset = (x - image_width/2) * 0.01 + (y - image_height/2) * 0.01
            ray_origin_pixel = ray_origin + ray_direction * pixel_offset
            transmittance = 1.0
            pixel_color = [0.0, 0.0, 0.0]

            num_samples = int(ray_length / step_size)

            for i in range(num_samples):
                sample_pos = ray_origin_pixel + ray_direction * (i * step_size)

                # Trilinear interpolation helper
                def trilinear_interpolate(grid, pos, field, gw, gh, gd):
                    ix, iy, iz = int(pos[0]), int(pos[1]), int(pos[2])
                    fx, fy, fz = pos[0] - ix, pos[1] - iy, pos[2] - iz
                    def get_val(x, y, z):
                        x = max(0, min(x, gw - 1))
                        y = max(0, min(y, gh - 1))
                        z = max(0, min(z, gd - 1))
                        return grid[z][y][x][field]
                    c00 = get_val(ix, iy, iz) * (1-fx) + get_val(ix+1, iy, iz) * fx
                    c10 = get_val(ix, iy+1, iz) * (1-fx) + get_val(ix+1, iy+1, iz) * fx
                    c01 = get_val(ix, iy, iz+1) * (1-fx) + get_val(ix+1, iy, iz+1) * fx
                    c11 = get_val(ix, iy+1, iz+1) * (1-fx) + get_val(ix+1, iy+1, iz+1) * fx
                    c0 = c00 * (1-fy) + c10 * fy
                    c1 = c01 * (1-fy) + c11 * fy
                    return c0 * (1-fz) + c1 * fz

                associated_color_sample = trilinear_interpolate(pre_classified_volume, sample_pos, 'associated_color', grid_width, grid_height, grid_depth)
                opacity_sample = trilinear_interpolate(pre_classified_volume, sample_pos, 'opacity', grid_width, grid_height, grid_depth)

                contribution = [associated_color_sample[k] * transmittance for k in range(3)]
                pixel_color = [pixel_color[k] + contribution[k] for k in range(3)]
                transmittance *= (1.0 - opacity_sample)

                if transmittance < 0.001:
                    break

            image[y][x] = pixel_color

    return image
```

### Parameters and Edge Cases
*   **Step Size ($\Delta s$):** Not given in the sources [G].
*   **Partial Voluming:** A major source of error where a single voxel represents multiple materials [S3, unofficial]. This is mitigated by using segmented volumes with material indices and probabilities during the pre-classification step [S3, unofficial].
*   **Blurring:** Pre-classification tends to cause excessive blurring when the image resolution exceeds the volume resolution (e.g., zoomed viewing or wide perspectives) [S2, unofficial][S4].
*   **Interpolation Error:** Interpolating voxel colors and opacities separately and then multiplying them introduces artifacts because interpolation is linear while the product is non-linear [S3, unofficial][S4]. One must multiply color and opacity beforehand at each voxel and then interpolate the product [S3, unofficial][S4].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:**
    *   Handles segmented anatomical parts effectively in medical imaging [S3, unofficial].
    *   Prevents partial voluming errors when segmentation data is available [S3, unofficial].
    *   Compatible with pre-integration techniques [S3, unofficial].
    *   Can be done as pre-processing (e.g., segmentation, diffuse lighting independent of viewing direction) [S1, unofficial].
*   **Limitations:**
    *   Prone to excessive blurring at high image resolutions or wide perspectives [S2, unofficial][S4].
    *   Harder to implement than post-classification due to the requirement of pre-multiplying color and opacity [S3, unofficial].

## Background
The concept of pre-classification was introduced by Drebin et al. in 1988, who defined associated color (opacity-weighted color) [S3, unofficial]. Wittenbrink et al. (1998) further analyzed the pipeline, highlighting the necessity of pre-multiplying color and opacity before interpolation to avoid artifacts [S3, unofficial][S4]. The term Pre-DVRI (pre-shaded DVRI) was used to distinguish this pipeline from post-shaded variants [S2, unofficial][S4]. It remains a critical tool in medical imaging for handling segmented data [S3, unofficial].

## Sources
[S1] Volume Ray Casting Techniques, https://www.scribd.com/document/102700078/03-raycasting, fetched 2026-10-25 (unofficial)
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S3] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S4] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29
