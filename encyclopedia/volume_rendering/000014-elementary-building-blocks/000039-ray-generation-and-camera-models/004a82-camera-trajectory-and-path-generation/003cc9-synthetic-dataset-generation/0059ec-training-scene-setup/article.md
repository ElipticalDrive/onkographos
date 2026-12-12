# Training Scene Setup
Also called: Lighting and View Configuration for Training
## Overview
Training Scene Setup defines the configuration of lighting and viewing angles used to generate ground truth and approximate images for neural rendering optimization [S1]. It ensures that solved material properties, such as albedo, generalize well across different settings by fitting against multiple lighting and viewing configurations [S1].
## How it works
**Inputs:**
- A 3D object model [S1].
- A bounding box defining the object's spatial extent [S1].
- A target number of clusters $K$ for albedo decomposition (typically 2–5) [S1].

**Outputs:**
- A set of rendered images $I$ (ground truth) and $\tilde{I}$ (approximate) for optimization [S1].
- Clustered albedo values $\bar{\alpha}_i$ [S1].

**Data Structures:**
- **View Directions:** A set of 6 unit vectors corresponding to the axes of the bounding box: $\pm X, \pm Y, \pm Z$ [S1].
- **Lighting Configurations:** A set of spherical harmonic (SH) lighting coefficients [S1].
- **Rendered Images:** 2D arrays of pixel intensities where foreground pixels are identified to compute mean intensity [S1].

**Steps:**
1. **Define View Directions:** Identify the six canonical directions relative to the object's bounding box: $+X, -X, +Y, -Y, +Z, -Z$ [S1].
2. **Define Lighting Configurations:** Select a set of spherical harmonic lighting environments [S1].
3. **Render Ground Truth and Approximate Images:** For each of the 6 view directions, render the object using each of the selected spherical harmonic lighting configurations to produce the set of ground truth images $I$ and approximate images $\tilde{I}$ [S1].
4. **Compute Error Metric:** For each configuration $r$, calculate the error between the ground truth image $I_r$ and the approximate image $\tilde{I}_r$ as the squared difference between the mean pixel intensities of the foreground pixels:
   $$ E_r = (\text{mean}(I_r) - \text{mean}(\tilde{I}_r))^2 $$
   where $\text{mean}(I)$ is the average intensity of all foreground pixels in image $I$ [S1].
5. **Optimize Material Properties:** Adjust the factors $w_1, \dots, w_K$ (representing material properties such as albedo) to minimize the total error across all configurations [S1].
6. **Cluster Albedos:** Apply K-means clustering to the downsampled albedos $\bar{\alpha}_i$ to refine the material representation, using a small number of clusters $K$ (typically 2–5) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def training_scene_setup(object_mesh, bounding_box, K=3):
    view_directions = [[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]]
    lighting_configs = generate_sh_lighting() # [G] Standard SH basis generation
    ground_truth_images = []
    approximate_images = []
    for view_dir in view_directions:
        for lighting in lighting_configs:
            I_r = render(object_mesh, view_dir, lighting) # [G] Standard rasterization/raymarching
            alpha_estimate = get_current_albedo_estimate() # [G] Current optimization state
            I_tilde_r = render_with_material(object_mesh, view_dir, lighting, alpha_estimate) # [G] Standard material shading
            ground_truth_images.append(I_r)
            approximate_images.append(I_tilde_r)
    total_error = 0.0
    for I_r, I_tilde_r in zip(ground_truth_images, approximate_images):
        total_error += (compute_mean_intensity(I_r) - compute_mean_intensity(I_tilde_r)) ** 2
    optimize_material_factors(total_error) # [G] Standard gradient descent update for w_1...w_K
    downsampled_albedos = downsample_albedos(get_current_albedos()) # [G] Standard spatial downsampling
    clustered_albedos = kmeans(downsampled_albedos, k=K) # [G] Standard K-means implementation
    return clustered_albedos

def compute_mean_intensity(image):
    foreground_pixels = get_foreground_pixels(image) # [G] Alpha mask or depth thresholding
    if not foreground_pixels:
        return 0.0
    return sum(foreground_pixels) / len(foreground_pixels)
```

**Parameters:**
- $K$: Number of albedo clusters. Typical values: 2–5 [S1].
- View Directions: Fixed to 6 canonical axes [S1].
- Lighting: Spherical Harmonics. Order not specified [S1].

**Edge Cases:**
- **No Foreground:** If an image has no foreground pixels, the mean intensity is undefined. The pseudocode handles this by returning 0.0 [G].
- **Degenerate Bounding Box:** If the bounding box is degenerate (zero volume), the view directions may be ill-defined. Not given in the sources [G].

## Subtopics

### [Single-category ShapeNet Training Protocol](21634-single-category-shapenet-training-protocol.md)
This protocol defines the training and evaluation configuration for single-category ShapeNet datasets, specifically chairs and cars, within the context of few-shot neural rendering. It addresses the problem of optimizing a neural radiance field from one or two input views by structuring the training schedule to balance convergence speed and generalization. It differs from the category-agnostic protocol by focusing on specific object classes and using fixed evaluation views (64 and 128) rather than random sampling for baseline comparisons.

## Operating characteristics
- **Time Complexity:** Depends on the number of views (6), the number of lighting configurations, and the complexity of the rendering engine. Not given in the sources.
- **Memory Complexity:** Stores rendered images for all configurations. Not given in the sources.
- **Strengths:** Ensures generalization of material properties by exposing the optimizer to diverse lighting and viewing conditions [S1].
- **Limitations:** Relies on spherical harmonics for lighting, which may not capture complex shadows or high-frequency lighting effects [G].
- **When to use:** When decomposing material properties (albedo) from multi-view images [G].
- **When not to use:** When high-fidelity lighting effects (e.g., complex shadows) are critical and SH is insufficient [G].

## Background
The method is used in the context of neural rendering optimization, specifically for material decomposition tasks where generalization across lighting and viewing conditions is required [S1]. The approach builds on previous work using mean pixel intensity differences for error metrics [S1].

## Sources
[S1] Downsampling scattering parameters for rendering anisotropic media, https://doi.org/10.1145/2980179.2980228, fetched 2026-10-28
