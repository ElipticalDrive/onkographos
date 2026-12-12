# Parameter Initialization

Also called: Emission, Roughness, and Specular Initialization, Median Texture Initialization for Diffuse Color

## Overview
Parameter initialization establishes neutral or geometrically consistent starting states for inverse rendering pipelines to prevent optimization from converging to poor local minima or suffering from vanishing or saturated gradients [S1, S2]. It differs from sibling techniques by focusing on specific statistical properties of BRDF lobes and environment map sampling, such as spherical Fibonacci lattices, rather than general coordinate or spherical harmonic basis initialization [S1, S2]. Builds on [Parameter and Coordinate Initialization](17024-parameter-and-coordinate-initialization.md) by applying its neutral-state principle to inverse rendering parameters [S1, S2].

## How it works
The method initializes parameters for inverse rendering systems that estimate geometry (signed distance fields), material properties (diffuse albedo, specular BRDF), and lighting (environment maps) [S1, S2].

### Inputs and Outputs
- **Inputs**: Input reference images (potentially with varying exposure), object bounding box, number of environment map lobes [S1, S2].
- **Outputs**: Initialized SDF weights $\Theta$, diffuse albedo function $a(x; \Phi)$, specular BRDF parameters ($\lambda, \mu$), environment map lobes, and pre-scaled input images [S1, S2].

### Data Structures
Not given in the sources.

### Steps
1. **Input Image Scaling** [S1]: Scale all input images by a constant factor such that the median intensity of all scaled images is $0.5$ to handle varying exposure across captures [S1].
2. **SDF Initialization** [S1]: Initialize SDF weights $\Theta$ using the method from [12] to ensure the initial shape is roughly a sphere [S1].
3. **Diffuse Albedo Initialization** [S1, S2]: Initialize the diffuse albedo $a(x; \Phi)$ such that the predicted albedo is $\sim 0.5$ at all locations inside the object bounding box [S1]. For spatially-varying color, build a median texture by iterating over all available reference pictures and projecting them into texture space [S2]. Use an online median estimator to manage memory for tens of thousands of views [S2]. The median is preferred over the mean to suppress view-dependent effects like specular reflections [S2].
4. **Specular BRDF Initialization** [S1]: Initialize lobe sharpness $\lambda$ randomly from the interval $[95, 125]$ [S1]. Initialize specular albedo $\mu$ randomly from the interval $[0.18, 0.26]$ [S1].
5. **Environment Map Initialization** [S1]: Initialize lobes to distribute uniformly on the unit sphere using a spherical Fibonacci lattice [18] [S1]. Assign monochrome colors to the lobes [S1]. Scale the randomly initialized lobes' amplitudes so that the initial rendered pixel intensity output by the pipeline is $\sim 0.5$ [S1].
6. **Neutral Material Parameters** [S2]: Initialize emission to $0$ [S2]. Initialize roughness to $0.5$ [S2]. Initialize specular to $0.5$ [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def initialize_parameters(input_images, bounding_box, num_env_lobe):
    # Step 1: Scale input images
    all_pixels = [pixel for img in input_images for pixel in img.flatten()]
    median_intensity = sorted(all_pixels)[len(all_pixels) // 2]
    scale_factor = 0.5 / median_intensity
    scaled_images = [[pixel * scale_factor for pixel in img_row] for img_row in input_images]

    # Step 2: SDF Initialization
    # [G] Specific SDF initialization method from [12] is not detailed in the sources.
    sdf_weights = None

    # Step 3: Diffuse Albedo Initialization
    # Option A: Constant ~0.5 (S1)
    diffuse_albedo_init = 0.5

    # Option B: Median Texture (S2)
    # [G] Online median estimator implementation details are not provided in the sources.
    diffuse_texture = None

    # Step 4: Specular BRDF Initialization
    lambda_sharpness = random.uniform(95, 125)
    mu_albedo = random.uniform(0.18, 0.26)

    # Step 5: Environment Map Initialization
    # Generate positions using spherical Fibonacci lattice [G]
    env_positions = []
    for i in range(num_env_lobe):
        y = 1.0 - (2.0 * i + 1.0) / num_env_lobe
        theta = i * 2.399963232
        x = math.cos(theta) * math.sqrt(1.0 - y * y)
        z = math.sin(theta) * math.sqrt(1.0 - y * y)
        env_positions.append((x, y, z))

    # Initialize monochrome colors (e.g., gray)
    env_colors = [(1.0, 1.0, 1.0) for _ in range(num_env_lobe)]

    # Randomly initialize amplitudes
    env_amplitudes = [random.uniform(0, 1) for _ in range(num_env_lobe)]

    # Scale amplitudes so initial render intensity is ~0.5
    # [G] Exact scaling requires a forward pass through the rendering pipeline to measure output intensity, as the gain depends on the specific BRDF and sampling strategy [S1].
    # env_amplitudes = [amp * target_intensity / current_intensity for amp in env_amplitudes]

    # Step 6: Neutral Material Parameters
    emission = 0.0
    roughness = 0.5
    specular = 0.5

    return {
        'sdf_weights': sdf_weights,
        'diffuse_albedo': diffuse_albedo_init,
        'lambda': lambda_sharpness,
        'mu': mu_albedo,
        'env_map': {'positions': env_positions, 'colors': env_colors, 'amplitudes': env_amplitudes},
        'emission': emission,
        'roughness': roughness,
        'specular': specular,
        'scaled_images': scaled_images
    }
```

### Edge Cases and Pitfalls
- **Environment Map Intensity** [S1]: If the initial environment map is too bright or too dark, the diffuse albedo MLP may get stuck, predicting all zeros or ones during training [S1]. The scaling step (Step 5) is critical to avoid this [S1].
- **Memory Constraints** [S2]: When dealing with tens of thousands of views, storing all projected textures in memory is infeasible [S2]. An online median estimator must be used instead of batch processing [S2].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [S1, S2]
- **Memory Complexity**: Not given in the sources. [S1, S2]
- **Strengths**: Prevents gradient saturation in MLPs; handles varying exposure in input data; suppresses specular artifacts in diffuse color initialization [S1, S2].
- **Limitations**: Requires a forward pass or gain estimation to scale environment map amplitudes correctly [S1].

## Background
This initialization strategy originates from inverse rendering pipelines that use neural representations for geometry and materials [S1, S2]. PhySG [S1] introduced the specific initialization for SDFs, specular BRDF lobes, and environment maps using spherical Fibonacci lattices to ensure stable training. Material and Lighting Reconstruction [S2] contributed the median texture initialization for spatially-varying diffuse color and the neutral parameter settings for emission, roughness, and specular.

## Sources
[S1] PhySG: Inverse Rendering with Spherical Gaussians for Physics-based Material Editing and Relighting, https://doi.org/10.1109/cvpr46437.2021.00541, fetched 2026-10-26
[S2] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
