# Multi-Stage Error-Guided Sampling

Also called: GEP Training Strategy, Grid-Error-Patch Sampling

## Overview
Multi-Stage Error-Guided Sampling is a three-stage adaptive ray sampling strategy designed to accelerate the training of neural volumetric head avatars by efficiently allocating computational budget to difficult facial regions [S1]. It builds on [Error Map Importance Sampling](10550-error-map-importance-sampling.md) by structuring the sampling process into distinct phases: initial uniform coverage, error-driven refinement, and perceptual patch-based sampling [S1]. Unlike standard uniform or purely error-based sampling, this method explicitly separates the concerns of global initialization, local error reduction, and perceptual sharpness, addressing the inefficiency of uniform sampling in small, complex regions like the mouth and eyes [S1].

## How it works
The method operates in three sequential stages, each with specific inputs, data structures, and sampling logic [S1].

### Inputs and Outputs
*   **Inputs:** Image dimensions $W \times H$, a set of training images $\{I^{(i)}\}$, tracked meshes $\{\mathcal{M}^{(i)}\}$, UV position maps $\{G_o^{(i)}\}$, and reconstructed depth maps $\{D^{(i)}\}$ [S1]. Neural network model parameters [G].
*   **Outputs:** Refined neural volume representation and rendered images with reduced artifacts in challenging regions [S1].

### Data Structures
1.  **Grid Error Map ($E$):** A 2D array of size $8 \times 8$ [S1]. Each element $E_{r,c}$ stores the accumulated reconstruction error for the corresponding grid cell [S1].
2.  **Sampling Probabilities ($P$):** A 2D array of size $8 \times 8$, where $P_{r,c}$ represents the probability of sampling a ray from grid $(r,c)$ [S1].
3.  **Image Grids:** The image is partitioned into $8 \times 8$ non-overlapping equal-sized grids [S1]. Let $G_{r,c}$ denote the set of pixels in grid $(r,c)$ [G].

### Numbered Steps

#### Stage 1: Grid-Sample Stage (G-Stage)
1.  **Initialization:** Initialize the neural network model parameters and set the grid error map $E$ to zeros [G].
2.  **Grid Partitioning:** Divide the image into $8 \times 8$ equal-sized grids [S1].
3.  **Uniform Sampling:** For each grid $(r,c)$, randomly select one pixel (ray) uniformly from the pixels in $G_{r,c}$ [S1].
4.  **Rendering and Loss:** Render the selected rays using the current model [S1]. Compute the per-pixel loss (e.g., $L_2$) for each sampled ray [S1].
5.  **Error Accumulation:** For each grid $(r,c)$, accumulate the error of the sampled ray into $E_{r,c}$ [S1].
6.  **Update:** Update the model parameters using the computed losses [G].

#### Stage 2: Error-Sample Stage (E-Stage)
1.  **Probability Calculation:** Compute the sampling probability for each grid $(r,c)$ based on the error map $E$ from the G-Stage [S1]. The probability $P_{r,c}$ is proportional to the error $E_{r,c}$:
    $$ P_{r,c} = \frac{E_{r,c}}{\sum_{i=0}^{7} \sum_{j=0}^{7} E_{i,j}} $$
    [S1]
2.  **Dynamic Update:** During this stage, the error map is maintained at a smaller size and dynamically updated [S1].
3.  **Importance Sampling:** For each training step, sample grids according to the probability distribution $P$ [S1]. Within the selected grid, sample rays [G].
4.  **Rendering and Loss:** Render the sampled rays [S1]. Compute the loss [G].
5.  **Error Update:** Update the error map $E$ with the new errors [S1]. Update the model parameters [G].
6.  **Repeat:** Continue this stage until the model converges or a predefined number of epochs is reached [S1]. This stage allocates more computing budget to difficult facial regions (e.g., mouth interior, hair, eyes) [S1].

#### Stage 3: Patch-Sample Stage (P-Stage)
1.  **Patch Selection:** Instead of sampling individual pixels, sample rays belonging to an image patch [S1].
2.  **Rendering and Loss:** Render all rays in the selected patch [S1]. Compute the loss using both per-pixel losses (e.g., $L_2$) and patch-based perceptual loss [Zhang et al. 2018] [S1].
3.  **Update:** Update the model parameters [G].
4.  **Repeat:** Continue sampling patches until training is complete [S1]. This stage improves perceptual quality and reduces image blur [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def multi_stage_error_guided_sampling(image_width, image_height, grid_size, num_epochs_g, num_epochs_e, num_epochs_p, samples_per_epoch, patch_size, training_data):
    # Initialize model parameters [G]
    model_params = {}

    # Data structures [S1]
    error_map = [[0.0] * grid_size for _ in range(grid_size)]

    # Stage 1: Grid-Sample Stage (G-Stage) [S1]
    for _ in range(num_epochs_g):
        for r in range(grid_size):
            for c in range(grid_size):
                # Uniform sampling: one ray per grid [S1]
                x_min, x_max = c * (image_width // grid_size), (c + 1) * (image_width // grid_size)
                y_min, y_max = r * (image_height // grid_size), (r + 1) * (image_height // grid_size)
                px = random.randint(x_min, x_max - 1)
                py = random.randint(y_min, y_max - 1)

                # Render and compute L2 loss [S1]
                rendered = render_ray(model_params, px, py)
                target = training_data[px, py]
                loss = 0.0
                for pred, gt in zip(rendered, target):
                    loss += (pred - gt) ** 2

                # Error accumulation [S1]
                error_map[r][c] += loss

                # Update model parameters [G]
                model_params = update_model(model_params, loss)

    # Normalize error map [G]
    total_error = sum(sum(row) for row in error_map)
    if total_error == 0:
        total_error = 1e-8 # Guard against division by zero [G]

    # Stage 2: Error-Sample Stage (E-Stage) [S1]
    for _ in range(num_epochs_e):
        # Probability calculation [S1]
        probabilities = [[error_map[r][c] / total_error for c in range(grid_size)] for r in range(grid_size)]
        flat_probs = [probabilities[r][c] for r in range(grid_size) for c in range(grid_size)]

        # Importance sampling [S1]
        sampled_grids = random.choices([(r, c) for r in range(grid_size) for c in range(grid_size)], weights=flat_probs, k=samples_per_epoch)

        for r, c in sampled_grids:
            x_min, x_max = c * (image_width // grid_size), (c + 1) * (image_width // grid_size)
            y_min, y_max = r * (image_height // grid_size), (r + 1) * (image_height // grid_size)
            px = random.randint(x_min, x_max - 1)
            py = random.randint(y_min, y_max - 1)

            rendered = render_ray(model_params, px, py)
            target = training_data[px, py]
            loss = 0.0
            for pred, gt in zip(rendered, target):
                loss += (pred - gt) ** 2

            # Dynamic update of error map [S1]
            error_map[r][c] = loss

            model_params = update_model(model_params, loss)

        # Recalculate total error [S1]
        total_error = sum(sum(row) for row in error_map)
        if total_error == 0:
            total_error = 1e-8

    # Stage 3: Patch-Sample Stage (P-Stage) [S1]
    for _ in range(num_epochs_p):
        # Patch selection [S1]
        px = random.randint(0, image_width - patch_size)
        py = random.randint(0, image_height - patch_size)

        # Render patch [S1]
        rendered_patch = render_patch(model_params, px, py, patch_size)
        target_patch = training_data[py:py+patch_size, px:px+patch_size]

        # Per-pixel loss [S1]
        pixel_loss = 0.0
        for pred_row, gt_row in zip(rendered_patch, target_patch):
            for pred, gt in zip(pred_row, gt_row):
                pixel_loss += (pred - gt) ** 2

        # Perceptual loss [S1]
        perceptual_loss = compute_perceptual_loss(rendered_patch, target_patch)

        # Combined loss and update [S1]
        total_loss = pixel_loss + perceptual_loss
        model_params = update_model(model_params, total_loss)

# Standard volume rendering implementation [G]
def render_ray(params, x, y): return [0.0, 0.0, 0.0]

# Standard volume rendering implementation [G]
def render_patch(params, x, y, size): return [[0.0]*3 for _ in range(size)]

# Standard optimizer step implementation [G]
def update_model(params, loss): return params

# Standard perceptual loss implementation [G]
def compute_perceptual_loss(rendered, target): return 0.0
```

### Parameters
*   **Grid Size:** $8 \times 8$ [S1].
*   **Loss Functions:** $L_2$ loss for per-pixel errors [S1]; Perceptual loss [Zhang et al. 2018] for patch-based stage [S1].
*   **Typical Values:** Not given in the sources [S1].

### Edge Cases and Pitfalls
*   **Zero Error:** If all grid errors are zero, probability calculation fails. A small epsilon should be added to the denominator [G].
*   **Patch Size:** The size of the patch in P-Stage is not specified in the sources [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The method significantly improves image quality within the same number of training epochs compared to uniform sampling [S1]. It reduces artifacts in difficult facial regions (mouth, eyes, hair) [S1].
*   **Strengths:** Efficiently allocates computational budget to challenging regions. Improves perceptual quality.
*   **Limitations:** Requires multiple stages, which may complicate implementation.

## Background
The method was proposed in the paper "Neural Point-based Volumetric Avatar: Surface-guided Neural Points for Efficient and Photorealistic Volumetric Head Avatar" [S1]. It addresses the inefficiency of uniform ray sampling in neural head avatar rendering, where artifacts often appear in small, complex regions [S1]. The method builds on error-based importance sampling techniques [Sucar et al. 2021; Zhu et al. 2022] and incorporates perceptual loss for improved visual quality [Zhang et al. 2018; Luo et al. 2021; Menon et al. 2020] [S1].

## Sources
[S1] Neural Point-based Volumetric Avatar: Surface-guided Neural Points for Efficient and Photorealistic Volumetric Head Avatar, https://arxiv.org/abs/2307.05000v3, fetched 2026-10-31
