# Coarse-to-fine inverse rendering optimization with adaptive path count

Also called: Adaptive path count optimization, Coarse-to-fine inverse rendering

## Overview
This method is an iterative inverse rendering schedule that initializes a volumetric reconstruction at low resolution with a fixed number of light paths, then progressively increases both image resolution and path count upon loss saturation until convergence at maximum resolution [S1, unofficial]. It distinguishes itself from sibling methods by combining a coarse-to-fine resolution schedule with path recycling (reusing light paths across optimization iterations) to significantly accelerate convergence on GPUs, achieving faster runtimes than deterministic approaches or non-recycled stochastic methods [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Target images (ground truth), camera intrinsics and extrinsics, initial volumetric representation (initialized via space carving), and optimization hyperparameters (initial path count, max path count, resolution schedule) [S1, unofficial].
*   **Outputs:** Reconstructed volumetric parameters (e.g., extinction coefficients) and the final rendered images [S1, unofficial].

**Data Structures**
*   **Volumetric Grid:** Stores the medium properties (e.g., extinction coefficient) [S1, unofficial]. Initialized using space carving to estimate a photo-hull, with the average extinction coefficient set to the cloud's average extinction coefficient [S1, unofficial].
*   **Light Paths:** A set of $N$ sampled light paths [S1, unofficial]. These paths are recycled across multiple optimization iterations rather than being resampled fresh every iteration [S1, unofficial].

**Numbered Steps**
1.  **Initialization:** Initialize the volumetric reconstruction using space carving to estimate the photo-hull. Set the estimated photo-hull's average extinction coefficient to the cloud's average extinction coefficient [S1, unofficial].
2.  **Setup:** Begin optimization with ground truth images down-sampled to $30 \times 30$ pixels and $N = 10^6$ light paths [S1, unofficial].
3.  **Optimization Loop:**
    a. Perform differentiable volume rendering using the current volumetric parameters and the current set of $N$ light paths to compute the rendered image [G].
    b. Compute the loss $\mathcal{L}$ between the rendered image and the target image [G].
    c. Compute gradients $\nabla_\theta \mathcal{L}$ via backpropagation through the renderer [G]. Note: Using recycled paths biases the gradient estimator, but this bias is negligible in practice for stochastic optimization [S1, unofficial].
    d. Update the volumetric parameters $\theta$ using an optimizer (e.g., Adam) [G].
    e. Monitor the loss function [S1, unofficial].
4.  **Progression Check:** When the loss function saturates (stops decreasing significantly) [S1, unofficial]:
    a. Increase the image resolution [S1, unofficial].
    b. Increase the number of light paths $N$ [S1, unofficial].
    c. Repeat the optimization loop with the new resolution and path count [S1, unofficial].
5.  **Termination:** Continue the coarse-to-fine progression until the highest resolution is reached [S1, unofficial]. At the highest resolution, the path count is capped at $N = 5 \times 10^7$ [S1, unofficial].

**Formulas**
*   **Loss Saturation:** The condition for increasing resolution and path count is when the loss function reaches saturation. The exact mathematical threshold for "saturation" is not specified in the sources [S1, unofficial]. Implementers typically use a relative change criterion: $\frac{|\mathcal{L}_{t} - \mathcal{L}_{t-1}|}{|\mathcal{L}_{t-1}| + \epsilon} < \tau$, where $\tau$ is a small threshold [G].
*   **Path Recycling Bias:** Using the same paths across multiple iterations biases the gradient estimator, unlike unbiased methods requiring fresh paths per iteration. However, the bias is negligible in practice for stochastic optimization [S1, unofficial].

**Parameters**
*   **Initial Resolution:** $30 \times 30$ pixels [S1, unofficial].
*   **Initial Path Count ($N_{\text{start}}$):** $10^6$ light paths [S1, unofficial].
*   **Max Path Count ($N_{\text{max}}$):** $5 \times 10^7$ light paths [S1, unofficial].
*   **Path Recycling Period ($N_r$):** The sources mention testing $N_r = 1$ (fresh paths every iteration) and $N_r = 30$ (reusing paths for 30 iterations). $N_r = 30$ converges faster because it enables more iterations per second, despite each iteration contributing less to error reduction [S1, unofficial]. The optimal $N_r$ is not explicitly defined, but $N_r = 30$ is used in the reported results [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Gradient Bias:** Recycling paths introduces bias into the gradient estimator. While the sources state this bias is negligible in practice, it is a theoretical pitfall for methods requiring strict unbiased gradients [S1, unofficial].
*   **Convergence Criteria:** The definition of "loss saturation" is not formally defined. Implementers must define a heuristic (e.g., relative change in loss below a threshold) to trigger resolution and path count increases [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coarse_to_fine_inverse_rendering(target_images, camera_params, initial_voxel_grid, max_resolution, max_path_count, initial_path_count, initial_resolution, recycling_period):
    voxel_grid = initial_voxel_grid
    current_resolution = initial_resolution
    current_path_count = initial_path_count
    light_paths = None
    iteration_since_resample = 0
    prev_loss = float('inf')
    saturation_threshold = 1e-4  # [G] Relative change threshold for loss saturation

    while current_resolution != max_resolution:
        # Sample paths if recycling period reached
        if light_paths is None or iteration_since_resample >= recycling_period:
            light_paths = sample_light_paths(camera_params, voxel_grid, current_path_count)
            iteration_since_resample = 0

        # Render
        rendered_image = differentiable_volume_rendering(camera_params, voxel_grid, light_paths, current_resolution)

        # Target image downsampled to current resolution
        target_image = downsample(target_images, current_resolution)

        # Loss
        loss = compute_loss(rendered_image, target_image)

        # Gradients & Update
        gradients = compute_gradients(loss, voxel_grid)
        voxel_grid = update_voxel_grid(voxel_grid, gradients)

        iteration_since_resample += 1

        # Check saturation
        if abs(prev_loss - loss) / (abs(prev_loss) + 1e-8) < saturation_threshold:
            current_resolution = increase_resolution(current_resolution, max_resolution)
            current_path_count = min(current_path_count * 2, max_path_count)  # [G] Standard geometric scaling, capped at 5e7
            light_paths = None  # Reset to sample fresh at new scale
        prev_loss = loss

    return voxel_grid

def sample_light_paths(camera_params, voxel_grid, count):
    # [G] Standard Monte Carlo path sampling given camera and medium
    return [generate_path(camera_params, voxel_grid) for _ in range(count)]

def differentiable_volume_rendering(camera_params, voxel_grid, paths, resolution):
    # [G] Standard differentiable volume rendering equation
    return render_paths(camera_params, voxel_grid, paths)

def downsample(images, resolution):
    # [G] Standard bilinear or average pooling downsample
    return [resize_image(img, resolution) for img in images]

def compute_loss(rendered, target):
    # [G] Standard L2 loss
    return sum((r - t) ** 2 for r, t in zip(rendered, target)) / len(rendered)

def compute_gradients(loss, voxel_grid):
    # [G] Standard backpropagation through the renderer
    return gradient(loss, voxel_grid)

def update_voxel_grid(grid, gradients):
    # [G] Standard gradient descent step
    return grid - 0.01 * gradients

def increase_resolution(current, max_res):
    # [G] Standard resolution doubling or fixed step
    return tuple(min(c * 2, m) for c, m in zip(current, max_res))
```

## Subtopics

### Path Recycling
Reusing light paths across multiple optimization iterations to speed up GPU execution. It biases the gradient but is negligible in practice. $N_r=30$ is more efficient than $N_r=1$ [S1, unofficial].

### Coarse-to-Fine Schedule
Progressively increasing image resolution and path count upon loss saturation. Reduces initial computational cost [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method is significantly faster than deterministic approaches and non-recycled stochastic methods [S1, unofficial].
*   **Memory Complexity:** Depends on the number of light paths $N$ and the voxel grid size. $N$ scales up to $5 \times 10^7$ at maximum resolution [S1, unofficial].
*   **Measured Performance:** Plume scene: 3 hours runtime, $\epsilon = 25\%$, $\delta = 6\%$ [S1, unofficial]. Single Cloud scene: 6.5 hours runtime, $\epsilon = 53.8\%$, $\delta = -1.5\%$ [S1, unofficial]. Cloud Field scene: 127 hours runtime, $\epsilon = 52.5\%$, $\delta = 0.07\%$ [S1, unofficial].
*   **Hardware:** Tesla V100 DGXS 32GB GPU [S1, unofficial].
*   **Strengths:** Fast convergence, efficient GPU utilization via path recycling, handles complex scenes (clouds, plumes) [S1, unofficial].
*   **Limitations:** Biased gradients (though negligible), requires careful tuning of saturation criteria and recycling period [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The method was proposed in [S1, unofficial] to accelerate inverse rendering by leveraging GPU efficiency and path recycling. It builds on differentiable volume rendering [43-differentiable-volume-rendering.md] and optimization frameworks [17386-optimization-and-reconstruction-frameworks.md]. The authors compare their method to [Loeub et al., 2020] and [Levis et al., 2015], noting that their approach scales better to large problems. The method was tested on scenes generated by a Mitsuba fluid solver and Large Eddy Simulation (LES) [S1, unofficial].

## Sources
[S1] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
