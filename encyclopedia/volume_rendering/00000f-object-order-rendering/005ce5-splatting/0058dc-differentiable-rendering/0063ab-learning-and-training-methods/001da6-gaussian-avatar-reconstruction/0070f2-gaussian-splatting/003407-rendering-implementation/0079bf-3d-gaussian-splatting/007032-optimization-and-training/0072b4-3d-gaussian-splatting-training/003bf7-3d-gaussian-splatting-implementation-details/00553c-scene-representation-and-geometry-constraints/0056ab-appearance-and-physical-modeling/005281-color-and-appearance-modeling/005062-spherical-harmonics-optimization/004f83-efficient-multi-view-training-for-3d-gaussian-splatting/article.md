# Efficient Multi-View Training for 3D Gaussian Splatting

Also called: Multi-View Mini-Batch Training for 3DGS, Thread-Efficient Partial Rendering for Multi-View 3DGS

## Overview
This method enables stable optimization of 3D Gaussian Splatting (3DGS) by training on multiple views per iteration, addressing the high variance of gradients inherent in the standard single-view approach [S1, unofficial]. It distinguishes itself from standard 3DGS by replacing the single-image mini-batch with a multi-image batch, while overcoming the rasterization overhead and adaptive density control incompatibilities that typically prevent such an implementation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ training images with corresponding camera poses; 3D Gaussian primitives $\{G_i\}$ defined by mean $\mu_i$, covariance $\Sigma_i$, opacity $o_i$, and spherical harmonic coefficients for color $c_i$; learning rate $\eta_t$ [S1, unofficial].
*   **Outputs:** Updated Gaussian parameters $w_{t+1}$; rendered images $\hat{C}(p)$ [S1, unofficial].

**Data Structures:**
The rasterizer splits the image into tiles [S1, unofficial]. A single thread block is allocated to a single tile [S1, unofficial]. Threads within a block cooperate to preprocess Gaussians and render pixels for that tile [S1, unofficial]. A thread is freed only when all peer threads in the same block have completed their work [S1, unofficial].

**Method Steps:**

1.  **Mini-Batch Construction:**
    Instead of selecting a single image, select a subset of $K$ images to form the mini-batch for the current iteration [S1, unofficial].

2.  **Thread-Efficient Partial Rendering:**
    Standard naive multi-view rendering incurs significant overhead because the tile-based rasterizer allocates one block per tile per image [S1, unofficial]. Rendering multiple images simultaneously causes idle threads when some blocks finish before others [S1, unofficial]. The method employs thread-efficient partial rendering to distribute the workload such that threads are not blocked waiting for other images' tiles to complete if their own work is done, minimizing idle time across the multi-view batch [S1, unofficial].

3.  **Gradient Estimation and Variance Reduction:**
    The method relies on the observation that multi-view mini-batches yield smaller gradient variance than single-view batches [S1, unofficial]. The variance of vectors $x$ is defined as $V(x) := E[\|x - \mu\|_2^2]$ where $E[x] = \mu$ [S1, unofficial]. The variance for a mini-batch $B_k$ is estimated via Monte Carlo sampling:
    $$ V_{B_k \in S} (\nabla \bar{\phi}_k) = E[\|\nabla \bar{\phi}_k - P(w_t)\|_2^2] $$
    where $K$ mini-batches are sampled to estimate this variance [S1, unofficial]. Lower variance leads to more stable optimization [S1, unofficial].

4.  **Weight Update:**
    The weights are updated using the standard SGD step:
    $$ w_{t+1} = w_t - \eta_t \nabla \bar{\phi}_k (w_t) $$
    where $\nabla \bar{\phi}_k (w_t) = \frac{1}{|B_k|} \sum_{i \in B_k} \nabla \phi_i (w_t)$ [S1, unofficial].

5.  **Adaptive Density Control (ADC) Adjustment:**
    Standard ADC assumes all 2D positional gradients reside within a single image plane [S1, unofficial]. Multi-view training computes gradients across different image planes, making direct arithmetic between these vectors invalid and leading to suboptimal densification [S1, unofficial]. The method requires a modified densification strategy that aggregates positional gradients from all views to make splitting and cloning decisions consistently in 3D space rather than relying on single-plane gradient magnitudes [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_multi_view_3dgs(Gaussians, Images, Cameras, num_iterations, K):
    for t in range(num_iterations):
        # 1. Select multiple images for the mini-batch
        batch_indices = random.sample(range(len(Images)), K)
        batch_images = [Images[i] for i in batch_indices]
        batch_cameras = [Cameras[i] for i in batch_indices]

        # 2. Thread-efficient partial rendering
        rendered_colors = []
        for image, camera in zip(batch_images, batch_cameras):
            tiles = split_image_into_tiles(image)
            tile_colors = []
            for tile in tiles:
                visible_G = preprocess_gaussians(Gaussians, tile, camera)
                color = render_tile(visible_G, tile, camera)
                tile_colors.append(color)
            rendered_colors.append(assemble_image(tile_colors))

        # 3. Compute loss and gradients
        total_loss = 0.0
        all_gradients = []
        for color, gt in zip(rendered_colors, batch_images):
            loss = compute_loss(color, gt)
            total_loss += loss
            grad = compute_gradients(loss, Gaussians)
            all_gradients.append(grad)

        # Average gradients over the multi-view batch
        avg_gradient = sum(all_gradients) / len(all_gradients)

        # 4. Update parameters
        Gaussians.update(avg_gradient, learning_rate=eta_t)

        # 5. Adaptive Density Control (ADC)
        Gaussians.adaptive_density_control_multi_view(all_gradients)
    return Gaussians

def split_image_into_tiles(image):
    # Splits the image into a grid of tiles for parallel processing
    return [image[y:y+H, x:x+W] for y in range(0, image.height, H) for x in range(0, image.width, W)]

def preprocess_gaussians(Gaussians, tile, camera):
    # Culling, projection, and organization of 3D Gaussian primitives for the tile
    visible = []
    for G in Gaussians:
        if is_in_tile(G, tile, camera):
            visible.append(project_gaussian(G, camera))
    return visible

def render_tile(visible_G, tile, camera):
    # Alpha-blending sorted Gaussians for each pixel in the tile
    # Threads cooperate; freed when all peers finish
    color = zeros_like(tile)
    for p in tile.pixels:
        T = 1.0
        for G in visible_G:
            alpha = G.opacity * exp(-0.5 * (p - G.mean).T @ inv(G.cov) @ (p - G.mean))
            color[p] += G.color * T * alpha
            T *= (1.0 - alpha)
    return color

def assemble_image(tile_colors):
    # Reconstructs the full image from tile outputs
    return concatenate_tiles(tile_colors)

def compute_loss(rendered, ground_truth):
    # Standard photometric loss (e.g., L1 + D-SSIM)
    return sum(abs(rendered - ground_truth)) / len(rendered)

def compute_gradients(loss, Gaussians):
    # Standard backpropagation of the loss w.r.t. Gaussian parameters
    grad = initialize_zeros_like(Gaussians)
    for pixel in rendered_pixels:
        grad += gradient_of_loss_wrt_Gaussians(pixel)
    return grad

def adaptive_density_control_multi_view(gradients):
    # Aggregates positional gradients from multiple views in 3D space
    # to perform splitting and cloning consistently across planes
    aggregated = aggregate_gradients_3d(gradients)
    for G in Gaussians:
        if norm(G.positional_gradient) > threshold:
            split_or_clone(G)
```

## Operating characteristics
*   **Time Complexity:** Theoretically higher per-iteration cost than single-view 3DGS due to rendering multiple images, but mitigated by thread-efficient partial rendering which reduces the overhead of idle threads [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Multi-view training results in smaller variance of mini-batch gradients, leading to more stable optimization compared to single-view training [S1, unofficial].
*   **Strengths:** More stable convergence; better utilization of training data per iteration [S1, unofficial].
*   **Limitations:** Requires careful handling of ADC to avoid suboptimal densification; naive implementation suffers from significant overhead [S1, unofficial].

## Background
3D Gaussian Splatting (3DGS) typically uses single-view mini-batch training because its rasterization pipeline makes gathering individual pixels from multiple images difficult, requiring rendering every pixel of all images in a single iteration which incurs considerable overhead [S1, unofficial]. NeRF, in contrast, uses multi-view mini-batches [S1, unofficial]. The method was introduced to bridge this gap, showing that multi-view training leads to smaller gradient variance and more stable optimization [S1, unofficial].

## Sources
[S1] Efficient multi-view training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2506.12727, fetched 2026-10-26 (unofficial)
