# Adaptive Ray Shooting & Quadtree Subdivision
Also called: Adaptive quadtree subdivision, Image context based probability distribution

## Overview
Adaptive Ray Shooting & Quadtree Subdivision is a general strategy to accelerate the training of radiance fields by reducing ray redundancy during volume rendering [S1]. It solves the problem of excessive computational cost in multi-view synthesis by dynamically allocating sampling resources: it shoots fewer rays in simple regions and more rays in complex regions with dramatic color changes [S1]. Unlike specialized architectures like Plenoxels, TensoRF, or Instant-NGP that require specific data structures (sparse voxel grids, discrete tensor coordinates, or hash coding), this method is a general framework applicable to almost all radiance field-based methods without architectural modifications [S1].

## How it works
The method consists of two main components: a probability-based sampling function guided by image context, and an adaptive quadtree subdivision strategy that determines ray density based on rendering error [S1].

**Inputs and Outputs**
*   **Inputs:** A set of $N$ training images $\mathcal{I}$, a neural radiance field model $F_\Theta$ (or volume rendering function $V_\Theta$), and a target loss function [S1].
*   **Outputs:** Optimized model parameters $\Theta$ and a set of sampled rays $R_i$ for each image $I_i$ [S1].

**Data Structures**
*   **5D Point Representation:** Each sample is a 5D point consisting of 3D spatial coordinates $\mathbf{x} = (x, y, z) \in \mathbb{R}^3$ and 2D viewing direction $\mathbf{d} = (\theta, \phi) \in \mathbb{R}^2$ [S1].
*   **Quadtree:** A hierarchical spatial subdivision of the image plane where each node represents a rectangular region of pixels [S2]. Nodes are subdivided based on average rendering error [S1] or pixel contrast [S2].

**Formulas**
The training objective minimizes the volume rendering loss $L$ [S1]:

$$
L = \frac{1}{NM} \sum_{I_i \in \mathcal{I}} \sum_{r_{ki} \in R_i} ||V_\Theta(r_{ki}) - c_{ki}||_2^2
$$

Where:
*   $L$: Volume rendering loss.
*   $N$: Number of training images.
*   $M$: Number of rays per image (initially, or average).
*   $\mathcal{I}$: Set of all training images.
*   $R_i$: Set of rays generated from image $I_i$.
*   $r_{ki}$: The $k$-th ray from the $i$-th training image $I_i$.
*   $V_\Theta$: Volume rendering function mapping a ray to rendered color $\hat{c}_{ki}$.
*   $c_{ki}$: Target pixel color for ray $r_{ki}$.

For GPU-based contrast estimation (used in variants), the contrast $c(Q)$ of a quadtree node $Q$ is computed as [S2]:

$$
c(Q) = \frac{\sum_{q \in Q} (q - \text{mean}_{\text{rg}}(Q))^2}{|Q|}
$$

Where:
*   $q \in \mathbb{R}^3$: RGB values for every pixel in the quadtree node.
*   $\text{mean}_{\text{rg}}(Q) \in \mathbb{R}^3$: Mean values for the three channels of the quadtree's pixels.
*   $|Q|$: Number of pixels in the node.
*   $(q - \text{mean}_{\text{rg}}(Q))^2$: Element-wise square of the difference vector.

**Parameters**
*   $N$: Number of training images [S1].
*   $\mathcal{I}$: Set of all training images [S1].
*   $R_i$: Set of rays generated from training image $I_i$ [S1].
*   $r_{ki}$: The $k$-th ray from the $i$-th training image $I_i$ [S1].
*   $V_\Theta$: Volume rendering function [S1].
*   $c_{ki}$: Target pixel color for ray $r_{ki}$ [S1].
*   Contrast threshold: 0.1 (used to determine if a quadtree node should be subdivided) [S2].
*   Minimum pixel size: 1 (prevents subdivision below a certain resolution) [S2].

**Algorithm Steps**
1.  **Initialization:** Initialize the radiance field model $F_\Theta$ and the quadtree structure for each training image $I_i \in \mathcal{I}$ [S1, S2]. The initial quadtree consists of a single root node covering the entire image [S2].
2.  **Complexity Estimation:** For each quadtree node, compute a metric indicating local complexity [G]. In the general framework, this is the average rendering error in each node [S1]. In the GPU-optimized variant, this is pixel contrast using the contrast formula [S2].
3.  **Adaptive Subdivision:** Iterate through quadtree nodes. If the metric exceeds a threshold AND the node size is greater than the minimum pixel size, subdivide the node into four children [S1, S2]. Repeat until all nodes satisfy the stopping criteria or a maximum depth is reached [S2].
4.  **Ray Shooting:** For each leaf node in the final quadtree, generate rays [S1]. Shoot more rays in regions with larger rendering error or higher contrast [S1]. Specifically, prioritize pixels with dramatic color changes to reduce training burden while maintaining accuracy [S1].
5.  **Volume Rendering:** For each sampled ray $r_{ki}$, sample 5D points $\mathbf{x}, \mathbf{d}$ along the ray [S1]. Query the neural network $F_\Theta(\mathbf{x}, \mathbf{d})$ to obtain color $c$ and density $\sigma$ [S1]. Perform volume rendering to compute $\hat{c}_{ki} = V_\Theta(r_{ki})$ [S1].
6.  **Loss Computation and Update:** Compute the loss $L$ using the formula above [S1]. Update model parameters $\Theta$ via gradient descent [S1].
7.  **Iteration:** Repeat steps 2-6 for subsequent training iterations, updating the quadtree structure based on the average rendering error in each node [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class QuadtreeNode:
    def __init__(self, size, children=None, metric=0.0, x_offset=0, y_offset=0):
        self.size = size
        self.children = children
        self.metric = metric
        self.x_offset = x_offset
        self.y_offset = y_offset

    def subdivide(self, threshold, min_size):
        if self.size > min_size and self.metric > threshold:
            half = self.size // 2
            self.children = [QuadtreeNode(half, x_offset=self.x_offset + (i % 2) * half, y_offset=self.y_offset + (i // 2) * half) for i in range(4)]
        else:
            self.children = None

    def collect_leaf_rays(self, image):
        rays = []
        if self.children is None:
            for y in range(self.y_offset, self.y_offset + self.size):
                for x in range(self.x_offset, self.x_offset + self.size):
                    rays.append(Ray(x, y, image))
        else:
            for child in self.children:
                rays.extend(child.collect_leaf_rays(image))
        return rays

    def update_metrics(self, rendered_colors, targets, idx):
        if self.children is None:
            errors = [abs(rendered_colors[i] - targets[i]) for i in range(idx, idx + self.size**2)]
            self.metric = sum(errors) / len(errors) if errors else 0.0
        else:
            for child in self.children:
                child.update_metrics(rendered_colors, targets, idx)
            self.metric = sum(c.metric for c in self.children) / 4

class Ray:
    def __init__(self, x, y, image):
        self.x, self.y = x, y
        self.target_color = image[y, x]
        self.origin = (0, 0, 0)
        self.direction = (0, 0, 1)
        self.sample_distances = [0.1, 0.2, 0.3]

def volume_render(colors, densities, transmittance):
    accumulated_color = 0.0
    for c, d in zip(colors, densities):
        alpha = 1.0 - math.exp(-d)
        accumulated_color += c * alpha * transmittance
        transmittance *= 1.0 - alpha
    return accumulated_color

def compute_mse_loss(rendered, targets):
    return sum((r - t)**2 for r, t in zip(rendered, targets)) / len(rendered)

def adaptive_ray_shooting_and_quadtree_subdivision(training_images, model, num_iterations, contrast_threshold=0.1, min_pixel_size=1):
    # Initialize per-image quadtrees (root covers full image) [S1, S2]
    quadtrees = {img_id: QuadtreeNode(size=max(image.shape[:2]), x_offset=0, y_offset=0) for img_id, image in training_images.items()}

    for iteration in range(num_iterations):
        all_rays = []
        all_targets = []

        for img_id, image in training_images.items():
            qt = quadtrees[img_id]
            # Subdivide nodes based on metric [S1, S2]
            qt.subdivide(contrast_threshold, min_pixel_size)

            # Shoot rays for leaf nodes [S1]
            rays = qt.collect_leaf_rays(image)
            all_rays.extend(rays)
            all_targets.extend([ray.target_color for ray in rays])

        # Volume rendering [S1]
        rendered_colors = []
        for ray in all_rays:
            points_5d = [(ray.origin + t * ray.direction, ray.direction) for t in ray.sample_distances]
            colors, densities = model.query(points_5d)
            rendered_colors.append(volume_render(colors, densities, 1.0))

        # Loss and update [S1]
        loss = compute_mse_loss(rendered_colors, all_targets)
        model.update(loss)

        # Update quadtree metrics for next iteration [S1]
        for img_id, image in training_images.items():
            qt = quadtrees[img_id]
            qt.update_metrics(rendered_colors, all_targets, 0)

    return model
```

## Subtopics

### GPU-Based Quadtree Subdivision
A parallel algorithm to construct an image-space quadtree guided by visibility and density cues, executed on the GPU using a breadth-first strategy to avoid recursion and leverage shared memory for reductions [S2]. It differs from the general CPU-oriented description by optimizing the subdivision step for high throughput on GPU hardware, using sum-reduction techniques for contrast estimation [S2]. It is chosen when training on GPU resources and maximizing throughput is critical [S2].

## Operating characteristics
*   **Time Complexity:** Reduces training time by significantly lowering the number of rays sampled in simple regions [S1]. The adaptive nature means complexity scales with scene complexity rather than being fixed per pixel [S1].
*   **Memory Complexity:** Requires storage for the quadtree structure per image and the radiance field model [S1]. The GPU variant keeps all supporting data in GPU memory to eliminate costly transfers [S2].
*   **Measured Performance:** Achieves comparable accuracy to state-of-the-art methods with much faster training speed [S1]. Evaluated with NeRF and Plenoxels under widely used benchmarks [S1].
*   **Strengths:** General applicability to various radiance field methods and reduced training burden without sacrificing accuracy [S1]; efficient parallelization on GPU [S2].
*   **Limitations:** Requires iterative updates to the quadtree structure based on rendering errors, which may add overhead in early training stages [S1].

## Background
The method was introduced to address the high computational cost of training radiance fields, which typically requires shooting many rays per pixel [S1]. Previous methods like Plenoxels, TensoRF, and Instant-NGP achieved speedups through specific architectural changes (sparse voxel grids, discrete tensor coordinates, hash coding), but these were not easily adaptable to other neural radiance field variations [S1]. This general strategy was developed to provide a universal acceleration technique by reducing ray redundancy through adaptive sampling [S1]. It has been evaluated with NeRF and Plenoxels [S1].

## Sources
[S1] Fast Learning Radiance Fields by Shooting Much Fewer Rays, https://doi.org/10.1109/tip.2023.3267049, fetched 2026-10-26
[S2] Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..., https://arxiv.org/abs/2511.21459, fetched 2026-10-29
