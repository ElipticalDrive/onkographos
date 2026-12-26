# Context-Based Adaptive Ray Sampling with Quadtree Subdivision

Also called: Adaptive Quadtree Subdivision, Fast Learning Radiance Fields by Shooting Much Fewer Rays method, Ours, Prior/Posterior Probability Sampling, Probability-based Ray Sampling with Quadtree Subdivision, Quadtree Subdivision

## Overview
This method is a training-stage sampling strategy that accelerates radiance field learning by adaptively partitioning the image space using a quadtree structure [S1]. It solves the problem of redundant computation in trivial image regions by dynamically reducing the number of rays sampled in areas with low rendering error, while concentrating rays in complex regions [S1]. It sets itself apart from sibling methods like [Coarse-to-Fine NeRF](3406-coarse-to-fine-nerf.md) by using a hierarchical subdivision of the 2D image plane based on rendering error thresholds and prior probability distributions, rather than hierarchical sampling along the ray depth or occupancy grids [S1].

## How it works
The method operates during the training phase of a radiance field model (e.g., NeRF, Instant-NGP) [S1]. It does not accelerate inference; at test time, rays are sampled uniformly at the pixel level [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Training images $I_i$ with height $H_i$ and width $W_i$ [S1].
    *   Ground truth colors $c_i$ for each pixel [S1].
    *   Radiance field model parameters $\Theta$ [S1].
    *   Hyperparameters: Subdivision frequency, threshold $\alpha$, initial depth, random sampling ratio, $n_0$ [S1].
*   **Outputs:**
    *   Updated radiance field model $\Theta$ [S1].
    *   Adaptive ray distribution for subsequent training epochs [S1].

### Data Structures
*   **Quadtree:** Constructed independently for each input view [S1].
    *   Each node represents a rectangular block of the image [S1].
    *   Leaf nodes represent the smallest blocks where rays are sampled [S1].
    *   Nodes have a state: `unmarked` (active) or `marked` (converged) [S1].
    *   Initial depth is set to 2 or 3 [S1].
*   **Error Buffer:** Stores the average rendering error $e_F$ for each leaf node $F$ at the end of each epoch [S1].

### Prior Probability Distribution (Context-Based Sampling)
Before subdivision, or within active leaf nodes, rays are sampled based on image context to prioritize non-trivial areas [S1].

1.  **Patch Variance Calculation:** For each pixel $(u, v)$, calculate the variance of color in a $3 \times 3$ patch [S1]:
    $$
    \text{variance}(c(u, v)) = \frac{1}{9} \sum_{x \in \{u-1, u, u+1\}} \sum_{y \in \{v-1, v, v+1\}} [c(x, y) - \bar{c}]^2
    $$
    where $\bar{c}$ is the mean color of the 9 pixels in the patch [S1].
2.  **Probability Density:** The variance serves as the prior probability density $g'(u, v)$ for sampling rays at $(u, v)$ [S1].
3.  **Random Sampling Ratio:** To ensure trivial areas (smooth surfaces) are also learned, a fraction of rays (typically 50%) are sampled randomly across the image, while the remainder follows the probability distribution [S1].

### Posterior Probability Distribution (Subdivision Logic)
After sampling and rendering, the quadtree is updated based on rendering error [S1].

1.  **Error Calculation:** For each leaf node $F$, calculate the average rendering error $e_F$ over all rays $r_i$ emitted from pixels in $F$:
    $$
    e_F = \text{mean}_{r_i \in F} (V_\Theta(r_i) - c_i)
    $$
    where $V_\Theta(r_i)$ is the rendered color and $c_i$ is the ground truth color [S1].
2.  **Subdivision Decision:**
    *   If $e_F < \alpha$ (threshold, typically $10^{-3}$): Mark node $F$ as `converged` [S1]. It is not subdivided further. Only $n_0$ rays are sampled in this node in future epochs [S1].
    *   If $e_F \ge \alpha$: Subdivide node $F$ into four equal-sized child leaf nodes [S1].

### Ray Count Formula
The total number of rays $M_{il}$ emitted from image $I_i$ after $l$ subdivisions is:
$$
M_{il} = Q_{l1} \times \frac{H_i W_i}{4^l} + Q_{l2} \times n_0
$$
where:
*   $Q_{l1}$ is the number of unmarked (active) leaf nodes [S1].
*   $Q_{l2}$ is the number of marked (converged) leaf nodes [S1].
*   $n_0$ is the constant number of rays sampled per marked node (typically 10) [S1].

### Algorithm Steps
1.  **Initialization:**
    *   For each view, initialize a quadtree to depth $D_{init}$ (2 or 3) [S1].
    *   Set subdivision frequency (e.g., every 3 epochs) [S1].
2.  **Training Loop (per epoch):**
    *   **Ray Sampling:**
        *   For each leaf node $F$:
            *   Determine number of rays to sample.
            *   If $F$ is `marked`: Sample $n_0$ rays randomly within $F$ [S1].
            *   If $F$ is `unmarked`:
                *   Calculate prior probability for each pixel in $F$ using variance [S1].
                *   Sample rays: 50% according to prior probability, 50% randomly [S1].
        *   Render rays using $V_\Theta$ and compute loss [S1].
    *   **Error Collection:**
        *   At the end of the epoch, compute $e_F$ for all leaf nodes $F$ [S1].
    *   **Quadtree Update (if epoch % frequency == 0):**
        *   For each leaf node $F$:
            *   If $e_F < \alpha$: Mark $F$ as `converged` [S1].
            *   If $e_F \ge \alpha$: Subdivide $F$ into 4 children [S1].
3.  **Finetuning (Optional):**
    *   At the last epoch, randomly sample rays across the whole image to finetune the radiance field [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def train_with_adaptive_quadtree(model, images, ground_truth, epochs,
                                 subdivision_freq=3, threshold=1e-3,
                                 init_depth=2, n0=10, random_ratio=0.5):
    """
    Train a radiance field using context-based adaptive ray sampling with quadtree subdivision.
    """
    num_views = len(images)
    quadtrees = []
    for i in range(num_views):
        h, w = images[i].shape[:2]
        qt = Quadtree(height=h, width=w, depth=init_depth)
        quadtrees.append(qt)

    for epoch in range(epochs):
        for view_idx in range(num_views):
            image = images[view_idx]
            gt = ground_truth[view_idx]
            qt = quadtrees[view_idx]
            h, w = image.shape[:2]

            rays_to_render = []
            leaf_errors = []

            for leaf in qt.get_leaves():
                if leaf.is_marked:
                    num_rays = n0
                else:
                    num_rays = leaf.height * leaf.width

                leaf_rays = []
                for _ in range(num_rays):
                    px, py = random.randint(leaf.x, leaf.x + leaf.width - 1), \
                             random.randint(leaf.y, leaf.y + leaf.height - 1)
                    prob = calculate_patch_variance(image, px, py)

                    if random.random() < random_ratio:
                        rx, ry = random.randint(leaf.x, leaf.x + leaf.width - 1), \
                                 random.randint(leaf.y, leaf.y + leaf.height - 1)
                    else:
                        rx, ry = weighted_random_pixel(leaf, get_variance_map(image, leaf))

                    ray = generate_ray(view_idx, rx, ry)
                    leaf_rays.append(ray)

                rays_to_render.extend(leaf_rays)

                rendered_colors = model.render(leaf_rays)
                gt_colors = get_ground_truth_colors(leaf_rays, gt)
                leaf_error = mean_absolute_error(rendered_colors, gt_colors)
                leaf_errors.append((leaf, leaf_error))

            model.update_parameters(rays_to_render, gt_colors)

        if (epoch + 1) % subdivision_freq == 0:
            for view_idx in range(num_views):
                qt = quadtrees[view_idx]
                leaf_errors = qt.get_leaf_errors()
                for leaf, error in leaf_errors:
                    if error < threshold:
                        leaf.mark_converged()
                    else:
                        leaf.subdivide()

    # Finetuning at last epoch
    for view_idx in range(num_views):
        image = images[view_idx]
        h, w = image.shape[:2]
        for _ in range(h * w):
            rx, ry = random.randint(0, w - 1), random.randint(0, h - 1)
            ray = generate_ray(view_idx, rx, ry)
            model.render([ray])

class Quadtree:
    def __init__(self, height, width, depth):
        self.height = height
        self.width = width
        self.depth = depth
        self.root = Node(0, 0, height, width, depth)
        self._build()
        self._leaf_errors = []

    def _build(self):
        self.root.subdivide_recursive(self.depth)

    def get_leaves(self):
        leaves = []
        self.root.collect_leaves(leaves)
        return leaves

    def get_leaf_errors(self):
        return self._leaf_errors

    def update_errors(self, errors):
        self._leaf_errors = errors

class Node:
    def __init__(self, x, y, height, width, depth):
        self.x = x
        self.y = y
        self.height = height
        self.width = width
        self.depth = depth
        self.children = None
        self.is_marked = False

    def subdivide_recursive(self, max_depth):
        if self.depth >= max_depth:
            return
        self.children = [
            Node(self.x, self.y, self.height // 2, self.width // 2, self.depth + 1),
            Node(self.x + self.width // 2, self.y, self.height // 2, self.width // 2, self.depth + 1),
            Node(self.x, self.y + self.height // 2, self.height // 2, self.width // 2, self.depth + 1),
            Node(self.x + self.width // 2, self.y + self.height // 2, self.height // 2, self.width // 2, self.depth + 1)
        ]
        for child in self.children:
            child.subdivide_recursive(max_depth)

    def collect_leaves(self, leaves):
        if self.children is None:
            leaves.append(self)
        else:
            for child in self.children:
                child.collect_leaves(leaves)

    def mark_converged(self):
        self.is_marked = True

    def subdivide(self):
        if self.children is None:
            self.children = [
                Node(self.x, self.y, self.height // 2, self.width // 2, self.depth + 1),
                Node(self.x + self.width // 2, self.y, self.height // 2, self.width // 2, self.depth + 1),
                Node(self.x, self.y + self.height // 2, self.height // 2, self.width // 2, self.depth + 1),
                Node(self.x + self.width // 2, self.y + self.height // 2, self.height // 2, self.width // 2, self.depth + 1)
            ]

def calculate_patch_variance(image, u, v):
    h, w = image.shape[:2]
    patch = []
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            x, y = max(0, min(w - 1, u + dx)), max(0, min(h - 1, v + dy))
            patch.append(image[y, x])
    mean_val = sum(patch) / 9.0
    return sum((c - mean_val) ** 2 for c in patch) / 9.0

def get_variance_map(image, leaf):
    h, w = image.shape[:2]
    prob_map = {}
    for y in range(leaf.y, leaf.y + leaf.height):
        for x in range(leaf.x, leaf.x + leaf.width):
            prob_map[(x, y)] = calculate_patch_variance(image, x, y)
    return prob_map

def weighted_random_pixel(leaf, prob_map):
    pixels = list(prob_map.keys())
    weights = [prob_map[p] for p in pixels]
    total = sum(weights)
    if total == 0:
        return random.choice(pixels)
    weights = [w / total for w in weights]
    r = random.random()
    cumulative = 0.0
    for p, w in zip(pixels, weights):
        cumulative += w
        if r <= cumulative:
            return p
    return pixels[-1]

def generate_ray(view_idx, x, y):
    return {"view_idx": view_idx, "x": x, "y": y}

def get_ground_truth_colors(rays, gt):
    return [gt[r["y"], r["x"]] for r in rays]

def mean_absolute_error(rendered, gt):
    return sum(abs(r - g) for r, g in zip(rendered, gt)) / len(rendered)

def update_model_parameters(model, rays, gt_colors):
    """Standard gradient descent update for the radiance field model [G]."""
    model.zero_grad()
    loss = mean_absolute_error(model.render(rays), gt_colors)
    loss.backward()
    model.step()
```

### Parameters and Typical Values
*   **Subdivision Frequency:** Every 3 epochs [S1].
*   **Threshold ($\alpha$):** $10^{-3}$ [S1].
*   **Initial Quadtree Depth:** 2 or 3 [S1].
*   **$n_0$ (Rays per marked node):** 10 [S1].
*   **Random Sampling Ratio:** 50% [S1].
*   **Patch Size for Variance:** $3 \times 3$ (insensitive to $5 \times 5$, $7 \times 7$, $9 \times 9$) [S1].

### Edge Cases and Pitfalls
*   **Boundary Conditions:** When calculating patch variance at image edges, the $3 \times 3$ patch coordinates must be clamped to the image bounds [S1].
*   **Test-Time Rendering:** The method is only applicable during training. At test time, rays must be sampled uniformly at the pixel level to match the ground truth resolution [S1].
*   **Threshold Sensitivity:** The threshold $\alpha$ controls the trade-off between subdivision frequency and ray reduction; improper values affect convergence speed and final accuracy [S1].

## Subtopics

### [Hierarchical Viewing Cube Sampling](10010-hierarchical-viewing-cube-sampling.md)
A method for computing scattering convolutions by adaptively placing viewing cubes along rays. It differs by operating in 3D scattering space rather than 2D image space, using quadtree subdivision to balance interpolation accuracy and sampling density for high-dimensional integrals.

## Operating characteristics
*   **Time Complexity:** Training time is reduced by 15-40% compared to baseline methods [S1].
    *   NeRF on Realistic Synthetic 360°: 22.0h to 16.9h (23% reduction) [S1].
    *   Plenoxels on Realistic Synthetic 360°: 25.6min to 19.6min (23% reduction) [S1].
    *   Instant-NGP on Realistic Synthetic 360°: 264s to 217s (18% reduction) [S1].
    *   Plenoxels on LLFF: 66.6min to 40.4min (39% reduction) [S1].
    *   Instant-NGP on Tanks and Temples: 354s to 285s (19% reduction) [S1].
    *   NeuS on DTU: 9.2h to 7.3h (21% reduction) [S1].
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Performance:** Achieves comparable or better PSNR, SSIM, and LPIPS scores than baselines [S1].
    *   Instant-NGP PSNR: 32.04 to 32.44 [S1].
    *   Plenoxels LLFF PSNR: 24.60 to 25.12 [S1].
    *   NeuS DTU Chamfer Distance: 0.87 to 0.73 [S1].
*   **Strengths:** Reduces training burden in trivial areas; captures details in complex areas; general framework applicable to multiple radiance field models (NeRF, NeRF++, Plenoxels, Instant-NGP, Mip-NeRF 360, NeuS) [S1].
*   **Limitations:** Only accelerates training, not inference; requires periodic error collection and quadtree updates, adding slight overhead at subdivision steps [S1].

## Background
The method was introduced in "Fast Learning Radiance Fields by Shooting Much Fewer Rays" (2023) [S1]. It builds on the observation that rendering error correlates with image complexity, allowing for adaptive ray distribution [S1]. It differs from prior work like iMap, which uses rendering loss to determine point counts per fixed-size block, by using error to drive quadtree subdivision and context-based sampling within blocks [S1].

## Sources
[S1] Fast Learning Radiance Fields by Shooting Much Fewer Rays, https://doi.org/10.1109/tip.2023.3267049, fetched 2026-10-26
