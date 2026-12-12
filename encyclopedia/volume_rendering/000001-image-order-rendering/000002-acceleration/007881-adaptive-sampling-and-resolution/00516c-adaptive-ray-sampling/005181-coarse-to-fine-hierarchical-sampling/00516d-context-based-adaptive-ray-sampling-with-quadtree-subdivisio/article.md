# Context-Based Adaptive Ray Sampling with Quadtree Subdivision

Also called: Adaptive Quadtree Subdivision, Fast Learning Radiance Fields by Shooting Much Fewer Rays method, Ours, Prior/Posterior Probability Sampling, Probability-based Ray Sampling with Quadtree Subdivision, Quadtree Subdivision

## Overview
This method is a training-stage sampling strategy for neural radiance fields that reduces training time by adaptively distributing rays based on image context and rendering error [S1]. It constructs a quadtree on each input view to partition the image space, sampling more rays in nontrivial areas (high color change/high rendering error) and fewer in trivial areas [S1]. It sets itself apart from uniform sampling by using a quadtree hierarchy to dynamically adjust ray distribution based on accumulated rendering error [S1]. Unlike siblings such as [Coarse-to-Fine NeRF](3406-coarse-to-fine-nerf.md) which focus on hierarchical scene representation, this method focuses on dynamic ray count reduction via image-space subdivision [S1].

## How it works
The method operates in two phases: prior probability-based sampling to guide initial ray placement, and posterior probability-based quadtree subdivision to reduce ray counts in converged regions [S1]. It is applied only during training; at test time, rays are sampled uniformly at the pixel level [S1].

### Inputs and Outputs
*   **Inputs:** Input views (images) with dimensions $H_i \times W_i$; ground truth colors $c_i$; a neural radiance field model $\Theta$; hyperparameters: initial quadtree depth $D_{init} \in \{2, 3\}$, subdivision threshold $\alpha$, subdivision frequency $F_{sub}$, random sampling ratio $r_{rand}$, constant rays for marked nodes $n_0$ [S1].
*   **Outputs:** Updated quadtree structure per view; reduced set of rays for training; rendered colors $\hat{c}$ [S1].

### Data Structures
1.  **Quadtree Node:**
    *   `region`: Tuple $(x, y, w, h)$ representing the bounding box of the node in image coordinates [G].
    *   `depth`: Integer current depth of the node [G].
    *   `marked`: Boolean. True if the node has converged (error $< \alpha$) [S1].
    *   `children`: List of 4 child nodes (None if leaf) [G].
    *   `error`: Scalar average rendering error accumulated over the last subdivision interval [S1].
2.  **Leaf Node List:** A list of all current leaf nodes in the quadtree for each view [G].

### Steps

1.  **Initialization:**
    For each input view $I_i$ with height $H_i$ and width $W_i$:
    *   Construct a quadtree of depth $D_{init}$ [S1].
    *   Initially, all leaf nodes are unmarked [G].
    *   The total number of rays $M_i$ is initially $H_i \times W_i$ (one ray per pixel) [S1].

2.  **Prior Probability Calculation (Context-Based Sampling):**
    For each leaf node $F$ in the current quadtree:
    *   Calculate the probability density for each pixel $(u, v)$ within $F$ using the standard deviation of color in a $3 \times 3$ patch [S1]:
        $$ \text{variance}(c(u, v)) = \frac{1}{9} \sum_{x \in \{u-1, u, u+1\}} \sum_{y \in \{v-1, v, v+1\}} [c(x, y) - \bar{c}]^2 $$
        where $\bar{c}$ is the mean color of the patch [S1].
    *   Normalize these variances to form a prior probability distribution $g'(u, v)$ [S1].
    *   Sample rays for this node: $50\%$ of the total rays for the node are sampled according to $g'(u, v)$, and the remaining $50\%$ are sampled randomly across the node to ensure trivial/smooth areas are also learned [S1].
    *   Shoot these rays through the scene using model $\Theta$ to get rendered colors $\hat{c}$ [S1].

3.  **Error Accumulation:**
    *   For each leaf node $F$, calculate the average rendering error $e_F$ over all emitted rays $r_i \in F$:
        $$ e_F = \text{mean}_{r_i \in F} (\hat{c}_i - c_i) $$
        where $c_i$ is the ground truth color of the pixel emitting $r_i$ [S1].
    *   Accumulate this error for the current epoch [S1].

4.  **Quadtree Subdivision (Posterior Probability/Adaptation):**
    *   This step occurs every $F_{sub}$ epochs (typically 3) [S1].
    *   For each leaf node $F$:
        *   If $e_F < \alpha$ (threshold, typically $10^{-3}$):
            *   Mark $F$ as `marked` (converged) [S1].
            *   In subsequent epochs, only $n_0$ rays (typically 10) are sampled on $F$ [S1].
            *   $F$ is not subdivided further [S1].
        *   If $e_F \ge \alpha$:
            *   Subdivide $F$ into four smaller leaf nodes [S1].
            *   Reset error accumulation for the new children [G].
            *   The new children are unmarked [G].

5.  **Ray Count Management:**
    *   Let $Q^l_1$ be the number of unmarked leaf nodes after $l$ subdivisions.
    *   Let $Q^l_2$ be the number of marked leaf nodes after $l$ subdivisions.
    *   The total number of rays $M_i$ for view $I_i$ after $l$ subdivisions is:
        $$ M_i^l = Q^l_1 \times \frac{H_i \times W_i}{2^l} + Q^l_2 \times n_0 $$
        This formula assumes uniform leaf sizes at depth $l$ [S1].
    *   As training progresses, $Q^l_2$ grows slower than $Q^l_1$, reducing the total ray count [S1].

6.  **Finetuning (Optional):**
    *   At the last epoch, randomly sample rays across the whole image to finetune the radiance field, as rays pruned by quadtree subdivision have reached local optimum [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_with_adaptive_quadtree(model, views, epochs, alpha=1e-3, 
                                 init_depth=2, sub_freq=3, n0=10, 
                                 rand_ratio=0.5):
    """
    views: List of view objects, each having:
        - image: Ground truth image array (H, W, 3)
        - quadtree: Root node of the quadtree
    """
    # 1. Initialization
    for view in views:
        view.quadtree = build_quadtree(view.image, depth=init_depth)
        mark_all_unmarked(view.quadtree)

    for epoch in range(epochs):
        for view in views:
            rays_to_sample = []
            
            # 2. Sample rays based on current quadtree leaves
            for leaf in get_leaves(view.quadtree):
                if leaf.marked:
                    # Marked nodes: sample n0 rays randomly
                    rays_to_sample.extend(sample_random_rays(leaf.region, n0))
                else:
                    # Unmarked nodes: sample based on prior probability + random
                    prob_map = calculate_prior_probability(view.image, leaf.region)
                    num_prob_rays = int(rand_ratio * leaf.region.width * leaf.region.height)
                    rays_prob = sample_from_distribution(leaf.region, prob_map, num_prob_rays)
                    
                    num_rand_rays = int((1 - rand_ratio) * leaf.region.width * leaf.region.height)
                    rays_rand = sample_random_rays(leaf.region, num_rand_rays)
                    
                    rays_to_sample.extend(rays_prob)
                    rays_to_sample.extend(rays_rand)

            # 3. Render and accumulate error
            rendered_colors = model.render(rays_to_sample)
            ground_truth_colors = get_ground_truth(rays_to_sample, view.image)
            
            for leaf in get_leaves(view.quadtree):
                leaf_errors = []
                for ray, gt_c in zip(rays_to_sample, ground_truth_colors):
                    if is_ray_in_region(ray, leaf.region):
                        leaf_errors.append(abs(rendered_colors[ray] - gt_c))
                leaf.error = sum(leaf_errors) / len(leaf_errors) if leaf_errors else 0.0

        # 4. Subdivide quadtree every sub_freq epochs
        if (epoch + 1) % sub_freq == 0:
            for view in views:
                subdivide_quadtree(view.quadtree, alpha)

    # 5. Finetuning at last epoch
    for view in views:
        final_rays = sample_random_rays_whole_image(view.image)
        model.render(final_rays)

def build_quadtree(image, depth):
    """Build a quadtree of specified depth over the image."""
    h, w = image.shape[:2]
    root = Node(region=(0, 0, h, w), depth=0)
    queue = [root]
    for d in range(1, depth):
        next_queue = []
        for node in queue:
            node.children = [Node(region=split_region(node.region, i), depth=node.depth + 1) for i in range(4)]
            next_queue.extend(node.children)
        queue = next_queue
    return root

def split_region(region, index):
    """Split a rectangular region into 4 quadrants."""
    y, x, h, w = region
    half_h, half_w = h // 2, w // 2
    if index == 0: return (y, x, half_h, half_w)
    elif index == 1: return (y, x + half_w, half_h, half_w)
    elif index == 2: return (y + half_h, x, half_h, half_w)
    else: return (y + half_h, x + half_w, half_h, half_w)

def get_leaves(node):
    """Return a list of all leaf nodes in the subtree."""
    if node.children is None:
        return [node]
    leaves = []
    for child in node.children:
        leaves.extend(get_leaves(child))
    return leaves

def mark_all_unmarked(node):
    """Recursively mark all nodes as unmarked."""
    node.marked = False
    if node.children is not None:
        for child in node.children:
            mark_all_unmarked(child)

def calculate_prior_probability(image, region):
    """Calculate variance-based probability for pixels in region."""
    y, x, h, w = region
    patch_size = 3
    prob_map = [[0.0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            # Extract 3x3 patch centered at (i, j) relative to region
            # Handle boundaries by clamping coordinates [G]
            patch_pixels = []
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    py, px = y + i + dy, x + j + dx
                    py = max(0, min(py, image.shape[0] - 1))
                    px = max(0, min(px, image.shape[1] - 1))
                    patch_pixels.append(image[py, px])
            # Compute variance manually
            mean_val = sum(patch_pixels) / len(patch_pixels)
            var_val = sum((p - mean_val) ** 2 for p in patch_pixels) / len(patch_pixels)
            prob_map[i][j] = var_val
    # Normalize to sum to 1
    total = sum(sum(row) for row in prob_map)
    if total > 0:
        prob_map = [[v / total for v in row] for row in prob_map]
    return prob_map

def sample_from_distribution(region, prob_map, count):
    """Sample `count` rays using inverse transform sampling on prob_map."""
    h, w = region[2], region[3]
    # Flatten and build cumulative distribution
    flat_probs = [prob_map[i][j] for i in range(h) for j in range(w)]
    cum_probs = []
    acc = 0.0
    for p in flat_probs:
        acc += p
        cum_probs.append(acc)
    
    rays = []
    import random
    for _ in range(count):
        r = random.random()
        idx = 0
        while idx < len(cum_probs) - 1 and cum_probs[idx] < r:
            idx += 1
        u = idx % w
        v = idx // w
        rays.append((region[0] + v, region[1] + u))
    return rays

def sample_random_rays(region, count):
    """Sample `count` rays uniformly at random within region."""
    import random
    h, w = region[2], region[3]
    rays = []
    for _ in range(count):
        u = random.randint(0, w - 1)
        v = random.randint(0, h - 1)
        rays.append((region[0] + v, region[1] + u))
    return rays

def sample_random_rays_whole_image(image):
    """Sample one ray per pixel across the whole image."""
    h, w = image.shape[:2]
    rays = []
    for v in range(h):
        for u in range(w):
            rays.append((v, u))
    return rays

def is_ray_in_region(ray, region):
    """Check if ray coordinates (v, u) fall within region bounding box."""
    v, u = ray
    y, x, h, w = region
    return y <= v < y + h and x <= u < x + w

def get_ground_truth(rays, image):
    """Lookup ground truth color for each ray."""
    return [image[v, u] for v, u in rays]

class Node:
    def __init__(self, region, depth):
        self.region = region
        self.depth = depth
        self.marked = False
        self.children = None
        self.error = 0.0

def subdivide_quadtree(root, alpha):
    """Subdivide leaves with error >= alpha."""
    leaves = get_leaves(root)
    for leaf in leaves:
        if leaf.error >= alpha:
            leaf.marked = False
            leaf.children = [Node(region=split_region(leaf.region, i), depth=leaf.depth + 1) for i in range(4)]
        else:
            leaf.marked = True
            leaf.children = None
```

### Parameters
*   **Initial Quadtree Depth:** 2 or 3 [S1].
*   **Subdivision Threshold ($\alpha$):** $10^{-3}$ (discussed in ablation study) [S1].
*   **Subdivision Frequency:** Every 3 epochs [S1].
*   **Random Sampling Ratio:** 50% (0.5) [S1].
*   **Marked Node Rays ($n_0$):** 10 [S1].
*   **Patch Size for Probability:** $3 \times 3$ (insensitive to $5 \times 5, 7 \times 7, 9 \times 9$) [S1].

### Edge Cases and Pitfalls
*   **Boundary Conditions:** When calculating the $3 \times 3$ patch for pixels on the image border, boundary handling (clamping, reflection, or zero-padding) must be defined [G].
*   **Test Time:** The method does not accelerate rendering; at test time, rays are sampled uniformly at the pixel level [S1].
*   **Convergence:** If $\alpha$ is too high, nodes may be marked too early, losing detail. If too low, subdivision continues unnecessarily, increasing overhead [S1].

## Subtopics

### [Hierarchical Viewing Cube Sampling](10010-hierarchical-viewing-cube-sampling.md)
A method for computing scattering convolutions by adaptively placing viewing cubes along rays. It differs by focusing on scattering integrals and spatial coherence of scattering terms rather than image-space ray count reduction for training acceleration.

## Operating characteristics
*   **Time Complexity:** Training time is reduced by 15-40% compared to baselines [S1].
    *   NeRF: 23% reduction (22.0h to 16.9h) [S1].
    *   Plenoxels: 23% reduction (25.6min to 19.6min) [S1].
    *   Instant-NGP: 18% reduction (264s to 217s) [S1].
    *   LLFF Plenoxels: 39% reduction (66.6min to 40.4min) [S1].
    *   DTU NeuS: 21% reduction (9.2h to 7.3h) [S1].
*   **Memory Complexity:** Not explicitly given, but the quadtree structure adds minimal overhead compared to the scene representation [S1].
*   **Performance:** Achieves comparable or better PSNR/SSIM/LPIPS scores than baselines [S1].
    *   Instant-NGP PSNR: 32.04 vs 32.44 [S1].
    *   LLFF Plenoxels PSNR: 24.60 vs 25.12 [S1].
    *   DTU NeuS Chamfer Distance: 0.87 vs 0.73 [S1].
*   **Strengths:** General framework applicable to NeRF, NeRF++, Plenoxels, Instant-NGP, Mip-NeRF 360, and NeuS [S1]. Reduces training burden in trivial areas while capturing details in complex regions [S1].
*   **Limitations:** Only accelerates training, not inference [S1]. Requires careful tuning of $\alpha$ and subdivision frequency [S1].

## Background
The method was introduced in "Fast Learning Radiance Fields by Shooting Much Fewer Rays" [S1]. It addresses the high computational cost of training neural radiance fields by reducing the number of rays sampled during training without sacrificing accuracy [S1]. It builds on the principle of adaptive sampling [G] but specifically uses image context (color variance) and rendering error to drive a quadtree subdivision strategy [S1]. It is distinct from iMap, which uses rendering loss for point sampling and uniform sampling within blocks, whereas this method uses error for subdivision and context-based sampling within blocks [S1].

## Sources
[S1] Fast Learning Radiance Fields by Shooting Much Fewer Rays, https://doi.org/10.1109/tip.2023.3267049, fetched 2026-10-26
