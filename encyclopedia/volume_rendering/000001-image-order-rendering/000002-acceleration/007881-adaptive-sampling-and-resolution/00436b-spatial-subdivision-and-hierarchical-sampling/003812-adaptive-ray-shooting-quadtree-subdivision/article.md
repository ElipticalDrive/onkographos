# Adaptive Ray Shooting & Quadtree Subdivision

Also called: Adaptive quadtree subdivision, Image context based probability distribution

## Overview
Adaptive Ray Shooting & Quadtree Subdivision is a general strategy to accelerate radiance field training by reducing ray redundancy through adaptive ray shooting and quadtree subdivision [S1]. It solves the problem of high computational cost in volume rendering by dynamically adjusting sampling density based on local image complexity [S1]. Unlike specialized architectures like Plenoxels, TensoRF, or Instant-NGP that require specific data structures (sparse voxel grids, discrete tensor coordinates, or hash coding), this method is a general framework applicable to almost all radiance field-based methods without requiring architectural modifications [S1]. It sets itself apart from siblings like [Adaptive Refinement for Volume Rendering](1892-adaptive-refinement-for-volume-rendering.md) by focusing on the training phase's ray sampling probability rather than just inference-time rendering optimization, and from [Adaptive Screen Sampling](5838-adaptive-screen-sampling.md) by explicitly using a quadtree hierarchy to guide the probability distribution of ray generation [S1].

## How it works
The method operates as a control loop that modulates the number of rays shot per image based on a local metric of rendering error or color variance [G]. It consists of two main components: a probability-based sampling function that selects rays based on input image context, and an adaptive quadtree subdivision strategy that determines where to reduce or increase rays [S1].

### Inputs and Outputs
*   **Inputs:**
    *   $\mathcal{I}$: Set of all training images.
    *   $N$: Number of training images.
    *   $M$: Number of rays per image (initial or maximum).
    *   $V_\Theta$: Volume rendering function mapping a ray to rendered color $\hat{c}_{ki}$.
    *   $c_{ki}$: Target pixel color for ray $r_{ki}$.
    *   Contrast threshold: Parameter for quadtree subdivision (typically 0.1) [S2].
    *   Minimum pixel size: Parameter for quadtree subdivision (typically 1) [S2].
*   **Outputs:**
    *   Optimized radiance field parameters $\Theta$.
    *   A set of rays $R_i$ for each image $I_i$ that are adaptively selected for training.

### Data Structures
The core data structure is a quadtree representing the image plane. Each node $Q$ in the quadtree represents a rectangular region of pixels.
*   **Node Fields:**
    *   `pixels`: List of RGB values $q \in \mathbb{R}^3$ for all pixels in the node's region.
    *   `size`: Width/height of the node's region in pixels.
    *   `contrast`: Scalar metric $c(Q)$ computed from the node's pixels.
    *   `children`: List of four child nodes (if subdivided).
    *   `is_leaf`: Boolean flag indicating if the node is a leaf.

### Formulas
The training objective minimizes the volume rendering loss [S1]:
$$
L = \frac{1}{NM} \sum_{I_i \in \mathcal{I}} \sum_{r_{ki} \in R_i} ||V_\Theta(r_{ki}) - c_{ki}||_2^2
$$
where $r_{ki}$ is the $k$-th ray from the $i$-th training image $I_i$, and $V_\Theta(r_{ki})$ is the rendered color $\hat{c}_{ki}$ [S1].

The contrast metric for a quadtree node $Q$ is computed as [S2]:
$$
c(Q) = \frac{\sum_{q \in Q} ||q - \text{mean}_{\text{rg}}(Q)||^2}{|Q|}
$$
where $q \in \mathbb{R}^3$ are the RGB values for every pixel in the quadtree node, $\text{mean}_{\text{rg}}(Q) \in \mathbb{R}^3$ is the mean RGB value of the pixels in $Q$, $|Q|$ is the number of pixels in the node, and $||\cdot||^2$ denotes the squared Euclidean distance (element-wise square sum) [S2]. Note: Source [S2] mentions luma weights $l = [0.2989, 0.5870, 0.1140]$ in the context of the formula, but the explicit formula provided uses the squared difference vector directly. The standard MSE form is implied by the description [S2].

### Parameters
*   **Contrast Threshold:** 0.1. Used to determine if a quadtree node should be subdivided [S2].
*   **Minimum Pixel Size:** 1. Prevents subdivision below a certain resolution [S2].
*   **Learning Rate:** Not specified in sources [G].
*   **Number of Iterations:** Not specified in sources [G].

### Steps
1.  **Initialize:** Start with a single root quadtree node covering the entire image. Initialize the radiance field network $\Theta$.
2.  **Compute Contrast:** For each leaf node $Q$ in the quadtree, compute the contrast metric $c(Q)$ using the formula above [S2].
3.  **Subdivide:** For each leaf node $Q$:
    *   If $c(Q) > \text{Contrast Threshold}$ AND $Q.\text{size} > \text{Minimum Pixel Size}$, subdivide $Q$ into four equal child nodes [S2].
    *   Otherwise, mark $Q$ as a final leaf.
4.  **Generate Rays:** For each final leaf node $Q$ in the quadtree:
    *   Shoot rays through the pixels covered by $Q$. The number of rays is proportional to the complexity or inversely proportional to the size, ensuring more rays are shot in complex regions (high contrast) and fewer in simple regions [S1].
    *   Specifically, rays are shot primarily at pixels with dramatic color change to reduce training burden [S1].
5.  **Render and Loss:** For each generated ray $r_{ki}$, render the color $\hat{c}_{ki} = V_\Theta(r_{ki})$ and compute the loss $L$ [S1].
6.  **Optimize:** Update $\Theta$ using gradient descent to minimize $L$ [S1].
7.  **Repeat:** Go to Step 2 for the next training iteration or epoch.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_ray_shooting_quadtree(images, target_colors, network, contrast_threshold=0.1, min_pixel_size=1):
    """
    Main loop for adaptive ray shooting and quadtree subdivision.
    """
    # Initialize network parameters Theta
    Theta = initialize_network()
    
    for epoch in range(num_epochs):
        for image_idx, I_i in enumerate(images):
            # Step 1: Build Quadtree based on current rendering error or image context
            # Note: Source [S1] says "according to the average rendering error", 
            # while Source [S2] describes a contrast-based GPU method. 
            # We assume the error is derived from a forward pass or image gradient.
            # For implementation, we use the contrast metric from [S2] as a proxy for complexity/error.
            
            root_node = QuadtreeNode(image_width, image_height, pixels=I_i)
            node_queue = [root_node]
            final_leaves = []
            
            while node_queue:
                next_queue = []
                for node in node_queue:
                    # Compute contrast for the node
                    contrast = compute_contrast(node.pixels)
                    
                    # Check subdivision criteria
                    if contrast > contrast_threshold and node.size > min_pixel_size:
                        # Subdivide into 4 children
                        children = subdivide_node(node)
                        next_queue.extend(children)
                    else:
                        final_leaves.append(node)
                
                node_queue = next_queue
            
            # Step 2: Generate rays based on leaf nodes
            rays = []
            for leaf in final_leaves:
                # Shoot rays through the pixels in this leaf
                # Density is higher in smaller/complex leaves
                leaf_rays = generate_rays_for_leaf(leaf, I_i)
                rays.extend(leaf_rays)
            
            # Step 3: Render and Compute Loss
            rendered_colors = []
            for ray in rays:
                # Sample 5D points along ray: x=(x,y,z), d=(theta, phi)
                # Map to color and density using network
                color, density = network.sample_ray(ray, Theta)
                # Volume render to get final pixel color
                rendered_color = volume_render(color, density)
                rendered_colors.append(rendered_color)
            
            # Compute loss
            loss = compute_loss(rendered_colors, target_colors[image_idx], rays)
            
            # Step 4: Optimize
            update_network(Theta, loss)

def compute_contrast(pixels):
    """
    Compute contrast metric for a set of pixels.
    """
    if not pixels:
        return 0.0
    mean_rgb = mean(pixels, axis=0)
    squared_diffs = sum((p - mean_rgb)**2 for p in pixels)
    return squared_diffs / len(pixels)

def subdivide_node(node):
    """
    Subdivide a node into 4 children.
    """
    half_w = node.width // 2
    half_h = node.height // 2
    children = []
    # Top-left
    children.append(QuadtreeNode(half_w, half_h, pixels=node.pixels[0:half_h, 0:half_w]))
    # Top-right
    children.append(QuadtreeNode(half_w, half_h, pixels=node.pixels[0:half_h, half_w:]))
    # Bottom-left
    children.append(QuadtreeNode(half_w, half_h, pixels=node.pixels[half_h:, 0:half_w]))
    # Bottom-right
    children.append(QuadtreeNode(half_w, half_h, pixels=node.pixels[half_h:, half_w:]))
    return children

def generate_rays_for_leaf(leaf, image):
    """
    Generate rays for pixels in a leaf node.
    """
    rays = []
    # Iterate over pixels in the leaf
    for y in range(leaf.y, leaf.y + leaf.height):
        for x in range(leaf.x, leaf.x + leaf.width):
            # Create ray from camera through pixel (x, y)
            ray = create_ray_from_pixel(x, y, camera_intrinsics)
            rays.append(ray)
    return rays

def compute_loss(rendered_colors, target_colors, rays):
    """
    Compute L2 loss between rendered and target colors.
    """
    total_loss = 0.0
    for rendered, target in zip(rendered_colors, target_colors):
        total_loss += sum((r - t)**2 for r, t in zip(rendered, target))
    return total_loss / len(rays)
```

### Edge Cases and Pitfalls
*   **Precision:** Floating-point precision in contrast calculation may affect subdivision boundaries. Use standard float32 or float64 as supported by the hardware [G].
*   **Boundaries:** Ensure pixel coordinates are handled correctly when subdividing, especially for non-power-of-two image dimensions. Rounding errors in `half_w` and `half_h` can lead to missing or overlapping pixels [G].
*   **Degenerate Input:** If an image is uniform (zero contrast), no subdivision occurs, and rays are shot uniformly. This is expected behavior [S1].
*   **GPU Recursion:** Recursion must be avoided on GPU to maintain throughput. Use a breadth-first strategy with queues [S2].

## Subtopics

### GPU-Based Quadtree Subdivision
A parallel algorithm to construct an image-space quadtree guided by visibility and density cues, executed on the GPU using a breadth-first strategy to avoid recursion and leverage shared memory for reductions. It sets itself apart by optimizing the quadtree construction for GPU parallelism, using sum-reduction techniques for contrast estimation. Choose this variant when training on GPU with large images where CPU-based quadtree construction becomes a bottleneck. Link: [GPU-Based Quadtree Subdivision](20867-gpu-based-quadtree-subdivision.md) (hypothetical link as no separate article exists).

## Operating characteristics
*   **Time Complexity:** The quadtree construction is $O(N)$ where $N$ is the number of pixels, as each pixel is processed once per level of the tree [S2]. Ray shooting is proportional to the number of leaf nodes, which is typically less than the total number of pixels [S1].
*   **Memory Complexity:** $O(N)$ for storing the quadtree and pixel data [S2].
*   **Measured Performance:** Evaluated with NeRF and Plenoxels under widely used benchmarks, achieving comparable accuracy to state-of-the-art with much faster training [S1].
*   **Scaling:** Scales well with image resolution due to the hierarchical nature of the quadtree [S1].
*   **Strengths:** General applicability to various radiance field methods; reduces training burden significantly; maintains accuracy [S1].
*   **Limitations:** Requires additional overhead for quadtree construction and ray generation logic; may not be as fast as fixed-grid methods for very simple scenes [S1].
*   **When to Use:** When training radiance fields with limited computational resources and when the scene has varying complexity [S1].
*   **When Not to Use:** When real-time inference is the primary concern and training time is not a bottleneck; when the scene is uniformly simple [S1].

## Background
The method was introduced in "Fast Learning Radiance Fields by Shooting Much Fewer Rays" [S1]. It addresses the challenge of slow training in neural radiance fields by reducing ray redundancy [S1]. The approach is based on the observation that shooting rays at pixels with dramatic color change reduces training burden without significantly affecting accuracy [S1]. It builds on the shared principles of [Adaptive Sampling and Resolution](1412-adaptive-sampling-and-resolution.md) and [Spatial Subdivision and Hierarchical Sampling](10997-spatial-subdivision-and-hierarchical-sampling.md) [G].

## Sources
[S1] Fast Learning Radiance Fields by Shooting Much Fewer Rays, https://doi.org/10.1109/tip.2023.3267049, fetched 2026-10-26
[S2] Resolution Where It Counts: Hash-based GPU-Accelerated 3D ..., https://arxiv.org/abs/2511.21459, fetched 2026-10-29
