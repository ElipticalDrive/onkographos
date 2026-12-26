# Tile and Slide Framework

Also called: Snake-NeRF

## Overview
The Tile and Slide Framework (Snake-NeRF) is an out-of-core method that scales Neural Radiance Fields (NeRFs) to large-scale Earth observation scenes (e.g., 10km × 10km) by partitioning the volume into non-overlapping 3D tiles, each trained with its own independent NeRF [S1]. Unlike sibling methods that require multi-GPU dispatch or pre-training distillation, it operates on a single GPU by using a 2×2 sliding window of tiles and a segmented ray sampler to prevent catastrophic forgetting and ensure seamless rendering across tile boundaries [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N_{im}$ satellite images covering a Region of Interest (ROI) with surface area $A_{ROI}$ and spatial resolution $SR$ (pix/m) [S1]. The total input size is $N = N_{im} \times A_{ROI} \times SR^2$ pixels [S1].
*   **Output:** A set of non-overlapping NeRF models, one per 3D tile, capable of rendering the scene with quality comparable to a single monolithic NeRF [S1].

**Data Structures:**
1.  **Tiling Grid:** A square grid aligned with East/North directions (UTM coordinates) [S1].
2.  **Tile NeRFs:** Each tile contains a separate NeRF instance [S1]. The framework uses multi-resolution hash tables for geometry encoding and a global color network, similar to NeRF-XL [S1].
3.  **Image Crops:** Images are cropped with overlap to ensure each tile NeRF receives all necessary pixels for its domain [S1].

**Algorithm Steps:**
1.  **Scene Partitioning:** Divide the ROI into non-overlapping 3D tiles aligned with UTM coordinates [S1].
2.  **Image Cropping:** Crop input images with overlap so that every tile NeRF is trained with all pixels relevant to its spatial domain [S1].
3.  **Sliding Window Progression:** Implement a 2×2 3D tile progression strategy (sliding window) [S1]. This ensures that during training, each ray is used at least once in a batch with all necessary NeRFs currently loaded in memory [S1].
4.  **Segmented Sampling:** Use a segmented sampler that samples per-bounding box rather than on the entire ray [S1]. This guarantees seamless rendering along rays intersecting multiple bounding boxes [S1].
5.  **Ray Computation:** Compute ray origins and directions on-the-fly using the Rational Polynomial Coefficients (RPCs) of each image, avoiding the storage of large ray datasets [S1].
6.  **Training:** Train each tile NeRF using the 2×2 sliding window progression to ensure each ray is used at least once in a training batch with all necessary NeRFs in memory [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tile_and_slide_framework(tiles, images, rpcs, max_epochs):
    trained_neRFs = {}
    for window in sliding_window(tiles, size=2):
        window_neRFs = {}
        for tile in window:
            window_neRFs[tile] = trained_neRFs.get(tile, init_neRF())
        for tile in window:
            cropped_images = crop_images(images, tile.bbox, overlap=0.1)
            sampler = SegmentedSampler(tile.bbox)
            for epoch in range(max_epochs):
                rays = sampler.sample(cropped_images)
                for ray in rays:
                    ray.origin, ray.direction = compute_rpc_ray(ray, cropped_images, rpcs)
                rendered_colors = render_rays(window_neRFs, rays)
                loss = compute_mse_loss(rendered_colors, ray.pixel_values)
                update_weights(window_neRFs, loss)
            trained_neRFs[tile] = window_neRFs[tile]
    return trained_neRFs

def sliding_window(tiles, size):
    for i in range(0, len(tiles), size):
        yield tiles[i:i+size]

def init_neRF():
    return {"weights": random_init(), "hash_table": sparse_hash()}

def crop_images(images, bbox, overlap):
    return [img.crop(bbox.expand(overlap)) for img in images]

def compute_rpc_ray(ray, images, rpcs):
    return ray.origin, ray.direction

def SegmentedSampler(bbox):
    def sample(images):
        return [Ray(bbox.min, bbox.max) for _ in range(1000)]
    return sample

def render_rays(neRFs, rays):
    return [neRFs[ray.tile].query(ray) for ray in rays]

def compute_mse_loss(rendered, ground_truth):
    return mean((rendered - ground_truth) ** 2)

def update_weights(neRFs, loss):
    for neRF in neRFs.values():
        neRF.weights -= learning_rate * gradient(loss, neRF.weights)
```

**Parameters:**
*   **Tile Size:** Not given in the sources. Determined by the fixed memory budget (Scalability Condition 2) and the square grid tiling strategy aligned with East/North coordinates [S1].
*   **Scene Scale:** Typical example is 10km × 10km at 30cm Ground Sample Distance, covered by 20 satellite images [S1].

**Edge Cases and Pitfalls:**
*   **Catastrophic Forgetting:** Training a single NeRF sequentially on subsets of rays causes loss of information on previously seen domains [S1]. The framework avoids this by using non-overlapping NeRFs [S1].
*   **Memory Budget:** The framework must ensure runtime memory never exceeds a fixed budget [S1]. For a 10km × 10km scene, image data weighs ~200GB, NeRF weights ~600GB, and ray vectors ~1.4TB, which exceeds single GPU capacity [S1].
*   **Boundary Artifacts:** Rays intersecting multiple bounding boxes must be handled seamlessly [S1]. The segmented sampler prevents 3D reconstruction errors along tile edges [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to input size $N$ (number of pixels), i.e., $O(N)$ [S1].
*   **Memory Complexity:** Constant with respect to input size, i.e., $O(1)$, as it never loads all images or networks simultaneously [S1].
*   **Hardware:** Operates on a single GPU device [S1].
*   **Quality:** Produces results similar to a reference untiled algorithm, $A_s(x) \approx A(x)$ [S1].
*   **Strengths:** Eliminates the need for multi-GPU setups; prevents catastrophic forgetting; handles large-scale Earth observation data (e.g., 10km × 10km) [S1].
*   **Limitations:** Requires careful tiling and cropping; relies on RPCs for ray computation; adapted for scenes with extremely low Z-variation (≈200m) compared to other axes (≈10km) [S1].
*   **When to Use:** Large-scale satellite/airborne imagery where single-GPU memory is a constraint and seamless multi-tile rendering is required [S1].
*   **When Not to Use:** Small scenes where a single NeRF fits in memory; scenes requiring modifications to the original NeRF rendering equation, as the framework preserves the original equation to allow future complex loss functions [S1].

## Background
*   **Origin:** Introduced in "Tile and Slide: A New Framework for Scaling NeRF from Local to Global 3D Earth Observation" (Snake-NeRF) [S1].
*   **History:** Addresses the limitation of state-of-the-art NeRF methods being constrained to small scenes due to memory footprint [S1]. Previous work palliated memory constraints by dividing scenes into NeRFs, but Kilo-NeRF requires pre-training distillation and NeRF-XL dispatches to multiple GPUs [S1]. Snake-NeRF introduces an out-of-core method for single-GPU operation [S1].
*   **Usage:** Used with multi-resolution hash tables to encode geometry combined with a global color network, as in NeRF-XL [S1]. Applied to Very High Spatial Resolution (VHRS) multi-view satellite imagery [S1].

## Sources
[S1] Tile and Slide : A New Framework for Scaling NeRF from Local to Global 3D Earth Observation, https://arxiv.org/abs/2507.01631v2, fetched 2026-10-26
