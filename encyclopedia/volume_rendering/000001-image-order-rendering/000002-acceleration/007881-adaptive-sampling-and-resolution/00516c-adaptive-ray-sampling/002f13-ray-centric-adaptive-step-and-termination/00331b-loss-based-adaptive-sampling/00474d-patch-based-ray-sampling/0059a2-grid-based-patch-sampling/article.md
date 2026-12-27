# Grid-based Patch Sampling
Also called: Grid Ray Patch Sampling
## Overview
Grid-based Patch Sampling partitions image rays into equal-size patches following rigid grid lines, shuffles them, and feeds them into an SR-based NeRF pipeline [S1]. It contrasts with random patch sampling by restricting sampling to fixed grid boundaries [S1].
## How it works
**Inputs and outputs:**
- Input: A set of training image rays and a target patch size $(H_p, W_p)$ defining the grid dimensions [S1].
- Output: A shuffled sequence of ray patches for batched training [S1].

**Data structures:**
- A 2D array of rays is divided into non-overlapping rectangular patches of size $(H_p, W_p)$ [S1].

**Steps:**
1. **Grid Partitioning:** Divide the image ray space into non-overlapping rectangular patches of size $(H_p, W_p)$ following rigid grid lines determined by the given grid size [S1].
2. **Patch Extraction:** Extract each patch as a contiguous block from the ray grid [G].
3. **Shuffling:** Randomly shuffle the order of the extracted patches [S1].
4. **Feeding:** Feed the shuffled patches into the SR-NeRF pipeline for supervision [S1].

**Formulas:**
- Number of patches horizontally: $N_x = \lfloor W / W_p \rfloor$ [G]
- Number of patches vertically: $N_y = \lfloor H / H_p \rfloor$ [G]
- Total patches: $N_{total} = N_x \times N_y$ [G]

**Parameters:**
- Patch size $(H_p, W_p)$: Determines the rigid grid lines [S1]. Not given in the sources [G].

**Edge cases and pitfalls:**
- **Boundary Artifacts:** The rigid grid cuts ray space strictly, causing variations between grid boundaries to never be seen by convolutional kernels during training [S1]. This limits the model's ability to learn patterns that span across patch edges [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def grid_based_patch_sampling(rays, image_height, image_width, patch_h, patch_w):
    """
    rays: 2D list of shape (H, W) containing ray data.
    image_height: H
    image_width: W
    patch_h: H_p
    patch_w: W_p
    Returns: List of shuffled patches, each of shape (H_p, W_p).
    """
    num_patches_x = image_width // patch_w
    num_patches_y = image_height // patch_h
    
    patches = []
    for y in range(num_patches_y):
        for x in range(num_patches_x):
            y_start = y * patch_h
            y_end = y_start + patch_h
            x_start = x * patch_w
            x_end = x_start + patch_w
            patches.append([row[x_start:x_end] for row in rays[y_start:y_end]])
            
    import random
    random.shuffle(patches)
    return patches
```
## Subtopics

### [Patch-based Ray Sampling for NeRF Rendering](25307-patch-based-ray-sampling-for-nerf-rendering.md)
This method selects random 2D image patches within a valid 3D bounding volume to generate rays for volume rendering, ensuring coverage of both object interior and exterior regions. It differs from its parent by using random patch centers and probabilistic selection between inside/outside mask regions rather than a rigid grid shuffle, allowing for more flexible sampling of complex geometries. Choose it when learning complex geometries with variations across patch edges is critical.

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Simple to implement; ensures strict spatial locality for CNNs; deterministic patch boundaries [S1].
- **Limitations:** Fails to capture cross-boundary variations; rigid grid may exclude edge rays; less flexible than random sampling for complex scenes [S1].
- **When to use:** When training SR-NeRF models with CNNs where strict grid alignment is required [S1].
- **When not to use:** When the scene contains fine details that span across arbitrary spatial locations, as grid boundaries will hide these variations from the CNN [S1].
## Background
Originated in the context of Super-Resolution NeRF (SR-NeRF) models, which require patch-style sampling to leverage CNN-based super-resolution pipelines [S1]. The method was identified as a baseline approach in FastSR-NeRF [S1], where it was contrasted with random patch sampling to address the issue of unseen variations between grid boundaries [S1].
## Sources
[S1] FastSR-NeRF: Improving NeRF Efficiency on Consumer Devices with A Simple Super-Resolution Pipeline, https://doi.org/10.1109/wacv57701.2024.00593, fetched 2026-10-26
