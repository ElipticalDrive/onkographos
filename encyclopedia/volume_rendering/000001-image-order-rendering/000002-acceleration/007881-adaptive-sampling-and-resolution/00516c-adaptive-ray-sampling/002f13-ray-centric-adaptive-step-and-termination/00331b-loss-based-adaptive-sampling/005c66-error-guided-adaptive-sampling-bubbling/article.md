# Error-Guided Adaptive Sampling (Bubbling)

Also called: Bubbling method

## Overview
Error-Guided Adaptive Sampling is a training-phase importance sampling strategy that dynamically adjusts ray sampling density based on per-pixel reconstruction error, specifically targeting missing or thin geometry during the "bubble" step of neural scene reconstruction [S1]. It sets itself apart from its parent [Loss-based Adaptive Sampling](6928-loss-based-adaptive-sampling.md) by maintaining a continuous Probability Density Function (PDF) map updated iteratively per image, rather than partitioning the image into static grids, and by explicitly pruning low-error pixels to focus computational resources on high-frequency details like thin poles [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current batch of training images, neural radiance/SDF fields, reconstruction error metric $E$ (specifically depth loss) for each pixel $p$ in the batch [S1].
*   **Outputs:** Updated PDF map for the next iteration, set of rays to sample for the current batch [S1].

**Data Structures:**
*   **PDF Map:** A 2D array matching the resolution of the training images [S1]. Each element $PDF(p)$ stores the sampling probability for pixel $p$ [S1]. Initialized based on reconstruction error at the start of the bubble step (50k iterations) [S1].

**Parameters:**
*   $P_{min}$: Pruning threshold for low-error pixels. Value: $0.05$ [S1].
*   $E(p)$: Reconstruction error at pixel $p$. In the source, depth loss is adopted [S1].

**Steps:**
1.  **Initialization:** At the start of the bubble step (50k iterations), initialize the PDF map for each training image based on the current reconstruction error [S1].
2.  **Error Calculation:** For the current training batch, calculate the error metric $E(p)$ for every pixel $p$ [S1].
3.  **PDF Update:** Update the PDF values for pixels in the current batch to be proportional to their error $E(p)$ [S1]. The relationship is defined as:
    $$ PDF(x(p; D)) \propto E(p) $$
    where $x(p; D)$ represents the ray or point associated with pixel $p$ [S1].
4.  **Pruning:** Filter out pixels where the error is sufficiently low. Specifically, pixels with $E(p) < P_{min}$ are pruned from the sampling distribution, meaning their PDF is effectively set to 0 or they are excluded from ray generation [S1].
5.  **Ray Generation:** Generate outgoing rays using importance sampling based on the updated PDF map [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def update_pdf_and_sample(pdf_map, error_map, p_min, n_rays):
    """
    Updates the PDF map based on current reconstruction error and prunes low-error pixels.
    Returns a list of pixel coordinates to sample.
    """
    h, w = len(pdf_map), len(pdf_map[0])
    size = h * w
    
    # Step 3 & 4: Update PDF values proportional to error and prune low-error pixels
    # Pixels with E(p) < P_min are pruned (ignored)
    valid_mask = [error_map[r][c] >= p_min for r in range(h) for c in range(w)]
    
    # Zero out PDF for pruned pixels
    for i in range(size):
        if not valid_mask[i]:
            pdf_map[i // w][i % w] = 0.0
            
    # Normalize the PDF map so it sums to 1 for importance sampling
    pdf_sum = sum(sum(row) for row in pdf_map)
    if pdf_sum > 0:
        for r in range(h):
            for c in range(w):
                pdf_map[r][c] /= pdf_sum
    else:
        # Fallback: uniform sampling if all pixels are pruned or error is zero [G]
        for r in range(h):
            for c in range(w):
                pdf_map[r][c] = 1.0 / size
                
    # Step 5: Sample pixels based on the updated PDF
    # Flatten the PDF map for sampling
    flat_pdf = [pdf_map[r][c] for r in range(h) for c in range(w)]
    
    # Standard multinomial sampling implementation [G]
    cumulative = []
    running_sum = 0.0
    for p in flat_pdf:
        running_sum += p
        cumulative.append(running_sum)
        
    sampled_indices = []
    for _ in range(n_rays):
        r = random.random()
        idx = 0
        while idx < size - 1 and cumulative[idx] < r:
            idx += 1
        sampled_indices.append(idx)
        
    # Convert flat indices back to 2D coordinates
    sampled_pixels = [(idx // w, idx % w) for idx in sampled_indices]
    
    return sampled_pixels, pdf_map
```

**Edge Cases and Pitfalls:**
*   **Zero Error:** If all pixels have error $< P_{min}$, the PDF becomes all zeros. The implementation must handle this by resetting to uniform sampling or maintaining a minimum probability [G].
*   **Thin Geometry:** Thin components (e.g., poles) grow slowly and maintain high error for many iterations, requiring sustained high PDF values [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the cost of calculating the error metric $E(p)$ for all pixels and the normalization of the PDF map [G]. Updating the PDF map is $O(H \times W)$ per batch [G].
*   **Memory Complexity:** Requires storing a PDF map of size $H \times W$ per training image [S1].
*   **Performance:** The method accelerates convergence by focusing on erroneous areas. In the source example, light balls (large objects) are reconstructed rapidly (55k iterations), while thin poles (high error, high frequency) are sampled more aggressively and reconstructed later (70k-150k iterations) [S1].
*   **Strengths:** Effectively preserves small-object areas (high frequency) while ignoring large planar areas (low frequency) [S1].
*   **Limitations:** Requires maintaining and updating a PDF map per image. The pruning threshold $P_{min}$ must be tuned; too high, and useful pixels are ignored; too low, and the benefit of pruning is lost [G].

## Background
*   **Origin:** The method is described in "I²-SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs" [S1].
*   **History:** It is used in the "bubble" step of a three-stage training process (50k, 100k, 50k iterations) for neural SDF reconstruction [S1]. The bubble step specifically addresses the reconstruction of missing objects, starting with the chandelier example where the object is initially missing at 50k iterations [S1].
*   **Usage:** Applied in neural radiance field/SDF training for indoor scene reconstruction, particularly for handling complex geometries with thin structures and light sources [S1].

## Sources
[S1] I²-SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs, https://doi.org/10.1109/cvpr52729.2023.01202, fetched 2026-11-01
