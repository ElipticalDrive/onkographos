# Input Pixel Sampling for SGD

Also called: Gaussian Pyramid Pixel Sampling, Multi-level Pixel Sampling

## Overview
This method facilitates convergence in Sparse Voxel Octree (SVO) optimization by simultaneously optimizing the scene at multiple levels of detail [S1, unofficial]. It addresses the slow convergence of standard Stochastic Gradient Descent (SGD) in early reconstruction stages by combining Gaussian pyramid subsampling with importance sampling based on photo consistency error [S1, unofficial]. Unlike [Random Pixel Subsampling](1668-random-pixel-subsampling.md), which selects pixels uniformly from a single resolution, this method leverages coarser pixels to optimize higher-level SVO nodes and finer pixels for detailed structures, while prioritizing pixels with high reconstruction error [S1, unofficial].

## How it works
**Inputs:** Input images $I_i$, ground truth images $I_{gt,i}$, current SVO structure, learning parameters $\theta$ [S1, unofficial].
**Outputs:** Updated SVO parameters via SGD [S1, unofficial].

**Data Structures:**
*   **Gaussian Pyramid:** A set of downsampled images for each input view [S1, unofficial].
*   **Loss Cache $C$:** Stores prefix sum offsets of sampling weights $w_{i,c}(p_i)$ for fast random selection [S1, unofficial].
*   **Error Averages:** Tracks running photo consistency errors per coarse pixel to steer importance sampling [S1, unofficial].

**Algorithm Steps:**

1.  **Preprocessing:** Compute a complete Gaussian (mipmap) pyramid for each input image [S1, unofficial].
2.  **Iteration Loop:** For each training iteration:
    a.  **Select Mipmap Level:** Randomly select a mipmap level $l$ from all available levels [S1, unofficial].
    b.  **Select Pixel:** Identify the set of fine pixels $P_{fine}$ that map to the coarse pixel $p_{coarse}$ at level $l$ [G]. Retrieve the cached error weight $w_{i,c}(p_{coarse})$ for this coarse pixel [S1, unofficial]. Use the loss cache $C$ to perform importance sampling based on weights $w_{i,c}(p_i)$ to select the specific pixel coordinate [S1, unofficial]. If multiple fine pixels map to the same coarse pixel, uniformly select one fine pixel from $P_{fine}$ [S1, unofficial].
    c.  **Compute Loss:** Calculate the photo consistency error for the selected pixel [S1, unofficial].
    d.  **Update Cache:** Update the running average error for the selected pixel [S1, unofficial].
    e.  **Update SVO:** Perform an SGD step to update the SVO parameters using the gradient from the selected pixel [S1, unofficial].
3.  **Cache Update:** Every 5000 iterations, update the prefix sum offsets in the loss cache $C$ based on the current running error averages [S1, unofficial].

**Formulas:**

The sampling weight for pixel $p_i$ in image $i$ at cache level $c$ is defined as [S1, unofficial]:

$$
w_{i,c}(p_i) = \max_c (\|I_i(p_i, \theta) - I_{gt,i}(p_i, \theta)\|^2) + \epsilon
$$

Where:
*   $I_i(p_i, \theta)$ is the rendered color at pixel $p_i$ with current parameters $\theta$ [S1, unofficial].
*   $I_{gt,i}(p_i, \theta)$ is the ground truth color [S1, unofficial].
*   $\| \cdot \|^2$ denotes the squared Euclidean distance across color channels [S1, unofficial].
*   $\epsilon = 0.05$ is a small constant added to ensure low-error pixels are sampled infrequently, preventing oscillating errors [S1, unofficial].
*   The index $c$ in $\max_c$ and $w_{i,c}$ refers to the color channel index, not the cache level [S1, unofficial].

**Parameters:**
*   $\epsilon = 0.05$ [S1, unofficial].
*   Cache update frequency: Every 5000 iterations [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class InputPixelSampler:
    def __init__(self, images, epsilon=0.05, cache_update_freq=5000):
        self.images = images
        self.epsilon = epsilon
        self.cache_update_freq = cache_update_freq
        self.iteration = 0
        
        # Compute Gaussian pyramids for all images
        self.pyramids = [self._compute_gaussian_pyramid(img) for img in images]
        
        # Initialize error averages. Only higher mipmap levels (1 to L) are stored for efficiency [G].
        # Structure: list of lists per image. Index l corresponds to mipmap level l+1.
        self.error_averages = [
            [np.zeros_like(level) for level in pyramid[1:]] 
            for pyramid in self.pyramids
        ]
        
        # Cache stores prefix sums of weights for fast sampling
        self.cache_offsets = [
            [np.zeros(len(level) + 1) for level in self.error_averages[i]] 
            for i in range(len(self.pyramids))
        ]
        
        # Update cache initially
        self._update_cache()

    def _compute_gaussian_pyramid(self, image):
        levels = [image]
        current = image
        while current.shape[0] > 1 and current.shape[1] > 1:
            current = self._downsample(current)
            levels.append(current)
        return levels

    def _downsample(self, image):
        h, w = image.shape[:2]
        return image[0:h:2, 0:w:2]

    def _compute_weight(self, error_avg, epsilon):
        # w = max_channel_error + epsilon
        return np.max(error_avg, axis=-1) + epsilon

    def _update_cache(self):
        for i, pyramid in enumerate(self.pyramids):
            for l, level in enumerate(self.error_averages[i]):
                weights = self._compute_weight(level, self.epsilon)
                self.cache_offsets[i][l] = np.cumsum(weights)

    def sample_pixel(self, image_idx):
        pyramid = self.pyramids[image_idx]
        error_cache = self.error_averages[image_idx]
        
        # 1. Randomly select a mipmap level
        level_idx = np.random.randint(len(pyramid))
        
        if level_idx == 0:
            # Finest level: sample directly from original resolution
            h, w = pyramid[0].shape[:2]
            total_pixels = h * w
            pixel_idx = np.random.randint(total_pixels)
            y, x = np.unravel_index(pixel_idx, (h, w))
            return (y, x), level_idx
        
        # 2. Importance sampling using prefix sums for selected level
        # Map level_idx to error_cache index (since cache skips level 0)
        cache_level_idx = level_idx - 1
        offsets = self.cache_offsets[image_idx][cache_level_idx]
        
        total_weight = offsets[-1]
        r = np.random.uniform(0, total_weight)
        coarse_pixel_idx = np.searchsorted(offsets, r, side='right') - 1
        
        # 3. Handle coarse-to-fine mapping
        # If level_idx > 0, multiple fine pixels map to this coarse pixel.
        # Uniformly select one fine pixel from the set mapping to coarse_pixel_idx [G]
        fine_pixels = self._get_fine_pixels_for_coarse(image_idx, level_idx, coarse_pixel_idx)
        selected_fine_pixel = np.random.choice(fine_pixels)
        return selected_fine_pixel, level_idx

    def _get_fine_pixels_for_coarse(self, image_idx, coarse_level, coarse_idx):
        # Standard mipmap mapping: each coarse pixel at level l covers a 2^l x 2^l block at level 0 [G]
        pyramid = self.pyramids[image_idx]
        h0, w0 = pyramid[0].shape[:2]
        stride = 2 ** coarse_level
        # coarse_idx is a flat index into the coarse grid
        cy, cx = np.divmod(coarse_idx, pyramid[coarse_level].shape[1])
        # Generate all fine pixel coordinates in the block
        ys = np.arange(cy * stride, min((cy + 1) * stride, h0))
        xs = np.arange(cx * stride, min((cx + 1) * stride, w0))
        return list(zip(ys, xs))

    def update_error(self, image_idx, pixel_coords, level_idx, rendered_color, gt_color):
        y, x = pixel_coords
        error = np.square(rendered_color - gt_color)
        max_err = np.max(error)
        
        # Update running average for the corresponding cache level
        if level_idx == 0:
            # Finest level error is tracked but not cached directly
            pass
        else:
            cache_level_idx = level_idx - 1
            # Map fine pixel back to coarse pixel index for cache update
            stride = 2 ** level_idx
            coarse_y, coarse_x = y // stride, x // stride
            coarse_h, coarse_w = self.pyramids[image_idx][level_idx].shape[:2]
            coarse_idx = coarse_y * coarse_w + coarse_x
            # Exact running average formula not specified in sources [G]
            self.error_averages[image_idx][cache_level_idx][coarse_idx] = max_err
        
        self.iteration += 1
        if self.iteration % self.cache_update_freq == 0:
            self._update_cache()
```

## Subtopics

### Loss-based Importance Sampling
A sampling technique that prefers pixels with high photo consistency error to accelerate convergence during early reconstruction stages [S1, unofficial]. It uses the per-pixel maxima of color channel errors as weights, adding a small constant $\epsilon = 0.05$ to prevent oscillating errors [S1, unofficial]. The loss cache stores prefix sum offsets of these weights, updating every 5000 iterations [S1, unofficial]. It only stores coarse error cache data at higher mipmap pyramid levels for efficiency [S1, unofficial]. If a low mipmap level is selected where multiple fine pixels fall into the same coarse pixel, the sampler uniformly selects between all fine pixels [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is part of the Explicit Radiance Field (ERF) reconstruction pipeline, introduced by [S1, unofficial]. It builds on the idea of multi-scale optimization and importance sampling to improve the efficiency of SGD in optimizing sparse voxel structures [S1, unofficial]. The approach is designed to handle the Nyquist sampling theorem constraints for leaf node refinement [S1, unofficial].

## Sources
[S1] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
