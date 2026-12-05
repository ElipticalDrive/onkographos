# Weight Freezing by Mask

Also called: freezweightsbymask, freezweightsbymasknounsqueeze

## Overview
Weight Freezing by Mask is a gradient modification technique used during the optimization of 3D Gaussian Splatting models to selectively disable updates for specific attributes [S1, unofficial]. It solves the problem of unwanted parameter drift by zeroing out gradients for designated attributes via element-wise multiplication with a binary mask [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of attribute names (`screenlist`) and their corresponding gradient tensors $\mathbf{G}$ from the backward pass [S1, unofficial].
*   **Output:** Modified gradient tensors $\mathbf{G}'$ where selected elements are zeroed [S1, unofficial].

**Data Structures:**
*   `screenlist`: A list of strings representing the names of the Gaussian model attributes whose gradients are to be modified (e.g., `['_omega']`, `['_rotation']`) [S1, unofficial].
*   `mask`: An optional binary tensor of the same shape as the gradient tensor $\mathbf{G}$, containing 1.0 for active parameters and 0.0 for frozen parameters [S1, unofficial].

**Steps:**
1. Iterate through each attribute name in `screenlist` [S1, unofficial].
2. Retrieve the gradient tensor $\mathbf{G}$ for the current attribute [S1, unofficial].
3. Retrieve the mask tensor $\mathbf{M}$ for this attribute, or use a zero tensor if no mask is provided [S1, unofficial].
4. Apply the mask to the gradient:
    * If using `freezweightsbymask`: Unsqueeze $\mathbf{M}$ by one dimension before multiplication, then compute $\mathbf{G}' = \mathbf{G} \odot \mathbf{M}$ [S1, unofficial].
    * If using `freezweightsbymasknounsqueeze`: Compute $\mathbf{G}' = \mathbf{G} \odot \mathbf{M}$ directly without unsqueezing [S1, unofficial].
5. Assign $\mathbf{G}'$ back to the attribute's gradient storage [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_weight_freezing_by_mask(gradients, screenlist, masks, mode='freezweightsbymask'):
    for attr in screenlist:
        if attr not in gradients:
            continue
        grad = gradients[attr]
        if attr in masks:
            mask = masks[attr]
            if mode == 'freezweightsbymask':
                mask = mask.unsqueeze(0)
            grad = grad * mask
        else:
            grad = grad * 0.0
        gradients[attr] = grad
    return gradients
```

**Parameters:**
*   `screenlist`: List of attribute names. Typical values: `['_omega']` (rotation), `['_rotation']` [S1, unofficial].
*   `mode`: String determining mask dimensionality handling (`'freezweightsbymask'` or `'freezweightsbymasknounsqueeze'`) [S1, unofficial].

**Edge Cases:**
*   **Missing Mask:** If no mask is provided for an attribute in `screenlist`, the gradient is set to zero [S1, unofficial].

## Subtopics

### Parameter Freezing
A simpler variant that freezes weights by setting `requires_grad` to `False` on specific named parameters [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Originating from implementations in SpacetimeGaussians [S1, unofficial], this method provides a flexible way to constrain the optimization landscape by selectively freezing weights.

## Sources
[S1] oppo-us-research/SpacetimeGaussians, https://github.com/oppo-us-research/SpacetimeGaussians, fetched 2026-10-27 (unofficial)
[S2] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
