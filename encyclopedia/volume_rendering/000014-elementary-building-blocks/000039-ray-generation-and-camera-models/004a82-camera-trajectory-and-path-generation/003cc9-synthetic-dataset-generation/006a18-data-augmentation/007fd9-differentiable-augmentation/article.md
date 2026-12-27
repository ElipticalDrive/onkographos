# Differentiable Augmentation

Also called: DiffAug

## Overview
Differentiable Augmentation is a set of differentiable image augmentations applied during training to improve data efficiency for GANs [S1, unofficial]. It applies geometric and color transformations within the computational graph, distinguishing itself from standard non-differentiable pipelines by supporting operations like random translation and cutout without breaking backpropagation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A tensor $x$ of shape $[N, H, W, C]$ or $[N, C, H, W]$ depending on `channels_first` [S1, unofficial].
- Output: The augmented tensor with the same shape and data type as the input [S1, unofficial].

**Data Structures:**
The augmentation functions are organized in a dictionary mapping policy types to lists of functions [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
AUGMENT_FNS = {
    'color': [rand_brightness, rand_saturation, rand_contrast],
    'translation': [rand_translation],
    'cutout': [rand_cutout]
}
```

**Parameters:**
- `policy`: A list of strings specifying which augmentation types to apply; if `None`, no augmentation is applied [S1, unofficial].
- `channels_first`: Boolean indicating if input is $[N, C, H, W]$ [S1, unofficial].

**Numbered Steps:**
1. If `policy` is not `None` and `channels_first` is `False`, permute tensor $x$ to $[N, C, H, W]$ [S1, unofficial].
2. For each augmentation type $p$ in `policy`, apply all functions in `AUGMENT_FNS[p]` sequentially to $x$ [S1, unofficial].
3. If `channels_first` was `False`, permute back to $[N, H, W, C]$ and make contiguous [S1, unofficial].

**Augmentation Functions:**
1. **`rand_brightness(x)`**: Add random scalar $b \sim \mathcal{U}(-0.5, 0.5)$ to all channels [S1, unofficial].
2. **`rand_saturation(x)`**: Compute channel mean, multiply difference by random scalar $s \sim \mathcal{U}(0, 2)$, add back mean [S1, unofficial].
3. **`rand_contrast(x)`**: Compute mean over spatial dims, multiply difference by random scalar $c \sim \mathcal{U}(0.5, 1.5)$, add back mean [S1, unofficial].
4. **`rand_translation(x)`**: Compute shift bounds from `ratio` = 0.125, generate random integer shifts, create meshgrid for batch, height, width, clamp grid coordinates, pad input by 1 on spatial dims, index padded tensor with shifted grid [S1, unofficial].
5. **`rand_cutout(x)`**: Compute cutout size from `ratio` = 0.5, generate random offset, create meshgrid for cutout region, clamp grid coordinates, create mask of ones, set cutout region to 0, multiply input by mask [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def differentiable_augmentation(x, policy=None, channels_first=False):
    if policy is None:
        return x
    if not channels_first:
        x = x.permute(0, 3, 1, 2)
    AUGMENT_FNS = {
        'color': [rand_brightness, rand_saturation, rand_contrast],
        'translation': [rand_translation],
        'cutout': [rand_cutout]
    }
    for aug_type in policy:
        if aug_type in AUGMENT_FNS:
            for fn in AUGMENT_FNS[aug_type]:
                x = fn(x)
    if not channels_first:
        x = x.permute(0, 2, 3, 1).contiguous()
    return x

def rand_brightness(x):
    b = torch.rand(1, device=x.device) * 1.0 - 0.5
    return x + b

def rand_saturation(x):
    mu = x.mean(dim=(2, 3), keepdim=True)
    s = torch.rand(1, device=x.device) * 2.0
    return mu + s * (x - mu)

def rand_contrast(x):
    mu = x.mean(dim=(2, 3), keepdim=True)
    c = torch.rand(1, device=x.device) * 1.0 + 0.5
    return mu + c * (x - mu)

def rand_translation(x):
    N, C, H, W = x.shape
    ratio = 0.125
    max_shift = int(ratio * min(H, W))
    dh = torch.randint(-max_shift, max_shift + 1, (1,), device=x.device).item()
    dw = torch.randint(-max_shift, max_shift + 1, (1,), device=x.device).item()
    grid_y, grid_x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    grid_y = grid_y.float() + dh
    grid_x = grid_x.float() + dw
    grid_y = torch.clamp(grid_y, 0, H - 1)
    grid_x = torch.clamp(grid_x, 0, W - 1)
    x_padded = F.pad(x, (1, 1, 1, 1), mode='constant', value=0)
    grid_y = grid_y.unsqueeze(0).expand(N, -1, -1)
    grid_x = grid_x.unsqueeze(0).expand(N, -1, -1)
    return x_padded[:, :, grid_y, grid_x]

def rand_cutout(x):
    N, C, H, W = x.shape
    ratio = 0.5
    size = int(ratio * min(H, W))
    oh = torch.randint(0, H - size + 1, (1,), device=x.device).item()
    ow = torch.randint(0, W - size + 1, (1,), device=x.device).item()
    y_cut, x_cut = torch.meshgrid(torch.arange(oh, oh + size), torch.arange(ow, ow + size), indexing='ij')
    y_cut = y_cut.float()
    x_cut = x_cut.float()
    y_cut = torch.clamp(y_cut, 0, H - 1)
    x_cut = torch.clamp(x_cut, 0, W - 1)
    mask = torch.ones_like(x)
    mask[:, :, y_cut, x_cut] = 0
    return x * mask
```

**Edge Cases and Pitfalls:**
- **Precision**: Floating-point precision issues may arise when computing means and applying multiplicative factors; use standard float32 or float64 as required by the training setup [G].
- **Boundaries**: Translation and cutout operations must handle boundary conditions carefully; padding and clamping are essential to avoid out-of-bounds errors [S1, unofficial].
- **Degenerate Input**: If the input tensor has zero size in any dimension, operations may fail; ensure input validation [G].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: Not given in the sources.
- **Scaling**: Scales linearly with batch size and image resolution [G].
- **Strengths**: Fully differentiable, allowing gradients to flow through augmentations; improves data efficiency for GANs [S1, unofficial].
- **Limitations**: Limited to a specific set of augmentations (color, translation, cutout); may not cover all types of geometric transformations (e.g., rotation, scaling) in a differentiable manner without additional complexity [G].
- **When to use**: When training GANs and data efficiency is a concern [S1, unofficial].
- **When not**: When complex geometric transformations are required; when computational resources are extremely limited [G].

## Background
Differentiable Augmentation is a set of differentiable image augmentations applied during training to improve data efficiency for GANs [S1, unofficial]. It is implemented in the GNeRF project configuration [S1, unofficial]. The approach builds on the idea that augmentations can be integrated into the computational graph, allowing the model to learn from augmented samples without losing gradient information [S1, unofficial].

## Sources
[S1] quan-meng/gnerf, https://github.com/quan-meng/gnerf, fetched 2026-11-03 (unofficial)
