# Image Resizing Utilities

Also called: Data Type Conversion, nerfies image_utils

## Overview
Image Resizing Utilities provide a suite of functions for image manipulation including trimming, downsampling, upsampling, rescaling, type conversion, and focus measurement [S1, unofficial]. They solve the problem of preparing image data for downstream processing by enforcing dimension constraints, handling dtype scaling, and ensuring divisibility requirements [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Inputs: Image arrays or tensors of shape $(H, W)$ or $(H, W, C)$; scaling factors (floats or integers); divisors (integers) [S1, S2, unofficial].
- Outputs: Modified arrays or tensors with adjusted dimensions, data types, or content [S1, S2, unofficial].

**Data Structures:**
- Images are represented as standard NumPy arrays or PyTorch tensors [S1, S2, unofficial].
- Common dtypes include `uint8`, `uint16`, `float16`, `float32`, `float64`, and signed integers [S1, S2, unofficial].
- No complex custom data structures are used; operations rely on vectorized array/tensor operations or standard library calls [S1, S2, unofficial].

**Steps and Formulas:**

1.  **make_divisible(image, divisor)** [S1, unofficial]
    -   Get height $H$ and width $W$ of the image [S1, unofficial].
    -   If $H \pmod{\text{divisor}} == 0$ and $W \pmod{\text{divisor}} == 0$, return the original image [S1, unofficial].
    -   Else, calculate new dimensions:
        $$ H_{new} = H - (H \pmod{\text{divisor}}) $$
        $$ W_{new} = W - (W \pmod{\text{divisor}}) $$
    -   Return the cropped image `image[:H_new, :W_new]` [S1, unofficial].

2.  **downsample_image(image, scale)** [S1, unofficial]
    -   If `scale` == 1, return the image [S1, unofficial].
    -   Check if $H \pmod{\text{scale}} == 0$ and $W \pmod{\text{scale}} == 0$; raise `ValueError` if not [S1, unofficial].
    -   Calculate output dimensions:
        $$ H_{out} = H // \text{scale} $$
        $$ W_{out} = W // \text{scale} $$
    -   Resize using `cv2.resize` with interpolation mode `INTER_AREA` [S1, unofficial].

3.  **upsample_image(image, scale)** [S1, unofficial]
    -   If `scale` == 1, return the image [S1, unofficial].
    -   Calculate output dimensions:
        $$ H_{out} = H \times \text{scale} $$
        $$ W_{out} = W \times \text{scale} $$
    -   Resize using `cv2.resize` with interpolation mode `INTER_AREA` [S1, unofficial].

4.  **rescale_image(image, scale_factor)** [S1, unofficial]
    -   If `scale_factor` <= 0, raise `ValueError` [S1, unofficial].
    -   If `scale_factor` == 1.0, return the image [S1, unofficial].
    -   If `scale_factor` is an integer, call `upsample_image(image, scale_factor)` [S1, unofficial].
    -   If $1/\text{scale\_factor}$ is an integer AND the resulting dimensions ($H \times \text{scale\_factor}$, $W \times \text{scale\_factor}$) are integers, call `downsample_image(image, int(1/scale_factor))` [S1, unofficial].
    -   Else, warn and compute target dimensions:
        $$ H_{target} = \lceil H \times \text{scale\_factor} \rceil $$
        $$ W_{target} = \lceil W \times \text{scale\_factor} \rceil $$
        Adjust $H_{target}$ and $W_{target}$ to the nearest even numbers [S1, unofficial].
    -   Resize using `cv2.resize` with interpolation mode `INTER_AREA` [S1, unofficial].

5.  **image_to_uint8(image)** [S1, unofficial]
    -   If `image.dtype` is `uint8`, return the image [S1, unofficial].
    -   If `image.dtype` is not a floating-point type, raise `ValueError` [S1, unofficial].
    -   Return `(image * 255).clip(0, 255).astype(uint8)` [S1, unofficial].

6.  **image_to_uint16(image)** [S1, unofficial]
    -   If `image.dtype` is `uint16`, return the image [S1, unofficial].
    -   If `image.dtype` is not a floating-point type, raise `ValueError` [S1, unofficial].
    -   Return `(image * 65535).clip(0, 65535).astype(uint16)` [S1, unofficial].

7.  **image_to_float32(image)** [S1, unofficial]
    -   If `image.dtype` is `float32`, return the image [S1, unofficial].
    -   Cast to `float32` [S1, unofficial].
    -   If original dtype was `uint8`, divide by 255 [S1, unofficial].
    -   If original dtype was `uint16`, divide by 65535 [S1, unofficial].
    -   If original dtype was `float64` or `float16`, return as is [S1, unofficial].
    -   Else, raise `ValueError` [S1, unofficial].

8.  **variance_of_laplacian(image)** [S1, unofficial]
    -   Convert image to grayscale [S1, unofficial].
    -   Apply Laplacian filter [S1, unofficial].
    -   Return the variance of the resulting pixel values [S1, unofficial].

9.  **convert_to_float(image, preserve_range)** [S2, unofficial]
    -   If `image.dtype` is `torch.float16`, convert to `torch.float32` [S2, unofficial].
    -   If `preserve_range` is True and dtype is not `float32`/`float64`, convert to `torch.float64` [S2, unofficial].
    -   If `preserve_range` is False and dtype is signed integer (`int8`, `int16`, `int32`, `int64`), divide by `iinfo.max`, convert to `torch.float64`, and clamp minimum value to -1.0 [S2, unofficial].
    -   For other integer types, apply linear scaling:
        $$ x_{new} = (x_{old} + 0.5) \times \frac{2}{\text{max} - \text{min}} $$
        then convert to `torch.float64` [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import cv2
import math
import torch
from torch import iinfo

def make_divisible(image: np.ndarray, divisor: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h % divisor == 0 and w % divisor == 0:
        return image
    new_h = h - (h % divisor)
    new_w = w - (w % divisor)
    return image[:new_h, :new_w]

def downsample_image(image: np.ndarray, scale: int) -> np.ndarray:
    if scale == 1:
        return image
    h, w = image.shape[:2]
    if h % scale != 0 or w % scale != 0:
        raise ValueError(f"Image dimensions ({h}x{w}) must be divisible by scale {scale}")
    out_h = h // scale
    out_w = w // scale
    return cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)

def upsample_image(image: np.ndarray, scale: int) -> np.ndarray:
    if scale == 1:
        return image
    h, w = image.shape[:2]
    out_h = h * scale
    out_w = w * scale
    return cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)

def rescale_image(image: np.ndarray, scale_factor: float) -> np.ndarray:
    if scale_factor <= 0:
        raise ValueError("Scale factor must be positive.")
    if scale_factor == 1.0:
        return image
    
    h, w = image.shape[:2]
    
    if scale_factor == int(scale_factor):
        return upsample_image(image, int(scale_factor))
    
    inv_scale = 1.0 / scale_factor
    if inv_scale == int(inv_scale):
        int_scale = int(inv_scale)
        if h % int_scale == 0 and w % int_scale == 0:
            return downsample_image(image, int_scale)
            
    target_h = math.ceil(h * scale_factor)
    target_w = math.ceil(w * scale_factor)
    
    if target_h % 2 != 0:
        target_h += 1
    if target_w % 2 != 0:
        target_w += 1
        
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)

def image_to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError("Image must be floating point for conversion to uint8")
    return np.clip(image * 255, 0, 255).astype(np.uint8)

def image_to_uint16(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint16:
        return image
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError("Image must be floating point for conversion to uint16")
    return np.clip(image * 65535, 0, 65535).astype(np.uint16)

def image_to_float32(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.float32:
        return image
    
    out = image.astype(np.float32)
    if image.dtype == np.uint8:
        return out / 255.0
    elif image.dtype == np.uint16:
        return out / 65535.0
    elif image.dtype in (np.float64, np.float16):
        return out
    else:
        raise ValueError("Unsupported dtype for float32 conversion")

def variance_of_laplacian(image: np.ndarray) -> float:
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return np.var(laplacian)

def convert_to_float(image: torch.Tensor, preserve_range: bool = True) -> torch.Tensor:
    if image.dtype == torch.float16:
        return image.to(torch.float32)
    
    if preserve_range:
        if image.dtype not in (torch.float32, torch.float64):
            return image.to(torch.float64)
        return image
    else:
        if image.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            max_val = iinfo(image.dtype).max
            out = image.to(torch.float64) / max_val
            return torch.clamp(out, min=-1.0)
        else:
            min_val = image.min().item()
            max_val = image.max().item()
            out = (image.to(torch.float64) + 0.5) * 2.0 / (max_val - min_val)
            return out
```

## Subtopics

### [Depth Estimation Data Resizing](12247-depth-estimation-data-resizing.md)
A preprocessing utility to resize depth estimation samples (image, disparity, mask) to a target size while optionally maintaining aspect ratio and ensuring dimensions are multiples of a specific value. It differs from generic resizing by enforcing discrete-value preservation for semantic and depth fields and by providing specific aspect-ratio constraints ('lower_bound', 'upper_bound', 'minimal') tailored for neural network input requirements.

## Operating characteristics
- **Time Complexity:** Resizing operations scale linearly with the number of pixels, $O(H \times W)$, due to the underlying interpolation or tensor operations [S1, S2, unofficial].
- **Memory Complexity:** Output memory scales linearly with the target image dimensions [S1, S2, unofficial].
- **Performance:** The use of `cv2.resize` with `INTER_AREA` provides efficient area-based interpolation for downsampling and upsampling [S1, unofficial].
- **Limitations:** Downscaling requires strict divisibility of input dimensions by the scale factor [S1, unofficial]. The fallback path in `rescale_image` uses ceiling rounding and even-number adjustment, which may introduce minor dimensional inaccuracies compared to exact integer scaling [S1, unofficial].
- **When to use:** When preparing images for NeRF or neural network pipelines that require specific dimension constraints, divisibility, or dtype normalization [S1, S2, unofficial].
- **When not to use:** When high-fidelity artistic resizing is required, as `INTER_AREA` prioritizes speed and aliasing reduction over sharpness [S1, unofficial].

## Background
The functions are implemented in open-source codebases associated with NeRF research [S1, unofficial]. They address common preprocessing requirements for volumetric and neural rendering data pipelines [S1, S2, unofficial].

## Sources
[S1] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S2] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
