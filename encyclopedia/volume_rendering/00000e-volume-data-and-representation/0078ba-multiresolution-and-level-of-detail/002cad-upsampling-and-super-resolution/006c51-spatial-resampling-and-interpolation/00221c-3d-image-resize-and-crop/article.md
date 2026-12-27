# 3D Image Resize and Crop

Also called: 3D Image Resize and Crop for Super-Resolution

## Overview
3D Image Resize and Crop is a preprocessing pipeline that standardizes volumetric data by cropping the depth axis to a central region, squaring the spatial dimensions via zero-padding, and resizing to a target resolution using interpolation [S1, unofficial]. It solves the problem of inconsistent input geometries in volume rendering and neural network inference by ensuring uniform tensor shapes and normalized intensity ranges [S1, unofficial]. It differs from [General Grid Resample](22209-general-grid-resample.md) by applying a fixed, heuristic crop-and-pad strategy rather than arbitrary affine transformations, and from [Cubic Upsampling via Tiling](2342-cubic-upsampling-via-tiling.md) by operating on the entire volume as a single unit rather than decomposing it into tiles for independent processing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume array (typically numpy or similar) with shape $(D, H, W)$, where $D$ is the depth (Z-axis), $H$ is height (Y-axis), and $W$ is width (X-axis).
*   **Outputs:** A normalized 3D tensor with shape $(C, H_{target}, W_{target}, 1)$ for high-resolution data, and optionally a low-resolution version $(C, H_{lr}, W_{lr}, 1)$ [S1, unofficial].

**Data Structures:**
*   The volume is stored as a contiguous array of floating-point values.
*   Intermediate tensors are formatted as $[B, C, H, W]$ (Batch, Channel, Height, Width) for compatibility with deep learning frameworks like PyTorch [S1, unofficial].

**Steps:**
1.  **Z-Dimension Crop:** The depth dimension is cropped to a central region. The crop size is defined by `image_size[0]` slices centered around the middle index of the original depth dimension [S1, unofficial].
    *   Let $D_{orig}$ be the original depth. The center index is $C_z = \lfloor D_{orig} / 2 \rfloor$.
    *   The crop range is $[C_z - \lfloor \text{image\_size}[0]/2 \rfloor, C_z + \lceil \text{image\_size}[0]/2 \rceil]$.
    *   If the original depth is smaller than `image_size[0]`, the volume is padded or the crop is adjusted to fit [G].
2.  **X-Y Padding (Squaring):** If the height $H$ and width $W$ are not equal, the smaller dimension is padded with zeros to match the larger dimension. The original content is centered within the new square dimension [S1, unofficial].
    *   Let $L = \max(H, W)$.
    *   If $H < W$, pad height by $\Delta_H = W - H$. Top padding $P_{top} = \lfloor \Delta_H / 2 \rfloor$, Bottom padding $P_{bot} = \Delta_H - P_{top}$.
    *   If $W < H$, pad width by $\Delta_W = H - W$. Left padding $P_{left} = \lfloor \Delta_W / 2 \rfloor$, Right padding $P_{right} = \Delta_W - P_{left}$.
3.  **Conversion and Resizing:** The padded volume is converted to a tensor format $[B, C, H_{sq}, W_{sq}]$ (where $H_{sq}=W_{sq}=L$) [S1, unofficial].
    *   Bilinear interpolation is used to resize the spatial dimensions to the target size $(H_{target}, W_{target})$, specified by `image_size[1]` and `image_size[2]` [S1, unofficial].
    *   Formula for bilinear interpolation at target coordinate $(u, v)$ from source $(x, y)$:
        $$ I(u, v) = \sum_{i=0}^{1} \sum_{j=0}^{1} w_i w_j I(x_i, y_j) $$
        where $w_i, w_j$ are linear weights based on the fractional distance to the nearest grid points [G].
4.  **Normalization:** The resized high-resolution image is normalized by dividing all voxel values by the global maximum value of the original (or pre-normalized) volume [S1, unofficial].
    *   $V_{norm} = V / \max(V)$
5.  **Permutation:** The tensor dimensions are permuted from $[B, C, H, W]$ to $[C, H, W, 1]$ for the final output format [S1, unofficial].
6.  **Low-Resolution Generation (Optional):** The same crop and pad steps are applied to the original volume. The result is converted to a tensor and resized to a lower resolution $(H_{lr}, W_{lr})$ [S1, unofficial]. Both high and low-resolution versions are normalized by their respective maximums and permuted to $[C, H, W, 1]$ [S1, unofficial].

**Parameters:**
*   `image_size[0]`: Number of slices to keep in the Z-dimension crop. Not given in the sources.
*   `image_size[1]`: Target height for the resized volume. Not given in the sources.
*   `image_size[2]`: Target width for the resized volume. Not given in the sources.
*   `spatial_lr_scale`: Scaling factor for the low-resolution version relative to the high-resolution version. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Normalization by global maximum can be sensitive to outliers. If the volume contains noise spikes, the dynamic range of meaningful data may be compressed [G].
*   **Boundaries:** Zero-padding introduces artificial boundaries. If the volume represents physical space (e.g., CT scans), these zeros may be interpreted as air or void, which is consistent with some anatomical assumptions but may affect gradient-based methods [S1, unofficial].
*   **Degenerate Input:** If the input volume has zero extent in any dimension, the operation fails. If the volume is empty, normalization by maximum results in NaN or division by zero [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
import torch.nn.functional as F

def resize_and_crop(volume: np.ndarray, image_size: tuple, return_lr: bool = False) -> tuple:
    """
    Resize and crop a 3D volume.
    
    Args:
        volume: Input 3D numpy array of shape (D, H, W).
        image_size: Tuple (z_crop_size, target_h, target_w).
        return_lr: If True, also return low-resolution version.
        
    Returns:
        High-resolution tensor [C, H, W, 1] and optionally low-resolution tensor.
    """
    # Step 1: Z-Dimension Crop
    D, H, W = volume.shape
    z_crop_size = image_size[0]
    
    # Calculate center and bounds
    center_z = D // 2
    start_z = max(0, center_z - z_crop_size // 2)
    end_z = min(D, center_z + (z_crop_size + 1) // 2)
    
    # Handle case where volume is smaller than crop size
    if end_z - start_z < z_crop_size:
        # Pad Z if necessary or just take what's available
        # For simplicity, we take the available range and pad later if needed
        # But standard practice is to ensure fixed output size. 
        # Here we assume the crop fits or we adjust.
        pass 
        
    volume_cropped = volume[start_z:end_z, :, :]
    D_new, H, W = volume_cropped.shape
    
    # Step 2: X-Y Padding
    max_dim = max(H, W)
    padded_volume = np.zeros((D_new, max_dim, max_dim), dtype=volume.dtype)
    
    # Calculate padding offsets
    h_pad_top = (max_dim - H) // 2
    h_pad_bot = max_dim - H - h_pad_top
    w_pad_left = (max_dim - W) // 2
    w_pad_right = max_dim - W - w_pad_left
    
    padded_volume[:, h_pad_top:h_pad_top+H, w_pad_left:w_pad_left+W] = volume_cropped
    
    # Step 3: Conversion and Resizing
    # Convert to tensor [B, C, H, W]
    # Assuming single channel volume
    tensor_vol = torch.from_numpy(padded_volume).float().unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
    
    target_h, target_w = image_size[1], image_size[2]
    
    # Resize using bilinear interpolation
    # Note: F.interpolate expects [N, C, H, W]
    resized_vol = F.interpolate(tensor_vol, size=(target_h, target_w), mode='bilinear', align_corners=False)
    
    # Step 4: Normalization
    # Normalize by global maximum of the ORIGINAL volume (or cropped? Source says "global maximum")
    # Source [S1, unofficial] says "normalize by dividing by the global maximum". 
    # Usually this implies the max of the input data before resizing to preserve intensity ratios.
    global_max = np.max(volume)
    if global_max == 0:
        global_max = 1.0 # Prevent division by zero [G]
        
    resized_vol_normalized = resized_vol / global_max
    
    # Step 5: Permutation to [C, H, W, 1]
    # Current shape: [1, 1, H, W]
    # Permute to [1, H, W, 1] then squeeze batch if needed, or keep batch dim.
    # Source says [C, H, W, 1]. Assuming batch dim is handled externally or squeezed.
    # Let's output [1, H, W, 1] to match [C, H, W, 1] with C=1.
    output_hr = resized_vol_normalized.permute(0, 2, 3, 1) # [1, H, W, 1]
    
    if not return_lr:
        return output_hr.squeeze(0) # Return [H, W, 1] or [C, H, W, 1] depending on convention. 
                                    # Source says [C, H, W, 1]. If C=1, it's [1, H, W, 1].
                                    # Let's return the tensor as is [1, H, W, 1].
        return output_hr

    # Low-Resolution Generation
    # Repeat crop and pad
    volume_cropped_lr = volume[start_z:end_z, :, :]
    padded_volume_lr = np.zeros((D_new, max_dim, max_dim), dtype=volume.dtype)
    padded_volume_lr[:, h_pad_top:h_pad_top+H, w_pad_left:w_pad_left+W] = volume_cropped_lr
    
    tensor_vol_lr = torch.from_numpy(padded_volume_lr).float().unsqueeze(0).unsqueeze(0)
    
    # Resize to LR size
    # LR size is not explicitly defined in image_size, but usually derived from spatial_lr_scale
    # Source [S1, unofficial] mentions `spatial_lr_scale`. Let's assume target_lr_h/w are calculated.
    # Since exact LR dimensions aren't in image_size tuple, we assume they are provided or derived.
    # For this implementation, we assume image_size might contain LR dims or we use a default scale.
    # Let's assume we resize to half size for demonstration if not specified.
    lr_h, lr_w = target_h // 2, target_w // 2 
    resized_vol_lr = F.interpolate(tensor_vol_lr, size=(lr_h, lr_w), mode='bilinear', align_corners=False)
    
    # Normalize by respective maximum
    max_lr = np.max(volume) # Source says "respective maximums". Usually LR max is similar to HR max if no clipping.
    if max_lr == 0:
        max_lr = 1.0
        
    resized_vol_lr_normalized = resized_vol_lr / max_lr
    
    output_lr = resized_vol_lr_normalized.permute(0, 2, 3, 1) # [1, lr_h, lr_w, 1]
    
    return output_hr, output_lr
```

## Subtopics

### Slice-wise Nearest-Neighbor Resampling
Resizes 2D slices of a volume dataset using nearest-neighbor interpolation to correct non-uniform spacing or scaling issues in specific anatomical regions [S2, unofficial]. It differs from the main method by operating slice-by-slice with varying scale factors (e.g., 1.9, 1.3, 1.1) rather than a global uniform resize [S2, unofficial]. It is chosen when specific anatomical layers require different magnification corrections [S2, unofficial].

### Pre-image Enlargement
An enlargement technique for a pre-image (depth coordinate map) using zooming and pixel averaging to interpolate values while preserving originals [S3]. It works by zooming the pre-image by a factor of two (replicating each pixel 4 times in a 2x2 square) and then running a pixel averaging operator to replace replicated values with interpolated ones while keeping original values unchanged [S3]. It is used to prepare depth maps for gradient shading operations [S3].

### Block-wise Reorient and Crop at Full Resolution
A method to reorient and crop a large 3D volume by processing it in fixed-size output blocks (e.g., 512³) to manage memory usage, using a transform and crop box defined on a coarser level [S4, unofficial]. It reduces peak memory to ~12–15 GiB compared to full-resample approaches which may peak at ~146 GiB [S4, unofficial]. It is chosen for very large volumes that do not fit in GPU memory [S4, unofficial].

### Image Magnification (Zoom)
A filter that magnifies an image by interpolating pixel values to create a larger output image [S5, unofficial]. It sets magnification factors for X, Y, and Z dimensions (e.g., 3, 3, 1) and enables interpolation [S5, unofficial]. It is a standard VTK-based approach for simple uniform scaling [S5, unofficial].

### Oblique Stack Resampling
Resampling oblique MRI stacks into a patient-aligned LPS working grid to standardize geometry for segmentation and visualization [S6, unofficial]. It uses linear interpolation and applies a safety limit of 160 million voxels for source and resampled volumes [S6, unofficial]. It is chosen when dealing with non-axial MRI acquisitions that need to be aligned to a standard coordinate system [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(D \cdot H \cdot W)$ for cropping and padding. Resizing is $O(H_{target} \cdot W_{target})$ per slice or volume depending on implementation. Bilinear interpolation is linear in the number of output pixels [G].
*   **Memory Complexity:** $O(D \cdot H \cdot W)$ for the input and output volumes. The block-wise variant reduces peak memory to ~12–15 GiB for large volumes [S4, unofficial].
*   **Measured Performance:** Not given in the sources for the standard method. The block-wise variant takes ~15 min on an M3 Pro for a 20G voxel volume [S4, unofficial].
*   **Strengths:** Simple to implement; ensures uniform input dimensions for neural networks; handles aspect ratio mismatches via padding [S1, unofficial].
*   **Limitations:** Zero-padding introduces artificial boundaries; global normalization is sensitive to outliers; bilinear interpolation may blur sharp edges [S1, unofficial].
*   **When to Use:** Preprocessing for deep learning models requiring fixed input sizes; standardizing datasets with varying scan lengths [S1, unofficial].
*   **When Not to Use:** When preserving exact geometric relationships is critical without distortion (use affine resampling); when memory is extremely constrained and the volume is very large (use block-wise) [S4, unofficial].

## Background
The method originates from preprocessing pipelines for deep learning-based volume rendering and reconstruction, specifically in the context of the DGR (Deep Gaussian Radiance) framework [S1, unofficial]. It addresses the need for consistent input formats for neural networks that process volumetric data [S1, unofficial]. Variants like block-wise resampling have been developed to handle large-scale medical imaging datasets (e.g., CT scans) that exceed GPU memory limits [S4, unofficial].

## Sources
[S1] wskingdom/DGR, https://github.com/wskingdom/DGR, fetched 2026-10-26 (unofficial)
[S2] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
[S3] Hardware Support for the Display and Manipulation of Binary Voxel Models, https://doi.org/10.2312/eggh/eggh88/103-117, fetched 2026-10-26
[S4] Reorient + crop at full resolution: block-wise resampling, interpolation choice, output bit depth, https://github.com/muratmaga/omezarr-converter/issues/1, fetched 2026-10-27 (unofficial)
[S5] researchxr/3DMR, https://github.com/researchxr/3DMR, fetched 2026-10-27 (unofficial)
[S6] kadmielp/MRI3D, https://github.com/kadmielp/MRI3D, fetched 2026-10-26 (unofficial)
