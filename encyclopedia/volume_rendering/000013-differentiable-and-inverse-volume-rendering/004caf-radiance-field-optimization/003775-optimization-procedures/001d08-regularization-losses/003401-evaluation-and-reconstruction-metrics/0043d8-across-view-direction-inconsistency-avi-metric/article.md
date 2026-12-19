# Across View-direction Inconsistency (AVI) Metric


## Overview
The Across View-direction Inconsistency (AVI) metric quantifies the degree of geometrical inconsistency between every pair of test frames corresponding to adjacent viewing directions [S1, unofficial]. It is designed to evaluate the structural coherence of rendered images in multi-view scenarios, particularly to distinguish between methods that operate in the 3D domain (such as volumetric super-resolution) and those that perform 2D post-processing [S1, unofficial]. Unlike standard photometric metrics like PSNR or SSIM which compare pixels directly, AVI measures consistency by warping one view to another using ground truth optical flow and computing the residual error on texture-normalized patches, masked to exclude occlusion artifacts [S1, unofficial].

## How it works
**Inputs:**
*   A set of rendered high-resolution (HR) images $\hat{i}^{k}_{sr}$ for $k = 0, \dots, k_{sr}-1$, where $k_{sr}$ is the number of rendered views [S1, unofficial].
*   Ground truth (GT) optical flow motion vectors for forward flow $f_{k \to k+1}$ and backward flow $f_{k+1 \to k}$ between all adjacent view-direction pairs $k, k+1$ [S1, unofficial].

**Outputs:**
*   A scalar AVI score representing the mean squared error of warped, normalized patches across all adjacent view pairs [S1, unofficial].

**Data Structures:**
*   Images: 2D arrays of RGB values.
*   Flow: 2D arrays of 2D vectors $(u, v)$ representing pixel displacement.
*   Mask: 2D binary array $M_{k,k+1}$ of the same spatial dimensions as the images.

**Parameters:**
*   Patch size: $7 \times 7$ pixels [S1, unofficial].
*   Noise threshold $\epsilon$: $3/255$ [S1, unofficial].
*   Morphological structuring element: 'cross' shape with radius 1 [S1, unofficial].

**Steps:**

1.  **Pre-processing Operator $g$:**
    For each image $\hat{i}$, apply the operator $g(\hat{i}) = \text{PatchNorm}(\text{Im2patch}(\hat{i}))$ [S1, unofficial].
    *   $\text{Im2patch}(\cdot)$ extracts all overlapping $7 \times 7$ patches from the RGB image [S1, unofficial].
    *   $\text{PatchNorm}(p)$ processes each patch $p$:
        $$ \text{PatchNorm}(p) = \begin{cases} 0, & \text{if } \text{std}(p) < \epsilon \\ p/\text{std}(p), & \text{otherwise} \end{cases} $$
        where $\text{std}(p)$ is the standard deviation of the pixel values in patch $p$, and $\epsilon = 3/255$ [S1, unofficial]. This normalizes texture intensity and discards smooth/noisy regions [S1, unofficial].

2.  **Warping:**
    For each adjacent pair $k, k+1$, warp the image from view $k$ to the coordinate system of view $k+1$ using the backward flow $f_{k+1 \to k}$ [S1, unofficial]:
    $$ \text{Warp}(\hat{i}^k_{sr})(r) = \hat{i}^k_{sr}(r + f_{k+1 \to k}(r)) $$
    where $r$ is the 2D pixel location [S1, unofficial].

3.  **Mask Generation:**
    Compute the error mask $M_{k,k+1}$ to exclude pixels involved in occlusions (ghosting artifacts) [S1, unofficial].
    *   **Raw Mask $\tilde{M}_{k,k+1}$:** Using the forward flow $f_{k \to k+1}$, count how many pixels from view $k$ map to each pixel $r$ in view $k+1$:
        $$ \text{Count}_{k,k+1}(r) = \#\{q \mid \lfloor q + f_{k \to k+1}(q) \rfloor = r\} $$
        Set $\tilde{M}_{k,k+1}(r) = 0$ if $\text{Count}_{k,k+1}(r) = 0$, else $1$ [S1, unofficial]. Pixels with count 0 have no correspondence in view $k$ and are likely occluded in view $k+1$ [S1, unofficial].
    *   **Morphological Processing:** Apply morphological closing followed by erosion to $\tilde{M}_{k,k+1}$ using a 'cross' structuring element of radius 1 to handle subpixel occlusions [S1, unofficial]:
        $$ M_{k,k+1} = \text{erosion}(\text{closing}(\tilde{M}_{k,k+1})) $$
        [S1, unofficial].

4.  **AVI Calculation:**
    Compute the number of unmasked elements $n = \#\{r \mid M_{k,k+1}(r) = 1\}$ [S1, unofficial]. The final AVI score is the mean squared error over all adjacent pairs and unmasked pixels:
    $$ AVI = \frac{1}{n} \sum_{k=0}^{k_{sr}-1} M_{k,k+1} \cdot \| \text{Warp}(\hat{i}^k_{sr}) - g(\hat{i}^{k+1}) \|_2^2 $$
    [S1, unofficial]. Note that the summation index $k$ iterates over the rendered views, and the mask $M_{k,k+1}$ is applied element-wise to the squared difference [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_avI(rendered_images, forward_flows, backward_flows, epsilon=3/255, patch_size=7, struct_elem_radius=1):
    """
    Compute the Across View-direction Inconsistency (AVI) metric.
    
    Args:
        rendered_images: List of numpy arrays [H, W, 3] for each view k=0..k_sr-1.
        forward_flows: List of numpy arrays [H, W, 2] for flow f_{k->k+1}.
        backward_flows: List of numpy arrays [H, W, 2] for flow f_{k+1->k}.
        epsilon: Threshold for patch normalization.
        patch_size: Size of patches for normalization.
        struct_elem_radius: Radius of the cross structuring element.
        
    Returns:
        avI_score: Scalar float.
    """
    k_sr = len(rendered_images)
    total_error = 0.0
    total_count = 0
    
    for k in range(k_sr - 1):
        img_k = rendered_images[k]
        img_k1 = rendered_images[k+1]
        f_fwd = forward_flows[k]
        f_bwd = backward_flows[k]
        
        # 1. Pre-processing: Patch Normalization
        # Extract overlapping patches and normalize
        # Im2patch extracts all overlapping patches
        patches_k = extract_patches(img_k, patch_size)
        patches_k1 = extract_patches(img_k1, patch_size)
        
        norm_patches_k = patch_normalize(patches_k, epsilon)
        norm_patches_k1 = patch_normalize(patches_k1, epsilon)
        
        # Reconstruct normalized images from patches for warping? 
        # Note: The formula applies g to the image. g(i) returns a structure of patches.
        # However, the warping is done on the image level. 
        # The error is computed between Warp(img_k) and g(img_k1).
        # Since g(img_k1) is a set of patches, we must align the warped image pixels 
        # with the corresponding patch centers or average the patch values at pixel locations.
        # The source implies g(i) is applied to the image, resulting in a patch-based representation.
        # To compute || Warp - g ||, we need to evaluate g(img_k1) at the pixel locations of Warp(img_k).
        
        # Warp img_k using backward flow
        warped_img_k = warp_image(img_k, f_bwd)
        
        # Generate mask M_{k,k+1}
        mask = compute_mask(img_k, img_k1, f_fwd, struct_elem_radius)
        
        # Calculate error
        # We need to compare warped_img_k (pixel grid) with g(img_k1) (patch grid)
        # The source formula uses || Warp - g ||_2^2. 
        # This implies g(img_k1) is treated as an image where each pixel's value is 
        # derived from the normalized patches covering it.
        
        # Reconstruct normalized image from patches for img_k1
        # Each pixel in the reconstructed image is the value of the normalized patch 
        # that covers it. If a pixel is covered by multiple patches, we take the value 
        # from the patch centered at the nearest patch center? Or average?
        # The source does not specify reconstruction. However, standard practice for 
        # patch-based metrics is to evaluate the patch value at the pixel location.
        # Given "g(i) = PatchNorm(Im2patch(i))", and the error is pixel-wise, 
        # we assume g(i) produces an image where each pixel r takes the value of the 
        # normalized patch that contains r. If multiple patches cover r, the source 
        # does not specify. We assume the patch centered at the nearest patch center 
        # or simply that the patch value is constant over its area for the purpose of 
        # the metric definition in the paper.
        
        # Let's assume g(i) results in an image where each pixel r has the value 
        # of the normalized patch p such that r is in p. If r is in multiple patches, 
        # we use the patch whose center is closest to r.
        
        norm_img_k1 = reconstruct_normalized_image(norm_patches_k1, patch_size, img_k1.shape)
        
        # Compute squared error
        diff = warped_img_k - norm_img_k1
        squared_diff = np.sum(diff ** 2)
        
        # Apply mask
        masked_error = np.sum(squared_diff * mask)
        unmasked_pixels = np.sum(mask)
        
        total_error += masked_error
        total_count += unmasked_pixels
        
    if total_count == 0:
        return 0.0
        
    avI_score = total_error / total_count
    return avI_score

def extract_patches(image, patch_size):
    """Extract all overlapping patches from an image."""
    H, W, C = image.shape
    patches = []
    for i in range(H - patch_size + 1):
        for j in range(W - patch_size + 1):
            patch = image[i:i+patch_size, j:j+patch_size, :]
            patches.append(patch)
    return np.array(patches)

def patch_normalize(patches, epsilon):
    """Normalize patches by standard deviation."""
    normalized_patches = []
    for p in patches:
        std_p = np.std(p)
        if std_p < epsilon:
            normalized_patches.append(np.zeros_like(p))
        else:
            normalized_patches.append(p / std_p)
    return np.array(normalized_patches)

def reconstruct_normalized_image(normalized_patches, patch_size, image_shape):
    """Reconstruct an image from normalized patches.
    Each pixel takes the value from the normalized patch that covers it.
    If a pixel is covered by multiple patches, we use the patch centered closest to the pixel.
    """
    H, W, C = image_shape
    reconstructed = np.zeros((H, W, C))
    
    # Map each pixel to the index of the patch that covers it best
    # Patch (i,j) covers pixels [i, i+patch_size) x [j, j+patch_size)
    # Center of patch (i,j) is (i + patch_size/2, j + patch_size/2)
    
    # For simplicity, we can iterate over patches and assign their values to the pixels they cover.
    # If a pixel is covered by multiple patches, the last one written wins, or we average.
    # The source does not specify. We assume the patch value is constant over its area.
    # To be precise, we should assign the value of the patch to the pixels it covers.
    
    # Initialize with zeros
    count = np.zeros((H, W, C))
    
    for i in range(H - patch_size + 1):
        for j in range(W - patch_size + 1):
            patch_idx = i * (W - patch_size + 1) + j
            patch_val = normalized_patches[patch_idx]
            
            # Assign patch value to the region it covers
            # This assumes the patch value is constant over the patch area
            # This is a simplification. The source formula || Warp - g ||_2^2 
            # implies g is an image.
            
            # We need to be careful: the patch is 7x7.
            # The pixel at (r,c) in the reconstructed image should be the value 
            # of the normalized patch that contains (r,c).
            # If multiple patches contain (r,c), which one?
            # The source does not specify. We assume the patch centered at the 
            # nearest patch center.
            
            # Let's use the patch whose center is closest to (r,c).
            # Center of patch (i,j) is (i + 3, j + 3) for 7x7 patch.
            pass
            
    # Alternative: The source might imply that g(i) is a set of patches, and the error 
    # is computed patch-wise. But the formula uses || ... ||_2^2 over the image.
    # Let's assume the standard reconstruction: each pixel takes the value of the 
    # normalized patch that covers it. If multiple, average them.
    
    for i in range(H - patch_size + 1):
        for j in range(W - patch_size + 1):
            patch_idx = i * (W - patch_size + 1) + j
            patch_val = normalized_patches[patch_idx]
            
            # Add patch value to the covered region
            reconstructed[i:i+patch_size, j:j+patch_size, :] += patch_val
            count[i:i+patch_size, j:j+patch_size, :] += 1
            
    # Average
    reconstructed = np.where(count > 0, reconstructed / count, 0)
    return reconstructed

def warp_image(image, flow):
    """Warp image using flow.
    Warp(i)(r) = i(r + flow(r))
    """
    H, W, C = image.shape
    warped = np.zeros_like(image)
    
    # Create grid of pixel coordinates
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    
    # Flow is (u, v) where u is x-displacement, v is y-displacement
    # r + flow(r) = (x + u, y + v)
    new_x = x + flow[:,:,0]
    new_y = y + flow[:,:,1]
    
    # Sample from original image
    # Use bilinear interpolation
    warped = bilinear_sample(image, new_y, new_x)
    return warped

def bilinear_sample(image, y, x):
    """Bilinear sampling of image at coordinates y, x."""
    H, W, C = image.shape
    y = np.clip(y, 0, H-1)
    x = np.clip(x, 0, W-1)
    
    # Integer parts
    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, H-1)
    x1 = np.minimum(x0 + 1, W-1)
    
    # Fractional parts
    dy = y - y0
    dx = x - x0
    
    # Interpolate
    val00 = image[y0, x0, :]
    val01 = image[y0, x1, :]
    val10 = image[y1, x0, :]
    val11 = image[y1, x1, :]
    
    val0 = val00 * (1 - dy)[:, :, np.newaxis] + val01 * dy[:, :, np.newaxis]
    val1 = val10 * (1 - dy)[:, :, np.newaxis] + val11 * dy[:, :, np.newaxis]
    
    result = val0 * (1 - dx)[:, :, np.newaxis] + val1 * dx[:, :, np.newaxis]
    return result

def compute_mask(img_k, img_k1, forward_flow, struct_elem_radius):
    """Compute the error mask M_{k,k+1}."""
    H, W, C = img_k.shape
    
    # Count how many pixels from view k map to each pixel r in view k+1
    # Count_{k,k+1}(r) = #{q | floor(q + f_{k->k+1}(q)) = r}
    
    # Create grid of pixel coordinates for view k
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    
    # Flow is (u, v)
    u = forward_flow[:,:,0]
    v = forward_flow[:,:,1]
    
    # Target coordinates
    target_x = np.floor(x + u).astype(int)
    target_y = np.floor(y + v).astype(int)
    
    # Clip to valid range
    target_x = np.clip(target_x, 0, W-1)
    target_y = np.clip(target_y, 0, H-1)
    
    # Count occurrences
    # Initialize count array
    count = np.zeros((H, W), dtype=int)
    
    # Flatten and count
    flat_target_x = target_x.flatten()
    flat_target_y = target_y.flatten()
    
    # Use bincount or similar to count
    # Indices are target_y * W + target_x
    indices = flat_target_y * W + flat_target_x
    counts = np.bincount(indices, minlength=H*W)
    count = counts.reshape((H, W))
    
    # Raw mask
    raw_mask = np.where(count > 0, 1, 0)
    
    # Morphological closing followed by erosion
    # Closing: Dilation then Erosion
    # Erosion: Min filter
    # Dilation: Max filter
    
    # Structuring element: cross of radius 1
    # Cross: center, up, down, left, right
    
    # Dilation
    dilated = max_filter(raw_mask, struct_elem_radius)
    
    # Erosion
    mask = min_filter(dilated, struct_elem_radius)
    
    return mask

def max_filter(image, radius):
    """Max filter with cross structuring element of given radius."""
    H, W = image.shape
    result = np.zeros_like(image)
    
    # Cross structuring element
    # For radius 1: (0,0), (-1,0), (1,0), (0,-1), (0,1)
    # For radius r: (0,0), (-r,0), (r,0), (0,-r), (0,r)
    
    # We can use scipy.ndimage.maximum_filter if available, but we must write it out.
    # For simplicity, we assume radius 1 as per source.
    if radius == 1:
        # Dilation with cross
        # Max of center, up, down, left, right
        up = np.roll(image, 1, axis=0)
        down = np.roll(image, -1, axis=0)
        left = np.roll(image, 1, axis=1)
        right = np.roll(image, -1, axis=1)
        
        result = np.maximum(image, np.maximum(up, np.maximum(down, np.maximum(left, right))))
    else:
        # General case: not needed for this metric
        result = image
    return result

def min_filter(image, radius):
    """Min filter with cross structuring element of given radius."""
    H, W = image.shape
    result = np.zeros_like(image)
    
    if radius == 1:
        # Erosion with cross
        # Min of center, up, down, left, right
        up = np.roll(image, -1, axis=0)
        down = np.roll(image, 1, axis=0)
        left = np.roll(image, -1, axis=1)
        right = np.roll(image, 1, axis=1)
        
        result = np.minimum(image, np.minimum(up, np.minimum(down, np.minimum(left, right))))
    else:
        result = image
    return result
```

## Operating characteristics
*   **Time Complexity:** The metric requires computing optical flow (if not provided), warping images, patch extraction, and morphological operations. The complexity is dominated by the warping and patch operations, which are $O(k_{sr} \cdot H \cdot W)$ [S1, unofficial].
*   **Memory Complexity:** Requires storing the rendered images, flow fields, and masks. The patch extraction and normalization require additional memory proportional to the number of patches [S1, unofficial].
*   **Performance:** In evaluations on 800 test frames across four synthetic scenes, the AVI score for the proposed volumetric super-resolution method was 1.86, compared to 2.82 for SwinIR (post-2D SR) and 1.63 for Naive (Planes pre-2D SR) [S1, unofficial]. Lower scores indicate better consistency [S1, unofficial].
*   **Strengths:** It effectively quantifies geometric consistency between views, penalizing ghosting artifacts and structural inconsistencies that photometric metrics might miss [S1, unofficial].
*   **Limitations:** It requires ground truth optical flow, which is only available for synthetic datasets or scenes with known camera motion [S1, unofficial]. It is sensitive to the choice of patch size and normalization threshold [S1, unofficial].

## Background
The AVI metric was introduced in the paper "Neural Volume Super-Resolution" [S1, unofficial]. It was developed to quantitatively evaluate the advantage of volumetric super-resolution methods over 2D post-processing methods in maintaining geometric consistency across adjacent viewing directions [S1, unofficial]. The metric leverages ground truth optical flow from synthetic datasets (such as those generated from Blender models) to compute the inconsistency [S1, unofficial].

## Sources
[S1] Neural Volume Super-Resolution, https://doi.org/10.48550/arXiv.2212.04666, fetched 2026-10-30 (unofficial)
