# Perspective View Depth Map Generation

Also called: Perspective View CGDM Calculation, Vanishing Point Depth Map Generation

## Overview
A method to generate a Cumulative Gradient Depth Map (CGDM) for perspective view images by calculating separate horizontal and vertical depth gradients based on the distance from a detected vanishing point [S1]. It distinguishes itself from [Close-Up Image Depth Map Generation](13992-close-up-image-depth-map-generation.md) by relying on global geometric convergence rather than local occlusion cues, and from [Distant View Depth Map Generation](#distant-view-depth-map-generation) by handling moderate-distance scenes with obvious perspective distortion rather than infinite-distance sky/land horizons [S1].

## How it works
**Inputs and Outputs:**
- Input: A 2D RGB image $I$ of dimensions $W \times H$.
- Output: A CGDM $D$ of dimensions $W \times H$, where pixel values represent depth gradients ranging from $0$ (farthest) to $2^{BD}-1$ (nearest) [S1].

**Data Structures:**
- $I$: Input image, dimensions $W \times H$.
- $D$: Output depth map, dimensions $W \times H$, type unsigned integer with bit depth $BD$ (typically $8$, range $0$–$255$) [S1].
- $(x_{vp}, y_{vp})$: Coordinates of the vanishing point [S1].
- $M, N$: Number of pixels in the CGDM in the horizontal and vertical directions, respectively [S1].

**Steps:**
1. **Edge Extraction:** Extract edges from the original image $I$ using the Canny algorithm [S1].
2. **Line Detection:** Detect straight lines from the extracted edges using the Hough transform [S1].
3. **Vanishing Point Identification:** Identify the vanishing point $(x_{vp}, y_{vp})$ as the intersection of the detected straight lines [S1]. If the lines do not intersect at a single point, the image is not a perspective image [S1].
4. **Image Expansion:** Expand the original image to twice its size by zero-padding to mitigate depth errors caused by non-central vanishing points [S1].
5. **Vanishing Point Search:** Search for the vanishing point within the padded image [S1].
6. **Cropping:** Crop the padded image using the vanishing point as the center and the maximum distance from the vanishing point to any image edge as the side length [S1].
7. **CGDM Calculation:** Calculate the CGDM for the cropped image using separate gradients for horizontal and vertical plane content [S1].
8. **Final Output:** Obtain the CGDM of the original image by cropping the calculated map back to the original image dimensions [S1].

**Formulas:**
The depth gradients are calculated as linear functions of the distance from the vanishing point [S1]:
$$
\text{depth}_h(x, y) = (2^{BD} - 1) \frac{y - y_{vp}}{N - y_{vp}}
$$
$$
\text{depth}_v(x, y) = (2^{BD} - 1) \frac{x - x_{vp}}{M - x_{vp}}
$$
Where $\text{depth}_h$ and $\text{depth}_v$ are the depth gradients on the horizontal and vertical planes, respectively [S1]. The variables $(x, y)$ are pixel coordinates, $(x_{vp}, y_{vp})$ is the vanishing point coordinate, $M$ and $N$ are the CGDM dimensions, and $BD$ is the bit depth [S1]. The formulas assume standard image coordinates where $y$ increases downwards and $x$ increases rightwards, producing a linear gradient of $0$ at the vanishing point that scales to $2^{BD}-1$ at the opposite image boundary ($y=N$ for horizontal content, $x=M$ for vertical content) [S1].

**Parameters:**
- $BD$: Bit depth of the CGDM (e.g., $8$) [S1].
- $M, N$: Number of pixels in the CGDM in the horizontal and vertical directions [S1].
- $(x_{vp}, y_{vp})$: Coordinate value of the vanishing point [S1].

**Edge Cases and Pitfalls:**
- **Non-Central Vanishing Point:** If the vanishing point is not in the central area, depth error occurs in holographic reconstruction [S1]. The padding and cropping steps are specifically designed to avoid this error [S1].
- **No Single Intersection:** If straight lines do not intersect at one point, the method cannot identify a perspective view [S1].
- **Plane Ambiguity:** The method assumes content belongs to either horizontal or vertical planes, distinguished by vanishing lines, but the algorithmic distinction is not detailed in the source [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_perspective_cgdm(image, BD):
    # 1. Edge extraction and vanishing point detection
    edges = canny_edge_detection(image)
    lines = hough_transform(edges)
    vp = find_intersection(lines)
    if vp is None:
        raise ValueError("Not a perspective image: no single vanishing point")
    x_vp, y_vp = vp

    # 2. Padding to handle non-central vanishing points
    h, w = image.shape[:2]
    image_pad = zero_pad(image, new_h=2*h, new_w=2*w)
    
    # 3. Search VP in padded image and crop
    # Adjust VP coordinates relative to padded image if padding is asymmetric
    vp_padded = adjust_coordinates(vp, padding_offsets)
    max_dist = max(vp_padded.x, vp_padded.y, image_pad.shape[1] - vp_padded.x, image_pad.shape[0] - vp_padded.y)
    crop_size = 2 * max_dist
    crop = crop_center(image_pad, center=vp_padded, size=crop_size)
    
    # 4. Calculate CGDM for cropped image
    crop_h, crop_w = crop.shape[:2]
    cgdm_crop = zeros_like(crop, dtype=uint)
    for y in range(crop_h):
        for x in range(crop_w):
            depth_h = (2**BD - 1) * (y - vp_padded.y) / (crop_h - vp_padded.y)
            depth_v = (2**BD - 1) * (x - vp_padded.x) / (crop_w - vp_padded.x)
            # Assign gradient based on plane content distinguished by vanishing lines [S1]
            cgdm_crop[y, x] = assign_plane_gradient(depth_h, depth_v)
            
    # 5. Output original dimensions
    return crop_to_original_size(cgdm_crop, original_dims=(h, w))
```

## Subtopics

### Distant View Depth Map Generation
A method to generate a CGDM for distant view images (outdoor scenes with sky, land, water) by assuming the sky is infinitely far and depth increases linearly from the sky-land borderline to the bottom of the image [S1]. It is applied when the proportion $p$ of pixels satisfying specific HSI color ranges exceeds $0.5$, which classifies the image as a distant view type [S1]. The vanishing point is located on the sky-land borderline, and depth is calculated using a cumulative horizontal edge histogram, avoiding the need for vanishing point detection [S1].

## Operating characteristics
Time and memory complexity, measured performance, and scaling behavior are not given in the sources [S1]. The method requires clear straight lines and a single vanishing point, and is not applicable to close-up or distant view images, which are handled by separate classification branches [S1].

## Background
Originated in the context of holographic 3D display using depth maps generated by 2D-to-3D rendering approaches [S1]. The method is part of a broader framework that classifies 2D images into distant view, perspective view, and close-up types to generate appropriate CGDMs [S1].

## Sources
[S1] Holographic 3D Display Using Depth Maps Generated by 2D-to-3D Rendering Approach, https://doi.org/10.3390/app11219889, fetched 2026-10-26
