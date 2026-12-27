# Explorable Image Representation

Also called: Image-based volume exploration, Multi-layer explorable images

## Overview
Explorable Image Representation is a method for interactive volume visualization that pre-renders scalar data into a set of multi-layered 2D images, allowing users to modify layer transparency and color without re-rendering the 3D scene [S1, unofficial]. It differs from standard ray-casting by decoupling interaction from the 3D data, enabling image-based exploration [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scalar volume data; user-defined ranges of interest; number of layers to explore [S1, unofficial].
*   **Output:** A set of 2D explorable images; metadata describing layer order, approximate color, and opacity for each layer [S1, unofficial].

**Data Structures:**
*   **Explorable Image:** A 2D raster image (RGBA) containing superimposed layers [S1, unofficial].
*   **Layer Metadata:** A list of objects, each containing:
    *   `layer_id`: Identifier for the material/region.
    *   `approx_color`: RGB estimate used for separation during generation [S1, unofficial].
    *   `approx_opacity`: Initial opacity estimate.
    *   `bounds`: Information about the innermost and outermost layers used to construct intermediate data [S1, unofficial].

**Algorithm Steps:**

1.  **Transfer Function Generation:**
    *   Compute peaks in the transfer function to identify material boundaries (iso-values) [S1, unofficial].
    *   Select peak centers to be as equally spaced as possible [S1, unofficial].
    *   Construct a transfer function consisting of Gaussian curves centered on these peaks [S1, unofficial].
    *   The width, height, and number of peaks determine the granularity of the layers [S1, unofficial].
    *   *Note:* The initial transfer function is not optimized for final visualization because it serves as a basis for separable layer extraction [S1, unofficial].
    *   **Formula:** The transfer function is defined as $$T(v) = \sum_{k=1}^{N} h_k \cdot \exp\left(-\frac{(v - \mu_k)^2}{2\sigma_k^2}\right)$$, where $v$ is the scalar value, $N$ is the number of peaks, $\mu_k$ is the center of the $k$-th peak, $\sigma_k$ is the width, and $h_k$ is the height [S1, unofficial].

2.  **Layer Separation and Image Generation:**
    *   Assume a rough estimate of each layer’s color to ensure separability during rendering [S1, unofficial].
    *   Render the volume using the generated transfer function [S1, unofficial].
    *   Apply boundary blurring control if specified by the user; otherwise, use a default value [S1, unofficial].

3.  **Layer Combination Scheme:**
    *   Generate a minimal set of images that allows reconstruction of any layer combination via compositing [S1, unofficial].
    *   **Image 1:** Contains the innermost and outermost layers [S1, unofficial].
    *   **Image 2:** Contains the innermost, outermost, and the middle layer [S1, unofficial].
    *   **Subsequent Images:** Follow the pattern where each new image adds the next intermediate layer, bounded by the previously established inner and outer layers, allowing data in between to be constructed from bounding layer information [S1, unofficial].

4.  **Interaction:**
    *   Users modify transparency and color of individual layers by applying image-based operations to the pre-rendered explorable images [S1, unofficial].
    *   No 3D data access or additional rendering passes are required during interaction [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_explorable_images(volume_data, scalar_range, num_layers):
    # Step 1: Transfer Function Generation
    peaks = find_peaks(volume_data)
    selected_peaks = select_equally_spaced_peaks(peaks, num_layers)
    transfer_function = [make_gaussian(p) for p in selected_peaks]

    # Step 2: Layer Separation and Image Generation
    layer_colors = [volume_data[p] for p in selected_peaks]
    blurred_volume = apply_blur(volume_data, default_blur=0.5)
    rendered_volume = ray_cast(blurred_volume, transfer_function)

    # Step 3: Layer Combination Scheme
    images = []
    metadata = []
    layer_indices = sorted(selected_peaks)

    if len(layer_indices) >= 2:
        inner_idx = layer_indices[0]
        outer_idx = layer_indices[-1]
        # Image 1: Contains the innermost and outermost layers
        img_1 = composite(rendered_volume, [inner_idx, outer_idx], layer_colors)
        images.append(img_1)
        metadata.append({'layers': [inner_idx, outer_idx], 'bounds': [inner_idx, outer_idx]})

        # Image 2 and subsequent: Add intermediate layers bounded by inner/outer
        for i in range(1, len(layer_indices) - 1):
            mid_idx = layer_indices[i]
            current_layers = [inner_idx, mid_idx, outer_idx]
            img = composite(rendered_volume, current_layers, layer_colors)
            images.append(img)
            metadata.append({'layers': current_layers, 'bounds': [inner_idx, outer_idx]})

    return images, metadata

def interact_with_explorable_image(image, metadata, user_color_changes, user_opacity_changes):
    # Image-based interaction: modify transparency and color of individual layers
    result_image = image
    for layer_id in metadata['layers']:
        if layer_id in user_color_changes:
            result_image = blend_color(result_image, layer_id, user_color_changes[layer_id])
        if layer_id in user_opacity_changes:
            result_image = blend_opacity(result_image, layer_id, user_opacity_changes[layer_id])
    return result_image

# Helper definitions
def find_peaks(vol):
    # Standard peak detection on the transfer function over the scalar range [G]
    return [i for i in range(1, len(vol)-1) if vol[i] > vol[i-1] and vol[i] > vol[i+1]]

def select_equally_spaced_peaks(peaks, num_layers):
    # Select peaks to be as equally spaced as possible [G]
    if not peaks or num_layers == 0: return []
    if num_layers >= len(peaks): return peaks
    step = len(peaks) / num_layers
    return [peaks[int(round(i * step))] for i in range(num_layers)]

def make_gaussian(center):
    # Standard Gaussian function definition [G]
    return lambda x: math.exp(-((x - center) ** 2) / 2)

def apply_blur(vol, default_blur=0.5):
    # Apply boundary blurring; uses default if amount is unspecified [S1, unofficial]
    return [v * default_blur for v in vol]

def ray_cast(vol, tf):
    # Standard volume rendering using the transfer function [G]
    return [sum(g(v) for g in tf) for v in vol]

def composite(vol, indices, colors):
    # Composite layers based on indices and approximate colors [G]
    return sum(vol[i] * colors[i] for i in indices)

def blend_color(img, layer_id, new_color):
    # Apply user-defined color change to the specified layer [G]
    return img * new_color

def blend_opacity(img, layer_id, new_opacity):
    # Apply user-defined opacity change to the specified layer [G]
    return img * new_opacity
```

**Parameters:**
*   **Boundary Blurring:** Controls the amount of blurring at material boundaries; uses a default value if not specified [S1, unofficial].
*   **Number of Layers:** Controls the number of generated input images; users can select a range from a single image (entire data) to individual images for each layer [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Storage/Bandwidth Trade-off:** There is a trade-off between storage space/bandwidth requirements and the ability to reproduce all possible interactions between layers [S1, unofficial].
*   **Initial Optimization:** The initial transfer function is not optimized for visualization because it allows users to change color and opacity of individual layers [S1, unofficial].
*   **Color Approximation:** The method assumes a rough estimate of each layer’s color for separating input images [S1, unofficial].

## Subtopics

### Parametric Function Generation
Generates transfer functions using parametric curves (like Gaussians). Explorable Image Representation uses this to create the initial multi-layered transfer function. Parametric Function Generation

## Operating characteristics
*   **Time Complexity:** Pre-rendering time depends on the volume size and the number of layers [S1, unofficial].
*   **Memory Complexity:** Storage requirements increase with the number of generated explorable images [S1, unofficial]. The method trades off storage/bandwidth for interactive flexibility [S1, unofficial].
*   **Strengths:** Enables image-based interaction without 3D data access or re-rendering passes [S1, unofficial].
*   **Limitations:** Initial transfer function is not optimized for final visualization and relies on color approximation for layer separation [S1, unofficial]. Trade-off between storage and interaction fidelity exists [S1, unofficial].
*   **When to Use:** When interactive exploration of layer properties is required on devices with limited rendering capabilities or constrained bandwidth [S1, unofficial].
*   **When Not to Use:** When high-fidelity, optimized visualization is the primary goal, as the initial transfer function is not optimized for visualization [S1, unofficial].

## Background
The Explorable Image Representation method was proposed in the context of volumetric medical images visualization on mobile devices [S1, unofficial]. It addresses the challenge of interactive volume exploration on resource-constrained devices by pre-computing explorable images [S1, unofficial].

## Sources
[S1] Volumetric Medical Images Visualization on Mobile Devices, http://hdl.handle.net/2099.1/11308, fetched 2026-10-26 (unofficial)
