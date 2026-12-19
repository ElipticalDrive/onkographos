# Neural Voxel Renderer (NVR)

## Overview
The Neural Voxel Renderer (NVR) is a framework that synthesizes realistic images from 3D voxel representations, enabling editing of illumination, object geometry, and appearance [S1]. It extends basic voxel rendering by incorporating a splatting network and a neural re-rendering network to handle high-frequency textures and complex lighting that standard interpolation smooths out [S1]. NVR+ accurately renders geometry and texture while realistically synthesizing shadows, specular reflections, and highlights, outperforming the base NVR model which captures color and structure but smooths fine details [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid $V$ representing the object, typically initialized at resolution $100^3$ and placed in a scene volume $\mathbb{R}^{128 \times 128 \times 128 \times 4}$ [S1]. The input also includes camera parameters and illumination information, specified either as light coordinates or a $32 \times 32$ environment map [S1].
*   **Output:** A synthesized 2D image $\hat{I}$ [S1].

**Data Structures:**
*   **Voxel Grid:** A 3D tensor storing object attributes in a scene volume of $128^3 \times 4$ channels [S1].
*   **Environment Map:** For the realism variant, a $32 \times 32$ map is processed by convolutional layers to extract a latent code supplied to the network [S1].

**Steps:**
1.  **Splatting:** A splatting network synthesizes a preliminary image by projecting colored voxel centers onto the target view's image plane [S2, unofficial]. This generates a base image $S$ [S1].
2.  **Feature Encoding:** The preliminary image $S$ and a feature vector (derived from illumination or scene context) are passed to a 2D convolutional encoder [S2, unofficial].
3.  **Neural Re-rendering:** The encoded features are processed by a neural re-rendering network to refine the image [S2, unofficial].
4.  **Output Generation:** The network produces the final output image $\hat{I}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def neural_voxel_renderer(voxel_grid, camera_params, light_info):
    # Step 1: Splatting network projects voxel centers to image plane
    S = splatting_network(voxel_grid, camera_params)
    
    # Step 2: 2D convolutional encoder processes image and light features
    if light_info is environment_map:
        light_code = conv_layers(light_info)
    else:
        light_code = encode_light_position(light_info)
    features = conv_encoder(S, light_code)
    
    # Step 3: Neural re-rendering network refines features
    refined_features = re_rendering_network(features)
    
    # Step 4: Generate final image
    output_image = generate_image(refined_features)
    return output_image
```

**Parameters:**
*   **Voxel Resolution:** Initial resolution is $100^3$ [S1]. Performance decreases gracefully at lower resolutions; plausible outputs are still produced at $25^3$ [S1].
*   **Environment Map Resolution:** $32 \times 32$ for the realism variant [S1].
*   **Training Data:** Trained on the ShapeNet chair category [S1]. Tested on Pix3D and Ikea datasets for sofas, tables, and miscellaneous objects [S1].

**Edge Cases and Pitfalls:**
*   **Resolution Scaling:** When using resolutions lower than the initial $100^3$, nearest-neighbor interpolation is used to rescale the voxels [S1].
*   **Texture Smoothing:** The base NVR model captures color and structure but smooths out fine texture details [S1].
*   **Lighting Complexity:** NVR+ accurately renders geometry and texture while realistically synthesizing shadows, specular reflections, and highlights, whereas the base model lacks these refinements [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** At $25^3$ voxel resolution, the method produces plausible outputs, though performance decreases gracefully from the initial $100^3$ [S1].
*   **Strengths:** Captures color and structure; NVR+ accurately renders geometry and texture; realistically synthesizes shadows, specular reflections, and highlights; supports editing of illumination, geometry, and appearance [S1].
*   **Limitations:** The base NVR model smooths fine texture details; low resolutions may degrade output quality [S1].
*   **When to use:** When realistic image synthesis from voxel data is required, especially with editing capabilities for lighting and appearance [S1].
*   **When not:** When fine texture preservation is critical without the re-rendering network, or when computational resources are insufficient for the convolutional and re-rendering stages [S1].

## Background
The Neural Voxel Renderer was introduced in the paper "Neural Voxel Renderer: Learning an Accurate and Controllable Rendering Tool" [S1]. It was trained on the ShapeNet chair category and tested on real-world objects from the Pix3D and Ikea datasets [S1]. The method addresses limitations of previous approaches like Image Translation (which produces GAN artifacts) and Deep Shading (which faces limitations with mesh representations) by combining voxel-based splatting with a neural re-rendering module [S1].

## Sources
[S1] Neural Voxel Renderer: Learning an Accurate and Controllable Rendering Tool, https://doi.org/10.1109/cvpr42600.2020.00546, fetched 2026-10-26
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
