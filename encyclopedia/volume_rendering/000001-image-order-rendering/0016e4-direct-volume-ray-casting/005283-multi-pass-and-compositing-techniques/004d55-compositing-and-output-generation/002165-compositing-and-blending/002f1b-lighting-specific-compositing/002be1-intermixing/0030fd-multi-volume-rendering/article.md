# Multi-volume rendering

Also called: MultiVolumeVisual, Multiple Volume Display, Shaded Multi-Volume Rendering

## Overview
Multi-volume rendering is a technique for visualizing multiple co-registered volumetric datasets simultaneously by evaluating samples along a viewing ray for all visible channels [S1, unofficial]. It solves the problem of mental fusion and independent classification, allowing users to interactively adjust shading, clipping, and transfer functions for each dataset without pre-segmentation [S3]. It is distinguished from its siblings by the specific point in the rendering pipeline where data from different volumes is combined: either by mixing raw values (classification-level), mixing pre-shaded results (accumulation-level), or mixing final images (image-level) [S1, unofficial][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ co-registered volume textures $V_1, \dots, V_N$, each with associated transfer functions $T_i$, shading parameters $P_i$, and spatial transformation matrices $M_i$.
*   **Outputs:** A single composite color image $C_{final}$.

**Data Structures:**
*   **Volume Texture:** 3D texture array or separate 3D textures for each dataset.
*   **Scene Graph:** A data structure holding nodes for each volume, storing $T_i$, $P_i$, $M_i$, and clip planes [S3].
*   **Gradient Texture:** An additional texture storing pre-computed gradients $\nabla V_i$ for each dataset to enable Phong shading [S3].

**Method:**
The core mechanism depends on the chosen intermixing level. All methods require ray casting through the combined volume space.

1.  **Initialization:** Load all volume datasets and their transformation matrices $M_i$ into the renderer [S3]. If using GPU-based shading, compile a shader program that accepts multiple volume textures and gradient textures [S3].
2.  **Ray Casting:** For each pixel, cast a ray $R$ through the scene.
3.  **Sampling:** At each step $s$ along the ray, sample the value $v_i$ from each volume $V_i$ using trilinear interpolation. If a volume is transformed, apply $M_i$ to the ray origin or sample coordinates [S3].
4.  **Intermixing:** Combine the samples based on the selected strategy (see Subtopics).
5.  **Compositing:** Accumulate the combined color and opacity along the ray to produce the final pixel color.

**Formulas:**

*Classification-level intermixing:*
The sampled values are mixed before shading. Let $\omega$ be a weighting factor (e.g., $\omega = 0.5$) [S1, unofficial].
$$ v_{mixed} = \omega \cdot v_1 + (1 - \omega) \cdot v_2 $$
The illumination model $I(v_{mixed})$ is then evaluated [S1, unofficial].

*Accumulation-level intermixing:*
The illumination model is evaluated separately for each channel, then results are combined.
$$ C_i = I_i(v_i) $$
$$ C_{final} = \sum_{i=1}^{N} w_i \cdot C_i $$
where $w_i$ is a combination weight or strategy (sum, difference, emitted color mixing) [S2].

*Image-level intermixing:*
Each volume is rendered to a separate image $I_i$, then blended.
$$ I_{final} = \alpha_1 \cdot I_1 + \alpha_2 \cdot I_2 $$
where $\alpha$ may include z-buffer or opacity information [S4, unofficial].

**Parameters:**
*   **Weighting Factor $\omega$:** Typically $0.5$ for equal contribution [S1, unofficial].
*   **Slab Thickness:** Trade-off between quality (thin slabs) and speed (thick slabs) [S5, unofficial].
*   **Anchor Volume:** One volume is selected as the anchor for alignment in overlapping rendering modes [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Occlusion:** Image-level intermixing fails to handle occlusions correctly because depth information is lost when blending final images [S1, unofficial][S4, unofficial].
*   **Tessellation:** In proxy geometry methods, adaptive tessellation must satisfy the deformation of all volumes simultaneously to prevent sampling overlap [S2].
*   **Hardware Limits:** Hardware like Cube-4/VolumePro requires cuboid subvolumes with borders as multiples of 32 voxels; slab thicknesses below this limit increase processing time linearly [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multi_volume(volumes, scene_graph, ray, image_plane):
    """
    Renders multiple co-registered volumes.
    volumes: List of Volume objects, each containing texture, transfer_func, shading_params, transform_matrix.
    scene_graph: Contains global settings and intermixing strategy.
    ray: Ray origin and direction.
    image_plane: Target image buffer.
    """
    # Initialize accumulation buffers
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    
    # Traverse ray through the combined bounding box
    for sample_point in ray.cast_through_bbox():
        # Apply transformations if necessary (GPU handles this per fragment usually)
        # For CPU simulation, transform sample_point for each volume
        combined_value = None
        individual_shaded_colors = []
        
        for vol in volumes:
            # Sample value from volume texture
            # If vol has a transform matrix M, transform sample_point
            local_point = apply_transform(sample_point, vol.transform_matrix)
            v = vol.texture.sample_trilinear(local_point)
            
            # Calculate gradient for shading if enabled
            grad = vol.gradient_texture.sample_trilinear(local_point)
            
            if scene_graph.intermixing_strategy == "CLASSIFICATION_LEVEL":
                # Mix raw values before shading
                if combined_value is None:
                    combined_value = v
                else:
                    # Simple linear interpolation with weight 0.5 as per [S1, unofficial]
                    combined_value = 0.5 * combined_value + 0.5 * v
                    
            elif scene_graph.intermixing_strategy == "ACCUMULATION_LEVEL":
                # Shade individually
                color = vol.transfer_func(v)
                opacity = vol.transfer_func_opacity(v)
                # Apply Phong shading using gradient
                shaded_color = apply_phong_shading(color, opacity, grad, vol.shading_params)
                individual_shaded_colors.append((shaded_color, opacity))
                
            elif scene_graph.intermixing_strategy == "IMAGE_LEVEL":
                # This strategy is handled by rendering separate buffers first.
                # This branch is skipped in a single-pass ray caster.
                pass
        
        if scene_graph.intermixing_strategy == "CLASSIFICATION_LEVEL":
            # Evaluate illumination on the mixed value
            color = combined_value.transfer_func(combined_value) # Simplified
            opacity = combined_value.transfer_func_opacity(combined_value)
            individual_shaded_colors.append((color, opacity))
            
        # Composite results for this step
        if scene_graph.intermixing_strategy == "IMAGE_LEVEL":
            # Not applicable here; handled externally
            continue
            
        # Accumulate
        for (c, o) in individual_shaded_colors:
            # Standard volume compositing equation
            # C_out = C_in + (1 - A_in) * A_sample * C_sample
            # A_out = A_in + (1 - A_in) * A_sample
            # Note: Simplified accumulation for demonstration
            accumulated_color = accumulated_color + (1 - accumulated_opacity) * o * c
            accumulated_opacity = accumulated_opacity + (1 - accumulated_opacity) * o
            
        if accumulated_opacity >= 1.0:
            break
            
    image_plane.write_pixel(accumulated_color)
```

## Subtopics

### Classification-level intermixing
Mixes raw sampled values from multiple volumes using a weighting factor (e.g., $\omega=0.5$) before evaluating the illumination model [S1, unofficial]. It is computationally efficient but offers limited flexibility in how different physical properties interact visually [S1, unofficial].

### [Accumulation-level intermixing](13575-accumulation-level-intermixing.md)
Evaluates the illumination model separately for each channel at each ray sample and then combines the results (e.g., sum, difference, emitted color mixing). It is more flexible than classification-level intermixing and correctly handles occlusion between datasets, but is computationally more expensive.

### Image-level intermixing
Renders each volume as a separate scalar dataset and blends the final images using alpha blending, potentially using z-buffer or opacity channels [S4, unofficial]. It requires no modification to the volume renderer core but fails to preserve depth ordering and occlusion relationships between volumes, resulting in limited practical value for complex interactions [S1, unofficial][S4, unofficial].

### Overlapping Volume Rendering via Slab Interlacing
A method to render multiple overlapping volumes correctly by interlacing and blending their slab images, solving hardware limitations (e.g., Cube-4/VolumePro) that cannot handle separate volume compositing directly [S5, unofficial]. It involves cutting volumes into slabs, interlacing them, and blending. One volume is designated as the "anchor" for alignment, while others use cut planes [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the intermixing level. Classification-level is $O(N \cdot S)$ where $N$ is volumes and $S$ is samples, but with lower constant factors due to single shading evaluation. Accumulation-level is $O(N \cdot S)$ with higher constant factors due to $N$ shading evaluations per sample. Image-level is $O(N \cdot S)$ but requires $N$ full passes or separate buffer writes.
*   **Memory Complexity:** $O(N \cdot V)$ where $V$ is the volume size, as all volume textures and gradient textures must be resident in memory (or VRAM) [S3].
*   **Performance:** Accumulation-level is significantly more expensive than classification-level [S1, unofficial]. Slab interlacing performance degrades linearly with the number of slabs if slab thickness drops below hardware limits (e.g., 32 voxels) [S5, unofficial].
*   **Strengths:** Allows independent classification and shading per dataset; supports dynamic scene graphs [S3]. Correctly handles occlusion in accumulation-level [S1, unofficial].
*   **Limitations:** Image-level fails at occlusion [S4, unofficial]. Proxy geometry methods require complex adaptive tessellation [S2]. Hardware-specific constraints exist for certain volume rendering cards [S5, unofficial].

## Background
Multi-volume rendering has been developed to support medical visualization, particularly in neurosurgery planning for cerebral AVMs, where multiple datasets (T1-weighted, angiography, time-of-flight) must be visualized simultaneously [S3]. The concept of intermixing levels (classification, accumulation, image) was outlined by Schubert and Scholl [S1, unofficial]. Techniques for overlapping volumes using slab interlacing were developed to support hardware like the Cube-4/VolumePro [S5, unofficial]. Dynamic deformation support allows rendering multiple deformed volumes using standard proxy geometries [S2].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Integrating Dynamic Deformations into Interactive Volume Visualization, https://doi.org/10.2312/vissym.eurovis06.219-226, fetched 2026-10-31
[S3] On the Value of Multi-Volume Visualization for Preoperative Planning of Cerebral AVM Surgery, https://doi.org/10.2312/VCBM/VCBM12/049-056, fetched 2026-11-05
[S4] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S5] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
