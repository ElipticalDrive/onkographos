# Label Map Masking for Volume Rendering

Also called: BinaryMaskType, LabelMapMaskType, MaskInput

## Overview
Label Map Masking is a technique that confines volume rendering to specific regions using either a binary mask or a label map [S1, unofficial]. It supports blending between standard and mask-specific color transfer functions [S1, unofficial]. The method explicitly maps label values to distinct color transfer function components and blending weights within the GPU Multi-Volume Ray Casting pipeline [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A primary volume dataset and a mask dataset (`MaskInput`) [S1, unofficial].
- **Output:** A rendered image where voxel visibility and color are determined by the mask values [S1, unofficial].

**Data Structures:**
- **Mask Input (`MaskInput`):** A `vtkImageData*` pointer [S1, unofficial].
  - **Binary Mode:** Values are strictly `0` (outside) or `255` (inside) [S1, unofficial].
  - **Label Map Mode:** Values are restricted to exactly three labels: `0`, `1`, and `2` [S1, unofficial].

**Numbered Steps:**
1. **Binary mask processing:** Assumes `UCHAR` datatype with values `255` (inside) and `0` (outside) [S1, unofficial]. Rendering is confined strictly to regions where mask value is `255` [S1, unofficial].
2. **Label map processing:** Assumes `UCHAR` datatype with exactly 3 labels (`0`, `1`, `2`) [S1, unofficial]. Label `0` uses component 0's CT [S1, unofficial]. Label `1` uses component 1's CT blended with component 0's CT using `MaskBlendFactor` [S1, unofficial]. Label `2` uses component 2's CT blended with component 0's CT using `MaskBlendFactor` [S1, unofficial].

**Formulas:**
For label maps, the final color $C_{final}$ is computed as:
$$C_{final} = C_0 + \alpha \cdot (C_k - C_0)$$
where $C_0$ is the standard color transfer function (component 0), $C_k$ is the mask-specific color transfer function (component 1 or 2), and $\alpha$ is the `MaskBlendFactor` [S1, unofficial].

**Parameters:**
- **MaskInput:** The source of the mask data [S1, unofficial].
- **MaskBlendFactor:** A float clamped to $[0.0, 1.0]$ with a default of $1.0$ [S1, unofficial]. A value of $0.0$ uses only the standard CT, while $1.0$ uses only the mask-specific CT [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Data Type:** The mask must be `UCHAR` [S1, unofficial]. Using other types may lead to undefined behavior [S1, unofficial].
- **Label Count:** Label map processing assumes exactly 3 labels (`0`, `1`, `2`) [S1, unofficial]. Values outside this range are not specified [S1, unofficial].
- **Blend Factor:** Must be clamped to $[0.0, 1.0]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_label_map_mask(volume_data, mask_data, mask_blend_factor, ct_components):
    """
    volume_data: 3D numpy array of voxel intensities
    mask_data: 3D numpy array of UCHAR values (0, 1, 2, or 255)
    mask_blend_factor: float in [0.0, 1.0]
    ct_components: list of 3 callable color transfer functions [ct0, ct1, ct2]
    Returns: 3D array of RGBA colors
    """
    alpha = max(0.0, min(1.0, mask_blend_factor))
    output = []
    for x in range(volume_data.shape[0]):
        row = []
        for y in range(volume_data.shape[1]):
            col = []
            for z in range(volume_data.shape[2]):
                mask_val = mask_data[x, y, z]
                if mask_val == 255:
                    color = ct_components[0](volume_data[x, y, z])
                elif mask_val == 0:
                    color = ct_components[0](volume_data[x, y, z])
                elif mask_val == 1:
                    c1 = ct_components[1](volume_data[x, y, z])
                    c0 = ct_components[0](volume_data[x, y, z])
                    color = tuple(c0[i] + alpha * (c1[i] - c0[i]) for i in range(4))
                elif mask_val == 2:
                    c2 = ct_components[2](volume_data[x, y, z])
                    c0 = ct_components[0](volume_data[x, y, z])
                    color = tuple(c0[i] + alpha * (c2[i] - c0[i]) for i in range(4))
                else:
                    color = (0, 0, 0, 0)
                col.append(color)
            row.append(col)
        output.append(row)
    return output
```

## Subtopics

### Mask Volume Brushing
A technique using a 3D binary data structure (mask volume) linked between attribute space views and object space rendering to select and highlight features [S2, book]. It involves creating or modifying the mask by brushing tensor properties in attribute space, evaluating it for rendering in the spatial domain, and refining selections iteratively if the final image lacks features [S2, book]. Mask values are binary (`0` or `1`) and stored in a 3D structure of the same size as the input data [S2, book].

### Mask-Guided Ray Casting
A ray casting technique used to handle tool occlusion by utilizing tool masks, allowing the recovery of hidden tissues [S3]. Tool masks are obtained by manual labeling [S3].

### Intensity-Based Blending for Contrast-Enhanced Vessels
A blending technique for contrast-enhanced T1 (T1 ce) data sets to visualize vessels and high activation areas of tumors by comparing voxel intensities between a vessel mask and the T1 volume [S4]. For each voxel, the intensity value of the vessel mask is compared with the corresponding voxel in the T1-weighted volume, and the voxel with the higher intensity value is rendered to ensure structures supplied with blood are visible [S4].

## Operating characteristics
Not given in the sources.

## Background
The method is integrated into the GPU Multi-Volume Ray Casting Mapper pipeline [S1, unofficial]. It is applied in medical visualization to isolate specific anatomical regions, handle surgical tool occlusion, and blend contrast-enhanced vessel data [S1, unofficial][S3][S4].

## Sources
[S1] VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S2] A Visual Approach to Analysis of Stress Tensor Fields, https://doi.org/10.4230/dfu.vol2.sciviz.2011.188, fetched 2026-10-26 (book)
[S3] Neural Rendering for Stereo 3D Reconstruction of Deformable Tissues in Robotic Surgery, https://doi.org/10.1007/978-3-031-16449-1_41, fetched 2026-10-26
[S4] High-Quality Multimodal Volume Visualization of Intracerebral Pathological Tissue, https://doi.org/10.2312/vcbm/vcbm08/167-176, fetched 2026-10-26
