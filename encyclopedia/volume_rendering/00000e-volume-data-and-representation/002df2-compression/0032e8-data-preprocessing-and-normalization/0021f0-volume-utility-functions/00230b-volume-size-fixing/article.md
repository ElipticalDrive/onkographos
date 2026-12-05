# Volume Size Fixing

Also called: Correct Volume Z Dimension, Fix Frame Count

## Overview
Volume Size Fixing corrects the Z dimension (frame count) of a volume dataset when the stored metadata `image_size[2]` is inconsistent with the actual binary data length [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `data` (binary buffer containing volume data), `volumeSize` (array `[X, Y, Z]` from metadata) [S1, unofficial].
- Output: `volumeSizeFixed` (corrected array `[X, Y, Z']`) [S1, unofficial].

**Data Structures:**
- `volumeSize`: Array of 3 integers representing width, height, and frame count [S1, unofficial].
- `data`: Byte buffer where `data.byteLength` provides the total byte count [S1, unofficial].

**Steps:**
1. Calculate `realFrameCount` as `data.byteLength` divided by `volumeSize[0] * volumeSize[1]` [S1, unofficial].
2. If `realFrameCount` does not equal `volumeSize[2]`, log a warning and update `volumeSizeFixed[2]` to `realFrameCount` [S1, unofficial].
3. Return `volumeSizeFixed` [S1, unofficial].

**Formulas:**
$$ \text{realFrameCount} = \left\lfloor \frac{\text{data.byteLength}}{\text{volumeSize}[0] \times \text{volumeSize}[1]} \right\rfloor $$
where `data.byteLength` is the total size of the binary buffer in bytes, and `volumeSize[0]` and `volumeSize[1]` are the X and Y dimensions respectively [S1, unofficial].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
The original file's `image_size[2]` attribute may be wrong, requiring correction based on actual data size [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fix_volume_size(data, volume_size):
    """
    Corrects the Z dimension of a volume based on actual data length.
    
    Args:
        data: Buffer or array with byteLength property.
        volume_size: List or tuple [width, height, stored_z].
        
    Returns:
        List [width, height, corrected_z].
    """
    width = volume_size[0]
    height = volume_size[1]
    stored_z = volume_size[2]
    
    frame_area = width * height
    
    if frame_area == 0:
        raise ValueError("Volume width or height cannot be zero.")
        
    real_frame_count = data.byteLength // frame_area
    
    volume_size_fixed = list(volume_size)
    if real_frame_count != stored_z:
        print(f"Warning: Stored Z ({stored_z}) does not match calculated Z ({real_frame_count}).")
        volume_size_fixed[2] = real_frame_count
        
    return volume_size_fixed
```

## Subtopics

### [Power-of-2 Ceiling Padding](22070-power-of-2-ceiling-padding.md)
Expands a volume dataset's dimensions to the next power of two if they are not already powers of two, typically required for texture hardware constraints or specific rendering algorithms. It sets itself apart by enforcing spatial boundaries rather than correcting metadata consistency. Choose it when GPU hardware or rendering algorithms require power-of-two dimensions.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] JaneliaSciComp/web-vol-viewer, https://github.com/JaneliaSciComp/web-vol-viewer, fetched 2026-10-26 (unofficial)
