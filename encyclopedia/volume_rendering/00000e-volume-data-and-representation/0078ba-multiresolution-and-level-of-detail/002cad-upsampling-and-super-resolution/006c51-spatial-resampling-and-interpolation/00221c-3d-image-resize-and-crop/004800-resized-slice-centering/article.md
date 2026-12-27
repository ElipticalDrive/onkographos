# Resized Slice Centering
Also called: Centered Resizing with Air Padding

## Overview
Resized Slice Centering places a resized 2D content matrix into the center of a larger container matrix, padding unused regions with the Hounsfield unit value for air (-1024) [S1, unofficial].

## How it works
**Inputs:**
- `content`: A 2D matrix [S1, unofficial].
- `containerWidth`: The target width of the output matrix, referred to as `CT_x_axis` in the source [S1, unofficial].
- `containerHeight`: The target height of the output matrix [S1, unofficial].
- `airValue`: The padding value, defaulting to -1024 [S1, unofficial].

**Outputs:**
- `output`: A 2D matrix of size `containerWidth x containerHeight` [S1, unofficial].

**Data Structures:**
- The `output` matrix is initialized entirely to `airValue` [S1, unofficial].
- `xCentre` and `yCentre` track the current position within the `content` matrix [S1, unofficial].

**Steps:**
1. Create `output` of size `containerWidth x containerHeight`, initialized to -1024 [S1, unofficial].
2. Calculate `centreBegins = (CT_x_axis - content.length) / 2` [S1, unofficial].
3. Initialize `xCentre = 0` and `yCentre = 0` [S1, unofficial].
4. Iterate `x` from 0 to `containerWidth - 1` and `y` from 0 to `containerHeight - 1` [S1, unofficial].
5. If `y > centreBegins` and `y < centreBegins + content.length`, copy `content[xCentre][yCentre]` to `output[x][y]` and increment `yCentre` [S1, unofficial].
6. If `x > centreBegins` and `x < centreBegins + content.length`, increment `xCentre` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def resized_slice_centering(content, container_width, container_height, air_value=-1024):
    content_len = len(content)
    # 1. Create output matrix initialized to air value
    output = [[air_value] * container_width for _ in range(container_height)]
    
    # 2. Calculate center begins (integer division for array indices)
    centre_begins = (container_width - content_len) // 2
    
    # 3. Initialize content indices
    x_centre = 0
    y_centre = 0
    
    # 4-6. Iterate through output matrix and map content
    # Note: The source increments x_centre and y_centre independently, which causes misalignment.
    # The corrected logic nests the x-check inside the y-check to correctly map 2D coordinates.
    for y in range(container_height):
        for x in range(container_width):
            if centre_begins <= y < centre_begins + content_len:
                if centre_begins <= x < centre_begins + content_len:
                    output[y][x] = content[y_centre][x_centre]
                    x_centre += 1
                y_centre += 1
                    
    return output
```

**Parameters:**
- `airValue`: Default is -1024, representing the Hounsfield unit of air [S1, unofficial].

**Edge Cases and Pitfalls:**
- The centering logic assumes `content.length` is less than `containerWidth` [S1, unofficial].
- If `content.length` is greater than `containerWidth`, `centreBegins` becomes negative [S1, unofficial].
- Negative or out-of-bounds `centreBegins` values cause invalid indices, and the source code does not explicitly clamp indices [S1, unofficial].

## Subtopics

### Sinogram Padding for Inscribed Circle Geometry
Pads the sinogram to a square shape to accommodate inscribed circle geometry, ensuring the detector width matches the image diagonal [S2, unofficial]. It calculates the diagonal size as `diagonal = ceil(sqrt(2) * sinogram.shape[2])`, determines the padding amount `pad = diagonal - sinogram.shape[2]`, and calculates center offsets `old_center = sinogram.shape[2] // 2`, `new_center = diagonal // 2`, `pad_before = new_center - old_center` [S2, unofficial]. The sinogram is then padded along the width dimension with zeros using `torch.nn.functional.pad` [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method originates from practical implementations in volume rendering pipelines, specifically noted in the `joshcodd/volume-rendering` repository [S1, unofficial]. The use of -1024 (air HU) is specific to Computed Tomography (CT) data, distinguishing it from generic image padding [S1, unofficial].

## Sources
[S1] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
