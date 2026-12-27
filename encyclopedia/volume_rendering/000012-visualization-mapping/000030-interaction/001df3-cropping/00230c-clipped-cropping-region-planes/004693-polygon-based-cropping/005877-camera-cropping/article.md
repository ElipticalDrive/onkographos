# Camera Cropping


## Overview
Camera cropping restricts the rendered output to a rectangular sub-region of the original image plane by adjusting the camera's intrinsic parameters, specifically the image resolution and principal point [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Original camera parameters (`image_size`, `principal_point`), and crop boundaries defined by pixel offsets from the top-left corner: `left`, `top`, `right`, `bottom` [S1, unofficial][S2, unofficial].
- **Outputs:** A new camera object with updated `image_size` and `principal_point` [S1, unofficial][S2, unofficial].

**Data Structures:**
- `image_size`: A 2D vector `[width, height]` representing the original image dimensions in pixels [S1, unofficial][S2, unofficial].
- `principal_point`: A 2D vector `[cx, cy]` representing the optical center in the original image coordinates [S1, unofficial][S2, unofficial].
- `crop_left_top`: A 2D vector `[left, top]` representing the pixel offset of the crop box's top-left corner relative to the original image [S1, unofficial][S2, unofficial].
- `crop_right_bottom`: A 2D vector `[right, bottom]` representing the pixel offset of the crop box's bottom-right corner relative to the original image [S1, unofficial][S2, unofficial].

**Steps:**
1. **Calculate Crop Offsets:** Define the top-left and bottom-right crop boundaries as vectors: `crop_left_top = [left, top]` and `crop_right_bottom = [right, bottom]` [S1, unofficial][S2, unofficial].
2. **Compute New Resolution:** Calculate the dimensions of the cropped image by subtracting the crop offsets from the original image size: `new_resolution = image_size - crop_left_top - crop_right_bottom` [S1, unofficial][S2, unofficial].
3. **Validate Dimensions:** Check if the resulting resolution is valid. If any dimension is non-positive, the crop is invalid: `if np.any(new_resolution <= 0): raise ValueError('Crop would result in non-positive image dimensions.')` [S1, unofficial][S2, unofficial].
4. **Update Principal Point:** Adjust the principal point to preserve the original optical axis relative to the new image frame: `new_principal_point = principal_point - crop_left_top` [S1, unofficial][S2, unofficial].
5. **Create New Camera:** Instantiate a copy of the original camera. Update its `image_size` to the integer values of `new_resolution` and its `principal_point` to `new_principal_point` [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Camera:
    def __init__(self, image_size, principal_point):
        self.image_size = image_size
        self.principal_point = principal_point

def camera_crop(camera, left, top, right, bottom):
    crop_left_top = np.array([left, top])
    crop_right_bottom = np.array([right, bottom])
    new_resolution = camera.image_size - crop_left_top - crop_right_bottom
    if np.any(new_resolution <= 0):
        raise ValueError('Crop would result in non-positive image dimensions.')
    new_principal_point = camera.principal_point - crop_left_top
    new_camera = Camera(
        image_size=np.array([int(new_resolution[0]), int(new_resolution[1])]),
        principal_point=new_principal_point
    )
    # Copy other necessary camera properties (e.g., extrinsics) from the original camera. This is implementation-specific [G].
    return new_camera
```

**Parameters:**
- `left`, `top`, `right`, `bottom`: Pixel offsets [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Non-positive dimensions:** If the sum of crop offsets exceeds the original image dimensions in either axis, `new_resolution` becomes $\le 0$. This must be caught and raised as an error [S1, unofficial][S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in the referenced repositories [S1, unofficial][S2, unofficial].

## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] 1lmao/4DGaussians, https://github.com/1lmao/4DGaussians, fetched 2026-11-16 (unofficial)
