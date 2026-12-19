# TripoSR Image Preprocessing
Also called: Sim2Real on Real Car Images Preprocessing

## Overview
This method prepares single-view images for the TripoSR model by isolating the foreground subject, normalizing its scale, and compositing it over a standardized 50% gray background [S2, unofficial]. It solves the problem of inconsistent object scales and distracting backgrounds in real-world imagery, which degrade 3D reconstruction accuracy [S1]. It differs from general wild-scene preprocessing by enforcing a strict object-centric canonical coordinate system with a specific gray background, rather than preserving scene context or using white backgrounds [S1][S2, unofficial].

## How it works
**Inputs:** Single RGB image (any resolution) [S1][S2, unofficial].
**Outputs:** Preprocessed 128×128 RGBA image (converted to uint8) with 50% gray background [S2, unofficial].

**Data Structures:**
- `Image`: Standard raster image object with width $W$, height $H$, and channels (RGB/RGBA).
- `Mask`: Binary or alpha channel mask of the foreground subject.
- `Bounding Box`: Defined by top-left $(x_{min}, y_{min})$ and bottom-right $(x_{max}, y_{max})$ coordinates.

**Parameters:**
- `target_size`: Fixed output resolution, 128 pixels [S1].
- `foreground_ratio`: Ratio applied to the foreground bounding box dimensions. Default 0.85 [S2, unofficial].
- `background_value`: 0.5 (50% gray) [S2, unofficial].

**Steps:**
1. **Foreground Segmentation:** Apply PointRend to the input image to generate a high-quality foreground mask and bounding box [S1]. Alternatively, use `rembg` to remove the background [S2, unofficial].
2. **Background Removal:** Create a mask where the subject is foreground (alpha > 0) and background is transparent/zero [S1][S2, unofficial].
3. **Resizing and Centering:** Translate and rescale the image so that the center of the bounding box is at the center of the image and the shorter side of the bounding box is 1/4 of the image side length (128) [S1]. Alternatively, resize the foreground to a target ratio using `resize_foreground` with a default `foreground_ratio` of 0.85 [S2, unofficial].
4. **Normalization:** Convert the RGBA image to float32 and normalize to $[0, 1]$ by dividing by 255.0 [S2, unofficial].
5. **Compositing:** Composite the RGB channels over the 50% gray background using the alpha channel $\alpha$:
   $$ I_{out} = I_{rgb} \cdot \alpha + (1 - \alpha) \cdot 0.5 $$
   Where $I_{rgb}$ is the RGB tensor and $\alpha$ is the alpha channel [S2, unofficial].
6. **Final Conversion:** Convert the result back to uint8 by multiplying by 255.0 and casting [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from PIL import Image

def preprocess_for_triposr(image: Image.Image, target_size: int = 128, foreground_ratio: float = 0.85) -> Image.Image:
    # 1. Remove background using rembg session [S2, unofficial]
    import rembg
    session = rembg.new_session()
    img_rgba = rembg.remove(image, session=session)

    # 2. Crop to foreground bounding box [S1]
    arr_rgba = np.array(img_rgba)
    mask = arr_rgba[:, :, 3] > 0
    if not np.any(mask):
        return Image.new('RGBA', (target_size, target_size), (128, 128, 128, 255))
    coords = np.argwhere(mask)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    fg_img = img_rgba.crop((x_min, y_min, x_max + 1, y_max + 1))

    # 3. Resize foreground to target ratio [S2, unofficial]
    fg_arr = np.array(fg_img)
    h, w = fg_arr.shape[:2]
    new_w, new_h = int(w * foreground_ratio), int(h * foreground_ratio)
    resized_fg = fg_img.resize((new_w, new_h), Image.LANCZOS)

    # 4. Center on canvas [S1]
    canvas = Image.new('RGBA', (target_size, target_size), (0, 0, 0, 0))
    offset_x = (target_size - new_w) // 2
    offset_y = (target_size - new_h) // 2
    canvas.paste(resized_fg, (offset_x, offset_y), resized_fg)

    # 5. Normalize to [0, 1] [S2, unofficial]
    arr_norm = np.array(canvas).astype(np.float32) / 255.0

    # 6. Composite over 50% gray background [S2, unofficial]
    rgb = arr_norm[:, :, :3]
    alpha = arr_norm[:, :, 3:4]
    composite = rgb * alpha + (1 - alpha) * 0.5

    # 7. Convert back to uint8 [S2, unofficial]
    result = (composite * 255.0).astype(np.uint8)
    return Image.fromarray(result, 'RGBA')
```

## Subtopics

### [HDR Image Preprocessing Pipeline](19206-hdr-image-preprocessing-pipeline.md)
Converts bracketed LDR exposures to normalized 32-bit HDR radiance images. Chosen when high dynamic range illumination data is available and linear radiance values are required for training NeRFs or diffusion models, unlike TripoSR's LDR gray-background approach.

## Operating characteristics
Time and memory complexity are not given in the sources [S2, unofficial]. Measured performance, scaling behavior, strengths, limitations, and usage conditions are not given in the sources [S2, unofficial].

## Background
The method originates from the TripoSR model's preprocessing pipeline for handling real-world images, specifically demonstrated on the Stanford Cars dataset [S1]. The implementation details, including the use of `rembg` and specific compositing logic, are documented in the `image-to-voxel` repository [S2, unofficial].

## Sources
[S1] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S2] mohamedmansour/image-to-voxel, https://github.com/mohamedmansour/image-to-voxel, fetched 2026-10-26 (unofficial)
