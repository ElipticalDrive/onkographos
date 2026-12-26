# Image-based Voxelization

Also called: Custom Maps Generation, Multiple Image to Schematic Conversion, Picture-to-Voxel Forge

## Overview
Image-based Voxelization converts a sequence of flat 2D images (PNG, JPG, JPEG) into a 3D voxel geometry, where the image index defines the depth axis and pixel coordinates define the lateral axes [S1, S2, unofficial]. It differs from [Voxel Carving](1213-voxel-carving.md) by directly mapping pixel presence to voxel existence without requiring a pre-existing 3D mesh or camera projection, and from [Image-to-Voxel Heightmap Generation](12828-image-to-voxel-heightmap-generation.md) by treating the image stack as a volumetric block rather than a surface heightfield [S1, unofficial].

## How it works
**Inputs:**
- A directory of 2D images (PNG/JPG/JPEG) [S1, unofficial].
- Optional color gradient file (width $\le 256$, height $= 1$) for distance-based color mapping from the image center [S2, unofficial].
- Configuration parameters: `mExcavate` (boolean), `mColorLimit` (integer), `mInputColorFile` (path) [S2, unofficial].

**Outputs:**
- A compiled voxel volume stored in `.npz` format [S1, unofficial].
- A `Schematic` data structure containing a list of voxels with position and color [S2, unofficial].

**Data Structures:**
- **Voxel:** Defined by integer coordinates $(x, y, z)$ and a `Color` object [S2, unofficial].
  - $x$: Image pixel column index.
  - $y$: Image index in the input sequence (depth).
  - $z$: Image pixel row index [S2, unofficial].
- **Schematic:** Contains a list of voxel objects. Each voxel has `X`, `Y`, `Z` coordinates and a `Color` [S2, unofficial].
- **Color Gradient:** A narrow image used to sample colors based on distance from the image center [S2, unofficial].

**Steps:**
1. **Load Images:** Iterate through each image in the input directory. Let $i$ be the sequential index of the image, mapping to the Y-axis (depth) [S1, S2, unofficial].
2. **Initialize Schematic:** Create an empty `Schematic` object [S2, unofficial].
3. **Process Each Image:**
   a. Load the image as a bitmap. Verify dimensions match the color map if provided, or standard dimensions otherwise [S2, unofficial].
   b. Iterate through each pixel $(x, y)$ in the image, where $0 \le x < \text{width}$ and $0 \le y < \text{height}$ [S2, unofficial].
   c. **Pixel Evaluation:**
      - Get the pixel's RGB and Alpha channels [S2, unofficial].
      - If the pixel is Empty, Transparent, Black, or has all RGB channels equal to zero, skip it [S2, unofficial].
   d. **Color Assignment:**
      - If `mInputColorFile` is provided:
        - Calculate distance $d$ from the center $(\text{width}/2, \text{height}/2)$ to $(x, y)$ [S2, unofficial].
        - Normalize $d$ to range $[0, 1]$ by dividing by the maximum possible distance from center to corner [S2, unofficial].
        - Sample color from `mInputColorFile` at index $\lfloor d \times (\text{colorWidth} - 1) \rfloor$ [S2, unofficial].
      - Else if `mColorLimit` is set, quantize the original pixel color to `mColorLimit` colors [S2, unofficial].
      - Else, use the original pixel color [S2, unofficial].
   e. **Voxel Generation:**
      - If `mExcavate` is true:
        - Check the four 4-connected neighbors (left, top, right, bottom) in the current image plane [S2, unofficial].
        - If any neighbor is empty/transparent/black or has zero RGB, the voxel is on the surface [S2, unofficial]. Add a voxel at coordinates $(x, i, y)$ corresponding to $(X, Y, Z)$ with the assigned color [S2, unofficial].
      - If `mExcavate` is false:
        - Add a voxel at coordinates $(x, i, y)$ corresponding to $(X, Y, Z)$ with the assigned color for every non-skipped pixel [S2, unofficial].
4. **Quantization:** Apply final color quantization to the voxel list using `mColorLimit` if specified [S2, unofficial].
5. **Save:** Export the `Schematic` to a `.npz` file in the output directory (e.g., `map/maps/`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def image_based_voxelization(image_dir, output_path, excavate=False, color_limit=None, color_map_path=None):
    """
    Converts a sequence of 2D images into a 3D voxel volume.
    """
    voxels = []
    import os
    import math
    images = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    color_map = None
    if color_map_path:
        color_map = read_image_to_array(color_map_path)
        if len(color_map) != 1 or len(color_map[0]) > 256:
            raise ValueError("Color map dimensions must be width <= 256 and height = 1")

    for i, img_name in enumerate(images):
        img_path = os.path.join(image_dir, img_name)
        img = read_image_to_array(img_path)
        height = len(img)
        width = len(img[0]) if height > 0 else 0
        
        center_x = width / 2.0
        center_y = height / 2.0
        max_dist = math.sqrt(center_x**2 + center_y**2)
        
        for y in range(height):
            for x in range(width):
                pixel = img[y][x]
                r, g, b, a = pixel[0], pixel[1], pixel[2], pixel[3] if len(pixel) > 3 else 255
                
                if a == 0 or (r == 0 and g == 0 and b == 0):
                    continue
                
                final_color = None
                if color_map is not None:
                    dist = math.sqrt((x - center_x)**2 + (y - center_y)**2)
                    norm_dist = dist / max_dist if max_dist > 0 else 0.0
                    norm_dist = max(0.0, min(1.0, norm_dist))
                    color_idx = int(norm_dist * (len(color_map[0]) - 1))
                    final_color = color_map[0][color_idx]
                elif color_limit is not None:
                    final_color = reduce_color_channels(pixel, color_limit)
                else:
                    final_color = (r, g, b)
                
                add_voxel = False
                if not excavate:
                    add_voxel = True
                else:
                    neighbors = [(x-1, y), (x+1, y), (x, y-1), (x, y+1)]
                    is_surface = False
                    for nx, ny in neighbors:
                        if 0 <= nx < width and 0 <= ny < height:
                            n_pixel = img[ny][nx]
                            nr, ng, nb, na = n_pixel[0], n_pixel[1], n_pixel[2], n_pixel[3] if len(n_pixel) > 3 else 255
                            if na == 0 or (nr == 0 and ng == 0 and nb == 0):
                                is_surface = True
                                break
                        else:
                            is_surface = True
                            break
                    if is_surface:
                        add_voxel = True
                
                if add_voxel:
                    voxels.append({'x': x, 'y': i, 'z': y, 'color': final_color})
    
    save_npz_archive(output_path, voxels)

def read_image_to_array(path):
    # Standard operation: reads an image file into a 2D list of RGBA tuples
    pass

def save_npz_archive(path, data):
    # Standard operation: serializes a list of dictionaries to a NumPy compressed archive
    pass

def reduce_color_channels(pixel, limit):
    # Standard operation: reduces color channels to `limit` discrete bins
    return pixel
```

**Parameters:**
- `mExcavate`: Boolean. If `true`, only adds voxels at surface boundaries (where at least one 4-connected neighbor is empty/transparent/black) [S2, unofficial]. If `false`, adds all non-transparent/non-black pixels [S2, unofficial].
- `mInputColorFile`: Optional string path to a color gradient file (width $\le 256$, height $= 1$). If present, overrides pixel colors based on distance from the image center [S2, unofficial].
- `mColorLimit`: Integer limit for color quantization applied to the final voxel list [S2, unofficial].

**Edge Cases and Pitfalls:**
- The input color file must have width $\le 256$ and height $= 1$; otherwise, an `ArgumentException` is thrown [S2, unofficial].
- Image dimensions must not exceed `Schematic.MAX_WORLD_WIDTH` and `Schematic.MAX_WORLD_LENGTH` [S2, unofficial].
- Pixels with all RGB channels zero are treated as empty, even if Alpha is non-zero [S2, unofficial].

## Subtopics

### [Image-to-Voxel Heightmap Generation](12828-image-to-voxel-heightmap-generation.md)
Converts a 2D image into a 3D voxel structure where pixel intensity determines voxel height along the Y-axis. It differs from standard rasterization by treating the image as a heightfield rather than a surface mesh, supporting both simple vertical extrusion and an 'excavate' mode that clips voxel columns to the minimum height of their 4-connected neighbors to prevent overhangs. It builds on [Image-based Voxelization](12822-image-based-voxelization.md) by mapping image pixels to X and Z axes while using intensity for Y.

### [Image-based Volume Reconstruction](21797-image-based-volume-reconstruction.md)
Image-based Volume Reconstruction assembles registered 2D images into a 3D volume by assigning a voxel value to each point in 3D space. It solves the problem of converting sparse or discrete 2D slice data into a dense, continuous 3D representation suitable for rendering or analysis. It differs from its parent [Image-based Voxelization](12822-image-based-voxelization.md) by focusing on value assignment and interpolation to fill the 3D space, rather than merely mapping image indices to axes. It is distinct from [Image-to-Voxel Heightmap Generation](12828-image-to-voxel-heightmap-generation.md) which typically generates surface heightmaps rather than full volumetric data.

### Launchpad UX Design
A specific chunk layout for the Picture-to-Voxel feature where Chunk row 0 contains a solid 16x16 launchpad runway at Z=0, Chunk row 1 is empty air, and Chunk row 2 contains the forged picture starting at Z=0 [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \cdot W \cdot H)$, where $N$ is the number of images, and $W, H$ are the image width and height. Each pixel is processed once, with neighbor checks for excavation mode [S2, unofficial].
- **Memory Complexity:** $O(V)$, where $V$ is the number of voxels generated. The output is stored in `.npz` format, which is efficient for sparse data [S1, unofficial].
- **Strengths:** Simple pipeline, no need for 3D modeling software, direct mapping from 2D art to 3D [S1, unofficial].
- **Limitations:** Limited to blocky, voxel-based aesthetics; no smooth surfaces; resolution limited by image dimensions [S2, unofficial].
- **When to use:** Creating custom maps for voxel-based games or simulations from 2D artwork [S1, unofficial].
- **When not to use:** When high-fidelity, smooth surfaces are required [S2, unofficial].

## Background
Originating from the "Picture-to-Voxel Forge" feature in the `pyvorengi-sdk-demo` repository and the FileToVox tool, this method was developed to allow users to easily convert 2D images into 3D voxel geometry for use in space flight simulators and voxel-based games [S1, S2, unofficial]. It is used in the context of "Custom Maps Generation" for the Porter Pipeline & Space Flight Game [S1, unofficial].

## Sources
[S1] herbal1st/pyvorengi-sdk-demo, https://github.com/herbal1st/pyvorengi-sdk-demo, fetched 2026-10-27 (unofficial)
[S2] FileToVox, https://github.com/Zarbuz/FileToVox, fetched 2026-10-29 (unofficial)
