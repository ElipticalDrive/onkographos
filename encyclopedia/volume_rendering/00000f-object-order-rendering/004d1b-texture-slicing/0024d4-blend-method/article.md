# Blend Method

Also called: Compositing in the Frame Buffer

## Overview
The Blend Method is a texture-based volume rendering technique that offloads the compositing operation to graphics hardware by resampling volume slices parallel to the image plane into a frame buffer and using the hardware's blending unit (specifically the "over" operator) to composite them [S1]. It differs from the Planes method, which performs compositing in software on the CPU, by using hardware blending for the compositing step, making it faster for fully translucent volumes where rays never reach full opacity, though data transfer overhead can make it slower for opaque volumes [S1].

## How it works
The method processes the volume by slicing it into planes parallel to the final image plane [S1]. It utilizes two frame buffers: one for the slices of samples and another for the blending of shaded images [S1].

**Inputs and Outputs:**
*   **Input:** Volume data, transfer function (for opacity), reflectance map (for shading/color), camera parameters, and image resolution [S1].
*   **Output:** A 2D image in the frame buffer [S1].

**Data Structures:**
*   **Sample Buffer:** Stores the resampled slice data (color and opacity) before blending [S1].
*   **Composite Buffer:** Accumulates the final composited image [S1].
*   **Texture Rotation Matrix:** Used to map the volume data to the slice planes [S1].

**Algorithm Steps:**
The algorithm processes slices from back to front (furthest to nearest) [S1].

1.  **Initialization:** Load the texture rotation matrix [S1].
2.  **Furthest Slice:** Resample the furthest slice of the volume into the sample buffer [S1].
3.  **Readback:** Read the furthest slice from the sample buffer into main memory [S1].
4.  **Loop (Back-to-Front):** For each remaining slice between the furthest and the nearest:
    a.  Resample the next slice into the sample buffer [S1].
    b.  **Shading Loop:** Iterate over all samples in the previous slice:
        i.  If the sample's opacity is greater than a threshold (indicating it is not empty):
            *   Lookup the shade (color) in the reflectance map [S1].
            *   Write the shaded color back into the sample buffer at the corresponding position [S1].
        ii. Else (opacity is below threshold/empty):
            *   Write a clear value (transparent/black) back into the sample buffer [S1].
    c.  **Blend:** Blend the contents of the sample buffer into the composite buffer using the graphics hardware's "over" compositing operator [S1].
    d.  **Readback:** Read the next slice from the composite buffer into memory [S1].
5.  **Final Step:** Shade and blend the nearest slice using the same shading and blending steps [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def blend_method(volume, transfer_function, reflectance_map, threshold, image_width, image_height, num_slices):
    # Two frame buffers: one for slice samples, one for compositing [S1]
    sample_buffer = [[(0.0, 0.0, 0.0, 0.0)] * image_width for _ in range(image_height)]
    composite_buffer = [[(0.0, 0.0, 0.0, 0.0)] * image_width for _ in range(image_height)]

    # 1. Load texture rotation matrix [S1]
    rotation_matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] # [G]

    # 2. Resample furthest slice into sample buffer [S1]
    resample_slice(volume, rotation_matrix, image_width, image_height, num_slices - 1, sample_buffer)

    # 3. Read furthest slice from sample buffer into memory [S1]
    prev_slice = read_buffer_to_memory(sample_buffer)

    # 4. Loop over all remaining slices back-to-front [S1]
    for slice_idx in range(num_slices - 2, 0, -1):
        # a. Resample next slice into sample buffer [S1]
        resample_slice(volume, rotation_matrix, image_width, image_height, slice_idx, sample_buffer)

        # b. Loop over all samples in previous slice [S1]
        for y in range(image_height):
            for x in range(image_width):
                sample = prev_slice[y][x]
                if sample[3] > threshold:
                    # Lookup shade in reflectance map [S1]
                    shade = lookup_reflectance_map(sample[0:3], reflectance_map)
                    sample_buffer[y][x] = (shade[0], shade[1], shade[2], sample[3])
                else:
                    # Write clear back into buffer [S1]
                    sample_buffer[y][x] = (0.0, 0.0, 0.0, 0.0)

        # c. Blend sample buffer into composite buffer [S1]
        blend_over(sample_buffer, composite_buffer)

        # d. Read next slice from composite buffer into memory [S1]
        prev_slice = read_buffer_to_memory(composite_buffer)

    # 5. Shade and blend nearest slice as above [S1]
    resample_slice(volume, rotation_matrix, image_width, image_height, 0, sample_buffer)
    for y in range(image_height):
        for x in range(image_width):
            sample = prev_slice[y][x]
            if sample[3] > threshold:
                shade = lookup_reflectance_map(sample[0:3], reflectance_map)
                sample_buffer[y][x] = (shade[0], shade[1], shade[2], sample[3])
            else:
                sample_buffer[y][x] = (0.0, 0.0, 0.0, 0.0)
    blend_over(sample_buffer, composite_buffer)

    return composite_buffer

def resample_slice(volume, rotation_matrix, width, height, slice_idx, buffer):
    for y in range(height):
        for x in range(width):
            # Compute volume coordinates from screen coordinates and slice index [G]
            u, v = x / width, y / height
            z = slice_idx / num_slices
            pos = transform_screen_to_volume(u, v, z, rotation_matrix)
            buffer[y][x] = (volume.get_color(pos), volume.get_opacity(pos))

def transform_screen_to_volume(u, v, z, rotation_matrix):
    # Standard affine mapping from screen to volume space [G]
    return (u, v, z)

def read_buffer_to_memory(buffer):
    return [row[:] for row in buffer]

def lookup_reflectance_map(position, reflectance_map):
    return reflectance_map.get(position, (0.0, 0.0, 0.0))

def blend_over(source, destination):
    for y in range(len(source)):
        for x in range(len(source[0])):
            src = source[y][x]
            dst = destination[y][x]
            alpha_src = src[3]
            dst_color = (src[0] + dst[0] * (1.0 - alpha_src),
                         src[1] + dst[1] * (1.0 - alpha_src),
                         src[2] + dst[2] * (1.0 - alpha_src))
            dst_opacity = alpha_src + dst[3] * (1.0 - alpha_src)
            destination[y][x] = (dst_color[0], dst_color[1], dst_color[2], dst_opacity)
```

**Parameters:**
*   **Threshold:** A value to determine if a sample is "empty" or opaque enough to shade. Not given in the sources.
*   **Resolution:** Image resolution affects the number of samples per ray [S1].

**Edge Cases and Pitfalls:**
*   **Early Ray Termination:** Cannot be directly employed because transparency values reside in the frame buffer's channel, not in main memory. Checking opacity requires a read from the frame buffer, which is expensive [S1].
*   **Data Transfer Overhead:** The method involves reading and writing between frame buffers and main memory for shading, which can negate the speed benefits of hardware compositing for opaque volumes [S1].

## Operating characteristics
*   **Time Complexity:** Faster than software compositing (Planes method) for fully translucent volumes because hardware blending is quicker than software accumulation [S1]. Slower for opaque volumes due to the overhead of shading all voxels and data transfer, and the inability to use early ray termination [S1].
*   **Memory Complexity:** Requires two frame buffers [S1].
*   **Performance:** In benchmarks, the Blend method produced better rendering rates for fully translucent volumes (e.g., MRI Head, Lobster CT) compared to the Planes method [S1]. For opaque volumes (e.g., Solid Sphere), the Planes method was faster [S1].
*   **Strengths:** Efficient hardware compositing; good for translucent volumes [S1].
*   **Limitations:** No early ray termination; high memory bandwidth usage due to buffer swaps and readbacks; shading is performed for all voxels regardless of opacity (except for the threshold skip) [S1].

## Background
The Blend Method was proposed as an optimization to the Planes method for texture-based volume rendering [S1]. It was introduced in the context of high-quality volume rendering using texture mapping, aiming to utilize the blending hardware of graphics cards to accelerate the compositing step [S1].

## Sources
[S1] High-Quality Volume Rendering Using Texture Mapping ..., https://cfcs.pku.edu.cn/baoquan/docs/20180622110034067331.pdf, fetched 2026-10-27
