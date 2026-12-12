# Pre-Integrated Volume Rendering with Pixel-Frustum Sampling

Also called: Three-Buffer Sampling Scheme, pixel frustum technique

## Overview
Pre-integrated volume rendering with pixel-frustum sampling is a buffering scheme that computes opacity and color for a pixel frustum by accessing all eight samples of the volume data, enabling accurate rendering of two-dimensional transfer functions and effective anti-aliasing [S1]. It sets itself apart from standard single-sample rendering and simpler pre-integration methods by accessing all eight samples of a pixel frustum to compute opacity and color, thereby reducing aliasing artifacts and achieving closed isolines that standard methods miss [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset (potentially compressed, requiring decoding), a set of volume slices to be rendered, and a two-dimensional transfer function [G].
*   **Output:** A final accumulated image with pre-integrated opacity and color values for each pixel [G].

**Data Structures:**
The method utilizes three render targets (buffers) [S1]:
1.  **Slice Buffer A:** Stores decoded volume samples from rasterized slices [S1].
2.  **Slice Buffer B:** Stores decoded volume samples from rasterized slices, used alternately with Slice Buffer A [S1].
3.  **Accumulation Buffer:** Stores the final accumulated result of the volume rendering [S1].

**Numbered Steps:**
The rendering process proceeds in a loop over the volume slices, typically from back-to-front or front-to-back [S1]. For each slice $i$ (where $i$ ranges from the first to the last slice):

1.  **Rasterize to Slice Buffers:** Rasterize slices of the volume data to the two slice buffers alternately, performing any necessary decoding of the volume data during this rasterization [S1]. No further processing of samples is performed here [S1].
2.  **Rasterize to Accumulation Buffer (for $i > 0$):** Rasterize all but the first slice to the third buffer [S1]. In the fragment program for this step, read four (already decoded) samples from each of the two slice buffers [S1].
3.  **Compute Opacity and Color:** Compute opacity and color using the eight samples (four from each slice buffer) accessed in Step 2 [S1].
4.  **Accumulate:** Accumulate the computed result in the third buffer by blending it with the existing content of the third buffer [S1].

**Formulas:**
The sources do not provide explicit mathematical formulas for the pre-integration or blending operations, but describe the process as computing opacity and color based on eight samples [S1]. The accumulation is performed via blending [S1].

**Parameters:**
*   **Blending Order:** The process can be employed for both back-to-front and front-to-back blending [S1].
*   **Number of Samples:** Eight samples per pixel frustum (four from each of the two adjacent slice buffers) [S1].

**Edge Cases and Pitfalls:**
*   **Boundary Validity:** One of the slice buffers may not provide valid data for all pixels because different slices cover different regions in screen space [S1]. For these pixels, the fragment program result should be transparent black unless subpixel-accurate boundary clipping methods are used [S1].
*   **Overhead:** The buffering of volume samples and frequent changes of render targets result in considerable overhead [S1]. This technique is most beneficial when volume data access is costly, such as for complex decoding operations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialize three buffers: two slice buffers and one accumulation buffer
slice_buffer_0 = allocate_buffer()  # [G] Standard graphics API buffer allocation
slice_buffer_1 = allocate_buffer()
accumulation_buffer = allocate_buffer()

# Get list of slices to render
slices = get_volume_slices()  # [G] Standard volume data iterator

for i, slice in enumerate(slices):
    # Step 1: Rasterize slice to alternating slice buffer
    current_slice_buffer = slice_buffer_0 if i % 2 == 0 else slice_buffer_1
    other_slice_buffer = slice_buffer_1 if i % 2 == 0 else slice_buffer_0

    # Rasterize slice geometry to current_slice_buffer
    # Decode volume data during rasterization if necessary
    rasterize_slice_to_buffer(slice, current_slice_buffer)  # [G] Standard rasterization pass

    # Step 2, 3, 4: Rasterize to accumulation buffer for all slices except the first
    if i > 0:
        # Fragment program for accumulation buffer
        def compute_pixel_frustum(x, y):
            # Read four decoded samples from current slice buffer
            samples_current = read_four_samples(current_slice_buffer, x, y)  # [G] Standard texture sampling
            # Read four decoded samples from other slice buffer
            samples_other = read_four_samples(other_slice_buffer, x, y)

            # Check boundary validity: one buffer may lack valid data for some pixels
            if not all_samples_valid(samples_current) or not all_samples_valid(samples_other):
                return (0.0, 0.0, 0.0, 0.0)  # transparent black

            # Combine to get eight samples of the pixel frustum
            frustum_samples = samples_current + samples_other

            # Compute opacity and color using eight samples and two-dimensional transfer function
            opacity, color = pre_integrate_volume(frustum_samples, transfer_function)  # [G] Standard pre-integration math
            return color, opacity

        # Rasterize to accumulation buffer, blending result with existing content
        rasterize_slice_to_buffer(slice, accumulation_buffer, fragment_program=compute_pixel_frustum)  # [G] Standard rasterization pass with custom shader
```

## Operating characteristics
*   **Time Complexity:** The method requires rasterizing each slice twice (once to a slice buffer, once to the accumulation buffer for $i>0$), leading to higher computational cost than single-sample rendering [G].
*   **Memory Complexity:** Requires storage for three buffers (two slice buffers and one accumulation buffer) [S1].
*   **Measured Performance:** On a Microsoft Vista-PC with an NVIDIA Quadro FX 5600 graphics board, rendering 300 slices on a $512 \times 512$ viewport: Single-sample: 0.019 sec/frame (53 fps); Pre-integrated (front/back): 0.066 sec/frame (15 fps); Pre-integrated (pixel frustum): 0.092 sec/frame (11 fps) [S1].
*   **Strengths:** Strongly reduces aliasing artifacts, especially at low image resolutions [S1]. Achieves closed isolines that standard rendering misses [S1]. Effective for two-dimensional transfer functions [S1].
*   **Limitations:** Considerable overhead due to buffer management and render target changes [S1]. Not beneficial for simple volume data access [S1].
*   **When to use:** When high-quality anti-aliasing and accurate two-dimensional transfer function application are required, and volume data access is costly (e.g., complex decoding) [S1].
*   **When not to use:** When performance is critical and aliasing artifacts are acceptable, or when volume data access is inexpensive [G].

## Background
The technique was implemented based on OpenGL and the VTK framework by Kitware, Inc. [S1]. It was proposed as a solution to the inefficiency of sampling all eight points of a pixel frustum directly from volume data, particularly for compressed volume data requiring decoding in the fragment program [S1].

## Sources
[S1] Pre-Integrated Volume Rendering for Multi-Dimensional ..., https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2008/Pre-Integrated_Volume_Rendering/vg08-kraus.pdf, fetched 2026-10-29
