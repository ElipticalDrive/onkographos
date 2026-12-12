# White Background Compositing
Also called: Alpha Blending over White
## Overview
White Background Compositing composites an RGBA image over a white background to produce an RGB image, assuming the alpha channel represents opacity against a white backdrop [S1, unofficial]. It is a specific instance of general background blending distinguished by its hardcoded background color of white ($1.0, 1.0, 1.0$) [S1, unofficial].
## How it works
**Inputs and Outputs:** Input is an RGBA image buffer; output is an RGB image buffer [S1, unofficial].
**Steps:**
1. Extract the alpha channel from the RGBA image [S1, unofficial].
2. Extract the RGB channels from the RGBA image [S1, unofficial].
3. Compute the output RGB by blending the input RGB with the white background using the alpha channel [S1, unofficial].
**Formula:** $RGB_{out} = RGB_{in} \cdot \alpha + (1 - \alpha) \cdot 1.0$ [S1, unofficial]. $RGB_{in}$ is the input color vector, $\alpha$ is the input alpha value, and the background color is fixed at $(1.0, 1.0, 1.0)$ [S1, unofficial].
**Parameters:** Background color is fixed at $(1.0, 1.0, 1.0)$ [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def white_background_compositing(images):
    alpha = images[..., 3:4]
    return images[..., :3] * alpha + (1.0 - alpha)
```
## Subtopics

### [General Background Blending](18469-general-background-blending.md)
General Background Blending composites a rendered RGBA image over an arbitrary background color to produce a final RGB image. Unlike [White Background Compositing](4015-white-background-compositing.md), which assumes a fixed white backdrop, this method allows the background to be specified dynamically, enabling the visualization of volume data against non-white environments or specific scene contexts. It serves as the final compositing step in many ray-casting pipelines where the alpha channel represents opacity against the chosen background.

## Operating characteristics
## Background
## Sources
[S1] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
