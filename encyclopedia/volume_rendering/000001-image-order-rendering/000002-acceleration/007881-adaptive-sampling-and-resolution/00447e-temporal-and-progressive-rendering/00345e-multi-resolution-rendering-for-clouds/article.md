# Multi-Resolution Rendering for Clouds
Also called: Low-resolution first rendering for clouds, Progressive resolution cloud rendering

## Overview
Multi-resolution rendering for clouds is an optimization strategy that limits computational cost by initially rendering volumetric clouds at a low resolution to identify regions requiring detailed sampling, then accumulating results through subsequent higher-resolution passes [S1, unofficial]. Comparison with sibling methods is not given in the sources.

## How it works
**Inputs and Outputs**
Not given in the sources [S1, unofficial].

**Data Structures**
Not given in the sources [S1, unofficial].

**Steps**
1. Render the cloud volume at a low resolution to obtain a quick indication of areas where fewer or no samples are necessary [S1, unofficial].
2. Accumulate the low-resolution render with higher-resolution passes, utilizing fewer overall samples [S1, unofficial].

**Formulas**
Not given in the sources [S1, unofficial].

**Parameters**
Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls**
- **Temporal Accumulation**: Applying temporal accumulation to this technique is considered very difficult for clouds [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_resolution_cloud_rendering():
    # Step 1: Render clouds at low resolution
    low_res_image = render_clouds_at_low_resolution()  # Not given in the sources.
    
    # Step 2: Identify areas needing fewer or no samples
    # Not given in the sources.
    
    # Step 3: Accumulate low-resolution render with higher-resolution passes
    high_res_image = render_clouds_at_high_resolution()  # Not given in the sources.
    final_image = accumulate_buffers(low_res_image, high_res_image)  # Not given in the sources.
    
    return final_image

def render_clouds_at_low_resolution():
    # Not given in the sources.
    pass

def render_clouds_at_high_resolution():
    # Not given in the sources.
    pass

def accumulate_buffers(img1, img2):
    # Not given in the sources.
    pass
```

## Subtopics

### [Iteratively Increasing Resolution](9448-iteratively-increasing-resolution.md)
Iteratively Increasing Resolution is a rendering strategy that reduces render times by starting from a lower resolution and gradually increasing it to the target resolution. It solves the problem of high computational cost in iterative intersection algorithms (like sphere tracing) by performing coarse passes first and refining only where necessary. It is distinguished from its siblings by its reliance on cone-tracing to guarantee that no surface intersections are skipped when jumping between resolutions.

### [Quarter-Resolution Temporal Upsampling](20378-quarter-resolution-temporal-upsampling.md)
Quarter-Resolution Temporal Upsampling is an optimization technique for real-time volumetric cloud rendering that reduces computational load by rendering to a buffer at one-quarter resolution (1/16th of total pixels) and upscaling to full resolution using temporal reprojection and pixel jittering to maintain visual fidelity. Unlike selective fragment rendering which stalls GPU waves by drawing sparse pixels, this method renders a full quarter-resolution image, utilizing all threads efficiently while avoiding wave stalls. It sets itself apart from standard bilinear upsampling by using jitter and temporal blending to fill missing gaps, preserving detail over 16 frames rather than simply stretching the low-res image.

## Operating characteristics
- **Time Complexity**: Reduces overall sample count by combining low-resolution and higher-resolution passes [S1, unofficial].
- **Strengths**: Provides a quick indication of areas where fewer or no samples are necessary [S1, unofficial].
- **Limitations**: Temporal accumulation is considered very hard to apply to clouds [S1, unofficial].
- **Measured Performance**: Not given in the sources [S1, unofficial].
- **When to Use**: Not given in the sources [S1, unofficial].

## Background
The technique was considered by the author of the source material but was not implemented, with the suspicion that it could be very effective [S1, unofficial]. The author also noted that applying temporal accumulation to this approach is very difficult for clouds [S1, unofficial].

## Sources
[S1] Efficient volumetric clouds - Resources - three.js forum, https://discourse.threejs.org/t/efficient-volumetric-clouds/66067, fetched 2026-10-29 (unofficial)
