# Eye-Tracking Position Adaptive Display (Parallax Barrier Variant)
Also called: Adaptive Parallax Barrier with Eye-Tracking

## Overview
An autostereoscopic display technique that uses a parallax barrier combined with multiple parallel strip backlight sources to direct light specifically to a viewer's eye positions [S1, unofficial]. It solves the fixed viewing zone limitation of static parallax barriers by dynamically selecting active light sources based on real-time eye tracking, ensuring correct image formation for the left and right eyes [S1, unofficial]. It differs from its parent [Directional Backlight Autostereoscopic Rendering](22651-directional-backlight-autostereoscopic-rendering.md) by using a physical barrier structure with segmented backlights rather than time-multiplexed directional emission, and from [Adaptive Parallax Barrier with Subbarriers](#adaptive-parallax-barrier-with-subbarriers) by using full strip sources rather than subbarrier adjustments [G].

## How it works
**Inputs:**
- Viewer’s left eye position $(x_L, y_L)$ and right eye position $(x_R, y_R)$, detected by an eye-tracking system [S1, unofficial].
- Display panel resolution and geometry [S1, unofficial].
- Configuration of multiple parallel strip backlight sources [S1, unofficial].

**Outputs:**
- Activated backlight strips corresponding to the viewer’s eye positions [S1, unofficial].
- Image data rendered for the left and right eyes directed through the selected strips [S1, unofficial].

**Data Structures:**
- Eye position coordinates are stored as 2D tuples $(x, y)$ per eye [G].
- Backlight strips are stored as an array of objects containing an identifier and a geometric zone definition (e.g., angular range or spatial bounds) [G].

**Steps:**
1. **Eye Tracking:** Detect the current 2D position of the viewer’s left eye $(x_L, y_L)$ and right eye $(x_R, y_R)$ using an eye-tracking camera or sensor [S1, unofficial].
2. **Source Selection:** An adaptive controller determines which parallel strip backlight sources are aligned with the detected eye positions [S1, unofficial].
3. **Activation:** The controller turns on the properly selected light source(s) to form images directed to the viewer’s left eye position and right eye position [S1, unofficial].
4. **Rendering:** Render the appropriate left-eye and right-eye views through the activated strips [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_display(eye_left_pos, eye_right_pos, backlight_strips):
    """
    Select and activate backlight strips based on eye positions.
    
    Args:
        eye_left_pos: Tuple (x, y) of left eye position.
        eye_right_pos: Tuple (x, y) of right eye position.
        backlight_strips: List of dicts, each with 'id' and 'x_range' (min_x, max_x) 
                          defining the strip's horizontal projection zone.
        
    Returns:
        List of activated strip identifiers.
    """
    activated_strips = []
    
    # Select strip for left eye
    for strip in backlight_strips:
        min_x, max_x = strip['x_range']
        # Check if eye x-coordinate falls within the strip's projection zone [G]
        if min_x <= eye_left_pos[0] <= max_x:
            activated_strips.append(strip['id'])
            break
            
    # Select strip for right eye
    for strip in backlight_strips:
        min_x, max_x = strip['x_range']
        if min_x <= eye_right_pos[0] <= max_x:
            activated_strips.append(strip['id'])
            break
            
    return activated_strips
```

**Parameters:**
- Number of parallel strip backlight sources: Not given in the sources.
- Eye-tracking latency: Not given in the sources.

**Edge Cases:**
- Not given in the sources.

## Subtopics

### Adaptive Parallax Barrier with Subbarriers
An eye-tracking method that uses multiple subbarriers to adjust the viewing zone location based on detected eye positions [S1, unofficial]. It differs from the main variant by using subbarriers for finer adjustment of the viewing zone rather than selecting from distinct parallel strip backlight sources [S1, unofficial]. Choose this when finer spatial control of the viewing zone is required [S1, unofficial].

## Operating characteristics
- **Strengths:** Provides autostereoscopic 3D without glasses, adapts to viewer position [S1, unofficial].
- **Limitations:** Requires eye-tracking hardware [S1, unofficial].
- **When to use:** Single-user application scenarios where eye position is known and tracked [S1, unofficial].
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.

## Background
Originated from attempts to make dynamic changes in the optical and electronic design of 3D display systems to adaptively optimize them based on the current position of the viewer’s eyes [S1, unofficial]. Wang et al. [S1, unofficial] designed a parallax-barrier-type autostereoscopic display device with multiple parallel strip backlight sources and an eye-tracking technique. Wu et al. [S1, unofficial] proposed an adaptive parallax barrier scheme using multiple subbarriers. These developments aim to fulfill the needs of providing autostereoscopic 3D display functionality for single-user application scenarios [S1, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
