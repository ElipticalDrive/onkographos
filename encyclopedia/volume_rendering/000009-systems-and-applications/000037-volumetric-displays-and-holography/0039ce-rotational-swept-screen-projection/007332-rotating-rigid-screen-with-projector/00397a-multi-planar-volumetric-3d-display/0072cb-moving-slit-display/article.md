# Moving Slit Display
Also called: Holotron
## Overview
The Moving Slit Display is a multi-planar volumetric 3D display technique that projects multiplexed 2D image columns onto a display screen using a laterally moving slit aperture to form a sequence of partial images [S1, unofficial]. It is distinguished from its siblings by replacing static lenses or oscillating screens with a physical slit that scans across a high-speed display (typically a CRT) to sequentially reveal columns of different views [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A set of $N$ distinct 2D views.
- Output: A sequence of partial images projected through the slit aperture.

**Data Structures:**
- **Display Buffer:** A frame buffer storing $N$ columns of image data, where each column corresponds to one of the $N$ views, arranged side-by-side behind the slit aperture [S1, unofficial].
- **Slit Aperture:** A physical mask with a narrow vertical slit that moves laterally across the display face [S1, unofficial].

**Steps:**
1. **View Multiplexing:** Arrange the $N$ views as corresponding columns side-by-side in the display buffer behind the slit aperture [S1, unofficial].
2. **Beam Restriction:** Restrict the horizontal deflection of the electron beam to the momentary position of the partial-image area on the CRT [S1, unofficial].
3. **Slit Movement:** Move the slit aperture laterally across the display face [S1, unofficial].
4. **Sequential Projection:** During a single pass of the slit, display the set of $N$ views as a sequence of partial images, each composed of $N$ columns [S1, unofficial].

**Parameters:**
- **Number of Views ($N$):** The number of distinct perspectives multiplexed into the partial images [S1, unofficial].
- **Slit Width:** Determines the trade-off between virtual image source density and brightness; a small aperture achieves dense distribution but greatly reduces brightness per view [S1, unofficial].
- **CRT Requirements:** Sampling frequency and phosphor persistence must be managed; to reduce these requirements, a multiple electron gun CRT in conjunction with a multiple moving-slit panel has been proposed [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def moving_slit_display(n_views, slit_scan_speed, display_width, display_height):
    """
    Implements the core rendering and control logic for a Moving Slit Display.
    """
    # Data structure: Display buffer storing N columns side-by-side
    col_width = display_width // n_views
    buffer = [[0] * display_width for _ in range(display_height)]
    
    # Step 1: View Multiplexing - arrange N views as columns side-by-side
    for v in range(n_views):
        view_pixels = get_view_columns(v, col_width, display_height) # [G] Standard view data fetch
        for y in range(display_height):
            for x in range(col_width):
                buffer[y][v * col_width + x] = view_pixels[y][x]
                
    # Step 2 & 3: Slit Movement & Beam Restriction
    # The slit moves laterally; beam deflection is restricted to the momentary partial-image area
    slit_x = 0
    while slit_x < display_width:
        # Restrict horizontal beam deflection to the slit's current position
        beam_start = int(slit_x)
        beam_end = beam_start + col_width
        
        # Step 4: Sequential Projection during a single pass
        # Display the N columns currently behind the slit
        for y in range(display_height):
            for x in range(beam_start, beam_end):
                if 0 <= x < display_width:
                    crt_write(x, y, buffer[y][x]) # [G] Standard CRT phosphor update
        
        # Advance slit position
        slit_x += slit_scan_speed
        
    return buffer

def get_view_columns(view_index, width, height):
    """[G] Standard operation: retrieves the 2D pixel array for a single view."""
    return [[0] * width for _ in range(height)]

def crt_write(x, y, intensity):
    """[G] Standard operation: updates the CRT phosphor at coordinates (x, y)."""
    pass
```

**Edge Cases and Pitfalls:**
- **Brightness vs. Aperture Size:** Selecting a small slit aperture to achieve a dense distribution of virtual image sources greatly reduces the brightness of each view [S1, unofficial].
- **CRT Limitations:** Standard CRTs may lack sufficient sampling frequency or phosphor persistence for this rapid sequential column display [S1, unofficial].
- **Hardware Mitigation:** To reduce CRT requirements, a multiple electron gun CRT in conjunction with a multiple moving-slit panel has been proposed [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Not given in the sources.

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths: Provides a glasses-free volumetric image by scanning multiplexed columns through a moving slit [S1, unofficial].
- Limitations: Brightness is significantly reduced when using small apertures for dense virtual source distribution [S1, unofficial]. Requires specialized CRT hardware (e.g., multiple electron guns) to manage sampling frequency and phosphor persistence constraints [S1, unofficial].

**When to Use:**
- Not given in the sources.

**When Not to Use:**
- Not given in the sources.

## Background
The Moving Slit Display, also known as the Holotron, was proposed by St. John [S1, unofficial]. It is a variant of the multi-planar volumetric 3D display technique that uses a moving slit aperture in front of a CRT to multiplex views into a sequence of partial images [S1, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
