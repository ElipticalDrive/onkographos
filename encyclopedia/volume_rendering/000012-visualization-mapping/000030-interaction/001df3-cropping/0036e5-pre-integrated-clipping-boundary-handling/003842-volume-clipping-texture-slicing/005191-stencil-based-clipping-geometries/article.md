# Stencil-based Clipping Geometries

Also called: Clipping geometries and Stenciling, Stencil buffer clipping

## Overview
Stencil-based clipping geometries is a method for clipping volumetric data using arbitrary closed surface geometries (lists of triangles) by locking pixels in the stencil buffer where the clipping object intersects the slicing planes, preventing the volume texture from being drawn to those locations [S1, unofficial][S2, unofficial]. It differs from standard depth-based clipping by allowing arbitrary closed surface geometries to define clipping regions via the stencil buffer, enabling complex UI overlays and split-screen effects [S1, unofficial].

## How it works
**Inputs:**
- A closed surface geometry defined as a list of triangles [S1, unofficial][S2, unofficial].
- A current slicing plane position and orientation [S1, unofficial][S2, unofficial].
- A volume texture to be rendered via texture slicing [S1, unofficial][S2, unofficial].
- The current viewing direction [S1, unofficial][S2, unofficial].

**Outputs:**
- A correctly initialized stencil buffer indicating which pixels correspond to the cross-section of the clipping object on the current slicing plane [S1, unofficial][S2, unofficial].
- The final rendered image with the volume clipped by the geometry [S1, unofficial][S2, unofficial].

**Data Structures:**
- **Stencil Buffer:** A per-pixel integer buffer [G]. The number of bits determines the maximum number of slices that can be processed without clearing the buffer if different stencil planes are used [S1, unofficial][S2, unofficial].
- **Clipping Geometry:** A list of triangles representing a closed surface [S1, unofficial][S2, unofficial].

**Parameters:**
- **Stencil Operation:** The specific operation to perform on the stencil buffer (e.g., set, clear) [S1, unofficial][S2, unofficial].
- **Stencil Test Function:** The condition under which a pixel is accepted or rejected based on the stencil buffer value [S1, unofficial][S2, unofficial].
- **Stencil Bits:** The number of bits available in the visual hardware's stencil buffer [S1, unofficial][S2, unofficial].

**Steps:**
1. **Enable Clipping Plane:** Enable an additional clipping plane with the same orientation and position as the current slicing plane [S1, unofficial][S2, unofficial].
2. **Initialize Stencil Buffer:** Initialize the stencil buffer to reject pixels inside the cross-section before rendering the volume [S2, unofficial]. This is typically done by clearing the buffer to zero and configuring the stencil test to reject pixels where the stencil value matches a specific reference value [S1, unofficial][S2, unofficial].
3. **Render Back Faces:** Render the back faces of the clipping object (closed triangle surface) in polygon mode [S1, unofficial]. This sets the stencil buffer for pixels covered by the cross-section without altering frame buffer color values [S1, unofficial][S2, unofficial]. The additional clipping plane ensures everything in front of the slicing plane is clipped [S1, unofficial][S2, unofficial].
4. **Correct Erroneous Entries:** Rendering only back faces may result in erroneous regions where the cross-section is not determined exactly due to topology [S2, unofficial]. To correct this, render the front faces of the clipping object into pixels where the stencil buffer was already set [S1, unofficial][S2, unofficial]. Clear the stencil buffer entry for these pixels if the pixel passes the depth test, correcting erroneous stencil entries caused by back-face-only rendering [S1, unofficial][S2, unofficial]. This step is necessary because in front of a back face which was written erroneously, there is always a front face due to the topology of the clipping object [S1, unofficial][S2, unofficial].
5. **Render Volume:** Render the textured volume polygon [S2, unofficial]. Configure the stencil test to accept or reject pixels based on the initialized stencil buffer, restricting drawing to pixels inside or outside the cross-section [S1, unofficial][S2, unofficial].
6. **Restrict Drawing:** Restrict further drawing operations to pixels where the stencil buffer is set (or vice versa) after correction [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for stencil operations and test functions
KEEP = "keep"
REPLACE = "replace"
ZERO = "zero"
EQUAL = "equal"
NOTEQUAL = "notequal"
ALWAYS_PASS = "always_pass"
FRONT = "front"
BACK = "back"
FILL = "fill"
STENCIL_BUFFER_BIT = "STENCIL_BUFFER_BIT"

# Helper definitions to make pseudocode self-contained
def enable_clipping_plane(plane):
    """Enable a user-defined clipping plane in the rasterization pipeline."""
    pass

def disable_clipping_plane():
    """Disable the user-defined clipping plane."""
    pass

def clear_stencil(value):
    """Set the clear value for the stencil buffer."""
    pass

def gl_clear(bit):
    """Clear specified buffers to their clear values."""
    pass

def set_stencil_test(func, ref, mask):
    """Configure stencil test: accept pixel if (stencil & mask) func (ref & mask)."""
    pass

def set_stencil_op(fail, zfail, zpass):
    """Set stencil buffer update operations for depth test fail, stencil fail, depth pass."""
    pass

def set_polygon_mode(face, mode):
    """Set rendering mode for specified faces (e.g., front, back)."""
    pass

def render_polygon(geometry):
    """Rasterize geometry, updating stencil buffer per current stencil operations."""
    pass

def render_volume_polygon(texture):
    """Rasterize volume slice polygon, applying current stencil test to color output."""
    pass

def stencil_clip_volume(clipping_geometry, slicing_plane, volume_texture, view_direction):
    # Step 1: Enable clipping plane
    enable_clipping_plane(slicing_plane)
    
    # Step 2: Initialize stencil buffer
    clear_stencil(0)
    gl_clear(STENCIL_BUFFER_BIT)
    
    # Step 3: Render back faces
    # Stencil test is disabled/always pass during geometry rendering to ensure all back faces update the buffer
    set_stencil_test(func=ALWAYS_PASS, ref=0, mask=0xFF)
    set_stencil_op(fail=KEEP, zfail=KEEP, zpass=REPLACE)
    set_polygon_mode(face=BACK, mode=FILL)
    render_polygon(clipping_geometry)
    
    # Step 4: Correct erroneous entries
    # Render front faces into pixels where stencil buffer is set (value != 0)
    # Clear stencil buffer where a pixel also passes the depth test
    set_stencil_test(func=NOTEQUAL, ref=0, mask=0xFF)
    set_stencil_op(fail=KEEP, zfail=KEEP, zpass=ZERO)
    set_polygon_mode(face=FRONT, mode=FILL)
    render_polygon(clipping_geometry)
    
    # Step 5: Render volume
    # Set stencil test to accept pixels where stencil value is 0 (outside cross-section)
    set_stencil_test(func=EQUAL, ref=0, mask=0xFF)
    set_stencil_op(fail=KEEP, zfail=KEEP, zpass=KEEP)
    render_volume_polygon(volume_texture)
    
    # Disable clipping plane
    disable_clipping_plane()
```

**Edge Cases and Pitfalls:**
- **Complex Geometries:** Rendering only back faces fails to determine the cross-section exactly for complex geometries [S1, unofficial][S2, unofficial]. This is corrected by subsequently rendering front faces and clearing the stencil buffer where the depth test passes [S1, unofficial][S2, unofficial].
- **Stencil Buffer Overflow:** Clearing the stencil buffer each time a new slice is to be rendered can be avoided by using different stencil planes [S1, unofficial]. Then the number of slices that can be processed without clearing the buffer depends on the number of stencil bits provided by the current visual [S1, unofficial][S2, unofficial].

## Subtopics

### [Stencil Clip Mask Generation](22103-stencil-clip-mask-generation.md)
Stencil Clip Mask Generation creates a stencil buffer mask for user interface clipping by applying a sequence of stencil operations based on a requested `ClipMaskOperation` (Set, SetInverse, or Intersect). It differs from standard depth-based clipping by allowing arbitrary closed surface geometries to define clipping regions via the stencil buffer, enabling complex UI overlays and split-screen effects. The method builds on [Stencil-based Clipping Geometries](14493-stencil-based-clipping-geometries.md) by locking pixels in the stencil buffer where the volume intersects the clipping object's cross-section with slicing planes.

## Operating characteristics
- **Time Complexity:** The method's complexity is independent of the number of triangles in the clipping geometry, as the approach works regardless of the used geometry [S1, unofficial][S2, unofficial]. Transformations of the geometry can be handled without any additional overhead [S1, unofficial][S2, unofficial].
- **Memory Complexity:** The method requires a per-pixel stencil buffer [S1, unofficial][S2, unofficial]. The memory footprint scales with the number of stencil bits provided by the visual hardware [S1, unofficial][S2, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Scaling:** The method scales with the number of stencil bits, allowing multiple slices to be processed without clearing the buffer if different stencil planes are used [S1, unofficial][S2, unofficial].
- **Strengths:** The approach is independent of the used geometry, allowing arbitrary shapes to be specified [S1, unofficial][S2, unofficial]. Transformations of the geometry can be handled without any additional overhead, providing a flexible tool for carving portions out of the data in an intuitive way [S1, unofficial][S2, unofficial].
- **Limitations:** The method relies on the stencil buffer, which may not be available or may have limited bits on some hardware [S1, unofficial][S2, unofficial]. Rendering only back faces may result in erroneous regions where the cross-section is not determined exactly due to topology [S2, unofficial].
- **When to use:** When arbitrary closed surface geometries are needed for clipping volumetric data, and the hardware supports stencil buffering [S1, unofficial][S2, unofficial].
- **When not to use:** When the hardware does not support stencil buffering or when the number of stencil bits is insufficient for the required number of slices [S1, unofficial][S2, unofficial].

## Background
The method was introduced in the context of volume visualization and volume rendering techniques [S1, unofficial][S2, unofficial]. It is part of the broader field of 3D texture-based volume rendering, where it provides extended functionality for clipping [S1, unofficial][S2, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
