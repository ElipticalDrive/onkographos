# 3D Cell Picking with Trackball Camera

Also called: VTK Trackball 3D Picking

## Overview
This method extends the VTK trackball camera interaction model to enable 3D coordinate picking via a left mouse button click [S1, unofficial]. It maps 2D screen interactions to 3D spatial coordinates within a volume rendering context [S1, unofficial]. Unlike [Image Plane Selection](7252-image-plane-selection.md), which is restricted to 2D slices, this approach retrieves the full 3D world position of the picked cell [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 2D screen coordinates $(x, y)$ captured from the mouse event [S1, unofficial].
*   **Output:** 3D world coordinates $(X, Y, Z)$ of the picked cell [S1, unofficial].

**Data Structures:**
*   `picker`: A VTK cell picker object that performs ray-casting and intersection logic against the renderer's geometry [S1, unofficial].
*   `event_pos`: An array storing the 2D event position [S1, unofficial].

**Steps:**
1. **Capture Event:** On the `OnLeftButtonDown` event, retrieve the mouse coordinates from the interactor [S1, unofficial].
   $$ \text{event\_pos} = \text{interactor.GetEventPosition()} $$
2. **Initialize Picker:** Instantiate a `picker` object [S1, unofficial].
3. **Execute Pick:** Call the `Pick` method with the 2D coordinates, a fixed $z=0$ (depth), and the default renderer [S1, unofficial].
   $$ \text{picker.Pick}(\text{event\_pos}[0], \text{event\_pos}[1], 0, \text{renderer}) $$
4. **Retrieve Position:** Extract the 3D world coordinates from the picker [S1, unofficial].
   $$ \text{pos}_{3D} = \text{picker.GetPickPosition()} $$
5. **Format Output:** Convert the coordinates to a string with 2 decimal places for display [S1, unofficial].
   $$ \text{display\_str} = \text{Format}(\text{"%.2lf,%.2lf,%.2lf"}, \text{pos}_{3D}[0], \text{pos}_{3D}[1], \text{pos}_{3D}[2]) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def on_left_button_down(interactor, renderer):
    # Step 1: Capture 2D screen coordinates
    event_pos = interactor.get_event_position()
    x, y = event_pos[0], event_pos[1]

    # Step 2: Initialize picker
    picker = vtk_cell_picker()

    # Step 3: Execute pick at z=0 against default renderer
    picker.pick(x, y, 0, renderer.get_default_renderer())

    # Step 4: Retrieve 3D world coordinates
    pos_3d = picker.get_pick_position()

    # Step 5: Format and display
    formatted_str = "%.2lf,%.2lf,%.2lf" % (pos_3d[0], pos_3d[1], pos_3d[2])
    set_window_title(formatted_str)

class vtk_cell_picker:
    def __init__(self):
        self.pick_position = [0.0, 0.0, 0.0]
    def pick(self, x, y, z, renderer):
        # Constructs a ray from the camera through screen coordinates (x,y) at depth z
        # Tests the ray against all cells in the renderer and records the first intersection
        # The internal ray-casting and cell intersection logic is handled by the VTK library
        pass
    def get_pick_position(self):
        return self.pick_position

def set_window_title(text):
    # Updates the application window title string with the formatted coordinates
    pass
```

**Parameters:**
*   **Z-coordinate in Pick:** Fixed at $0$ in the source implementation [S1, unofficial].

**Edge Cases:**
*   **No Intersection:** If the ray does not intersect any cell, `GetPickPosition()` may return undefined or zero values. The source does not specify error handling for this case [S1, unofficial].
*   **Precision:** Coordinates are formatted to 2 decimal places, which may be insufficient for high-precision medical imaging applications where sub-millimeter accuracy is required [S1, unofficial].

## Subtopics

### 3D Spatial Picking via VTK CellPicker
This variant uses the `vtkCellPicker` object to perform the ray-casting and intersection logic against the renderer's geometry [S1, unofficial]. It is chosen when working within a VTK-based application and needing direct access to cell data properties (e.g., scalar values, normals) in addition to position [S1, unofficial]. It provides a high-level API that abstracts the ray construction and intersection testing [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Integrated with VTK's interaction model; provides direct access to cell data [S1, unofficial].
*   **Limitations:** The specific implementation uses a fixed $z=0$ parameter [S1, unofficial]. Precision is limited by the formatting step [S1, unofficial].
*   **When to use:** When using VTK and requiring 3D coordinate picking with cell data access [S1, unofficial].
*   **When not to use:** When high-precision sub-millimeter coordinates are required without post-processing, or when working outside the VTK ecosystem [G].

## Background
This method originates from the VTK (Visualization Toolkit) library, specifically from implementations found in medical imaging software such as IGS [S1, unofficial]. It leverages VTK's `vtkCellPicker` to bridge the gap between 2D user interaction and 3D data space [S1, unofficial]. The specific code snippet is from an unofficial repository (TechCloud-x/IGS) demonstrating a custom interaction handler [S1, unofficial].

## Sources
[S1] TechCloud-x/IGS, https://github.com/TechCloud-x/IGS, fetched 2026-10-26 (unofficial)
