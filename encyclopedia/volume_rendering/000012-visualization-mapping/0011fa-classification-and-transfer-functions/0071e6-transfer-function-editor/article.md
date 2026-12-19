# Transfer Function Editor

Also called: Gradient Picker, TransfareFunctionPicker

## Overview
The Transfer Function Editor is an interactive user interface component that allows users to define and modify 1D transfer functions in real-time to classify volumetric data [S1][S2, unofficial]. It solves the problem of manual parameter tuning by providing a visual mechanism to adjust color and opacity mappings for material separation [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** User interactions (clicks, drags, double-clicks) on a UI container representing the transfer function domain (typically scalar intensity) [S2, unofficial].
*   **Output:** An updated transfer function definition (set of keypoints with color and opacity values) applied to the rendering shader [S1][S2, unofficial].

**Data Structures:**
The editor maintains a list of handles. Each handle represents a keypoint in the transfer function and stores:
*   `position`: A normalized float representing the scalar value domain.
*   `color`: A hex string or RGB vector representing the output color.
*   `opacity`: A float in $[0, 1]$ representing the output opacity.
*   `hard`: A boolean toggle for gradient interpolation mode, updated via a UI control [S2, unofficial].

**Numbered Steps:**
1.  **Initialization:** Query the DOM for the slider container and background gradient element [S2, unofficial].
2.  **Handle Addition:** On a double-click event within the container:
    a. Clone a template element for the color handle [S2, unofficial].
    b. Calculate the handle position percentage $p$ based on the click location relative to the container width $bw$ and handle width $hw$:
       $$ p = \max(0, \min(bw - hw, \text{clientX} - \text{box.left} - hw/2) / bw) $$
    c. Compute the initial color via linear interpolation based on $p$ [S2, unofficial].
    d. Set the handle's value attribute to the computed hex color.
3.  **Handle Dragging:** Attach pointer event listeners to each handle:
    a. `pointerdown`: Capture the pointer to track movement across the container [S2, unofficial].
    b. `pointermove`: Update the handle's `left` CSS position based on the pointer's current coordinates [S2, unofficial].
    c. `pointerup`: Release the pointer capture [S2, unofficial].
4.  **Handle Removal:** On a double-click event on an existing handle (detected via `event.detail === 2`), remove the handle element from the DOM and update the gradient representation [S2, unofficial].
5.  **Gradient Update:** After any modification (add, remove, move), recalculate the visual gradient bar and update the transfer function data structure passed to the renderer [S2, unofficial].

**Parameters:**
*   `hard`: Boolean toggle for gradient interpolation mode [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Clamping:** The position formula inherently clamps values using `max(0, min(...))` to keep handles within the container bounds [S2, unofficial].
*   **Precision:** Floating-point precision in position calculation should be sufficient to distinguish adjacent handles.
*   **Degenerate Input:** If no handles exist, the transfer function defaults to a uniform color/opacity or requires a default handle creation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Handle:
    def __init__(self, element, position, color):
        self.element = element
        self.position = position
        self.color = color

class TransferFunctionEditor:
    def __init__(self, container, gradient):
        self.container = container
        self.gradient = gradient
        self.handles = []
        self.hard_mode = False
        self.dragging_handle = None

    def on_double_click(self, event):
        if event.target.is_handle and event.detail == 2:
            self.remove_handle(event.target)
            return
        handle = self.create_handle(event)
        self.handles.append(handle)
        self.container.append(handle.element)
        self.update_gradient()

    def create_handle(self, event):
        element = {"tag": "colorHandle", "value": "", "style": {"left": "0px"}}
        box = self.container.get_bounding_rect()
        bw = box.width
        hw = 20
        client_x = event.clientX
        left_offset = client_x - box.left
        pct = max(0, min(bw - hw, left_offset - hw / 2) / bw)
        color = self.linear_interpolate_color(pct)
        element["value"] = color
        element["style"]["left"] = f"{pct * bw}px"
        element.on_pointer_down = lambda e: self.on_pointer_down(e, self)
        element.on_pointer_move = lambda e: self.on_pointer_move(e, self)
        element.on_pointer_up = lambda e: self.on_pointer_up(e, self)
        return Handle(element, pct, color)

    def linear_interpolate_color(self, t):
        r = int(255 * t)
        g = int(255 * t)
        b = int(255 * t)
        return f"#{r:02x}{g:02x}{b:02x}"

    def on_pointer_down(self, event, handle):
        event.pointer_captured = True
        self.dragging_handle = handle

    def on_pointer_move(self, event, handle):
        if not event.pointer_captured or self.dragging_handle != handle:
            return
        box = self.container.get_bounding_rect()
        bw = box.width
        hw = 20
        left_offset = event.clientX - box.left
        new_pct = max(0, min(bw - hw, left_offset - hw / 2) / bw)
        handle.position = new_pct
        handle.element["style"]["left"] = f"{new_pct * bw}px"
        self.update_gradient()

    def on_pointer_up(self, event, handle):
        event.pointer_captured = False
        self.dragging_handle = None

    def remove_handle(self, handle):
        self.handles.remove(handle)
        handle.element.remove()
        self.update_gradient()

    def update_gradient(self):
        pass
```

## Subtopics

### Interaction and Editing Interfaces
Provides general UI design principles for transfer function editing, emphasizing direct manipulation and visual feedback [G]. [Link](6592-interaction-and-editing-interfaces.md)

### 1D Transfer Function
Defines the mathematical representation of the function being edited, mapping scalar values to optical properties [G]. [Link](11719-1d-transfer-function.md)

### 1D Lookup Table with Interpolation
Describes the underlying data structure often used to store the transfer function for efficient GPU sampling [G]. [Link](2528-1d-lookup-table-with-interpolation.md)

## Operating characteristics
Not given in the sources.

## Background
The Transfer Function Editor originated as a standard component in volume visualization software to facilitate user-driven classification [S1][S2, unofficial]. Early implementations evolved from simple sliders into gradient-based editors with draggable handles [S2, unofficial]. Specific implementations include a VR application using Unity3D with a 256 × 256 × 213 MRI volume and a single-pass ray-casting shader [S1], and a web-based version using Three.js and D3.js [S2, unofficial].

## Sources
[S1] Real-time Volume Rendering Interaction in Virtual Reality, https://doi.org/10.14716/ijtech.v10i7.3259, fetched 2026-10-26
[S2] SubairProject1/Volume-Rendering-Visualization-Project, https://github.com/SubairProject1/Volume-Rendering-Visualization-Project, fetched 2026-10-26 (unofficial)
