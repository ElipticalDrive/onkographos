# Omniview View Volume Control

Also called: Direct Manipulation via Joystick, Tracking Window

## Overview
Omniview View Volume Control is a user interface technique for a true 3-D display device that allows users to control the position and size (radius) of the 3D view volume using a mouse tracking window and a joystick [S1, unofficial]. It provides a direct manipulation alternative to the indirect WIMP (Windows, Icons, Menus, Pointer) interface, enabling rapid large-scale movements to a desired display area [S1, unofficial]. While the WIMP interface offers finer control, it requires the user to be 3–4 feet from the display, whereas the direct manipulation methods allow for more immersive interaction [S1, unofficial].

## How it works
The method combines two input modalities: a 2D mouse-based tracking window for spatial orientation and a joystick for precise control of the view volume's location, scale, and data value [S1, unofficial].

### Inputs and Outputs
*   **Inputs:** Mouse (for tracking window) and joystick (stick movement, forward/backward tilt, top button, bottom button) [S1, unofficial].
*   **Outputs:** Updated 3D view volume parameters (center position, radius, displayed value range) rendered on the Omniview display [S1, unofficial].

### Data Structures
The tracking window is a 2D map representing the area of interest, similar to a topographic or road map [S1, unofficial].
*   **Tracking Map:** A 2D coordinate system representing the global area of interest [S1, unofficial].
*   **View Volume Indicator:** A circle rendered on the tracking map [S1, unofficial].
    *   **Center:** Represents the center of the Omniview display [S1, unofficial].
    *   **Radius:** Represents the area being viewed [S1, unofficial].

### Parameters
*   **View Volume Radius:** The radius of the view volume, typically greater than 2,500 meters and up to 500,000 meters [S1, unofficial].
*   **Joystick State:**
    *   `stick_x`, `stick_y`: Horizontal and vertical displacement of the joystick stick [S1, unofficial].
    *   `tilt_north`: Boolean, true if joystick is tilted forward [S1, unofficial].
    *   `tilt_south`: Boolean, true if joystick is tilted backward [S1, unofficial].
    *   `btn_top`: Boolean, true if top button is pressed [S1, unofficial].
    *   `btn_bottom`: Boolean, true if bottom button is pressed [S1, unofficial].

### Steps
1.  **Initialize Tracking Window:** Display a 2D map of the area of interest and render a circle on this map representing the current center and radius of the Omniview view volume [S1, unofficial].
2.  **Mouse Control (Position):** Detect user drag of the circle on the tracking map and update the center position of the view volume based on the drag delta, reflecting the new center on the tracking map [S1, unofficial].
3.  **Joystick Position Control:** Map joystick stick movement (horizontal/vertical displacement) to changes in the location of the view volume center [S1, unofficial].
4.  **Joystick Scale Control:** When neither button is pressed, map joystick forward movement (north) to increase the view volume radius and backward movement (south) to reduce the radius [S1, unofficial].
5.  **Joystick Value Control:** When the top button is pressed, map joystick forward movement to raising the value being viewed and backward movement to lowering it; the bottom button performs the identical mapping [S1, unofficial].
6.  **Feedback Update:** Update the tracking map to show the change in location and size of the volume being displayed [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OmniviewViewVolumeControl:
    def __init__(self, initial_radius=2500):
        # View volume state
        self.view_center = (0.0, 0.0)
        self.view_radius = initial_radius
        self.viewed_value = 0.0
        
        # Tracking window state
        self.tracking_map_center = self.view_center
        self.tracking_map_radius = self.view_radius
        
        # Joystick state
        self.joystick_stick = (0.0, 0.0)
        self.joystick_tilt_north = False
        self.joystick_tilt_south = False
        self.joystick_btn_top = False
        self.joystick_btn_bottom = False
        
        # Mouse state
        self.mouse_dragging = False
        self.mouse_drag_start = (0.0, 0.0)
        self.mouse_drag_current = (0.0, 0.0)

    def update_mouse(self, event):
        """Handle mouse events for tracking window interaction."""
        if event.type == "drag_start":
            self.mouse_dragging = True
            self.mouse_drag_start = event.position
            self.mouse_drag_current = event.position
        elif event.type == "drag_move":
            if self.mouse_dragging:
                self.mouse_drag_current = event.position
                delta = (
                    self.mouse_drag_current[0] - self.mouse_drag_start[0],
                    self.mouse_drag_current[1] - self.mouse_drag_start[1]
                )
                self.view_center = (
                    self.view_center[0] + delta[0],
                    self.view_center[1] + delta[1]
                )
                self.tracking_map_center = self.view_center
                self.mouse_drag_start = self.mouse_drag_current
        elif event.type == "drag_end":
            self.mouse_dragging = False

    def update_joystick(self, state):
        """Handle joystick input for position, scale, and value control."""
        self.joystick_stick = state.stick
        self.joystick_tilt_north = state.tilt_north
        self.joystick_tilt_south = state.tilt_south
        self.joystick_btn_top = state.btn_top
        self.joystick_btn_bottom = state.btn_bottom

        # Position Control: Map stick movement to location change
        # Exact mapping factor not specified in sources [G]
        position_scale = 1.0
        self.view_center = (
            self.view_center[0] + self.joystick_stick[0] * position_scale,
            self.view_center[1] + self.joystick_stick[1] * position_scale
        )
        self.tracking_map_center = self.view_center

        # Scale Control: Map tilt to radius change when no button is pressed
        if not self.joystick_btn_top and not self.joystick_btn_bottom:
            # Step size not specified in sources [G]
            scale_step = 100.0
            if self.joystick_tilt_north:
                self.view_radius += scale_step
            elif self.joystick_tilt_south:
                self.view_radius -= scale_step
            self.view_radius = max(0.0, self.view_radius)
            self.tracking_map_radius = self.view_radius

        # Value Control: Map tilt + button to value change
        # Step size not specified in sources [G]
        value_step = 1.0
        if self.joystick_btn_top or self.joystick_btn_bottom:
            if self.joystick_tilt_north:
                self.viewed_value += value_step
            elif self.joystick_tilt_south:
                self.viewed_value -= value_step

    def render_tracking_window(self):
        """Render the 2D map and view volume indicator."""
        # Standard rendering call: draw 2D map [G]
        # Standard rendering call: draw circle at tracking_map_center with tracking_map_radius [G]

    def render_omniview(self):
        """Render the 3D view volume on the Omniview display."""
        # Standard rendering call: render volumetric data clipped to view_center, view_radius, viewed_value [G]
```

### Edge Cases and Pitfalls
*   **Precision vs. Scale:** For increasingly large view volumes (up to 500,000 meters), accurate scaling of objects may cause them to become smaller than a single voxel, making them invisible [S1, unofficial]. The system prioritizes relative positioning and spacing over precise detail [S1, unofficial].
*   **User Distance:** The direct manipulation interface (joystick/voice) does not provide all controls that the indirect WIMP interface does, requiring users to be close to the display for effective joystick use, whereas WIMP allows for distance [S1, unofficial].
*   **Button Function:** Both the top and bottom buttons perform the identical function of raising or lowering the viewed value based on tilt direction; the sources do not differentiate their specific purposes beyond labeling [S1, unofficial].

## Subtopics

### Orbital Control Panel Placement
Places a single physical control panel along a rail on the display's perimeter, allowing the user to drag it while moving around the display [S2]. The system infers the user's approximate location based on the control panel's orbital placement along the rail and adjusts the input controls and UI accordingly [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Allows rapid large-scale movements to the desired display area and provides direct manipulation for spatial tasks [S1, unofficial].
*   **Limitations:** Does not provide all controls available in the indirect WIMP interface and requires the user to be close to the display for effective joystick use, whereas WIMP allows for distance [S1, unofficial].
*   **When to Use:** When rapid navigation and direct spatial control are prioritized over fine-grained parameter adjustment [S1, unofficial].
*   **When Not to Use:** When fine-grained control is required or when the user needs to be at a distance from the display [S1, unofficial].

## Background
The Omniview View Volume Control method was developed for the SIMNET battlefield simulation environment as part of a user interface for a true 3-D display device, aiming to provide effective visualization of battlefield data [S1, unofficial]. The system was described in a report from the Defense Technical Information Center (DTIC) [S1, unofficial].

## Sources
[S1] DTIC ADA258995: A User Interface to a True 3-D Display Device, https://archive.org/details/DTIC_ADA258995, fetched 2026-10-26 (unofficial)
[S2] User interfaces for volumetric displays, https://doi.org/10.1109/2.910892, fetched 2026-10-26
