# Volumetric Display Interaction System

Also called: Direct Touch and Gestural Input System, SurfaceBrowser

## Overview
A system for interacting with a 3D volumetric display using direct touch and gestural input, leveraging the ability of users to walk around the display and interact from all directions [S1]. It differs from standard 3D cursors by simulating a touch-sensitive enclosure surface via motion tracking and providing specific techniques for file management (SurfaceBrowser) and 3D model transformation that respect the display's hemispheric geometry rather than imposing arbitrary global axes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D positions of passive reflective markers on the user's fingers, tracked by a motion capture system [S1].
*   **Output:** Interaction commands (selection, rotation, translation) and visual feedback (cursors, captions, animated transitions) rendered on the volumetric display [S1].

**Data Structures:**
*   **Marker Data:** Streamed at 120 Hz. Contains 3D coordinates $(x, y, z)$ for markers on the index fingers of both hands and the thumb of the dominant hand [S1].
*   **Finger State:** Discrete state for each tracked finger tip: `DOWN` (touching the display enclosure surface), `HOVERING` (within 6 cm of the surface), `UP` (more than 6 cm from the surface) [S1].
*   **Surface Menu:** Two menus (one per hand) displayed on the surface of the display's enclosure using pre-printed acetate overlays to simulate buttons, due to a 3–10 cm gap between the display volume and enclosure [S1].
*   **SurfaceBrowser:** A file/object management mechanism displaying objects in cells of a 2D array. Four pages (arrays) are projected around the entire inner surface of the display [S1]. Cells rotate slowly to aid visualization [S1].

**Numbered Steps:**
1.  **Track Markers:** Receive 3D coordinates of markers on the index fingers of both hands and the dominant thumb from the tracking system [S1].
2.  **Determine Finger States:** For each index finger tip, calculate the distance $d$ to the display enclosure surface [S1]. If $d = 0$, state is `DOWN` [S1]. If $0 < d \le 6$ cm, state is `HOVERING` [S1]. If $d > 6$ cm, state is `UP` [S1].
3.  **Detect Postures and Gestures:** Analyze relative distances between markers on the fingers to identify static postures (e.g., index finger pointing, flat, pinch, curl) and dynamic gestures based on movement characteristics over time [S1].
4.  **Handle Surface Menu Interaction:** Non-dominant hand buttons are used for kinesthetically held transient modal commands, acting like a 'shift' key while the finger is `DOWN` [S1]. Dominant hand buttons are for frequently used commands, executed with a quick tap [S1]. If either index finger is `HOVERING` over a surface menu button, display a caption associated with its function [S1]. The caption is dynamically oriented to always face the user, estimated by examining the position and orientation of their fingers [S1].
5.  **SurfaceBrowser Navigation:** Rotate pages by scrubbing the non-dominant hand's index finger along the display surface [S1]. Display a flat arrow cursor below the dominant hand's index finger [S1]. If the finger is `DOWN` and the cursor is above an object, select it; lifting the finger (`UP`) deselects it [S1]. While selected, drag within a page to move it to a new cell, drag to another page to copy it, or drag into a trash can area at the top of the display to delete it [S1]. A quick tap on any object opens it, animating smoothly from its 2D form on the surface to its 3D shape at the center of the display [S1].
6.  **Model Transformation (Rotation):** Initiate rotation by touching the display with the dominant hand's index finger (`DOWN`) [S1]. Drag the finger across the surface to map 2D movement to a 2D rotation of the model, as if a stick connects the finger to the model's center, providing two degrees of freedom [S1]. While the finger remains `DOWN`, twist the hand to map the twist to a rotation about the vector defined from the finger to the model center, providing the third degree of freedom [S1]. Rotation stops when the finger is removed from the surface (`UP`) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
HOVER_THRESHOLD_M = 0.06
OFFSET_BELOW_FINGER = [0.0, -0.05, 0.0]  # 5 cm below finger tip [G]
IDENTITY_MATRIX = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

class FingerState:
    DOWN = 0
    HOVERING = 1
    UP = 2

class InteractionSystem:
    def __init__(self, display_surface, tracking_data):
        self.display_surface = display_surface  # Geometry of the enclosure
        self.tracking_data = tracking_data      # Stream of marker positions
        self.non_dominant_mode = None           # Current modal command
        self.selected_object = None             # Currently selected object in SurfaceBrowser
        self.model_rotation = IDENTITY_MATRIX   # Current rotation of the active model
        self.prev_finger_pos = None             # For drag calculation
        self.prev_finger_orient = None          # For twist calculation
        self.non_dominant_state = FingerState.UP
        self.dominant_prev_state = FingerState.UP

    def update(self):
        markers = self.tracking_data.get_latest_markers()
        left_tip = markers['left_index_tip']
        right_tip = markers['right_index_tip']
        left_orient = markers['left_index_orient']
        right_orient = markers['right_index_orient']
        
        left_state = self._get_finger_state(left_tip)
        right_state = self._get_finger_state(right_tip)
        
        # 1. Handle Surface Menu (Non-dominant hand for modes)
        if left_state == FingerState.DOWN:
            # Source does not specify exact button mapping logic [G]
            self.non_dominant_mode = self._get_mode_for_button_at(left_tip)
        elif left_state == FingerState.HOVERING:
            caption = self._get_caption_for_hovered_button(left_tip)
            user_pos = self._estimate_user_position(left_tip, right_tip)
            self._render_caption(caption, user_pos)
            
        # 2. Handle Surface Menu (Dominant hand for taps)
        if right_state == FingerState.DOWN and self.dominant_prev_state == FingerState.UP:
            button = self._get_button_at(right_tip)
            if button:
                self._execute_command(button, self.non_dominant_mode)
                
        # 3. Handle SurfaceBrowser
        if self._is_surface_browser_active():
            self._update_surface_browser(markers, right_state)
            
        # 4. Handle Model Rotation
        if self._is_model_active():
            if right_state == FingerState.DOWN:
                self._rotate_model(right_tip, right_orient)
            else:
                self._stop_rotation()
                
        self.non_dominant_state = left_state
        self.dominant_prev_state = right_state

    def _get_finger_state(self, finger_tip_pos):
        dist = self.display_surface.distance_to_surface(finger_tip_pos)
        if dist == 0:
            return FingerState.DOWN
        elif dist <= HOVER_THRESHOLD_M:
            return FingerState.HOVERING
        else:
            return FingerState.UP

    def _rotate_model(self, finger_tip, finger_orientation):
        # Source does not specify exact mapping formulas [G]
        stick_vector = self._subtract(finger_tip, self.model_center)
        drag_movement = self._subtract(finger_tip, self.prev_finger_pos) if self.prev_finger_pos else [0, 0, 0]
        twist_angle = self._calculate_twist_angle(finger_orientation, self.prev_finger_orient) if self.prev_finger_orient else 0.0
        
        # Apply 2 DoF rotation from drag, then 3rd DoF from twist
        self.model_rotation = self._apply_2d_rotation(self.model_rotation, drag_movement, stick_vector)
        self.model_rotation = self._apply_3d_rotation(self.model_rotation, twist_angle, stick_vector)
        
        self.prev_finger_pos = finger_tip
        self.prev_finger_orient = finger_orientation

    def _update_surface_browser(self, markers, dominant_state):
        # Rotate pages if non-dominant finger scrubs
        if self.non_dominant_state == FingerState.DOWN:
            scrub_vector = self._get_scrub_vector(markers['non_dominant_index_tip'])
            self.surface_browser.rotate_pages(scrub_vector)
            
        # Select/Deselect
        if dominant_state == FingerState.DOWN:
            cursor_pos = self._subtract(markers['dominant_index_tip'], OFFSET_BELOW_FINGER)
            object_under_cursor = self.surface_browser.get_object_at(cursor_pos)
            if object_under_cursor:
                self.selected_object = object_under_cursor
                self._render_cursor(cursor_pos, shape="arrow")
        else:
            self.selected_object = None
            self._render_cursor(None)
            
        # Move/Copy/Delete if selected
        if self.selected_object and dominant_state == FingerState.DOWN:
            drag_vector = self._get_drag_vector(markers['dominant_index_tip'])
            if self._is_in_trash_area(drag_vector):
                self.surface_browser.delete(self.selected_object)
            else:
                self.surface_browser.move_or_copy(self.selected_object, drag_vector)

    # Standard math/vector operations assumed or implemented inline
    def _subtract(self, a, b): return [a[i] - b[i] for i in range(3)]
    def _estimate_user_position(self, left, right): return [(left[i] + right[i]) / 2 for i in range(3)]
    def _calculate_twist_angle(self, curr, prev): return 0.0  # Standard orientation delta calculation [G]
    def _apply_2d_rotation(self, mat, drag, stick): return mat  # Standard stick-perpendicular rotation [G]
    def _apply_3d_rotation(self, mat, angle, axis): return mat  # Standard axis-angle rotation [G]
```

**Parameters:**
*   Hover threshold: 6 cm [S1].
*   Gap between display volume and enclosure: 3–10 cm [S1].
*   Tracking rate: 120 Hz [S1].
*   Display refresh rate: 24 Hz [S1].

**Edge Cases and Pitfalls:**
*   **Coordinate System:** The hemispheric display lacks inherent left-right or front-back axes [S1]. Rotation axes are defined by the display's hemispheric surface and the user's hands to avoid imposing an arbitrary global coordinate system [S1].
*   **Surface Menu Gap:** The physical gap between the display volume and enclosure requires the use of pre-printed acetate overlays for buttons, as direct touch sensitivity is cost-prohibitive [S1].

## Subtopics

### Hemispheric Rotation
A 3D rotation technique for volumetric displays where rotation is initiated by touching the display with the dominant hand's index finger [S1]. Dragging the finger across the surface rotates the model as if a stick connects the finger to the model's center, providing two degrees of freedom [S1]. Twisting the hand while the finger remains down rotates the model about the vector from the finger to the model, providing the third degree of freedom [S1]. The pitfall is that the display lacks inherent left-right or front-back axes, so rotation axes are defined by the display's hemispheric surface and the user's hands rather than global axes to avoid imposing an arbitrary coordinate system [S1].

### Deformable Membrane Input Surface
A transparent digitizer covering the volumetric display that acts as a deformable membrane to detect multiple pressure points for gestures like pinching, stretching, and pushing [S2]. It is used in research systems such as the Haptic Lens and deformable cube [S2].

### Touch-Based Ring Controllers
Using touch-based controllers placed in continuous rings around the display to provide input surfaces that conform to the display's geometry [S2].

## Operating characteristics
*   **Time Complexity:** Real-time interaction, dependent on tracking system latency (120 Hz) and display refresh rate (24 Hz) [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The system was demonstrated on a 10" spherical volumetric display with 116 million voxels, driven by a 2 GHz Pentium4 computer [S1].
*   **Strengths:** Allows users to walk around the display and interact from all directions; supports natural gestural input; provides context-sensitive feedback (dynamic captions) [S1].
*   **Limitations:** Requires motion capture hardware (Vicon system with 4 cameras); limited by the 3–10 cm gap between display and enclosure for direct touch simulation; rotation axes are constrained by the hemispheric geometry [S1].
*   **When to use:** When interacting with 3D volumetric displays where natural, multi-directional interaction is desired and motion capture infrastructure is available [S1].

## Background
Originated in the paper "Multi-finger gestural interaction with 3d volumetric displays" [S1]. The system was designed to exploit the unique properties of volumetric displays, which allow users to view and interact with 3D scenes from any direction, unlike head-tracked displays with limited fields of view [S1]. It was implemented using an Actuality Systems volumetric display and a Vicon motion tracking system [S1].

## Sources
[S1] Multi-finger gestural interaction with 3d volumetric displays, https://doi.org/10.1145/1029632.1029644, fetched 2026-10-28
[S2] User interfaces for volumetric displays, https://doi.org/10.1109/2.910892, fetched 2026-10-26
