# Cinematic Camera Metaphor
Also called: Eyeball-in-Hand Metaphor, Flying Vehicle Metaphor, StyleCam, Unicam, cinematic camera

## Overview
The Cinematic Camera Metaphor is a navigation technique for non-immersive 3D environments where user input manipulates the position of a virtual camera to control the user's viewpoint [S1, unofficial]. It enables standard camera operations such as tumbling, tracking, and dollying [S1, unofficial]. It is distinguished from the Scene-in-Hand Metaphor by moving the camera rather than the world, and from the Flying Vehicle Metaphor by mapping input directly to camera state rather than vehicle velocity [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Mouse movements, modifier keys, or 6DoF input device position/orientation [S1, unofficial].
- **Output:** Updated virtual camera position and orientation (viewpoint) [S1, unofficial].

**Data Structures:**
The virtual camera state consists of:
- `position`: 3D vector $(x, y, z)$ representing the camera location in the scene [S1, unofficial].
- `orientation`: Defined by the parent camera model [G].

**Steps:**
1. **Input Capture:** Detect mouse movement, modifier key presses, or 6DoF device displacement [S1, unofficial].
2. **Mapping Mode Selection:** Choose between absolute or relative mapping [S1, unofficial].
   - **Absolute Mapping:** Map the input device position directly to the eyeball position for continuous control [S1, unofficial].
   - **Relative Mapping:** Update the viewpoint only when a button is depressed, allowing for ratcheting [S1, unofficial].
3. **Camera Update:**
   - If using mouse/keys: Translate gestures into tumbling, tracking, or dollying motions [S1, unofficial].
   - If using 6DoF device: Map device position to eyeball position, or control the spatial and angular velocity of a virtual vehicle to move throughout the scene [S1, unofficial].
4. **Rendering:** Project the updated viewpoint onto the viewing display [S1, unofficial].

**Pitfalls:**
- Relative mapping destroys the user's mental model of a fixed invisible scene, causing confusion [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_cinematic_camera(input_device, camera_state, mode='absolute'):
    """
    Update camera state based on input device and mapping mode.
    Args:
        input_device: Object with .position (vec3), .orientation (vec3/quat), .button_depressed (bool), .previous_position (vec3), .previous_orientation (vec3/quat).
        camera_state: Object with .position (vec3), .orientation (vec3/quat).
        mode: 'absolute' or 'relative'.
    Returns:
        Updated camera_state.
    """
    if mode == 'absolute':
        camera_state.position = input_device.position
        camera_state.orientation = input_device.orientation
    elif mode == 'relative':
        if input_device.button_depressed:
            delta_pos = input_device.position - input_device.previous_position
            delta_orient = input_device.orientation - input_device.previous_orientation
            camera_state.position += delta_pos
            camera_state.orientation += delta_orient
            input_device.previous_position = input_device.position
            input_device.previous_orientation = input_device.orientation
    return camera_state
```

## Subtopics

### [Scene-in-Hand Metaphor](11305-scene-in-hand-metaphor.md)
The Scene-in-Hand Metaphor is a navigation technique where the three-dimensional world moves in correspondence with a six degree-of-freedom (6DoF) input device. It is particularly useful for changing viewpoints in hierarchical scenes.

## Operating characteristics
- **Strengths:** Allows precise control over camera position and orientation using standard input devices [S1, unofficial]. Supports tailored camera paths for specific viewing needs [S1, unofficial].
- **Limitations:** Relative mapping can confuse users by breaking the mental model of a static scene [S1, unofficial].
- **Usage:** Implemented in Unicam (mouse + single button + gestures) and StyleCam (tailored camera positions/paths) [S1, unofficial].

## Background
The Cinematic Camera Metaphor was introduced for non-immersive 3D environments, such as 3D graphics and animation programs [S1, unofficial]. It is based on the work of Burtnyk et al. (2002) and Zeleznik and Forsberg (1999) [S1, unofficial]. The term "cinematic camera" refers to the ability to tumble, track, and dolly a viewpoint [S1, unofficial]. Variations include the Eyeball-in-Hand Metaphor and the Flying Vehicle Metaphor, both proposed by Ware and Osborne (1990) [S1, unofficial].

## Sources
[S1] Interaction with volumetric displays, http://hdl.handle.net/1807/16733, fetched 2026-10-26 (unofficial)
