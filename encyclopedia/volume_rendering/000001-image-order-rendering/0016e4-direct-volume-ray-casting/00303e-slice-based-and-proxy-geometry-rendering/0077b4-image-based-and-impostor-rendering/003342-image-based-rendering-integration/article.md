# Image-based rendering integration

Also called: Image-Based Rendering with Impostors, Impostor rendering

## Overview
This method integrates volume rendering into a polygonal virtual environment by treating rendered volume images as image-based primitives (impostors) within the scene [S1, unofficial]. It solves the problem of combining high-fidelity volume visualization with interactive polygonal environments by decoupling the expensive volume rendering computation from the real-time scene graph update loop [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** A volume dataset stored on a server and user viewing directions for both eyes derived from a head-tracker [S1, unofficial].
*   **Outputs:** Two stereo texture images, one per eye, mapped onto two quads in the client's polygonal scene [S1, unofficial].

**Data Structures**
*   **Impostor:** A geometric primitive consisting of a single quad [S1, unofficial].
*   **State:** The impostor maintains a center position and a surface normal vector that is updated to face the respective eye [S1, unofficial].
*   **Texture:** The rendered volume image is mapped as a 2D texture onto the quad [S1, unofficial].

**Steps**
1.  **Server Setup:** A dedicated server, typically a fast PC with sufficient memory, loads the volume dataset [S1, unofficial].
2.  **Client Request:** The client application detects user movement via a head-tracker and sends the current viewing directions for both eyes to the server via a LAN [S1, unofficial].
3.  **Volume Rendering:** The server renders the volume data for the two requested viewing directions, with performance depending on the rendering mode [S1, unofficial].
4.  **Image Transmission:** The server sends the two resulting images back to the client [S1, unofficial].
5.  **Impostor Update:** The client receives the rendered images and assigns them to two quads acting as impostors, one for each stereoscopic view [S1, unofficial].
6.  **Orientation:** Each quad is rotated around its center so that its surface normal always faces the respective eye of the user [S1, unofficial].
7.  **Rendering:** The images are applied as textures to the quads, and their size remains constant because normal perspective rendering handles the scaling [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import threading
import queue

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/length, v[1]/length, v[2]/length)

def render_volume(volume_data, view_direction):
    # Sources do not specify the internal volume rendering algorithm.
    return [[0.0 for _ in range(128)] for _ in range(128)]

class Impostor:
    def __init__(self, center):
        self.center = center
        self.normal = (0, 0, 1)
        self.texture = None
        self.quad = [(0,0), (1,0), (1,1), (0,1)]

    def update_orientation(self, eye_pos):
        direction = normalize((eye_pos[0]-self.center[0], eye_pos[1]-self.center[1], eye_pos[2]-self.center[2]))
        self.normal = direction
        # Standard graphics operation: rotates quad vertices around center so normal faces eye_pos.

    def receive_image(self, image_data):
        self.texture = image_data

    def render(self, eye_pos):
        self.update_orientation(eye_pos)
        # Standard graphics pipeline: binds texture to quad and draws with perspective projection.

def background_render_thread(volume_data, request_queue, image_queue):
    while True:
        if not request_queue.empty():
            left_dir, right_dir = request_queue.get()
            img_l = render_volume(volume_data, left_dir)
            img_r = render_volume(volume_data, right_dir)
            image_queue.put((img_l, img_r))

def main_loop():
    volume_data = "loaded_volume_dataset"
    impostor_left = Impostor((0, 0, 0))
    impostor_right = Impostor((0, 0, 0))
    request_queue = queue.Queue()
    image_queue = queue.Queue()

    thread = threading.Thread(target=background_render_thread, args=(volume_data, request_queue, image_queue), daemon=True)
    thread.start()

    while True:
        eye_pos_left = (0.0, 0.0, 0.0)
        eye_pos_right = (0.0, 0.0, 0.0)
        user_moved = True

        if user_moved:
            left_dir = normalize((eye_pos_left[0]-impostor_left.center[0], eye_pos_left[1]-impostor_left.center[1], eye_pos_left[2]-impostor_left.center[2]))
            right_dir = normalize((eye_pos_right[0]-impostor_right.center[0], eye_pos_right[1]-impostor_right.center[1], eye_pos_right[2]-impostor_right.center[2]))
            request_queue.put((left_dir, right_dir))

        # Standard graphics operation: render the base polygonal virtual environment.

        if impostor_left.texture is not None:
            impostor_left.render(eye_pos_left)
        if impostor_right.texture is not None:
            impostor_right.render(eye_pos_right)

        if not image_queue.empty():
            img_l, img_r = image_queue.get()
            impostor_left.receive_image(img_l)
            impostor_right.receive_image(img_r)
```

**Parameters**
*   **Volume Resolution:** 128^3 or 256^3 [S1, unofficial].
*   **Rendering Modes:** Surface shaded, maximum intensity projection, non-photorealistic [S1, unofficial].
*   **Network:** LAN connection between server and client [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Network Delay:** Network delay is the primary problem besides rendering rate, causing delayed responses when manipulating the volume data [S1, unofficial].
*   **Discontinuity:** Decoupling image updates from impostor display causes visible artifacts when turning the volume object quickly [S1, unofficial].
*   **Freezing:** Without asynchronous background threading, the virtual environment would freeze during the rendering time, which ranges from 20ms to 500ms [S1, unofficial].

## Operating characteristics
*   **Performance:** Interactive frame rates for stereo pairs reach up to 25fps for a 128^3 resolution or approximately 11fps for 256^3, depending on complexity and rendering modes [S1, unofficial].
*   **Environment Performance:** The virtual environment itself runs independently at 60fps [S1, unofficial].
*   **Update Time:** The update process takes between 20ms and 500ms depending on dataset complexity and rendering mode [S1, unofficial].
*   **Strengths:** Seamless integration of volume and polygonal rendering, flexibility via distributed architecture, and real-time graphical feedback for 3D selection and clipping [S1, unofficial].
*   **Limitations:** Network lag causes delayed response, visual discontinuity during rapid rotation, and server memory dependency for volume datasets [S1, unofficial].
*   **When to use:** This method is suitable when integrating volume data into a larger polygonal virtual environment with stereoscopic display and 6DoF interaction is required and network latency is acceptable [S1, unofficial].
*   **When not to use:** It should not be used when real-time, lag-free interaction with the volume data is critical or when network bandwidth is insufficient for timely image transfer [S1, unofficial].

## Background
This method was developed by A.L. Fuhrmann et al. and presented at Eurographics 2005 [S1, unofficial]. It builds on previous VR techniques employed in visualization settings and uses the Real Time Volume Rendering Library and the Studierstube virtual environment [S1, unofficial]. The approach distributes volume rendering to a separate server to add flexibility and scalability to the system [S1, unofficial].

## Sources
[S1] Distributed Software-Based Volume Visualization in a Virtual Environment, https://doi.org/10.2312/egve/ipt_egve2005/129-140, fetched 2026-10-26 (unofficial)
