# Image-based rendering integration

Also called: Image-Based Rendering with Impostors, Impostor rendering

## Overview
This method integrates volume rendering into a polygonal virtual environment by treating rendered volume images as image-based primitives (impostors) within the scene [S1, unofficial]. It solves the problem of combining high-fidelity volume visualization with interactive polygonal environments by decoupling the expensive volume rendering computation from the real-time scene graph update loop [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Volume dataset (stored on server), user viewing directions (left and right eye vectors from head-tracker) [S1, unofficial].
*   **Outputs:** Two stereo texture images (one per eye) mapped onto two quads in the client's polygonal scene [S1, unofficial].

**Data Structures**
*   **Impostor:** A geometric primitive consisting of a single quad (two triangles) [S1, unofficial].
*   **State:** The impostor maintains a center position and a surface normal vector [S1, unofficial]. The normal is updated to face the respective eye [S1, unofficial].
*   **Texture:** The rendered volume image is mapped as a 2D texture onto the quad [S1, unofficial].

**Steps**
1.  **Server Setup:** A dedicated server (fast PC with sufficient memory) loads the volume dataset [S1, unofficial].
2.  **Client Request:** The client (Studierstube application) detects user movement via a head-tracker [S1, unofficial]. It sends the current viewing directions for both eyes to the server via a LAN [S1, unofficial].
3.  **Volume Rendering:** The server renders the volume data for the two requested viewing directions [S1, unofficial]. The rendering mode (e.g., surface shaded, maximum intensity projection, non-photorealistic) affects performance [S1, unofficial].
4.  **Image Transmission:** The server sends the two resulting images back to the client [S1, unofficial].
5.  **Impostor Update:** The client receives the images [S1, unofficial]. Two quads act as impostors, one for each stereoscopic view [S1, unofficial].
6.  **Orientation:** Each quad is rotated around its center so that its surface normal always faces the respective eye of the user [S1, unofficial].
7.  **Rendering:** The images are applied as textures to the quads [S1, unofficial]. The size of the impostors does not have to be varied, since normal perspective rendering of the quads takes place afterwards [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import threading

def normalize(v):
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/length, v[1]/length, v[2]/length)

def align_quad_to_normal(quad_vertices, center, normal):
    # [G] Standard graphics operation: compute rotation matrix that aligns local Z-axis with normal,
    # then apply to quad vertices around center.
    return [rotate_vertex(v, center, normal) for v in quad_vertices]

def render_volume(volume_data, view_direction):
    # Software-based volume rendering for a given direction
    return [0] * 128 * 128

class Impostor:
    def __init__(self, center):
        self.center = center
        self.normal = (0, 0, 1)
        self.texture = None
        self.quad = [(0,0), (1,0), (1,1), (0,1)]

    def update_orientation(self, eye_position):
        direction = normalize((eye_position[0]-self.center[0], eye_position[1]-self.center[1], eye_position[2]-self.center[2]))
        self.normal = direction
        self.quad = align_quad_to_normal(self.quad, self.center, self.normal)

    def receive_image(self, image_data):
        self.texture = image_data

    def render(self, eye_position):
        self.update_orientation(eye_position)
        # [G] Standard graphics pipeline: bind texture, draw quad with perspective projection
        draw_quad_with_texture(self.quad, self.texture)

def background_render_thread(volume_data, request_queue, image_queue):
    while True:
        if request_queue:
            left_dir, right_dir = request_queue.pop(0)
            img_l = render_volume(volume_data, left_dir)
            img_r = render_volume(volume_data, right_dir)
            image_queue.append((img_l, img_r))

def main_loop():
    volume_data = load_volume()
    impostor_left = Impostor((0, 0, 0))
    impostor_right = Impostor((0, 0, 0))
    request_queue = []
    image_queue = []
    
    thread = threading.Thread(target=background_render_thread, args=(volume_data, request_queue, image_queue), daemon=True)
    thread.start()

    while True:
        eye_pos_left = get_head_tracker_position(0)
        eye_pos_right = get_head_tracker_position(1)

        if has_user_moved():
            left_dir = normalize((eye_pos_left[0]-impostor_left.center[0], eye_pos_left[1]-impostor_left.center[1], eye_pos_left[2]-impostor_left.center[2]))
            right_dir = normalize((eye_pos_right[0]-impostor_right.center[0], eye_pos_right[1]-impostor_right.center[1], eye_pos_right[2]-impostor_right.center[2]))
            request_queue.append((left_dir, right_dir))

        render_polygonal_scene()

        if impostor_left.texture is not None:
            impostor_left.render(eye_pos_left)
        if impostor_right.texture is not None:
            impostor_right.render(eye_pos_right)

        if image_queue:
            img_l, img_r = image_queue.pop(0)
            impostor_left.receive_image(img_l)
            impostor_right.receive_image(img_r)
```

**Parameters**
*   **Volume Resolution:** 128^3 or 256^3 [S1, unofficial].
*   **Rendering Modes:** Surface shaded, maximum intensity projection, non-photorealistic [S1, unofficial].
*   **Network:** LAN connection between server and client [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Network Delay:** The primary problem besides rendering rate is network delay (lag), which results in delayed response when manipulating the volume data [S1, unofficial].
*   **Discontinuity:** Decoupling image update from impostor display causes visible artifacts when turning the volume object quickly, as the texture may not match the new orientation immediately [S1, unofficial].
*   **Freezing:** Without asynchronous background threading, the virtual environment would freeze during the rendering time (20ms to 500ms) [S1, unofficial].

## Operating characteristics
*   **Performance:** Interactive frame (stereo pair) rates of up to 25fps for a resolution of 128^3 or approximately 11fps for 256^3, depending on complexity and rendering modes [S1, unofficial].
*   **Environment Performance:** The virtual environment itself delivers independently of the volume rendering at 60fps [S1, unofficial].
*   **Update Time:** The update process takes between 20ms and 500ms, depending on the complexity of the volume data set and the rendering mode [S1, unofficial].
*   **Strengths:** Seamless integration of volume visualization and polygonal rendering; flexibility and scalability via distributed architecture; real-time graphical feedback for 3D selection and clipping [S1, unofficial].
*   **Limitations:** Network lag causes delayed response; visual discontinuity during rapid rotation; dependency on server memory for volume datasets [S1, unofficial].
*   **When to use:** When integrating volume data into a larger polygonal virtual environment with stereoscopic display and 6DoF interaction is required, and network latency is acceptable [S1, unofficial].
*   **When not to use:** When real-time, lag-free interaction with the volume data is critical, or when the network bandwidth is insufficient for timely image transfer [S1, unofficial].

## Background
This method was developed by A.L. Fuhrmann et al. and presented at Eurographics 2005 [S1, unofficial]. It builds on previous VR techniques employed in visualization settings [FLS97, FG98] and uses the Real Time Volume Rendering Library (RTVR) and the Studierstube virtual environment [SFH* 02] [S1, unofficial]. The approach distributes volume rendering to a separate server to add flexibility and scalability to the system [S1, unofficial].

## Sources
[S1] Distributed Software-Based Volume Visualization in a Virtual Environment, https://doi.org/10.2312/egve/ipt_egve2005/129-140, fetched 2026-10-26 (unofficial)
