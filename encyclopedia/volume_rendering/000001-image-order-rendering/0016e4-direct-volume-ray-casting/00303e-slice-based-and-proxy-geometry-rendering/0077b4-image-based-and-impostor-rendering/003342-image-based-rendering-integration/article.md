# Image-based rendering integration
Also called: Image-Based Rendering with Impostors, Impostor rendering

## Overview
This method integrates volume rendering into a polygonal virtual environment by treating rendered volume images as image-based primitives (impostors) within the polygonal scene [S1, unofficial]. It solves the problem of maintaining interactive frame rates for complex volume data sets in distributed virtual environments by decoupling the heavy volume rendering computation from the client-side display loop [S1, unofficial]. Unlike direct ray casting, it relies on pre-rendered 2D images mapped onto geometric proxies, allowing the virtual environment to continue updating smoothly even during long server-side rendering times [S1, unofficial].

## How it works
The method operates in a distributed client-server architecture where the server handles volume rendering and the client handles polygonal scene integration.

**Inputs and Outputs:**
*   **Input:** 3D volume data set on the server; user viewing directions (left and right eye) and head-tracker updates on the client [S1, unofficial].
*   **Output:** Stereo pair of 2D RGBA images sent to the client; textured quads rendered in the client's polygonal scene [S1, unofficial].

**Data Structures:**
*   **Impostor:** A geometric quad (two triangles) used as a proxy for the volume object [S1, unofficial].
*   **Texture:** The 2D RGBA image received from the server, mapped to the impostor quad [S1, unofficial].
*   **Orientation:** The impostor quad is rotated around its center so its surface normal always faces the respective eye of the user [S1, unofficial].

**Steps:**
1.  **Server Setup:** A fast PC with sufficient memory for the volume data sets acts as the rendering server [S1, unofficial].
2.  **Client Request:** The client (e.g., a Studierstube application) sends two viewing directions (one for each eye) to the server via a LAN [S1, unofficial].
3.  **Volume Rendering:** The server renders the volume data for the requested directions using a standard volume rendering algorithm (e.g., surface shaded, maximum intensity projection, or non-photorealistic modes) [S1, unofficial].
4.  **Image Transmission:** The server sends the resulting stereo pair of images to the client [S1, unofficial].
5.  **Impostor Update:** The client receives the images and maps them as textures onto two impostor quads [S1, unofficial].
6.  **Orientation Adjustment:** The impostor quads are rotated around their center so their surface normal always faces the respective eye of the user [S1, unofficial].
7.  **Integration:** The textured quads are integrated into the polygonal renderings of the virtual environment as image-based primitives [S1, unofficial].
8.  **Asynchronous Update:** The update process happens asynchronously in a background thread to prevent the virtual environment from freezing during the rendering time [S1, unofficial].

**Formulas:**
Let $c$ be the quad center, $e$ be the eye position, and $n_0 = (0,0,1)$ be the initial quad normal. The rotation aligns $n_0$ with the normalized direction vector $d = \frac{e - c}{\|e - c\|}$ [G].

**Parameters:**
*   **Rendering Modes:** Surface shaded, maximum intensity projection, non-photorealistic [S1, unofficial].
*   **Update Frequency:** Depends on user movement and head-tracker updates [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Network Delay:** Network lag can result in a delayed response when manipulating the volume data [S1, unofficial].
*   **Quick Rotation:** Turning the volume object quickly exposes the disadvantage of decoupling between image update and impostor display, as the static impostor may not reflect the new view immediately [S1, unofficial].
*   **Freezing:** Without asynchronous updates, the virtual environment would freeze during the rendering time [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import threading

# Standard vector operations
def vec_sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def vec_norm(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else (0, 0, 0)

# Define quad geometry
quad_left = {"center": (0, 0, 0), "vertices": [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]}
quad_right = {"center": (0, 0, 0), "vertices": [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]}

# Standard volume rendering (back-to-front compositing) [G]
def render_volume(volume_data, view_direction):
    # Standard ray-marching or texture-based volume rendering
    # Returns a 2D RGBA image
    pass

# Standard network request [G]
def send_request_to_server(server_addr, dir_left, dir_right):
    # Sends directions via LAN, receives stereo RGBA images
    pass

# Standard head tracker polling [G]
class HeadTracker:
    def get_eye_positions(self):
        # Returns (left_eye_pos, right_eye_pos) from hardware
        return ((0, 0, 0), (0, 0, 0))

# Standard polygonal scene rendering [G]
def render_polygonal_scene():
    # Renders the base virtual environment
    pass

# Standard quad rasterization with texture [G]
def render_quad_with_texture(quad, texture):
    # Projects quad to screen, applies texture mapping
    pass

class Client:
    def __init__(self, server_address):
        self.server = server_address
        self.impostors = [quad_left, quad_right]
        self.textures = [None, None]
        self.tracker = HeadTracker()
        self.running = True

    def update_loop(self):
        while self.running:
            left_pos, right_pos = self.tracker.get_eye_positions()
            # Calculate viewing directions from eye positions to scene center
            view_dir_left = vec_norm(vec_sub((0, 0, 0), left_pos))
            view_dir_right = vec_norm(vec_sub((0, 0, 0), right_pos))

            # Request new volume renderings
            images = send_request_to_server(self.server, view_dir_left, view_dir_right)
            if images:
                self.textures[0] = images[0]
                self.textures[1] = images[1]

            # Update impostor orientation: rotate around center so normal faces eye
            for i, pos in enumerate([left_pos, right_pos]):
                center = self.impostors[i]["center"]
                direction = vec_norm(vec_sub(pos, center))
                # Compute rotation matrix to align quad normal (0,0,1) with direction
                self.impostors[i]["rotation"] = direction

            # Render scene
            render_polygonal_scene()
            for i, quad in enumerate(self.impostors):
                if self.textures[i]:
                    render_quad_with_texture(quad, self.textures[i])

    def start_async_update(self):
        self.thread = threading.Thread(target=self.update_loop)
        self.thread.start()
```

## Operating characteristics
*   **Performance:** Interactive frame (stereo pair) rates reach up to 25fps for a resolution of $128^3$ or approximately 11fps for $256^3$, depending on complexity and rendering modes [S1, unofficial].
*   **Virtual Environment Performance:** The virtual environment itself delivers independently at 60fps [S1, unofficial].
*   **Rendering Time:** The update time can vary from 20ms up to 500ms, depending on the complexity of the volume data set and the rendering mode [S1, unofficial].
*   **Strengths:** Decoupling between image update and impostor display prevents the virtual environment from freezing, allowing smooth interaction and graphical feedback during long rendering times [S1, unofficial].
*   **Limitations:** Network delay (lag) can result in delayed response when manipulating the volume data [S1, unofficial]. Turning the volume object quickly can expose the disadvantage of decoupling between image update and impostor display [S1, unofficial].
*   **When to use:** The method is used when integrating volume rendering into a polygonal virtual environment with distributed computing resources, and when maintaining interactive frame rates for the overall environment is critical [S1, unofficial].

## Background
This method was developed by A.L. Fuhrmann et al. and presented at the Eurographics Symposium on Virtual Environments (EGVE) in 2005 [S1, unofficial]. It builds on previous VR techniques employed in visualization settings [S1, unofficial]. The system uses the Real Time Volume Rendering Library (RTVR) and the Studierstube virtual environment [S1, unofficial]. It addresses the problem of integrating volume visualization into polygon-based OpenGL rendering by distributing the volume rendering to a separate server [S1, unofficial].

## Sources
[S1] Distributed Software-Based Volume Visualization in a Virtual Environment, https://doi.org/10.2312/egve/ipt_egve2005/129-140, fetched 2026-10-26 (unofficial)
