# Perspective Slab Rendering via Texture Mapping

Also called: Cube-4/VolumePro Perspective Rendering via Slabbing

## Overview
Perspective Slab Rendering via Texture Mapping is a method for performing perspective volume rendering on hardware originally designed for parallel projection, such as the Cube-4/VolumePro architecture [S1, unofficial]. It solves the problem of perspective distortion in volume data by partitioning the volume into slabs and using graphics card texture mapping to handle the perspective scaling of each slab individually [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset, a perspective camera definition, and a partitioning strategy for slabs [S1, unofficial].
*   **Output:** A final composited image in the framebuffer [S1, unofficial].

**Data Structures:**
*   **Slab:** A subset of volume slices aligned either along a major volume axis or parallel to the image plane [S1, unofficial].
*   **Slab Image:** A 2D RGB image rendered from the slab data [S1, unofficial].
*   **Geometry Plane:** A polygon used to map the slab image onto the screen [S1, unofficial].

**Steps:**
1.  **Partition Volume:** Divide the volume into slabs of slices aligned either along a major volume axis or parallel to the image plane [S1, unofficial].
2.  **Render Slab Images:** For each slab, compute the RGB slab image [S1, unofficial].
3.  **Perspective Scaling via Texture Mapping:** Map each computed slab image onto a geometry plane using the graphics card's texture mapping unit to handle the perspective scaling required for that specific slab [S1, unofficial].
4.  **Depth Positioning:** Set the depth position of each slab's geometry plane to the center of the slab it represents [S1, unofficial].
5.  **Compositing:** Draw the slab images from back to front and blend them into the framebuffer using channel compositing [S1, unofficial].

**Parameters:**
*   **Slab Thickness:** Determines the number of slabs; a large number of thin slabs are required when perspective distortion is great [S1, unofficial].
*   **Number of Planes (for artifact elimination):** The number of geometric planes used to map a single slab image to reduce artifacts at oblique angles [S1, unofficial].

**Pitfalls:**
*   **Perspective Distortion:** If slabs are too thick, significant perspective distortion artifacts occur, especially at oblique viewing angles [S1, unofficial].
*   **Fill Rate:** Using multiple planes for artifact elimination increases texture mapping fill rate on the geometry processing side [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def perspective_slab_rendering(volume, camera, slab_thickness, width, height):
    # 1. Partition volume into slabs aligned along a major axis or parallel to image plane
    slabs = []
    num_slices = volume.shape[2]
    for i in range(0, num_slices, slab_thickness):
        end = min(i + slab_thickness, num_slices)
        slabs.append({'start': i, 'end': end, 'center': (i + end) / 2.0})

    # 2. Sort slabs back-to-front relative to camera
    slabs.sort(key=lambda s: s['center'], reverse=True)

    # 3. Initialize framebuffer
    framebuffer = [0.0] * (width * height * 4)

    for slab in slabs:
        # 4. Render slab image (hardware-specific volume rendering step)
        slab_image = volume[slab['start']:slab['end']].render_2d()

        # 5. Set depth position to center of slab
        plane_depth = slab['center']

        # 6. Compute geometry plane vertices at slab depth
        plane_vertices = [camera.project(x, y, plane_depth) for x, y in camera.frustum_corners]

        # 7. Apply perspective scaling via texture mapping
        mapped_image = rasterize_perspective(slab_image, plane_vertices)

        # 8. Composite into framebuffer using channel compositing
        framebuffer = over_composite(framebuffer, mapped_image)

    return framebuffer

def rasterize_perspective(image, vertices):
    # Standard graphics pipeline: apply perspective division to vertices,
    # then rasterize image texture onto resulting screen quad
    return rasterize(image, vertices, perspective_division=True)

def over_composite(fb, img):
    # Alpha compositing: C = C_src * alpha_src + C_dst * (1 - alpha_src)
    for i in range(0, len(fb), 4):
        alpha = img[i + 3]
        fb[i] = img[i] * alpha + fb[i] * (1.0 - alpha)
        fb[i+1] = img[i+1] * alpha + fb[i+1] * (1.0 - alpha)
        fb[i+2] = img[i+2] * alpha + fb[i+2] * (1.0 - alpha)
    return fb
```

## Subtopics

### Slab Artifacts Elimination via Multi-Plane Texture Mapping
A method to eliminate artifacts caused by viewing slabs at oblique angles (where adjacent slabs project more than one pixel apart) by texture mapping the slab image onto multiple geometric planes, without increasing the burden on the volume rendering hardware [S1, unofficial]. It reduces the values of the computed RGB slab image and modifies the values of the slab polygon during texture mapping to compensate for the reduced image values [S1, unofficial]. The tradeoffs are evaluated based on ultimate frame rate to determine both slab thickness and the number of planes for texture mapping [S1, unofficial]. This technique increases texture mapping fill rate on the geometry processing side, but is only used when slabs are more oblique so that slab images project to smaller areas on the screen [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The system evaluates tradeoffs based on ultimate frame rate to determine both slab thickness and the number of planes for texture mapping [S1, unofficial]. It is designed to avoid increasing the burden on Cube-4/VolumePro hardware [S1, unofficial].
*   **Strengths:** Enables perspective rendering on parallel projection hardware; leverages hardware texture mapping for efficiency [S1, unofficial].
*   **Limitations:** Requires many thin slabs when perspective distortion is great [S1, unofficial]. Multi-plane mapping increases texture mapping fill rate on the geometry processing side [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
This method is associated with the Cube-4/VolumePro hardware and the CTK software framework [S1, unofficial]. It was developed to enable perspective volume rendering on hardware originally designed for parallel projection, replacing the default parallel camera with a perspective camera node [S1, unofficial].

## Sources
[S1] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
