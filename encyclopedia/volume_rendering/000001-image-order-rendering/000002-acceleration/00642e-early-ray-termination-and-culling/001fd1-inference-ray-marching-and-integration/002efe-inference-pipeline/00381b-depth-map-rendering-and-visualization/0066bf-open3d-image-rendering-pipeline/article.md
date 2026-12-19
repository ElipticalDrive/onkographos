# Open3D Image Rendering Pipeline

Also called: Open3D Geometry Image Conversion, Open3D Visualization Pipeline

## Overview
This method converts rendering results (depth, opacity, ellipsoid, or RGB) to Open3D geometry images for visualization, handling different modalities via UI checkboxes [S1, unofficial]. It builds on [Depth Map Rendering and Visualization](8160-depth-map-rendering-and-visualization.md) and differs from siblings like [4DGS Rendering Pipeline](16175-4dgs-rendering-pipeline.md) by routing scalar outputs through `imgviz.depth2rgb` and using a custom OpenGL context for ellipsoid rasterization [S1, unofficial].

## How it works
**Inputs:**
- `results`: Dictionary containing rendering tensors (`depth`, `opacity`, or RGB) [S1, unofficial].
- `current_cam`: Camera object with `FoVy` and `get_view_matrix()` [S1, unofficial].
- `gaussian_cur`: Gaussian model instance with `get_xyz`, `get_opacity`, `get_scaling`, `get_rotation`, `get_features` [S1, unofficial].
- `self`: State object holding `g_renderer`, `g_camera`, `window`, `window_gl`, `widget3d_width_ratio`, and checkbox flags `depth_chbox`, `opacity_chbox`, `ellipsoid_chbox` [S1, unofficial].

**Outputs:**
- Open3D `Image` objects containing the processed modality [S1, unofficial].

**Data Structures:**
- **Gaussian Attributes (OpenGL Upload):** `xyz` (positions), `opacity` (scalar), `scale` (scaling), `rot` (quaternions), `sh` (Spherical Harmonics coefficients, specifically `[:, 0, :]`) [S1, unofficial].

**Steps:**
1. Check active checkboxes (`depth`, `opacity`, `ellipsoid`) [S1, unofficial]. If none are active, default to RGB processing [S1, unofficial].
2. Depth: Extract `results["depth"]`, detach from the computation graph, move to CPU, and convert to a NumPy array [S1, unofficial]. Compute `max_depth = np.max(depth)` [S1, unofficial]. Normalize to RGB using `imgviz.depth2rgb(depth, min_value=0.1, max_value=max_depth, colormap="jet")` [S1, unofficial]. Convert to a PyTorch tensor, permute dimensions from $(H, W, 3)$ to $(3, H, W)$, cast to float then byte, permute back to $(H, W, 3)$, make contiguous, and create an Open3D `Image` [S1, unofficial].
3. Opacity: Extract `results["opacity"]`, detach, move to CPU, and convert to NumPy [S1, unofficial]. Compute `max_opacity = np.max(opacity)` [S1, unofficial]. Normalize using `imgviz.depth2rgb(opacity, min_value=0.0, max_value=max_opacity, colormap="jet")` [S1, unofficial]. Convert to a PyTorch tensor, permute dimensions from $(H, W, 3)$ to $(3, H, W)$, cast to float then byte, permute back to $(H, W, 3)$, make contiguous, and create an Open3D `Image` [S1, unofficial].
4. Ellipsoid: Poll GLFW events and clear color, depth, and stencil buffers [S1, unofficial]. Adjust window width using `self.window.size.width * self.widget3d_width_ratio` [S1, unofficial]. Set `self.g_camera.fovy` from `current_cam.FoVy`, update resolution, and set renderer resolution [S1, unofficial]. Compute the camera frustum by inverting the view matrix, applying a coordinate transformation matrix `cv_gl`, and extracting eye, center, and up vectors [S1, unofficial]. Assign `self.gaussians_gl.xyz`, `opacity`, `scale`, `rot` from `gaussian_cur` attributes as CPU NumPy arrays, and assign `self.gaussians_gl.sh` from `gaussian_cur.get_features.cpu().numpy()[:, 0, :]` [S1, unofficial]. Update renderer state, call `self.g_renderer.sort_and_update(self.g_camera)`, and draw [S1, unofficial]. Read pixels with `glReadPixels`, convert to a NumPy array of shape $(H, W, 3)$, flip vertically using `cv2.flip(img, 0, img)` to correct the OpenGL bottom-left origin, and create an Open3D `Image` [S1, unofficial].
5. RGB: Clamp the RGB tensor to $[0, 1]$, scale to $[0, 255]$, permute to $(H, W, 3)$, and convert to an Open3D `Image` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
import imgviz
import cv2
import open3d as o3d
import glfw
import OpenGL.GL as gl

# Standard coordinate conversion matrix from OpenCV to OpenGL [G]
CV_GL_MATRIX = np.array([
    [1, 0, 0, 0],
    [0, -1, 0, 0],
    [0, 0, -1, 0],
    [0, 0, 0, 1]
], dtype=np.float32)

def create_frustum(view_matrix):
    """Extract camera eye, center, and up vectors from a view matrix [G]."""
    inv_mat = np.linalg.inv(view_matrix)
    eye = inv_mat[:3, 3]
    center = eye + inv_mat[:3, :3] @ np.array([0, 0, -1])
    up = inv_mat[:3, :3] @ np.array([0, 1, 0])
    return type('Frustum', (), {'eye': eye, 'center': center, 'up': up})()

def render_o3d_image(results, current_cam, gaussian_cur, self):
    if self.depth_chbox.checked:
        depth = results["depth"][0, :, :].detach().cpu().numpy()
        max_depth = np.max(depth)
        depth_rgb = imgviz.depth2rgb(depth, min_value=0.1, max_value=max_depth, colormap="jet")
        depth_tensor = torch.from_numpy(depth_rgb).permute(2, 0, 1).float().byte().permute(1, 2, 0).contiguous()
        return o3d.geometry.Image(depth_tensor.numpy())

    elif self.opacity_chbox.checked:
        opacity = results["opacity"][0, :, :].detach().cpu().numpy()
        max_opacity = np.max(opacity)
        opacity_rgb = imgviz.depth2rgb(opacity, min_value=0.0, max_value=max_opacity, colormap="jet")
        opacity_tensor = torch.from_numpy(opacity_rgb).permute(2, 0, 1).float().byte().permute(1, 2, 0).contiguous()
        return o3d.geometry.Image(opacity_tensor.numpy())

    elif self.ellipsoid_chbox.checked:
        if gaussian_cur is None:
            return None
        glfw.poll_events()
        gl.glClearColor(0, 0, 0, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT | gl.GL_STENCIL_BUFFER_BIT)
        w = int(self.window.size.width * self.widget3d_width_ratio)
        h = self.window.size.height
        glfw.set_window_size(self.window_gl, w, h)
        self.g_camera.fovy = current_cam.FoVy
        self.g_camera.update_resolution(h, w)
        self.g_renderer.set_render_reso(w, h)
        inv_view = np.linalg.inv(CV_GL_MATRIX @ current_cam.get_view_matrix())
        frustum = create_frustum(inv_view)
        self.g_camera.position = frustum.eye.astype(np.float32)
        self.g_camera.target = frustum.center.astype(np.float32)
        self.g_camera.up = frustum.up.astype(np.float32)
        self.gaussians_gl.xyz = gaussian_cur.get_xyz.cpu().numpy()
        self.gaussians_gl.opacity = gaussian_cur.get_opacity.cpu().numpy()
        self.gaussians_gl.scale = gaussian_cur.get_scaling.cpu().numpy()
        self.gaussians_gl.rot = gaussian_cur.get_rotation.cpu().numpy()
        self.gaussians_gl.sh = gaussian_cur.get_features.cpu().numpy()[:, 0, :]
        self.update_activated_renderer_state(self.gaussians_gl)
        self.g_renderer.sort_and_update(self.g_camera)
        width, height = glfw.get_framebuffer_size(self.window_gl)
        self.g_renderer.draw()
        bufferdata = gl.glReadPixels(0, 0, width, height, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
        img = np.frombuffer(bufferdata, dtype=np.uint8).reshape((height, width, 3))
        img = cv2.flip(img, 0)
        return o3d.geometry.Image(img)

    else:
        rgb = results["rgb"].detach().cpu().numpy()
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb_uint8 = (rgb * 255).astype(np.uint8)
        # Ensure shape is (H, W, 3) as per evidence
        if rgb_uint8.ndim == 4:
            rgb_uint8 = rgb_uint8.transpose(0, 2, 3, 1)
        return o3d.geometry.Image(rgb_uint8)
```

**Parameters:**
- `min_value` for depth normalization: `0.1` [S1, unofficial].
- `min_value` for opacity normalization: `0.0` [S1, unofficial].
- `colormap`: `"jet"` [S1, unofficial].

**Edge Cases and Pitfalls:**
- OpenGL framebuffer read returns images with a bottom-left origin; failing to flip vertically results in an inverted image [S1, unofficial].
- Depth normalization uses a hardcoded `min_value=0.1`, which clips depth values closer than 0.1 units [S1, unofficial].
- Ellipsoid rendering only uploads the 0th-degree Spherical Harmonics coefficients (`[:, 0, :]`), ignoring higher-order color variations [S1, unofficial].

## Operating characteristics
- Time complexity: Depth and opacity rendering perform $O(H \times W)$ normalization and permutation [S1, unofficial]. Ellipsoid rendering is dominated by the OpenGL rasterization pass and Gaussian sorting, which scales with the number of Gaussians and resolution [S1, unofficial].
- Memory complexity: Requires CPU storage for detached tensors and NumPy arrays, plus an OpenGL framebuffer of size $O(H \times W)$ for pixel reads [S1, unofficial].
- Strengths: Direct conversion to Open3D geometry images; supports multiple visualization modalities via UI flags [S1, unofficial].
- Limitations: Requires an active OpenGL context and GLFW window management, complicating headless execution [S1, unofficial].
- When to use: Interactive visualization of Gaussian Splatting outputs in Open3D [S1, unofficial].

## Background
Origin: Implemented in the MonoGS repository [S1, unofficial].
History: Developed to provide a flexible visualization interface for different Gaussian attributes (depth, opacity, ellipsoids) within a single rendering pipeline [S1, unofficial].
Usage: Used in 3D computer vision applications requiring real-time or interactive inspection of Gaussian Splatting representations [S1, unofficial].

## Sources
[S1] muskie82/MonoGS, https://github.com/muskie82/MonoGS, fetched 2026-10-27 (unofficial)
