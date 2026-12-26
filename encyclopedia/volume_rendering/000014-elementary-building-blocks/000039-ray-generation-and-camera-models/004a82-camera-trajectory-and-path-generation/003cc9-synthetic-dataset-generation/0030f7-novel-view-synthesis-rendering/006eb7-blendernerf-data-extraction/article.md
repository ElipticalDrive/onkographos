# BlenderNeRF Data Extraction

Also called: COS, SOF, TTC

## Overview
BlenderNeRF Data Extraction is a method for generating synthetic training and testing datasets for Neural Radiance Fields (NeRF) and 3D Gaussian Splatting directly from a Blender scene [S1, unofficial]. It solves the problem of manually exporting camera parameters and rendered images by automating the creation of `transforms_train.json` and `transforms_test.json` files alongside rendered image sequences [S1, unofficial]. It distinguishes itself from general ray generation methods by providing three specific camera trajectory strategies—Subset of Frames (SOF), Train and Test Cameras (TTC), and Camera on Sphere (COS)—tailored for different novel view synthesis scenarios, while also supporting direct export of Gaussian Splatting point clouds [S1, unofficial].

## How it works
**Inputs:**
*   A Blender scene containing a 3D model and at least one camera [S1, unofficial].
*   Scene properties: `scene.render.resolution_percentage`, `scene.render.resolution_x`, `scene.render.resolution_y`, `scene.render.pixel_aspect_x`, `scene.render.pixel_aspect_y`, `scene.frame_start`, `scene.frame_end`, `scene.frame_step`, `scene.aabb` [S1, unofficial].
*   Method-specific properties: `scene.sof_dataset_name`, `scene.ttc_dataset_name`, `scene.cos_dataset_name`, `scene.train_frame_steps`, `scene.cos_nb_frames`, `scene.ttc_nb_frames`, `scene.splats`, `scene.splats_test_dummy`, `scene.render_frames`, `scene.logs`, `scene.test_data`, `scene.train_data`, `scene.nerf` [S1, unofficial].
*   For COS: `scene.cos_location`, `scene.cos_rotation`, `scene.cos_scale`, `scene.cos_radius`, `scene.cos_lens`, `scene.cos_seed`, `scene.cos_upper_views`, `scene.cos_outwards` [S1, unofficial].

**Outputs:**
*   `transforms_train.json`: List of frame dictionaries with `file_path` and `transform_matrix` [S1, unofficial].
*   `transforms_test.json`: List of frame dictionaries with `file_path` and `transform_matrix` [S1, unofficial].
*   Rendered images (if `scene.render_frames` is true) [S1, unofficial].
*   `points3d.ply`: ASCII PLY file with vertex colors and normals (if `scene.splats` is true) [S1, unofficial].
*   Log file (if `scene.logs` is true) [S1, unofficial].

**Data Structures:**
*   `camera_intr_dict`: Dictionary with keys: `camera_angle_x` (float), `camera_angle_y` (float), `fl_x` (float), `fl_y` (float), `k1` (0.0), `k2` (0.0), `p1` (0.0), `p2` (0.0), `cx` (float), `cy` (float), `w` (float), `h` (float), `aabb_scale` (float) [S1, unofficial].
*   `frame_data`: Dictionary with keys: `file_path` (string), `transform_matrix` (list of lists of floats, 4x4) [S1, unofficial].
*   `camera_extr_dict`: List of `frame_data` dictionaries [S1, unofficial].

**Steps:**
1.  **Validation:** Check if a camera is selected. If not, abort with error [S1, unofficial]. Assert camera type is PERSP for SOF and COS [S1, unofficial]. Assert both train and test cameras are PERSP for TTC [S1, unofficial].
2.  **Intrinsics Calculation:** Call `get_camera_intrinsics` to populate `camera_intr_dict` [S1, unofficial].
    *   Calculate scale: $s = \text{scene.render.resolution\_percentage} / 100.0$ [S1, unofficial].
    *   Calculate width: $w_{px} = \text{scene.render.resolution\_x} \times s$ [S1, unofficial].
    *   Calculate height: $h_{px} = \text{scene.render.resolution\_y} \times s$ [S1, unofficial].
    *   Calculate optical center: $c_x = w_{px} / 2.0$, $c_y = h_{px} / 2.0$ [S1, unofficial].
    *   Calculate pixel aspect ratio: $p_{ar} = \text{scene.render.pixel\_aspect\_x} / \text{scene.render.pixel\_aspect\_y}$ [S1, unofficial].
    *   If sensor fit is vertical and $w_{px} \le h_{px}$:
        *   Swap angles: $\theta_x = \text{camera\_angle\_y}$, $\theta_y = \text{camera\_angle\_x}$ [S1, unofficial].
        *   Calculate focal lengths: $f_x = w_{px} / (2 \times \tan(\theta_x / 2))$, $f_y = f_x \times p_{ar}$ [S1, unofficial].
    *   Else:
        *   $\theta_x = \text{camera\_angle\_x}$, $\theta_y = \text{camera\_angle\_y}$ [S1, unofficial].
        *   $f_x = w_{px} / (2 \times \tan(\theta_x / 2))$, $f_y = h_{px} / (2 \times \tan(\theta_y / 2))$ [S1, unofficial].
    *   Set `camera_intr_dict['w'] = w_{px}`, `camera_intr_dict['h'] = h_{px}`, `camera_intr_dict['cx'] = c_x`, `camera_intr_dict['cy'] = c_y`, `camera_intr_dict['fl_x'] = f_x`, `camera_intr_dict['fl_y'] = f_y`, `camera_intr_dict['camera_angle_x'] = \theta_x`, `camera_intr_dict['camera_angle_y'] = \theta_y`, `camera_intr_dict['aabb_scale'] = \text{scene.aabb}` [S1, unofficial].
3.  **Directory Setup:** Clean output directory name (replace unsupported characters with `_`) [S1, unofficial]. Create output path [S1, unofficial].
4.  **Logging:** If `scene.logs` is true, save log file [S1, unofficial].
5.  **Splats Export:** If `scene.splats` is true:
    *   Call `save_splats_ply` [S1, unofficial].
    *   Create temporary vertex colors for all visible meshes if they don't exist [S1, unofficial].
    *   Switch to OBJECT mode [S1, unofficial].
    *   Deselect all objects [S1, unofficial].
    *   Select only visible meshes (check `is_object_visible` for each object: true if not hidden in render and not in a hidden user collection) [S1, unofficial].
    *   Export PLY file with normals, no attributes, ASCII format [S1, unofficial].
    *   Remove temporary vertex colors [S1, unofficial].
    *   Restore initial object mode [S1, unofficial].
6.  **Extrinsics Generation:**
    *   If `scene.test_data` is true:
        *   Call `get_camera_extrinsics` in TEST mode [S1, unofficial].
        *   Save `transforms_test.json` [S1, unofficial].
    *   If `scene.train_data` is true:
        *   Call `get_camera_extrinsics` in TRAIN mode [S1, unofficial].
        *   Save `transforms_train.json` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def extract_data(scene, method):
    # 1. Validation
    if not is_camera_selected():
        raise ValueError("No camera selected")
    if method in ["SOF", "COS"] and get_camera_type() != "PERSP":
        raise ValueError("SOF/COS require PERSP camera")
    if method == "TTC" and (get_train_camera_type() != "PERSP" or get_test_camera_type() != "PERSP"):
        raise ValueError("TTC requires PERSP cameras")

    # 2. Intrinsics
    scale = scene.render.resolution_percentage / 100.0
    w_px = scene.render.resolution_x * scale
    h_px = scene.render.resolution_y * scale
    cx = w_px / 2.0
    cy = h_px / 2.0
    p_ar = scene.render.pixel_aspect_x / scene.render.pixel_aspect_y
    theta_x = scene.camera_angle_x
    theta_y = scene.camera_angle_y
    if scene.sensor_fit == "VERTICAL" and w_px <= h_px:
        theta_x, theta_y = scene.camera_angle_y, scene.camera_angle_x
        f_x = w_px / (2.0 * math.tan(theta_x / 2.0))
        f_y = f_x * p_ar
    else:
        f_x = w_px / (2.0 * math.tan(theta_x / 2.0))
        f_y = h_px / (2.0 * math.tan(theta_y / 2.0))
    camera_intr_dict = {
        "camera_angle_x": theta_x, "camera_angle_y": theta_y,
        "fl_x": f_x, "fl_y": f_y, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "cx": cx, "cy": cy, "w": w_px, "h": h_px, "aabb_scale": scene.aabb
    }

    # 3. Directory Setup
    out_dir = clean_name(scene.dataset_name)
    create_path(out_dir)

    # 4. Logging
    if scene.logs:
        save_log(out_dir)

    # 5. Splats Export
    if scene.splats:
        save_splats_ply(out_dir)

    # 6. Extrinsics & JSON
    if scene.test_data:
        if scene.splats_test_dummy:
            extrinsics = []
        else:
            extrinsics = get_camera_extrinsics(scene, "TEST", method)
        save_json(out_dir + "/transforms_test.json", extrinsics, camera_intr_dict)
    if scene.train_data:
        extrinsics = get_camera_extrinsics(scene, "TRAIN", method)
        save_json(out_dir + "/transforms_train.json", extrinsics, camera_intr_dict)

def get_camera_extrinsics(scene, mode, method):
    if method == "SOF":
        start = scene.frame_start
        step = scene.train_frame_steps if mode == "TRAIN" else 1
        end = scene.frame_end
    elif method == "TTC":
        start = scene.frame_start
        step = 1
        end = start + scene.ttc_nb_frames - 1
    elif method == "COS":
        start = scene.frame_start
        step = 1
        end = start + scene.cos_nb_frames - 1
    frames = range(start, end + 1, step)
    camera_extr_dict = []
    initial_frame = scene.frame_current
    for i in frames:
        scene.frame_current = i
        file_path = get_frame_filename(i, mode)
        transform_matrix = get_camera_transform_matrix()
        camera_extr_dict.append({"file_path": file_path, "transform_matrix": transform_matrix})
    scene.frame_current = initial_frame
    return camera_extr_dict

def save_splats_ply(out_dir):
    visible_objs = [obj for obj in scene.objects if is_object_visible(obj)]
    for obj in visible_objs:
        if not has_vertex_color(obj):
            create_temp_vertex_color(obj, color=(0.0, 0.0, 0.0))
    switch_to_object_mode()
    deselect_all()
    select_objects(visible_objs)
    export_ply(out_dir + "/points3d.ply", format="ASCII", normals=True, attributes=False)
    for obj in visible_objs:
        remove_temp_vertex_color(obj)
    restore_object_mode()

def is_object_visible(obj):
    if obj.hide_render:
        return False
    for collection in obj.users_collection:
        if collection.hide_render:
            return False
    return True
```

**Edge Cases and Pitfalls:**
*   No camera selected: Error [S1, unofficial].
*   Non-perspective cameras: Error for SOF/COS/TTC [S1, unofficial].
*   Splats test dummy: If `scene.splats_test_dummy` is true, return empty list for test transforms [S1, unofficial].
*   AABB: Must be integer power of 2 [S1, unofficial].
*   Focal length: Avoid extreme values (30-70mm recommended) [S1, unofficial]. Avoid changing focal length during animation [S1, unofficial].
*   Sensor fit: Vertical fit with $w \le h$ requires angle swap [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of frames rendered [S1, unofficial].
*   **Memory Complexity:** Linear with respect to the number of frames stored in JSON and the number of vertices in the PLY file [S1, unofficial].
*   **Performance:** Rendering time depends on the chosen Blender engine (Cycles or Eevee) when `scene.render_frames` is true [S1, unofficial]. JSON and PLY generation is fast [S1, unofficial].
*   **Strengths:** Integrates directly into Blender, supports both NeRF and Gaussian Splatting formats, provides multiple camera trajectory options [S1, unofficial].
*   **Limitations:** Requires Blender, synthetic data only, limited to perspective cameras, AABB must be power of 2, focal length should be constant [S1, unofficial].
*   **When to use:** When creating synthetic datasets for NeRF/Gaussian Splatting from Blender scenes [S1, unofficial].
*   **When not to use:** For real-world data, non-perspective cameras, or when high-performance rendering is not required [S1, unofficial].
*   **Training Tips:** NeRF trains best with 50 to 150 images [S1, unofficial]. Testing views should not deviate too much from training views [S1, unofficial]. Scene movement, motion blur, or blurring artefacts can degrade reconstruction quality [S1, unofficial]. The captured scene should be at least one Blender unit away from the camera [S1, unofficial]. Keep `AABB` as tight as possible to the scene scale, as higher values slow down training [S1, unofficial]. Avoid adjusting camera focal lengths during animation [S1, unofficial]. A `Vertical` camera sensor fit sometimes leads to distorted NeRF volumes, so avoid it if possible [S1, unofficial].

## Background
BlenderNeRF is an unofficial Blender add-on developed by Maximeraafat [S1, unofficial]. It was created to simplify the process of generating synthetic datasets for NeRF and Gaussian Splatting [S1, unofficial]. It builds on the NeRF format conventions and extends them with Instant NGP parameters [S1, unofficial]. The add-on supports three main methods: SOF, TTC, and COS [S1, unofficial]. It is designed for VFX artists, researchers, and graphics amateurs [S1, unofficial].

## Sources
[S1] maximeraafat/BlenderNeRF, https://github.com/maximeraafat/BlenderNeRF, fetched 2026-10-26 (unofficial)
