# Parallax-barrier and Lenticular Display Calibration

Also called: Automatic calibration of parallax-barrier

## Overview
A procedure to automatically calibrate the position of a parallax-barrier with respect to the underlying rear-projection image using a digital camera and homography [S1]. It differs from manual alignment by using a computer-guided laser-cut barrier and automated image processing to map projector sub-pixels to specific viewing angles [S1].

## How it works
**Inputs:**
- A rear-projection screen with a parallax-barrier mounted ~10 mm in front [S1].
- A high-resolution digital camera (3K × 2K) positioned ~3 meters from the screen, facing the center [S1].
- Multiple projectors covering the screen area [S1].
- The physical barrier has slits 1 pixel wide, spaced 16 pixels apart, supporting 16 views [S1].

**Outputs:**
- A 3 × 3 homography matrix for each projector mapping display coordinates to camera pixels [S1].
- A view assignment for every sub-pixel in each projector's image space [S1].

**Data Structures:**
- Homography matrix $H$: 3 × 3 matrix representing the projective transformation between the projector plane and the camera image plane [S1].
- Slit line equation: $ax + by + c = 0$, derived via linear regression [S1].
- View map: A 2D array matching the projector resolution, where each element stores an integer view index (0–15) [S1].

**Steps:**
1. **Homography Computation:**
   - Display checkerboard images on each projector [S1].
   - Capture corresponding images with the camera [S1].
   - Fit horizontal and vertical lines to the observed checkerboard patterns [S1].
   - Compute the intersection of each horizontal line with each vertical line analytically to obtain 48 coordinates of checkerboard corners in the camera image [S1].
   - Compute the 3 × 3 homography matrix $H$ that maps points on the display to camera pixels using these corner correspondences [S1].

2. **Slit Detection in Camera Space:**
   - Project a white image on each projector to create a continuous bright surface [S1].
   - Capture a single image with the camera [S1].
   - Apply a Laplacian edge detector to the captured image [S1].
   - Threshold the result to isolate pixels belonging to the slits (high intensity areas) [S1].
   - Perform a flood-fill operation to group pixels corresponding to each slit [S1].
   - Use linear regression on the pixels of each slit group to compute an analytical line equation for the slit [S1].

3. **Mapping to Projector Space:**
   - Transform the slit lines from camera space to the image space of each projector using the computed homographies $H$ [S1].
   - The resulting slit lines in the projector images are roughly 16 pixels apart [S1].

4. **Interpolation and View Assignment:**
   - Interpolate the line equations for neighboring original slit lines to obtain slit lines for the remaining 15 views [S1].
   - Rasterize all lines for all 16 views [S1].
   - Entirely fill the projector image space so that each sub-pixel has a view assignment [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calibrate_parallax_barrier(projectors, camera, num_views=16):
    homographies = {}
    # Step 1: Homography Computation
    for projector in projectors:
        projector.display_checkerboard()
        camera_image = camera.capture()
        h_lines = fit_lines(camera_image, 'horizontal')
        v_lines = fit_lines(camera_image, 'vertical')
        corners = []
        for h in h_lines:
            for v in v_lines:
                corners.append(intersect_lines(h, v))
        display_points = get_checkerboard_pattern_points()
        H = solve_homography(display_points, corners)
        homographies[projector.id] = H

    # Step 2: Slit Detection in Camera Space
    for projector in projectors:
        projector.display_white()
    white_image = camera.capture()
    edges = apply_laplacian(white_image)
    slit_mask = threshold(edges)
    slit_groups = flood_fill(slit_mask)
    slit_lines_camera = []
    for group in slit_groups:
        slit_lines_camera.append(linear_regression_line(group))

    # Step 3: Mapping to Projector Space
    slit_lines_projector = {}
    for proj_id, H in homographies.items():
        H_inv = invert_3x3(H)
        lines_proj = []
        for line_cam in slit_lines_camera:
            lines_proj.append(transform_line(line_cam, H_inv))
        slit_lines_projector[proj_id] = lines_proj

    # Step 4: Interpolation and View Assignment
    view_maps = {}
    for proj_id, lines_proj in slit_lines_projector.items():
        all_lines = interpolate_lines(lines_proj, num_views)
        width, height = projector.resolution
        view_map = [[0] * width for _ in range(height)]
        for view_idx, line in enumerate(all_lines):
            rasterize_and_assign(view_map, line, view_idx, all_lines)
        view_maps[proj_id] = view_map

    return homographies, view_maps

def fit_lines(image, orientation):
    edges = find_edges(image)
    lines = []
    for group in edges:
        if orientation_matches(group, orientation):
            lines.append(line_fit(group))
    return lines

def find_edges(image):
    return [(x, y) for y in range(len(image)) for x in range(len(image[0])) if image[y][x] > 0]

def orientation_matches(points, orientation):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if orientation == 'horizontal':
        return max(ys) - min(ys) < 5 and max(xs) - min(xs) > 10
    return max(xs) - min(xs) < 5 and max(ys) - min(ys) > 10

def line_fit(points):
    n = len(points)
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sxx = sum(p[0]**2 for p in points)
    sxy = sum(p[0]*p[1] for p in points)
    syy = sum(p[1]**2 for p in points)
    det = n * sxx - sx**2
    if abs(det) < 1e-6:
        return [0, 1, -sy/n]
    a = (syy - sy*sy/n) / det
    b = (n*sxy - sx*sy) / det
    c = -(a*sx + b*sy) / n
    norm = (a**2 + b**2)**0.5
    return [a/norm, b/norm, c/norm]

def intersect_lines(l1, l2):
    det = l1[0]*l2[1] - l1[1]*l2[0]
    if abs(det) < 1e-6: return None
    x = (l1[1]*l2[2] - l1[2]*l2[1]) / det
    y = (l1[2]*l2[0] - l1[0]*l2[2]) / det
    return (x, y)

def solve_homography(src_pts, dst_pts):
    A = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        A.append([sx, sy, 1, 0, 0, 0, -sx*dx, -sy*dx, -dx])
        A.append([0, 0, 0, sx, sy, 1, -sx*dy, -sy*dy, -dy])
    h = solve_linear_system(A)
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]]

def solve_linear_system(A):
    # Standard least-squares solution for homogeneous system [G]
    import numpy as np
    A_arr = np.array(A)
    h, _, _, _ = np.linalg.lstsq(A_arr, np.zeros(len(A)), rcond=None)
    return h

def apply_laplacian(image):
    kernel = [[0, 1, 0], [1, -4, 1], [0, 1, 0]]
    h, w = len(image), len(image[0])
    out = [[0]*w for _ in range(h)]
    for y in range(1, h-1):
        for x in range(1, w-1):
            val = 0
            for ky in range(3):
                for kx in range(3):
                    val += image[y-1+ky][x-1+kx] * kernel[ky][kx]
            out[y][x] = val
    return out

def threshold(image):
    return [[1 if abs(v) > 0 else 0 for v in row] for row in image]

def flood_fill(mask):
    h, w = len(mask), len(mask[0])
    visited = [[False]*w for _ in range(h)]
    groups = []
    for y in range(h):
        for x in range(w):
            if mask[y][x] == 1 and not visited[y][x]:
                group = []
                stack = [(x, y)]
                visited[y][x] = True
                while stack:
                    cx, cy = stack.pop()
                    group.append((cx, cy))
                    for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nx, ny = cx+dx, cy+dy
                        if 0 <= nx < w and 0 <= ny < h and mask[ny][nx] == 1 and not visited[ny][nx]:
                            visited[ny][nx] = True
                            stack.append((nx, ny))
                groups.append(group)
    return groups

def transform_line(line_cam, H_inv):
    return [sum(H_inv[j][i]*line_cam[i] for i in range(3)) for j in range(3)]

def interpolate_lines(lines, num_views):
    if not lines: return []
    l_start = lines[0]
    l_end = lines[-1]
    result = []
    for i in range(num_views):
        t = i / (num_views - 1)
        l = [(1-t)*l_start[j] + t*l_end[j] for j in range(3)]
        norm = (l[0]**2 + l[1]**2)**0.5
        result.append([l[0]/norm, l[1]/norm, l[2]/norm])
    return result

def rasterize_and_assign(view_map, line, view_idx, all_lines):
    h, w = len(view_map), len(view_map[0])
    for y in range(h):
        for x in range(w):
            val = line[0]*x + line[1]*y + line[2]
            if val > 0:
                view_map[y][x] = view_idx

def get_checkerboard_pattern_points():
    return [(i, j) for i in range(8) for j in range(6)]

def invert_3x3(H):
    det = H[0][0]*(H[1][1]*H[2][2]-H[1][2]*H[2][1]) - H[0][1]*(H[1][0]*H[2][2]-H[1][2]*H[2][0]) + H[0][2]*(H[1][0]*H[2][1]-H[1][1]*H[2][0])
    inv_det = 1.0 / det
    return [
        [(H[1][1]*H[2][2]-H[1][2]*H[2][1])*inv_det, (H[0][2]*H[2][1]-H[0][1]*H[2][2])*inv_det, (H[0][1]*H[1][2]-H[0][2]*H[1][1])*inv_det],
        [(H[1][2]*H[2][0]-H[1][0]*H[2][2])*inv_det, (H[0][0]*H[2][2]-H[0][2]*H[2][0])*inv_det, (H[0][2]*H[1][0]-H[0][0]*H[1][2])*inv_det],
        [(H[1][0]*H[2][1]-H[1][1]*H[2][0])*inv_det, (H[0][1]*H[2][0]-H[0][0]*H[2][1])*inv_det, (H[0][0]*H[1][1]-H[0][1]*H[1][0])*inv_det]
    ]
```

**Parameters:**
- Camera resolution: 3K × 2K [S1].
- Camera distance: ~3 meters [S1].
- Barrier slit width: 1 pixel [S1].
- Barrier slit spacing: 16 pixels [S1].
- Number of views: 16 [S1].

**Edge Cases:**
- Degenerate checkerboard patterns (e.g., collinear points) will fail homography computation [G].
- If the camera resolution is insufficient to detect slits, the Laplacian edge detection may fail. Not given in the sources.

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Measured performance: Not given in the sources.
- Strengths: Automated calibration, high precision from high-resolution camera and analytical fitting [S1].
- Limitations: Requires precise camera placement (~3 m) and sufficient camera resolution to detect 1-pixel slits [S1].
- When to use: Multiview parallax displays with rear-projection and physical barriers [S1].
- When not: Not given in the sources.

## Background
The method is applied to a multiview parallax display system implemented in a distributed rendering environment using Chromium [S1]. The physical barrier is constructed using a computer-guided laser to cut slits into a sheet of black Mylar polyester film, glued to glass mounted ~10 mm in front of the rear-projection screen [S1].

## Sources
[S1] Distributed rendering for multiview parallax displays, https://doi.org/10.1117/12.650171, fetched 2026-11-01
