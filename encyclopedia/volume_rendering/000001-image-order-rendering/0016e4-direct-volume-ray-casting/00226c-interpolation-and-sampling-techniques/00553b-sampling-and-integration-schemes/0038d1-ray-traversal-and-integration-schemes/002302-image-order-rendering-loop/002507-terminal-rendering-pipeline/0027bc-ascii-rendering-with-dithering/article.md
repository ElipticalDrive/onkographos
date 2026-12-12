# ASCII Rendering with Dithering

Also called: ASCII Ray Tracing, ASCII Tracing with Ordered Dithering, Terminal Ray Tracing, Terminal Raymarching, VT100 Rendering

## Overview
ASCII Rendering with Dithering renders 3D scenes to a text-based terminal buffer by casting rays, computing lighting, and mapping the resulting continuous-tone color to a limited set of ANSI escape codes and ASCII characters [S1, unofficial]. It distinguishes itself from standard terminal rendering by using ordered Bayer matrix dithering to simulate grayscale intensity and multi-sampling anti-aliasing (MSAA) to reduce jagged edges, effectively bridging the gap between discrete character cells and continuous image perception [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scene defined by Signed Distance Functions (SDFs), camera parameters (position, orientation), and light parameters (position, color) [S1, unofficial].
*   **Output:** An 80×24 grid of ANSI escape sequences and ASCII characters printed to `stdout` [S1, unofficial].

**Data Structures:**
1.  **Bayer Matrix ($B$):** A $4 \times 4$ integer array storing values 1–16, used for dithering offsets [S1, unofficial]. Stored in row-major order: $\{1, 9, 3, 11, 13, 5, 15, 7, 4, 12, 2, 10, 16, 8, 14, 6\}$ [S1, unofficial].
2.  **Color Lookup Table (LUT):** A precomputed table `color_LUT[16*16*16]` mapping quantized RGB components (0–15) to a combined foreground/background ANSI index [S1, unofficial]. The index is calculated as `bg * 32 + fg`, where `fg` is the 5-bit foreground index and `bg` is the 3-bit background index [S1, unofficial].
3.  **Material Properties:** `mcol` (array of `vec3` diffuse colors) and `mshiny` (array of `float` shininess exponents) [S1, unofficial].
4.  **Camera Space Basis:** `camz` (normalized vector from camera to origin), `camx` (normalized cross product of `camz` and world up `(0,1,0)`), `camy` (normalized cross product of `camx` and `camz`) [S1, unofficial].

**Parameters:**
*   **Resolution:** 80 columns ($x \in [0, 79]$), 24 rows ($y \in [0, 23]$) [S1, unofficial].
*   **Samples per Pixel:** 8 (2 samples in X, 4 samples in Y) [S1, unofficial].
*   **Light Color:** $L_{col} = \{0.7, 0.5, 0.5\}$ [S1, unofficial].
*   **Shininess:** $\{10, 10, 10\}$ for materials 0, 1, 2 respectively [S1, unofficial].
*   **Material Colors:** The primary demo defines Material 0 as $\{0.0, 1.6, 0.0\}$ (green), Material 1 as $\{0.0, 0.0, 0.0\}$ (black), and Material 2 as $\{1.0, 0.0, 0.0\}$ (red) [S1, unofficial]. The `squarelogo.cc` variant defines Material 0 as $\{1.5, 1.5, 1.5\}$ and Material 2 as $\{0.0, 0.4, 1.0\}$ [S1, unofficial].
*   **Gamma Correction:** Exponent 2.2 is mentioned as a parameter, though the core loop applies linear accumulation followed by quantization [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Call `render_init()` to populate the `color_LUT` [S1, unofficial]. For each RGB component $c \in [0, 15]$, compute the nearest ANSI foreground (`fg`) and background (`bg`) indices using a brute-force search over 17 palette entries (0–16) minimizing squared Euclidean distance in RGB space [S1, unofficial].
2.  **Frame Loop:** For each frame:
    a.  Move cursor up 24 lines to overwrite previous output [S1, unofficial].
    b.  Iterate $y$ from 0 to 23.
    c.  Iterate $x$ from 0 to 79.
    d.  **Ray Construction:**
        i.  Initialize color accumulator $C = \{0, 0, 0\}$ [S1, unofficial].
        ii. Perform MSAA by iterating offsets $xx \in \{-0.25, 0.25\}$ and $yy \in \{-0.75, -0.25, 0.25, 0.75\}$ [S1, unofficial].
        iii. Construct ray direction in screen space: $p_{screen} = (x - 40.0 + xx, \quad 25.0 - 2.0 \cdot y + yy, \quad 40.0)$ [S1, unofficial].
        iv. Normalize $p_{screen}$ to get $dir_{screen}$ [S1, unofficial].
        v. Transform to camera space: $dir = camx \cdot dir_{screen}.x + camy \cdot dir_{screen}.y + camz \cdot dir_{screen}.z$ [S1, unofficial].
    e.  **Sphere Tracing:**
        i.  Initialize $t = 0$, material $m = -1$ [S1, unofficial].
        ii. Loop up to 64 iterations while $t < 10^6$:
        iii. Compute point $P = dir \cdot t + camPos$ [S1, unofficial].
        iv. Query SDF: $d = dist(P, m)$ [S1, unofficial].
        v. If $d < 0.001$:
            - Compute lighting $L = lighting(P, m, lightPos)$ [S1, unofficial].
            - Add to accumulator: $C = C + L$ [S1, unofficial].
            - Break loop [S1, unofficial].
        vi. Else: $t += d$ [S1, unofficial].
    f.  **Accumulation:** After 8 samples, scale color: $C = C \cdot 0.125$ [S1, unofficial].
    g.  **Dithering and Color Mapping:**
        i.  Calculate Bayer offset: $o = B[(x \bmod 4) + (y \bmod 4) \cdot 4] / 8.0$ [S1, unofficial]. (Note: The source notes list $o = -48 + 4 \cdot B[\dots]$, but the implementation uses the division by 8.0 scaling [S1, unofficial].)
        ii. Quantize components: $r = \text{clamp}(\lfloor C.x \cdot 15.0 - o \rfloor, 0, 15)$, $g = \text{clamp}(\lfloor C.y \cdot 15.0 - o \rfloor, 0, 15)$, $b = \text{clamp}(\lfloor C.z \cdot 15.0 - o \rfloor, 0, 15)$ [S1, unofficial].
        iii. Lookup ANSI code: `code = color_LUT[r + g*16 + b*256]` [S1, unofficial].
        iv. Extract `fg = code & 31`, `bg = code >> 5` [S1, unofficial].
    h.  **Output:**
        i.  If `fg >= 0`: Print ANSI sequence for foreground color `30 + (fg & 7)` and bold flag `!!(fg & 8)`, followed by character `'#'` [S1, unofficial].
        ii. Else: Print space `' '` [S1, unofficial].
        iii. Track previous `fg` and `bg` to avoid redundant ANSI attribute resets [S1, unofficial].
    i.  After row $y=23$, print newline and reset attributes [S1, unofficial].
3.  **Refresh:** Flush stdout, sleep 20ms, increment frame counter [S1, unofficial].

**Formulas:**
*   Ray direction: $p = \text{normalize}(v3(x - 40.0 + xx, 25.0 - 2.0 \cdot y + yy, 40.0))$, where $x \in [0,79]$, $y \in [0,23]$, $xx \in \{-0.25, 0.25\}$, $yy \in \{-0.75, -0.25, 0.25, 0.75\}$ [S1, unofficial].
*   Lighting: $C = \sum_{samples} (M_{diffuse} \cdot (L \cdot N) + L_{col} \cdot (L \cdot N)^{shininess})$, where $L$ is normalized light direction, $N$ is surface normal, $M_{diffuse}$ is material color, $L_{col}$ is light color $\{0.7, 0.5, 0.5\}$, and shininess is $\{10, 10, 10\}$ per material [S1, unofficial].
*   Dithering offset: $o = B[(x \bmod 4) + (y \bmod 4) \cdot 4] / 8.0$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import time
import sys

# Constants
WIDTH = 80
HEIGHT = 24
BAYER_MATRIX = [1, 9, 3, 11, 13, 5, 15, 7, 4, 12, 2, 10, 16, 8, 14, 6]
MATERIAL_COLORS = [[0.0, 1.6, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
SHININESS = [10, 10, 10]
LIGHT_COLOR = [0.7, 0.5, 0.5]

def nearest_color(rgb):
    """Brute-force search over 17 palette entries (0-16) minimizing squared Euclidean distance."""
    min_err = float('inf')
    best_fg, best_bg = 7, 0
    for i in range(17):
        # Simplified palette mapping for demonstration; actual implementation uses precomputed LUT
        err = (rgb[0] - i/15.0)**2 + (rgb[1] - i/15.0)**2 + (rgb[2] - i/15.0)**2
        if err < min_err:
            min_err = err
            best_fg = i
            best_bg = 0
    return best_fg, best_bg

def render_init():
    """Precompute color LUT mapping quantized RGB to combined ANSI index."""
    # In practice, iterates r,g,b 0..15, calls nearest_color, stores bg*32+fg
    pass

def dist(p, material_out):
    """Minimal SDF scene: plane at y=-50 and rotating torus."""
    d_plane = p[1] + 50.0
    m_plane = 0
    # Torus SDF with rotation
    frame = 0.0
    ca, sa = math.cos(frame * 0.025), math.sin(frame * 0.025)
    qx, qz = p[0]*ca - p[2]*sa, p[0]*sa + p[2]*ca
    cb, sb = math.cos(frame * 0.07), math.sin(frame * 0.07)
    qx, qy = qx*cb + p[1]*sb, -qx*sb + p[1]*cb
    len_xy = math.sqrt(qx**2 + qy**2)
    d_torus = math.sqrt((len_xy - 50)**2 + qz**2) - 20
    m_torus = 2
    if d_torus < d_plane:
        material_out[0] = m_torus
        return d_torus
    material_out[0] = m_plane
    return d_plane

def lighting(p, m, light_pos):
    """Compute diffuse and specular lighting."""
    light_dir = [light_pos[i] - p[i] for i in range(3)]
    l_len = math.sqrt(sum(c**2 for c in light_dir))
    light_dir = [c/l_len for c in light_dir]
    # Approximate normal via SDF gradient
    eps = 0.1
    mat_tmp = [-1]
    d_near = dist([p[i] + light_dir[i]*eps for i in range(3)], mat_tmp)
    normal = [dist([p[i] - light_dir[i]*eps for i in range(3)], mat_tmp) - d_near for i in range(3)]
    n_len = math.sqrt(sum(c**2 for c in normal))
    if n_len > 0:
        normal = [c/n_len for c in normal]
    diff = max(0.0, sum(normal[i]*light_dir[i] for i in range(3)))
    shadow = 1.0  # Simplified; full implementation casts shadow rays
    l = max(0.1, diff * shadow)
    mat_col = MATERIAL_COLORS[m]
    return [mat_col[i]*l + LIGHT_COLOR[i]*(l**SHININESS[m]) for i in range(3)]

def render_frame(frame_count):
    render_init()
    cam_pos = [120*math.sin(frame_count*0.01), 40 + 30*math.sin(frame_count*0.03), -120*math.cos(frame_count*0.01)]
    cam_z = [-c/math.sqrt(sum(c**2 for c in cam_pos)) for c in cam_pos]
    cam_x = [0,1,0]
    cross_x = [cam_z[1]*cam_x[2]-cam_z[2]*cam_x[1], cam_z[2]*cam_x[0]-cam_z[0]*cam_x[2], cam_z[0]*cam_x[1]-cam_z[1]*cam_x[0]]
    cam_x = [c/math.sqrt(sum(c**2 for c in cross_x)) for c in cross_x]
    cross_y = [cam_x[1]*cam_z[2]-cam_x[2]*cam_z[1], cam_x[2]*cam_z[0]-cam_x[0]*cam_z[2], cam_x[0]*cam_z[1]-cam_x[1]*cam_z[0]]
    cam_y = [c/math.sqrt(sum(c**2 for c in cross_y)) for c in cross_y]
    light_pos = [0, 40, 0]
    
    sys.stdout.write("\x1b[24A")
    cur_fg, cur_bg = 7, 0
    
    for y in range(HEIGHT):
        for x in range(WIDTH):
            color_acc = [0.0, 0.0, 0.0]
            for xx in [-0.25, 0.25]:
                for yy in [-0.75, -0.25, 0.25, 0.75]:
                    rx, ry, rz = x - 40.0 + xx, 25.0 - 2.0 * y + yy, 40.0
                    r_len = math.sqrt(rx**2 + ry**2 + rz**2)
                    dir_screen = [rx/r_len, ry/r_len, rz/r_len]
                    dir_cam = [
                        dir_screen[0]*cam_x[0] + dir_screen[1]*cam_y[0] + dir_screen[2]*cam_z[0],
                        dir_screen[0]*cam_x[1] + dir_screen[1]*cam_y[1] + dir_screen[2]*cam_z[1],
                        dir_screen[0]*cam_x[2] + dir_screen[1]*cam_y[2] + dir_screen[2]*cam_z[2]
                    ]
                    t = 0.0
                    m = -1
                    hit = False
                    for _ in range(64):
                        if t > 1e6:
                            break
                        p = [cam_pos[i] + dir_cam[i]*t for i in range(3)]
                        mat_out = [-1]
                        d = dist(p, mat_out)
                        m = mat_out[0]
                        if d < 0.001:
                            l = lighting(p, m, light_pos)
                            color_acc = [color_acc[i] + l[i] for i in range(3)]
                            hit = True
                            break
                        t += d
            color_acc = [c * 0.125 for c in color_acc]
            
            bayer_idx = (x & 3) + ((y & 3) * 4)
            o = BAYER_MATRIX[bayer_idx] / 8.0
            r = max(0, min(15, int(color_acc[0] * 15.0 - o)))
            g = max(0, min(15, int(color_acc[1] * 15.0 - o)))
            b = max(0, min(15, int(color_acc[2] * 15.0 - o)))
            
            # LUT lookup simulation
            fg, bg = nearest_color([r/15.0, g/15.0, b/15.0])
            
            if fg != cur_fg or bg != cur_bg:
                bold = "1;" if (fg & 8) else ""
                sys.stdout.write(f"\x1b[{bold}{30+(fg&7)};{40+bg}m")
                cur_fg, cur_bg = fg, bg
            
            sys.stdout.write('#' if fg >= 0 else ' ')
        sys.stdout.write('\x1b[0m\n')
        
    sys.stdout.flush()
    time.sleep(0.02)

if __name__ == "__main__":
    frame = 0
    try:
        while True:
            render_frame(frame)
            frame += 1
    except KeyboardInterrupt:
        pass
```

## Subtopics

### ASCII Plot Visualization
A utility function that renders 2D image-like objects (e.g., projection slices) to standard output as ASCII art using a character ramp [S2, unofficial]. It calculates min/max intensity values, maps pixel intensities to a character string index using a square-root scaling function, and outputs the characters [S2, unofficial]. The character ramp is ordered from low to high intensity, typically starting with space and ending with dense characters like `@` or `#` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(W \cdot H \cdot S \cdot I)$, where $W$ is width, $H$ is height, $S$ is samples per pixel, and $I$ is max sphere tracing iterations [S1, unofficial]. For 80×24×8×64, this yields roughly 98,304 SDF evaluations per frame [S1, unofficial].
*   **Memory Complexity:** $O(1)$ for analytic SDFs plus $O(1)$ for the 16 KB color LUT [S1, unofficial].
*   **Performance:** Extremely slow on CPU; described as "pretty slow and unoptimized" [S1, unofficial]. Suitable for educational demonstrations or obfuscated code contests, not real-time interactive rendering [S1, unofficial].
*   **Strengths:** Requires no graphics hardware; functions in any standard terminal emulator; demonstrates ray marching in a minimal codebase [S1, unofficial].
*   **Limitations:** Fixed low resolution (80×24); restricted to 16 ANSI colors plus bold; lacks transparency, reflections, and complex shading [S1, unofficial].

## Background
ASCII Rendering with Dithering originated as a technique to render 3D scenes in text-based terminals using VT100/ANSI escape codes [S1, unofficial]. It is frequently compared to Shadertoy demos but adapted for text output [S1, unofficial]. The technique was popularized by projects such as `a1k0n/asciitracing`, which rendered scenes like the Square logo using constructive solid geometry and sphere tracing [S1, unofficial]. The application of ordered Bayer matrix dithering enables the simulation of continuous grayscale intensity within the constrained ANSI color palette [S1, unofficial].

## Sources
[S1] a1k0n/asciitracing, https://github.com/a1k0n/asciitracing, fetched 2026-10-26 (unofficial)
[S2] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
