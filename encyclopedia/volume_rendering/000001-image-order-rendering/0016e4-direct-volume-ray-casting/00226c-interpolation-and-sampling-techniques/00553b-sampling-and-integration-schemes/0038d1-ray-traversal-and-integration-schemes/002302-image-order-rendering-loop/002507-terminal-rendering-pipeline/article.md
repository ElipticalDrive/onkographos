# Terminal Rendering Pipeline

Also called: ASCII Raymarcher Display, ASCII/ANSI Volume Rendering, Character-based Screen Buffer, Terminal ASCII Rendering Pipeline

## Overview
The Terminal Rendering Pipeline renders a 3D scene to a text-based terminal buffer by iterating over pixels, mapping them to Normalized Device Coordinates (NDC), casting rays via a raymarcher, and applying ASCII/ANSI styling based on depth and lighting [S1, unofficial]. It differs from standard terminal rendering by explicitly accounting for character aspect ratio when converting pixel indices to NDC and using ANSI escape codes to modulate brightness based on depth percentage, effectively acting as a low-resolution, text-based raymarcher [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Camera position and orientation, raymarcher instance (step count, max distance, epsilon), list of lights, screen height, aspect ratio, and ASCII gradient string [S1, unofficial].
- **Outputs:** Terminal screen buffer containing ASCII characters and ANSI escape codes [S1, unofficial].

**Data Structures:**
- **Screen Buffer:** Two vectors of size `width * height` [S1, unofficial].
  - `pixels_vector`: `std::vector<char>`, stores the ASCII character for each pixel [S1, unofficial].
  - `modifiers_vector`: `std::vector<std::string>`, stores per-pixel ANSI escape codes [S1, unofficial].
- **Dimensions:**
  - `height`: Number of rows [S1, unofficial].
  - `width`: Number of columns, calculated as `height * aspect * CHAR_ASPECT` [S1, unofficial].
  - `CHAR_ASPECT`: Constant value `2.0` to account for character aspect ratio [S1, unofficial].
  - `pixels`: Total pixel count `width * height` [S1, unofficial].
- **NDC Constants:**
  - `half_pixel_width`: `1.0 / (2.0 * width)` [S1, unofficial].
  - `half_pixel_height`: `1.0 / (2.0 * height)` [S1, unofficial].
- **Gradient:**
  - `gradient`: String of ASCII characters representing brightness levels [S1, unofficial].
  - `gradient_size`: Length of the gradient string [S1, unofficial].

**Numbered Steps:**
1. **Initialize Screen:** Determine screen height, calculate width using `width = height * aspect * CHAR_ASPECT`, initialize `pixels_vector` with `EMPTY_CHAR` and `modifiers_vector` with empty strings, calculate `half_pixel_width` and `half_pixel_height`, and set `gradient_size` to the length of the gradient string [S1, unofficial].
2. **Render Loop (per frame):** Clear the terminal screen and hide cursor using static methods, clear the screen buffer, and iterate over all pixel indices $i$ from $0$ to `screen.get_pixel_count() - 1` [S1, unofficial]. For each pixel:
   a. **Convert Pixel Index to NDC:** Calculate NDC coordinates using $ndc_x = \frac{col}{width} + \frac{1}{2 \cdot width}$ and $ndc_y = \frac{row}{height} - \frac{1}{2 \cdot height}$, where $col$ and $row$ are derived from the pixel index [S1, unofficial].
   b. **Map NDC to World Position:** Use camera projection to map $(ndc_x, ndc_y)$ to world position `pixel_wpos` [G].
   c. **Raymarch:** Cast ray from `cam.pos` to `pixel_wpos` [S1, unofficial]. If hit: compute normalized light intensity `light` based on surface normal and lights, compute depth percentage $D_{perc} = \frac{hit\_distance}{MAX\_DIST}$, and set pixel color based on brightness and depth [S1, unofficial]. If $D_{perc} > 0.666$, apply dim modifier `\u001b[2m`; if $D_{perc} > 0.333$, apply no modifier; else apply bright modifier `\u001b[1m` [S1, unofficial]. Map brightness to gradient character index: $idx = \lfloor \max(brightness - 0.0001, 0.0) \times gradient\_size \rfloor$, clamp $idx$ to $[0, gradient\_size - 1]$, set `pixels_vector[i]` to `gradient[idx]`, and set `modifiers_vector[i]` to the selected ANSI modifier [S1, unofficial]. If no hit: the buffer retains `EMPTY_CHAR` and empty string from initialization/clearing [S1, unofficial].
3. **Output:** Print the buffer to the terminal using `print_buffer()`, which outputs each character with its corresponding ANSI modifier [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(height, aspect, gradient, camera_pos, lights, max_dist):
    CHAR_ASPECT = 2.0
    width = height * aspect * CHAR_ASPECT
    num_pixels = width * height
    gradient_size = len(gradient)
    EMPTY_CHAR = ' '
    
    pixels_vector = [EMPTY_CHAR] * num_pixels
    modifiers_vector = [''] * num_pixels
    
    # [G] Clear terminal and hide cursor using ANSI escape codes.
    print('\033[2J\033[H', end='')
    print('\033[?25l', end='')
    
    for i in range(num_pixels):
        col = i % width
        row = i // width
        
        # [S1, unofficial] NDC conversion accounting for character aspect ratio
        ndc_x = (col / width) + (1.0 / (2.0 * width))
        ndc_y = (row / height) - (1.0 / (2.0 * height))
        
        # [G] Standard perspective projection maps NDC to world coordinates
        pixel_wpos = (ndc_x, ndc_y, 1.0)
        
        # [S1, unofficial] Raymarch from camera position to pixel_wpos
        # [G] SDF marching loop and hit detection not detailed in sources
        hit, normal, hit_distance = raymarch(camera_pos, pixel_wpos)
        
        if hit:
            # [G] Diffuse lighting calculation from scene lights
            light = sum(l.calculate_diffuse(normal) for l in lights)
            
            depth_percentage = hit_distance / max_dist
            
            if depth_percentage > 0.666:
                modifier = "\u001b[2m"
            elif depth_percentage > 0.333:
                modifier = ""
            else:
                modifier = "\u001b[1m"
            
            brightness = light
            idx = int(max(brightness - 0.0001, 0.0) * gradient_size)
            idx = max(0, min(idx, gradient_size - 1))
            
            pixels_vector[i] = gradient[idx]
            modifiers_vector[i] = modifier
        # [S1, unofficial] On miss, pixels_vector[i] and modifiers_vector[i] 
        # retain EMPTY_CHAR and empty string from initialization/clearing
    
    # Output buffer to terminal
    for i in range(num_pixels):
        print(f"{modifiers_vector[i]}{pixels_vector[i]}", end='')
        if (i + 1) % width == 0:
            print()
    print('\033[?25h', end='')
```

**Parameters:**
- **FPS:** Target frame rate is 30. `FRAME_TIME = 1.0 / FPS` [S1, unofficial].
- **CHAR_ASPECT:** 2.0 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Aspect Ratio:** Failure to account for character aspect ratio (`CHAR_ASPECT`) results in distorted scenes [S1, unofficial]. The width is scaled by `CHAR_ASPECT` to compensate for the taller-than-wide nature of terminal characters [S1, unofficial].
- **Precision:** The brightness mapping uses a small epsilon (`0.0001`) to avoid index out-of-bounds errors due to floating-point inaccuracies [S1, unofficial].

## Subtopics

### [ASCII Rendering with Dithering](4103-ascii-rendering-with-dithering.md)
ASCII Rendering with Dithering renders 3D scenes to a text-based terminal buffer by casting rays, computing lighting, and mapping the resulting continuous-tone color to a limited set of ANSI escape codes and ASCII characters. It distinguishes itself from standard terminal rendering by using ordered Bayer matrix dithering to simulate grayscale intensity and multi-sampling anti-aliasing (MSAA) to reduce jagged edges, effectively bridging the gap between discrete character cells and continuous image perception.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
The Terminal Rendering Pipeline is an unofficial method described in the GitHub repository [JamesRicher/TerminalSignedDistanceFieldRenderer](https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer) [S1, unofficial]. It demonstrates how to render 3D scenes using only text-based output, leveraging raymarching and ASCII art techniques [S1, unofficial].

## Sources
[S1] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)
