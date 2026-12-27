# Sphere Tracing with Composite SDF and Adaptive Sampling

Also called: Ray Marching with Character SDFs, SDF Sphere Tracing with Letter/Arc Geometry, SDF-Sphere-Tracing

## Overview
This method renders scenes composed of standard geometric primitives, character segments (letters), and arcs by evaluating their Signed Distance Functions (SDFs) into a single composite scene representation [S1, unofficial]. It employs sphere tracing to find the closest surface intersection and uses path tracing with up to 3 bounces to compute lighting [S1, unofficial]. The method distinguishes itself by handling heterogeneous hit types (DIFFUSE, LETTER, ARC, SUN) with specific shading logic and uses adaptive sampling with variance-based convergence to determine when to stop accumulating samples per pixel [S1, unofficial]. It builds on [Distance-field ray marching](21-distance-field-ray-marching.md) [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Camera parameters: origin $\mathbf{o}$, direction vectors, width, height, FOV (32 degrees) [S1, unofficial].
*   Scene data:
    *   `shapes`: List of primitive objects (e.g., boxes) with a `Distance(position)` method [S1, unofficial].
    *   `characters`: List of `vec3` pairs representing line segments (letters). Index $j$ is start, $j+1$ is end [S1, unofficial].
    *   `arcs`: List of arc objects with a `distance(position)` method [S1, unofficial].
    *   `surronding_bbox`: A bounding box object for acceleration, with a `Distance(position)` method [S1, unofficial].
*   Parameters: `thicc` (0.6f), `bbox_threshold` (5.5f), `minimum_hit_distance` (0.0001f), `maximum_hit_distance` (1000.0f), `maximum_step` (1024) [S1, unofficial].
*   Sampling parameters: `ns` (16 total samples), `step` (16 samples per batch), `convergence_rate` (0.0001) [S1, unofficial].

**Outputs:**
*   Final color buffer (8-bit PPM) with Reinhard tone mapping and bias [S1, unofficial].

### Data Structures
*   `Ray`: Struct with `o` (origin, `vec3`) and `d` (direction, `vec3`) [S1, unofficial].
*   `Shape`: Abstract base class with virtual `Distance(vec3)` and `bsdf_sample(vec3, vec3)` methods [S1, unofficial].
*   `Arc`: Object with `distance(vec3)` method [S1, unofficial].
*   `characters`: `std::vector<vec3>` storing endpoints sequentially [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def Luminance(v: vec3) -> float:
    return 0.2126 * v.x + 0.7152 * v.y + 0.0722 * v.z

def Sphere_Tracing(r: Ray, shapes, characters, arcs, surronding_bbox) -> tuple:
    total_distance_travel = 0.0
    maximum_step = 1024
    minimum_hit_distance = 0.0001
    maximum_hit_distance = 1000.0
    thicc = 0.6
    bbox_threshold = 5.5

    for _ in range(maximum_step):
        mint = 1e20
        position = r.o + r.d * total_distance_travel
        hit_type = None
        shape_id = character_id = arc_id = None

        # Check primitives
        for j, shape in enumerate(shapes):
            d = shape.Distance(position)
            if d < mint:
                mint = d
                hit_type = "DIFFUSE"
                shape_id = j

        # Check characters and arcs if inside acceleration box
        if surronding_bbox.Distance(position) < bbox_threshold:
            # Characters (line segments)
            for j in range(0, len(characters), 2):
                begin = characters[j]
                end = characters[j + 1]
                begin_end = end - begin
                # Project point onto segment, clamp to [0, 1]
                u = min(max(-(begin - position).dot(begin_end) / begin_end.length2(), 0.0), 1.0)
                hit_point_letter = begin + u * begin_end
                d = (position - hit_point_letter).length() - thicc
                if d < mint:
                    mint = d
                    hit_type = "LETTER"
                    character_id = j

            # Arcs
            for j, arc in enumerate(arcs):
                d = arc.distance(position)
                if d < mint:
                    mint = d
                    hit_type = "ARC"
                    arc_id = j

        total_distance_travel += mint

        # Hit or miss conditions
        if mint < minimum_hit_distance:
            t = total_distance_travel
            hit_point = r.o + r.d * total_distance_travel
            # SUN detection
            if 19.9 - hit_point.y < 0.0:
                hit_type = "SUN"
            return True, t, hit_point, hit_type, shape_id, character_id, arc_id

        if total_distance_travel > maximum_hit_distance:
            return False, None, None, None, None, None, None

    return False, None, None, None, None, None, None

def path_tracing(r: Ray, shapes, characters, arcs, mats, surronding_bbox) -> vec3:
    L = vec3(0.0)
    T = vec3(1.0)
    light_direction = normalize(vec3(0.6, 0.6, 1.0))
    new_ray = Ray(r.o, r.d)

    for bounce in range(3):
        hit, t, hit_point, hit_type, shape_id, character_id, arc_id = Sphere_Tracing(new_ray, shapes, characters, arcs, surronding_bbox)
        
        if hit:
            T *= 0.2
            if hit_type == "DIFFUSE":
                normal = calc_normal(hit_point, shapes[shape_id])
                coord = mats[shape_id].bsdf_sample(new_ray.d, normal)
                local_onb = ONB(normal)
                d = coord.x * local_onb.u + coord.y * local_onb.v + coord.z * local_onb.w
                new_ray.o = hit_point + normal * 0.001  # [G] standard offset
                new_ray.d = normalize(d)
                # Shadow ray to light
                shadow_hit, _, _, shadow_type, _, _, _ = Sphere_Tracing(Ray(new_ray.o, light_direction), shapes, characters, arcs, surronding_bbox)
                if shadow_hit and shadow_type == "SUN":
                    incident = max(0.0, dot(normal, light_direction))
                    L += T * vec3(500, 400, 100) * incident
            elif hit_type in ("LETTER", "ARC"):
                smallStep = 0.001
                # Finite difference normal
                dx = compute_distance_letter_optimize(hit_point + vec3(smallStep, 0, 0), characters, character_id) - compute_distance_letter_optimize(hit_point - vec3(smallStep, 0, 0), characters, character_id)
                dy = compute_distance_letter_optimize(hit_point + vec3(0, smallStep, 0), characters, character_id) - compute_distance_letter_optimize(hit_point - vec3(0, smallStep, 0), characters, character_id)
                dz = compute_distance_letter_optimize(hit_point + vec3(0, 0, smallStep), characters, character_id) - compute_distance_letter_optimize(hit_point - vec3(0, 0, smallStep), characters, character_id)
                normal = normalize(vec3(dx, dy, dz))
                direction = new_ray.d - 2.0 * new_ray.d.dot(normal) * normal
                hit_point += normal * 0.2
                local_onb = ONB(normal)
                new_ray.o = hit_point + normal * 0.1
                new_ray.d = normalize(direction.x * local_onb.u + direction.y * local_onb.v + direction.z * local_onb.w)
            elif hit_type == "SUN":
                L += T * vec3(50, 80, 100)
                return L
        else:
            # Miss
            L += T * vec3(50, 80, 100)
            return L
    return L

def render(width, height, ns, step, convergence_rate):
    c = [vec3(0.0)] * (width * height)
    for j in range(height):
        for i in range(width):
            sum_color = vec3(0.0)
            sum_square = 0.0
            sum_so_far = 0.0
            num_sample_used = 0
            converged = False

            for s in range(0, ns, step):
                for _ in range(step):
                    p = ((i + randf()) / width)
                    q = ((j + randf()) / height)
                    ray = camera.generate_ray(p, q)
                    color = path_tracing(ray, shapes, characters, arcs, mats, surronding_bbox)
                    sum_color += color
                    lux = Luminance(color)
                    sum_square += lux * lux
                    sum_so_far += lux
                num_sample_used += step

                mean = sum_so_far / num_sample_used
                variance = (sum_square / num_sample_used - mean * mean) / (num_sample_used - 1)
                if variance < convergence_rate and min(sum_color.x, sum_color.y, sum_color.z) > 0.2:
                    c[j * width + i] = sum_color / num_sample_used
                    converged = True
                    break

            if not converged:
                c[j * width + i] = sum_color / ns

    # Tone mapping
    for i in range(len(c)):
        color = c[i] + vec3(14.0 / 241.0)
        color = vec3(color.x / (color.x + 1.0), color.y / (color.y + 1.0), color.z / (color.z + 1.0)) * 255.0
        c[i] = color
    return c
```

### Formulas
*   **Luminance**: $L(C) = 0.2126 C_x + 0.7152 C_y + 0.0722 C_z$ [S1, unofficial].
*   **Variance**: $V = \frac{\sum L^2}{N} - \left(\frac{\sum L}{N}\right)^2 \frac{1}{N-1}$ where $L$ is luminance of each sample [S1, unofficial].
*   **Character Projection**: $u = \min(\max(-\frac{(\mathbf{b} - \mathbf{p}) \cdot (\mathbf{e} - \mathbf{b})}{\|\mathbf{e} - \mathbf{b}\|^2}, 0.0), 1.0)$ [S1, unofficial].
*   **Character Distance**: $d = \|\mathbf{p} - (\mathbf{b} + u(\mathbf{e} - \mathbf{b}))\| - 0.6$ [S1, unofficial].
*   **Normal Estimation**: $\mathbf{n} = \text{normalize}(\frac{f(\mathbf{p} + \mathbf{h}) - f(\mathbf{p} - \mathbf{h})}{2h})$ where $\mathbf{h}$ is axis-aligned step $0.001$ [S1, unofficial].
*   **Tone Mapping**: $C_{final} = \frac{C_{raw} + \frac{14}{241}}{C_{raw} + \frac{14}{241} + 1} \times 255$ [S1, unofficial].

### Parameters
*   `thicc`: 0.6f [S1, unofficial].
*   `bbox_threshold`: 5.5f [S1, unofficial].
*   `minimum_hit_distance`: 0.0001f [S1, unofficial].
*   `maximum_hit_distance`: 1000.0f [S1, unofficial].
*   `maximum_step`: 1024 [S1, unofficial].
*   `ns`: 16 [S1, unofficial].
*   `step`: 16 [S1, unofficial].
*   `convergence_rate`: 0.0001f [S1, unofficial].
*   `smallStep`: 0.001f [S1, unofficial].
*   FOV: 32 degrees [S1, unofficial].
*   Max Bounces: 3 [S1, unofficial].
*   Light Color: (500, 400, 100) [S1, unofficial].
*   Background Color: (50, 80, 100) [S1, unofficial].
*   Bias: 14.0/241.0 [S1, unofficial].

### Edge Cases and Pitfalls
*   **Self-Intersection**: Offset hit point by normal * 0.1f after reflection to avoid re-hitting the same surface [S1, unofficial].
*   **Normal Precision**: Finite difference step size 0.001f is used to balance precision and noise [S1, unofficial].
*   **Character Distance**: The distance calculation for letters uses a thickness offset (`thicc`) subtracted from the Euclidean distance to the segment [S1, unofficial].
*   **SUN Detection**: The SUN is detected implicitly by checking if $19.9 - y < 0$ at the hit point [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot M \cdot B)$ where $N$ is pixels, $M$ is max sphere trace steps (1024), $B$ is bounces (3) [S1, unofficial]. Adaptive sampling reduces effective $N$ for converged pixels [S1, unofficial].
*   **Memory Complexity**: $O(S + C + A)$ for storing shapes, characters, and arcs [S1, unofficial].
*   **Performance**: The method uses a fixed step size for sphere tracing and a bounding box acceleration for characters/arcs [S1, unofficial]. The optimized character distance calculation (`compute_distance_letter_optimize`) is used for path tracing [S1, unofficial].
*   **Strengths**: Handles complex character geometry efficiently using SDFs [S1, unofficial]. Adaptive sampling reduces noise without fixed high sample counts [S1, unofficial].
*   **Limitations**: Fixed maximum steps (1024) may cause artifacts for distant objects [S1, unofficial]. SUN detection is hardcoded [S1, unofficial]. No global illumination beyond direct lighting and simple reflections [S1, unofficial].

## Background
This method is based on the "SDF-Sphere-Tracing" project by AlerianEmperor, which implements ray marching with character SDFs and adaptive sampling [S1, unofficial]. It is an unofficial implementation found on GitHub [S1, unofficial].

## Sources
[S1] AlerianEmperor/SDF-Sphere-Tracing, https://github.com/AlerianEmperor/SDF-Sphere-Tracing, fetched 2026-10-26 (unofficial)
