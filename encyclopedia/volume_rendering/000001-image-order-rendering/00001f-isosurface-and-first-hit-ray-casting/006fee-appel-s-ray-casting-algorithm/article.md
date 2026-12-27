# Appel's Ray Casting Algorithm

Also called: Appel's Algorithm

## Overview
Appel's Ray Casting Algorithm is the foundational image-order rendering method for determining visible surfaces and occlusion in 3D scenes by tracing rays from the viewpoint through the image plane [S1]. It solves the hidden surface removal problem and enables realistic shading by identifying the first intersection between a ray and object surfaces, distinguishing itself from earlier scanline-based approaches by prioritizing ray-object intersection tests [S1].

## How it works
**Inputs and Outputs:**
Not given in the sources.

**Data Structures:**
Not given in the sources.

**Algorithm Steps:**
1. For each pixel in the image plane, cast a primary ray from the camera viewpoint through the pixel center into the scene [S1].
2. Compute intersections between the ray and all geometric objects in the scene. Identify the intersection with the smallest positive parameter $t$ (the nearest hit) [S2, unofficial].
3. Cast a secondary ray from the hit point toward the light source to test for occlusion (shadow) [S2, unofficial].
4. Assign the final color to the pixel based on the hit point's visibility and shadow status [S2, unofficial].

**Formulas:**
The ray is parameterized as $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the ray origin (viewpoint) and $\mathbf{d}$ is the direction vector [G].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def appels_ray_casting(scene, camera_origin, camera_directions, image_width, image_height, light_direction, light_distance):
    """
    Implements Appel's Ray Casting Algorithm.
    scene: list of objects with intersect(origin, direction) -> (t, point, normal)
    camera_origin: 3D vector (x, y, z)
    camera_directions: 2D list of 3D vectors, shape (image_height, image_width)
    light_direction: 3D vector
    light_distance: float
    """
    # Initialize output image buffer
    image = [[(0, 0, 0) for _ in range(image_width)] for _ in range(image_height)]
    
    for y in range(image_height):
        for x in range(image_width):
            # 1. Generate primary ray for the current pixel
            ray_origin = camera_origin
            ray_direction = camera_directions[y][x]
            
            # 2. Find the closest intersection
            closest_t = float('inf')
            hit_point = None
            hit_normal = None
            
            for obj in scene:
                t, point, normal = obj.intersect(ray_origin, ray_direction)
                if t > 0 and t < closest_t:
                    closest_t = t
                    hit_point = point
                    hit_normal = normal
            
            # 3. Determine color and shadows
            if hit_point is not None:
                # Cast shadow ray toward light
                shadow_origin = hit_point + hit_normal * 1e-4  # Avoid self-intersection
                in_shadow = False
                for obj in scene:
                    t, _, _ = obj.intersect(shadow_origin, light_direction)
                    if 0 < t < light_distance:
                        in_shadow = True
                        break
                
                # Assign color based on shadow status
                if in_shadow:
                    color = (0, 0, 0)
                else:
                    color = (255, 255, 255)
                image[y][x] = color
            else:
                image[y][x] = (0, 0, 0)
                
    return image
```

## Subtopics

## Operating characteristics
Not given in the sources.

## Background
Appel's Ray Casting Algorithm was developed by Arthur Appel at IBM in 1968 [S1]. It was one of the first computational approaches to realistic shading and solved the hidden surface removal problem by tracing rays from the viewpoint through the image plane [S1]. This method laid the foundational principles for later rendering techniques by prioritizing ray-object intersections over the scanline-based methods prevalent at the time [S1]. It casts one ray per pixel to find the nearest surface and uses a second ray toward the light to decide whether that surface sits in shadow, representing a single-bounce, first-hit approach without recursion [S2, unofficial].

## Sources
[S1] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S2] A field guide to rendering: from triangles to Gaussians, https://www.4rknova.com/blog/2026/07/19/a-field-guide-to-rendering, fetched 2026-10-27 (unofficial)
