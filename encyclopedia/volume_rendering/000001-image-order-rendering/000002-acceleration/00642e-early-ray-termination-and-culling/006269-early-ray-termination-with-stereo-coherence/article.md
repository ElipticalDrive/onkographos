# Early Ray Termination with Stereo Coherence

Also called: Guaranteeing Correct Stereoscopic Views with Early Termination, Stereo Early Ray Termination

## Overview
Early Ray Termination with Stereo Coherence is an acceleration technique for stereoscopic volume rendering that allows rays to terminate when accumulated opacity reaches 1.0, while ensuring that samples ignored by the left-eye ray do not cause visual errors in the right-eye view [S1]. It differs from standard early termination by bounding the right-eye projection of subsequent left-eye rays to prevent the accumulation of data from unknown regions behind the termination point [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A volume dataset, left-eye and right-eye camera parameters (typically defined by a shear or rotation angle), and a scan-line processing order [S1].
*   **Output:** Correctly rendered left-eye and right-eye images [S1].

**Data Structures**
*   **Ray State:** Each ray maintains an accumulated color $C$ and opacity $\alpha$ [S1].
*   **Projection State:** For each right-eye ray, the current projection coordinate along the scan-line is tracked [S1].
*   **Bounding State:** A variable `max_right_proj` stores the maximum allowable right-eye projection coordinate for the current batch of left-eye rays [S1].

**Formulas**
The accumulation of samples uses the Porter-Duff over operator [S1]:
$$ S(i) \text{ over } S(f) = S(i) + (1 - \alpha(i)) S(f) $$
where $S(i) = [C(i), \alpha(i)]$ is the color/opacity pair of the sample closer to the viewpoint, and $S(f) = [C(f), \alpha(f)]$ is the accumulated result of the samples further from the viewpoint [S1].

For regularly spaced samples, the projection value on a ray increases at each interval by $\Delta z$ (or $\Delta z \sin(\theta)$ if rotations are used instead of shears), which is a predetermined constant [S1]. Furthermore, if the left-eye rays are processed sequentially along scan-lines, the initial right-eye projection from two consecutive left-eye rays will differ by the constant $\Delta x$ (or $\Delta x \cos(\theta)$) [S1].

**Parameters**
*   **Termination Threshold:** $\alpha_{max} = 1.0$. When accumulated opacity reaches this value, the left-eye ray traversal stops [S1].
*   **Processing Order:** Left-eye rays are processed sequentially along scan-lines, right to left, and front to back along the ray [S1].

**Steps**
1.  Initialize `max_right_proj` to infinity (or the projection coordinate of the first left-eye ray processed) [S1].
2.  Iterate through scan-lines from right to left [S1].
3.  For each left-eye ray, initialize left-eye accumulated color $C_L = 0$ and opacity $\alpha_L = 0$, and right-eye accumulated color $C_R = 0$ and opacity $\alpha_R = 0$ [S1].
4.  March samples along the left-eye ray from front to back [S1].
5.  For each sample, calculate its right-eye projection coordinate [S1].
6.  If $\alpha_L \ge 1.0$, set `max_right_proj` to the current right-eye projection coordinate and terminate the ray traversal [S1].
7.  If $\alpha_R < 1.0$ and the sample's right-eye projection coordinate $\le$ `max_right_proj`, accumulate the sample into the right-eye ray using the over operator [S1].
8.  Accumulate the sample into the left-eye ray using the over operator [S1].
9.  Store the final $C_L$ and $C_R$ for the respective pixels [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_stereo_volume(volume, width, height, step_size, max_depth, delta_x, delta_z):
    # Initialize output buffers with float lists for color components
    left_image = [[0.0, 0.0, 0.0] for _ in range(height)]
    right_image = [[0.0, 0.0, 0.0] for _ in range(height)]
    ALPHA_THRESHOLD = 1.0

    # Process scan-lines right to left
    for y in range(height):
        max_right_proj = float('inf')
        for x in range(width - 1, -1, -1):
            # Initialize ray states
            left_alpha = 0.0
            left_color = [0.0, 0.0, 0.0]
            right_alpha = 0.0
            right_color = [0.0, 0.0, 0.0]
            
            # Initial right-eye projection for this left-eye ray
            current_right_proj = x + delta_x
            
            # March front to back
            t = 0.0
            while t < max_depth:
                # Sample volume at current position
                # Returns (r, g, b, alpha) as floats
                r, g, b, s_alpha = volume.sample(x, y, t)
                s_color = [r, g, b]
                
                # Check if left ray has terminated
                if left_alpha >= ALPHA_THRESHOLD:
                    max_right_proj = current_right_proj
                    break
                
                # Check if we should accumulate into right eye
                if right_alpha < ALPHA_THRESHOLD and current_right_proj <= max_right_proj:
                    right_color[0] = s_color[0] + (1.0 - s_alpha) * right_color[0]
                    right_color[1] = s_color[1] + (1.0 - s_alpha) * right_color[1]
                    right_color[2] = s_color[2] + (1.0 - s_alpha) * right_color[2]
                    right_alpha = s_alpha + (1.0 - s_alpha) * right_alpha
                
                # Accumulate into left eye
                left_color[0] = s_color[0] + (1.0 - s_alpha) * left_color[0]
                left_color[1] = s_color[1] + (1.0 - s_alpha) * left_color[1]
                left_color[2] = s_color[2] + (1.0 - s_alpha) * left_color[2]
                left_alpha = s_alpha + (1.0 - s_alpha) * left_alpha
                
                # Advance ray
                t += step_size
                current_right_proj += delta_z
            
            left_image[y][x] = left_color
            right_image[y][x] = right_color
            
    return left_image, right_image
```

**Edge Cases and Pitfalls**
*   **Termination Bounding:** If a left-eye ray terminates early, samples beyond that point are ignored. If these samples would project into a right-eye ray that is not yet opaque, failing to accumulate them results in an incorrect stereoscopic view [S1]. The method handles this by setting `max_right_proj` to the final projection of the terminated ray, ensuring no subsequent left-eye ray projects into the "unknown" region behind the termination [S1].
*   **Precision:** The comparison `current_right_proj <= max_right_proj` must handle floating-point precision carefully to avoid excluding valid samples or including invalid ones due to rounding errors [G].

## Operating characteristics
*   **Time Complexity:** The method adds a constant-time check per sample for the right-eye accumulation and bounding logic. The overall complexity remains linear with respect to the number of samples traversed, but the number of samples is reduced by early termination [S1].
*   **Memory Complexity:** Requires storing the volume data and two output images [S1].
*   **Strengths:** Ensures correct stereoscopic depth perception by preventing missing data in the right eye due to left-eye early termination [S1]. Efficiently accelerates rendering by terminating rays early [S1].
*   **Limitations:** Requires processing left-eye rays in a specific order (right to left) to maintain the bounding property [S1].

## Background
The method was introduced in the context of fast stereoscopic volume rendering [S1]. It addresses the specific problem that standard early ray termination, while efficient for monoscopic views, breaks the correspondence between left and right eye views in stereoscopy [S1]. The technique relies on the observation that if left-eye rays are processed in a specific order, the right-eye projections can be bounded to ensure correctness [S1].

## Sources
[S1] Fast stereoscopic images with ray-traced volume rendering, https://digital.library.unt.edu/ark:/67531/metadc1315616/?q=ct volume rendering, fetched 2026-10-28
