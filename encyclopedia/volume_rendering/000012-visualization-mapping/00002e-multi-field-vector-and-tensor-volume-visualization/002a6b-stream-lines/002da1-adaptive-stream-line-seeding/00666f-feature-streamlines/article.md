# Feature Streamlines
Also called: Automatic Streamline Placement, DOI-based Streamline Seeding

## Overview
Feature Streamlines visualizes vector fields by placing streamlines near significant features such as object surfaces, high velocity regions, or vortices [S2, unofficial]. It extends Jobard et al.'s evenly-spaced placement by applying a smooth Degree of Interest (DOI) function to control seeding locations and streamline termination [S1, unofficial]. Unlike sibling methods that rely on entropy or multi-seed strategies, this approach allows explicit, brush-based definition of focal interest regions [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D vector field $\mathbf{V}(x,y,z)$; a scalar DOI function $D(x,y,z)$ mapping spatial locations to $[0, 1]$; a rendering style (color/opacity mapping or shading) [S1, unofficial].
*   **Output:** A set of 3D streamlines, each associated with a unique feature color and intensity derived from the DOI [S1, unofficial].

**Data Structures**
*   **DOI Field:** A 3D grid or texture storing scalar values $D \in [0, 1]$. $D=1$ indicates "focal interest"; $D=0$ indicates "context" or "ignore" [S1, unofficial].
*   **Streamline:** A sequence of points $\mathbf{p}_0, \mathbf{p}_1, \dots, \mathbf{p}_n$ where $\mathbf{p}_0$ is the seed [G]. Each streamline has an associated `feature_id` and `color_intensity` [S1, unofficial].

**Algorithm Steps**
The method supports two seeding modes. Non-random seeding is preferred for deterministic results and explicit control [S1, unofficial].

1.  **Feature Identification:** Identify significant features (e.g., object surfaces, high velocity regions, vortices) to define the DOI function $D(x,y,z)$ [S2, unofficial].
2.  **Seeding:**
    *   *Mode 1 (Focal Interest):* Allow seeding only at locations where $D(x,y,z) = 1$ [S1, unofficial].
    *   *Mode 2 (Probability):* Randomly sample a spatial location $\mathbf{p}$ [S1, unofficial]. Generate a random float $n \in (0, 1)$. If $n < D(\mathbf{p})$, use $\mathbf{p}$ as a seed [S1, unofficial].
3.  **Integration:** Compute the streamline starting from the seed $\mathbf{p}_0$ by integrating the vector field $\mathbf{V}$ to generate points $\mathbf{p}_i$ [G].
4.  **Termination Condition:** Stop integration if the endpoint leaves the scene boundary [S1, unofficial] or enters a region where $D(\mathbf{p}) = 0$ (for Mode 1, integration continues while $D > 0$; for Mode 2, the break condition is handled similarly) [S1, unofficial].
5.  **Rendering Mapping:** Assign a unique color to the streamline based on its `feature_id` [S1, unofficial]. Map the color intensity or opacity of each point on the streamline proportional to the DOI value $D(\mathbf{p}_i)$ at that point [S1, unofficial]. Alternatively, apply the Zöckler shading model [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_feature_streamlines(vector_field, doi_field, candidate_points, bounds, seeding_mode='focal', max_steps=1000, step_size=1.0):
    """
    vector_field: function V(x,y,z) -> (vx, vy, vz)
    doi_field: function D(x,y,z) -> float in [0,1]
    candidate_points: list of (x,y,z) tuples to evaluate for seeding
    bounds: tuple of ((min_x, max_x), (min_y, max_y), (min_z, max_z))
    seeding_mode: 'focal' or 'probability'
    max_steps: maximum integration steps per streamline
    step_size: integration step length
    """
    streamlines = []
    feature_counter = 0
    seeds = []

    if seeding_mode == 'focal':
        for point in candidate_points:
            if doi_field(point) == 1.0:
                seeds.append(point)
    elif seeding_mode == 'probability':
        for i in range(len(candidate_points)):
            rx = bounds[0][0] + (bounds[0][1] - bounds[0][0]) * ((i * 1103515245 + 12345) % 2147483647) / 2147483647.0
            ry = bounds[1][0] + (bounds[1][1] - bounds[1][0]) * ((i * 1103515245 + 67890) % 2147483647) / 2147483647.0
            rz = bounds[2][0] + (bounds[2][1] - bounds[2][0]) * ((i * 1103515245 + 11111) % 2147483647) / 2147483647.0
            point = (rx, ry, rz)
            n = ((i * 1103515245 + 22222) % 2147483647) / 2147483647.0
            if n < doi_field(point):
                seeds.append(point)

    for seed in seeds:
        streamline = [seed]
        current_pos = seed
        feature_counter += 1

        for step in range(max_steps):
            velocity = vector_field(current_pos)
            next_pos = (
                current_pos[0] + step_size * velocity[0],
                current_pos[1] + step_size * velocity[1],
                current_pos[2] + step_size * velocity[2]
            )

            if not (bounds[0][0] <= next_pos[0] <= bounds[0][1] and
                    bounds[1][0] <= next_pos[1] <= bounds[1][1] and
                    bounds[2][0] <= next_pos[2] <= bounds[2][1]):
                break

            if doi_field(next_pos) == 0.0:
                break

            streamline.append(next_pos)
            current_pos = next_pos

        color_intensity_map = []
        for point in streamline:
            doi_val = doi_field(point)
            intensity = doi_val
            color_intensity_map.append((intensity, feature_counter))

        streamlines.append({
            'points': streamline,
            'colors': color_intensity_map
        })

    return streamlines
```

**Parameters and Edge Cases**
*   **DOI Threshold:** $D=1$ is the strict focal interest. $D=0$ terminates or hides. Values in $(0,1)$ provide context [S1, unofficial].
*   **Precision:** Non-random seeding ensures deterministic results, avoiding the influence of random entities during focus variation [S1, unofficial].
*   **Pitfall:** Random seeding speeds up computation but lacks explicit control over placement [S1, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources. Non-random seeding evaluates the DOI condition at every candidate point to ensure highest seeding density [S1, unofficial]. Random seeding evaluates only sampled locations [S1, unofficial].
*   **Strengths:** Reduces visual clutter by displaying zero DOI regions transparent or black; allows intuitive, brush-based definition of focus [S1, unofficial]. Deterministic with non-random seeding [S1, unofficial].
*   **Limitations:** Random seeding lacks explicit control over placement [S1, unofficial].
*   **When to use:** When the user wants to focus on specific features (e.g., vortices, surfaces) and reduce occlusion from background flow [S1, S2, unofficial].

## Background
Feature Streamlines was introduced by Mlejnek et al. in 2003 as an extension of Jobard et al.'s evenly-spaced streamline placement [S1, unofficial]. It was developed to address occlusion problems in volume rendering of simulation data by using a focus-and-context approach [S1, unofficial]. The method integrates concepts from Löffelman et al. for probability-based seeding and Zöckler for shading [S1, unofficial]. It is used in interactive frameworks for visualizing computational simulation data, particularly in aerodynamic and fluid dynamics contexts [S1, S2, unofficial].

## Sources
[S1] Feature-based Volume Rendering of Simulation Data, https://old.cescg.org/CESCG-2003/MMlejnek/index.html, fetched 2026-10-27 (unofficial)
[S2] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
