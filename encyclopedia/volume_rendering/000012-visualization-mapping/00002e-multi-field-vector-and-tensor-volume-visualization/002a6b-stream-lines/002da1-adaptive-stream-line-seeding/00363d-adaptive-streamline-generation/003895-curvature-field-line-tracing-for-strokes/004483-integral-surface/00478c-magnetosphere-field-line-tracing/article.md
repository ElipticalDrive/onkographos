# Magnetosphere Field Line Tracing

Also called: Earth Magnetosphere Dataset Generation Pipeline, Earth Magnetosphere Field Line Tracing, Earth data generation, dipole field line integration

## Overview
This method generates a synthetic dataset of Earth's magnetospheric magnetic field lines by tracing dipole field lines from ionospheric footpoints and magnetosheath draped lines, encoding field intensity to grayscale, and outputting the result as a compact JSON file [S1, unofficial]. It serves as a data preparation step for volumetric visualization, distinct from general stream line tracing by its specific geometric constraints (ionospheric seeding, magnetopause boundaries) and reliance on an analytical dipole model rather than a grid-based vector field [S1, unofficial]. It builds on [Integral Surface](11268-integral-surface.md) by providing the discrete point-cloud input required for surface generation [S1, unofficial].

## How it works
**Inputs:**
- `r_start`: Initial radial distance (default 3.0 $R_E$) [S1, unofficial].
- `theta0`: Co-latitude of the ionospheric footpoint (radians) [S1, unofficial].
- `phi0`: Azimuth (longitude) of the footpoint (radians) [S1, unofficial].
- `n_points`: Maximum number of sample points per field line [S1, unofficial].
- `step`: Fixed step size for Euler integration (value not given in the sources) [G].
- `N_FIELD_LINES`, `N_POINTS_PER_LINE`, `N_SHEATH_LINES`, `N_POINTS_SHEATH`: Global dataset parameters [S1, unofficial].
- `MAX_RECORDS`: Hard cap on total output points (default 5000) [S1, unofficial].
- `RANDOM_SEED`: Seed for reproducibility [S1, unofficial].
- `OUTPUT_FILE`: Destination path for the JSON output [S1, unofficial].

**Outputs:**
- A JSON array where the first record is metadata (`source='meta'`) and subsequent records are field line points [S1, unofficial].
- Raw trace records contain `x`, `y`, `z` (position in $R_E$), `Bx`, `By`, `Bz` (field vector), `intensity` (field magnitude), and `source` ('magnetosphere' or 'magnetosheath') [S1, unofficial]. The `gray` field is computed during the encoding step and appended to the output records [S1, unofficial].

**Data Structures:**
- `Record`: Dictionary with keys `x`, `y`, `z`, `Bx`, `By`, `Bz`, `intensity`, `source`, `gray`. All floats are rounded to a specified precision (e.g., 3 decimal places) for compression [S1, unofficial].
- `Metadata`: Dictionary with keys `source` ('meta'), `source_label`, `date`, `coord_units`, `field_units`, `planetary_ref`, `domain_scale`, `measured`, `data_type`, `mp_model`, `bs_model`, `B_model`, `notes` [S1, unofficial].

**Algorithm:**
1. **Initialize Global State:** Set random seed and initialize `all_records` list [S1, unofficial].
2. **Trace Magnetospheric Dipole Field Lines:** Define angular steps, loop over azimuth and co-latitude, call the tracing function, and extend `all_records` [S1, unofficial].
3. **Trace Magnetosheath Lines:** Call the magnetosheath generation function and extend `all_records` [S1, unofficial].
4. **Encode Intensity to Grayscale:** Extract intensities, calculate range, normalize with gamma correction, and compute `gray` values [S1, unofficial].
5. **Enforce Point Cap:** Truncate `all_records` if it exceeds `MAX_RECORDS` [S1, unofficial].
6. **Create Metadata:** Construct the metadata dictionary [S1, unofficial].
7. **Output:** Combine metadata and records, write to JSON with compact separators [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random
import json

def trace_magnetosphere_field_lines(
    N_FIELD_LINES, N_POINTS_PER_LINE, N_SHEATH_LINES, N_POINTS_SHEATH,
    MAX_RECORDS, RANDOM_SEED, OUTPUT_FILE, step
):
    random.seed(RANDOM_SEED)
    all_records = []

    # 1. Trace Magnetospheric Dipole Field Lines
    phi_steps = 8
    theta_steps = N_FIELD_LINES // phi_steps
    for i_phi in range(phi_steps):
        phi = (i_phi / phi_steps) * 2.0 * math.pi
        for i_th in range(theta_steps):
            theta = math.radians(25.0 + i_th * 30.0 / max(theta_steps - 1, 1))
            line_points = trace_dipole_field_line(theta, phi, N_POINTS_PER_LINE, step)
            all_records.extend(line_points)

    # 2. Trace Magnetosheath Lines
    sheath_records = generate_magnetosheath_lines(N_SHEATH_LINES, N_POINTS_SHEATH)
    all_records.extend(sheath_records)

    # 3. Encode Intensity to Grayscale
    intensities = [r['intensity'] for r in all_records]
    i_min = min(intensities)
    i_max = max(intensities)
    span = max(i_max - i_min, 1e-9)
    for r in all_records:
        norm = (r['intensity'] - i_min) / span
        norm = max(0.0, min(1.0, norm)) ** 0.7
        r['gray'] = int(round(norm * 255))

    # 4. Enforce Point Cap
    if len(all_records) > MAX_RECORDS:
        all_records = all_records[:MAX_RECORDS]

    # 5. Create Metadata
    meta = {
        'source': 'meta', 'source_label': '', 'date': '', 'coord_units': 'R_E',
        'field_units': 'arbitrary', 'planetary_ref': 'Earth', 'domain_scale': 'R_E',
        'measured': False, 'data_type': 'field_line', 'mp_model': 'external',
        'bs_model': 'external', 'B_model': 'dipole', 'notes': ''
    }

    # 6. Output
    output = [meta] + all_records
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(output, f, separators=(',', ':'))

def trace_dipole_field_line(theta0, phi0, n_points, step):
    r_start = 3.0
    x = r_start * math.sin(theta0) * math.cos(phi0)
    y = r_start * math.sin(theta0) * math.sin(phi0)
    z = r_start * math.cos(theta0)
    line_points = []

    for _ in range(n_points):
        r = math.sqrt(x**2 + y**2 + z**2)
        if r < 1.1:
            break
        theta_sun = math.atan2(math.sqrt(y**2 + z**2), max(x, -40.0))
        mp_r = magnetopause_radius(theta_sun)  # Not given in the sources [G]
        if r > mp_r:
            break
        Bx, By, Bz = dipole_field(x, y, z)
        mag = math.sqrt(Bx**2 + By**2 + Bz**2)
        if mag < 1e-9:
            break
        line_points.append({
            'x': x, 'y': y, 'z': z, 'Bx': Bx, 'By': By, 'Bz': Bz,
            'intensity': mag, 'source': 'magnetosphere'
        })
        x += step * Bx / mag
        y += step * By / mag
        z += step * Bz / mag
    return line_points

def dipole_field(x, y, z):
    r = math.sqrt(x**2 + y**2 + z**2)
    r5 = r**5
    Bx = 3 * x * z / r5
    By = 3 * y * z / r5
    Bz = (3 * z**2 - r**2) / r5
    return Bx, By, Bz

def generate_magnetosheath_lines(n_lines, n_points):
    # Implementation not provided in the sources [G]
    return []

def magnetopause_radius(theta_sun):
    # Implementation not provided in the sources [G]
    return 10.0  # Placeholder value for compilation; must be replaced with a physical model [G]
```

**Edge Cases and Pitfalls:**
- The singularity at $r=0$ is avoided by initializing tracing at $r=3.0 R_E$ [S1, unofficial].
- A zero field magnitude (`mag < 1e-9`) causes immediate termination to prevent division by zero during normalization [S1, unofficial].
- The metadata record (`source='meta'`) is filtered out by the downstream visualizer at ingestion [S1, unofficial].
- Integer division for `theta_steps` truncates the grid if `N_FIELD_LINES` is not a multiple of 8, which is handled by the `max(theta_steps - 1, 1)` guard to prevent division by zero in the co-latitude calculation [S1, unofficial].

## Subtopics

### [Magnetosheath Draped Field Line Generation](12013-magnetosheath-draped-field-line-generation.md)
Generates draped interplanetary magnetic field (IMF) line samples within the magnetosheath region, bounded by the bow shock and the magnetopause. Unlike the parent method which traces single lines from ionospheric footpoints, this method seeds lines randomly in the dayside magnetosheath to capture the draped topology of the solar wind magnetic field. It is distinct from general stream line tracing by its specific geometric constraints (dayside-only seeding) and reliance on external magnetosheath field models.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of field lines and points per line ($O(N_{lines} \times N_{points})$) [S1, unofficial].
- **Memory Complexity:** Linear with respect to the total number of output points, capped at `MAX_RECORDS` [S1, unofficial].
- **Measured Performance:** At precision=3, a reduction of 8–15% in file size is observed relative to default 4–5 decimal place output, with negligible visual impact for scene-scale data [S1, unofficial].
- **Scaling:** The method is designed for offline dataset generation. The visualizer enforces a secondary cap of 5000 records if the generated dataset exceeds `MAX_RECORDS` (default 5000) [S1, unofficial].
- **Strengths:** Simple, fast generation of synthetic magnetospheric data; compact JSON output; handles boundary conditions (ionosphere, magnetopause) explicitly [S1, unofficial].
- **Limitations:** Relies on a static dipole model and requires external implementations for the magnetopause and magnetosheath boundaries [S1, unofficial].
- **When to Use:** When a synthetic, reproducible dataset of magnetospheric field lines is needed for testing visualization pipelines or educational purposes [S1, unofficial].

## Background
This method is implemented in the `AstroSplat-Browser` repository, which focuses on native volumetric visualization for astrophysical vector fields [S1, unofficial]. The method uses a fixed-step Euler integration scheme, a common choice for its simplicity and low computational overhead in synthetic data generation [S1, unofficial].

## Sources
[S1] VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, https://github.com/VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, fetched 2026-10-26 (unofficial)
