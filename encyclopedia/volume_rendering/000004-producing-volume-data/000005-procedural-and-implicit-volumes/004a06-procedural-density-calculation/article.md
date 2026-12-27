# Procedural Density Calculation

Also called: Density Curve Filter, calculateCloudDensity, calculateCloudDensityMinimal

## Overview
Procedural Density Calculation generates volumetric density fields algorithmically using noise functions and shape modulation rather than relying on scanned physical data or pre-simulated grids [S1, unofficial][S2]. It computes density on-the-fly or via post-processing filters applied to a base volume [S1, unofficial][S2]. It differs from sibling methods like [Height Fog](14108-height-fog.md) by computing density through procedural noise and shape modulation inside functions like `calculateCloudDensity`, whereas height fog typically generates density based on altitude functions [S1, unofficial][G]. It differs from [Extinction Coefficient Computation](20230-extinction-coefficient-computation.md) by deriving opacity from stochastic field evaluation rather than explicit physical geometry or atomic cross-sections [G].

## How it works
The method computes density values on-the-fly or via post-processing filters applied to a base volume [S1, unofficial][S2]. The core implementation often resides in functions named `calculateCloudDensity` or `calculateCloudDensityMinimal` [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** 3D coordinate $(x, y, z)$, base volume texture (containing noise, albedo, or raw density), and procedural parameters such as eccentricity, curvature, and noise seed [S1, unofficial].
*   **Output:** A scalar density value or an RGBA voxel value stored in a 3D volume texture [S1, unofficial].

**Data Structures:**
*   **3D Volume Texture:** A 3D array storing voxel data [S1, unofficial]. In specific implementations, the channels are mapped as follows [S1, unofficial]:
    *   **R (Red):** Noise value.
    *   **G (Green):** Local Ambient Occlusion (AO).
    *   **B (Blue):** Noise-driven height-based baseline albedo.
    *   **A (Alpha):** Procedural cloud physical density.

**Steps:**
1.  **Retrieve Base Data:** Access the 3D volume texture to retrieve density and albedo values directly [S1, unofficial]. This ensures rendering consistency between the generation pass and the ray-marching pass [S1, unofficial].
2.  **Evaluate Procedural Noise:** Implement on-the-fly procedural 3D noise and shape modulation inside the density calculation function to preserve noise details [S1, unofficial]. This often involves decoding parameters like eccentricity and curvature from a cell ID hash [S1, unofficial].
3.  **Apply Shape Modulation:** Modulate the noise using an ellipsoid profile driven by eccentricity, curvature exponent, and center distance [S1, unofficial].
4.  **Filter/Adjust Density (Optional):**
    *   **Density Curve Filter:** Create a density curve between two points (in and out) to add, subtract, multiply, or overwrite volume data [S2]. This is used to smoothly subtract false signals at the edge of the data [S2].
    *   **Note:** The Density Curve Filter works only in preview mode in the DF3 Viewer. Filtered data must be exported to new `.df3` files for PovRay rendering [S2].
5.  **Store Result:** Store the computed physical density in the Alpha channel and albedo in the Blue channel of the 3D volume texture [S1, unofficial].

**Formulas:**
The specific mathematical formula for the procedural noise and shape modulation is not provided in the sources [S1, unofficial]. However, related density adjustments in procedural cloud systems use the following logic [S3, unofficial]:
*   **Top-Heavy Scaling:** Density at the top of the cloud is multiplied by a factor based on voxel position to simulate denser tops [S3, unofficial].
    $$ \rho_{\text{top}} = \rho_{\text{base}} \times M $$
    where $\rho_{\text{top}}$ is the adjusted top density, $\rho_{\text{base}}$ is the base density, and $M$ is the multiplier (e.g., 15) [S3, unofficial].
*   **Transmittance Fitting:** To mitigate dark bottoms caused by high multipliers, density is copied to a transmittance field and fitted from least dense to most dense between 1.75 and 1 [S3, unofficial].
    $$ T = \text{map}(\rho, \rho_{\min}, \rho_{\max}, 1.0, 1.75) $$
    where $T$ is the fitted transmittance value [S3, unofficial].

**Parameters:**
*   **Eccentricity and Curvature:** Decoded from cell ID hash [S1, unofficial].
*   **Multiplier:** A scalar value (e.g., 15) used to increase density at the top of clouds [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Preview vs. Render:** Filters like the Density Curve Filter only work in preview mode. Exporting filtered data to new files is required for final rendering in tools like PovRay [S2].
*   **Dark Bottoms:** Multiplying the top of clouds with a high factor (e.g., 15) causes the bottom to be very dark. This may require additional transmittance fitting to allow light penetration [S3, unofficial].
*   **Data Alignment:** If data is not aligned well with the axes, cross-sectional images may be poor [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_cloud_density(x, y, z, cell_id_hash):
    # Decode parameters from cell ID hash [S1, unofficial]
    eccentricity, curvature, center_dist = decode_params(cell_id_hash)
    
    # Retrieve base noise, AO, albedo from 3D volume texture [S1, unofficial]
    noise_val = texture_3d_read(x, y, z, channel='R')
    ao_val = texture_3d_read(x, y, z, channel='G')
    albedo_val = texture_3d_read(x, y, z, channel='B')
    
    # Evaluate procedural noise and shape modulation on-the-fly [S1, unofficial]
    # Note: Exact noise/shape modulation formula not provided in sources [S1, unofficial]
    density_val = evaluate_noise_and_shape(noise_val, eccentricity, curvature, center_dist)
    
    # Apply optional density curve filter for edge smoothing [S2]
    density_val = apply_density_curve_filter(density_val, in_point, out_point)
    
    # Store results in 3D volume texture [S1, unofficial]
    texture_3d_write(x, y, z, R=noise_val, G=ao_val, B=albedo_val, A=density_val)
    
    return density_val
```

## Subtopics

### [Procedural Volume Data Creation](13065-procedural-volume-data-creation.md)
Generates volumetric datasets algorithmically rather than from scanned or simulated physical data. It differs from [Height Fog](14108-height-fog.md) by using constructive solid geometry Boolean operations on an empty voxel grid, whereas height fog generates density based on altitude functions[G]. Choose when constructing complex landscapes without external assets. [Procedural Volume Data Creation](13065-procedural-volume-data-creation.md)

### [Height Fog](14108-height-fog.md)
Procedural volumetric effect where density falls exponentially with height to fade the horizon and fill valleys. It simulates atmospheric volume by blending scene colors with a fog color based on a submersion factor or distance-height visibility curve. Choose for atmospheric depth and horizon blending. [Height Fog](14108-height-fog.md)

### [Particle Fog Density Injection](16240-particle-fog-density-injection.md)
Adds fog density to a defined area using a particle emitter, operating exclusively within the Legacy Particle Editor. It differs from height-based or procedural noise approaches by tying volumetric density directly to particle emission bounds and attributes. Choose when fog distribution must follow particle emission patterns. [Particle Fog Density Injection](16240-particle-fog-density-injection.md)

### [Short-circuit Cave Noise Evaluation](18939-short-circuit-cave-noise-evaluation.md)
Optimization for procedural cave generation that avoids computing the second trilinear noise field when the first band check fails. It differs from eager evaluation by deferring `field_b` computation until `cond_a` passes, leveraging short-circuit logic to skip expensive trilinear sampling. Choose when generating caves with multi-band noise to reduce per-voxel cost. [Short-circuit Cave Noise Evaluation](18939-short-circuit-cave-noise-evaluation.md)

### [Extinction Coefficient Computation](20230-extinction-coefficient-computation.md)
Calculates extinction coefficient $K$ by binning surface area density from hierarchical vegetation models or integrating atomic cross-sections for X-ray radiography. It builds on procedural density calculation by deriving opacity from explicit physical geometry or fundamental atomic physics rather than stochastic field evaluation [G]. Choose when physical accuracy for vegetation or radiography is required. [Extinction Coefficient Computation](20230-extinction-coefficient-computation.md)

### Density Equalization and Top-Heavy Density Scaling
This variant adjusts the density distribution of procedural clouds to enhance visual realism [S3, unofficial]. It involves clamping and equalizing density across the volume using a volume wrangle to even out density [S3, unofficial]. Additionally, the density of the top parts of the cloud is multiplied by a multiplier based on voxel position to make them denser [S3, unofficial]. A common multiplier is 15, which simulates denser top parts but causes the bottom to be very dark [S3, unofficial]. To mitigate the dark bottoms, the density field can be copied to a transmittance field and fitted from least dense to most dense between 1.75 and 1, allowing more light to reach the bottom of the cloud [S3, unofficial].

### Heat Index Calculation for Volume Rendering
This variant calculates a synthetic scalar variable, the heat index, to visualize heat transport of currents in volume rendering [S4, unofficial]. The heat index is defined as the product of southward velocity ($v$), eastward velocity ($u$), and layer thickness ($dp$), divided by pressure ($P$) [S4, unofficial].

**Formula:**
$$ \text{heat\_index}(i, j, l) = \frac{v(i, j, l) \cdot u(i, j, l) \cdot dp(i, j, l)}{P(i, l)} $$
where $i$ and $j$ are longitudinal and latitudinal indices, and $l$ refers to the isopycnic layer [S4, unofficial].

**Steps:**
1. Process MICOM layers starting from layer 1 and going down in depth [S4, unofficial].
2. Convert density to depth for each layer [S4, unofficial].
3. Maintain a map of the current depth at a given Cartesian coordinate for each layer [S4, unofficial].
4. Map the current thickness of the layer to a number of slices for volume rendering [S4, unofficial].

**Formula for Depth Conversion:**
$$ km = \frac{dp(i, j)}{980.6/100000} $$
where $km$ is the distance in kilometers, $dp(i, j)$ is the layer thickness in pressure units, and $980.6/100000$ is the gravitational constant conversion factor [S4, unofficial].

**Parameters:**
*   **Horizontal Resolution:** 1/12th degree (roughly 6 km) [S4, unofficial].
*   **Vertical Resolution:** 20 layers [S4, unofficial].
*   **Data Subset Geographic Area:** 0 to 60 degrees Latitude and -95 to 16 degrees Longitude [S4, unofficial].
*   **Data Resolution:** 395 x 376 x 20 [S4, unofficial].
*   **Temporal Resolution:** Readings provided every three days [S4, unofficial].
*   **Dataset Size:** Approximately 120 individual datasets per year [S4, unofficial].
*   **Total Data Points per Year:** Roughly 360 million discrete data points [S4, unofficial].

## Operating characteristics
Formal time and memory complexity are not given in the sources. On-the-fly calculation avoids pre-baking overhead but requires per-voxel evaluation during rendering [S1, unofficial]. Filtering operations (e.g., Density Curve) add overhead but are limited to preview mode in some tools [S2]. Memory complexity requires storage for the 3D volume texture [S1, unofficial]. In specific implementations, this includes noise, AO, albedo, and density channels [S1, unofficial]. Strengths include ensuring 100% rendering consistency by retrieving data directly from the 3D volume texture [S1, unofficial]. Limitations include filtered data not rendering correctly in all engines (e.g., PovRay) without export [S2], and high multipliers for top-heavy density causing dark bottoms [S3, unofficial]. Use this method when generating volumetric density fields algorithmically without external assets [S1, unofficial].

## Background
Procedural density calculation is a fundamental technique in volume rendering, enabling the generation of complex volumetric data algorithmically [S1, unofficial]. It is widely used in cloud rendering, atmospheric effects, and scientific visualization [S1, unofficial][S4, unofficial]. The method has been implemented in various contexts, including GitHub-based cloud rendering optimizations [S1, unofficial], DF3 Viewer filters [S2], Houdini and Arnold workflows [S3, unofficial], and scientific visualization of ocean currents [S4, unofficial].

## Sources
[S1] Optimize cloud rendering with eroded Voronoi weather maps and stable linear raymarching, https://github.com/ricecake/boidsish/pull/679, fetched 2026-10-28 (unofficial)
[S2] DF3 Viewer Oosawa, https://qcganime.web.fc2.com/OOSAWA/MANUAL/FilterE.html, fetched 2026-10-29
[S3] Creating Cloudscapes with Houdini and Arnold, https://sergeneren.com/2019/09/07/creating-cloudscapes/, fetched 2026-10-30 (unofficial)
[S4] "Volume Rendering with Animation of Gulf Stream Currents", http://web.eng.ucsd.edu/~jschulze/publications/Ehrens2005.pdf, fetched 2026-10-29 (unofficial)
