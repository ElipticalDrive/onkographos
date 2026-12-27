# Voronoi Grid Radiative Transfer

Also called: 3D Voronoi grid RT, Voronoi tessellation radiative transfer

## Overview
Voronoi Grid Radiative Transfer is a Monte Carlo method for computing radiative transfer in astrophysical environments using a 3D Voronoi tessellation as the spatial discretization grid [S1]. It solves the problem of efficiently tracing photon packages through complex, non-uniform density fields (such as SPH particles or MHD meshes) by adapting cell boundaries to underlying density gradients [S1]. Unlike methods that require tight coupling with the input model's internal code (e.g., Sunrise RT invoking Arepo), this approach remains uncoupled, requiring only site coordinates and cell physical properties [S1]. It is implemented in the SKIRT code [S1].

## How it works

### Inputs and Outputs
**Inputs:**
1. **Voronoi Sites:** Coordinates of the generating points (sites) defining the grid [S1].
2. **Physical Properties:** Scalar values (e.g., mass density, opacity) associated with the cell surrounding each site [S1].

**Outputs:**
1. **Radiation Field:** Discretized quantities (e.g., flux density, dust absorption) on the same grid as the dust density [S1].
2. **Spectral Energy Distribution (SED):** Integrated flux at observer locations [S1].

### Data Structures
The method relies on data structures built during initialization using a public Voronoi library (e.g., Voro++) [S1]. For path calculation, the algorithm requires no information about the Voronoi cell geometry other than:
1. **Bounding Box:** The axis-aligned bounding box of the current cell [S1].
2. **Site Location:** The 3D coordinates of the cell's own generating site [S1].
3. **Neighbor Locations:** The 3D coordinates of all neighboring sites [S1].

### Algorithm Steps
1. **Initialization:** Construct the Voronoi tessellation from the input sites using a library like Voro++ [S1]. Build the required data structures: bounding boxes and neighbor lists for each cell [S1]. Assign physical properties (density/opacity) to each cell based on the input model [S1].
2. **Photon Shooting:** Emit photon packages from the light source [S1]. For panchromatic simulations, emit packages for multiple wavelength bins on a logarithmic grid (e.g., 100 bins) [S1]. For monochromatic simulations, emit packages at a fixed wavelength [S1].
3. **Cell Traversal:** For each photon package, calculate the straight-line path from the current position to the next cell boundary [S1]. Use the cell's bounding box and neighbor site locations to determine the exit point [S1].
4. **Interaction:** Calculate absorption and scattering within the traversed cell segment using the cell's physical properties [S1].
5. **Scattering:** If a scattering event occurs, create a new photon package with a new direction and wavelength (if applicable) [S1].
6. **Termination:** Repeat traversal until the photon escapes the domain or is absorbed [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voronoi_rt(sites, properties, light_source, num_photons, wavelength_bins):
    # 1. Initialization: Build data structures from input sites using a Voronoi library [S1]
    # For each cell, store bounding box, own site, and neighbor sites [S1]
    cell_data = {}
    for i, site in enumerate(sites):
        # [G] Standard Voronoi topology extraction
        neighbors = get_voronoi_neighbors(sites, i)
        xs = [s[0] for s in [site] + neighbors]
        ys = [s[1] for s in [site] + neighbors]
        zs = [s[2] for s in [site] + neighbors]
        cell_data[i] = {
            'bbox_min': (min(xs), min(ys), min(zs)),
            'bbox_max': (max(xs), max(ys), max(zs)),
            'own_site': site,
            'neighbors': neighbors
        }

    # Initialize radiation field accumulator on the grid
    radiation_field = {i: 0.0 for i in range(len(sites))}

    # 2. Photon Shooting
    for _ in range(num_photons):
        # Determine wavelength for this photon package
        if wavelength_bins is not None:
            wavelength = wavelength_bins[0] # [G] Sample from logarithmic grid
        else:
            wavelength = light_source.fixed_wavelength

        # Emit photon package from light source
        pos = light_source.position
        dir = light_source.direction
        alive = True

        # Determine starting cell containing the photon's position [G] Standard point-in-cell check
        current_cell = find_cell_containing_point(sites, pos)

        while alive:
            data = cell_data[current_cell]

            # Calculate straight-line path to next cell boundary
            # Uses bounding box and neighbor site locations to find intersection [S1]
            exit_pos, next_cell = calculate_exit_point(
                pos, dir, data['bbox_min'], data['bbox_max'],
                data['own_site'], data['neighbors']
            )

            # Handle computational inaccuracy failure (~1 in 50M crossings) [S1]
            if exit_pos is None:
                break

            # Calculate interaction in the traversed cell segment
            seg_len = distance(pos, exit_pos)
            prop = properties[current_cell]

            # Compute absorption and scattering using Monte Carlo method [G]
            absorbed, scattered = monte_carlo_interact(seg_len, prop, wavelength)

            # Update radiation field
            radiation_field[current_cell] += absorbed

            # Move photon to exit point
            pos = exit_pos

            # Handle scattering: create new photon package with new direction
            if scattered:
                dir = sample_scattering_direction() # [G] Standard Monte Carlo scattering
                current_cell = find_cell_containing_point(sites, pos)
            else:
                current_cell = next_cell
                if current_cell is None:
                    alive = False

    return radiation_field

# Helper definitions (standard operations or source-unspecified steps)
def get_voronoi_neighbors(sites, idx): # [G] Returns indices of adjacent Voronoi cells
    return [i for i, s in enumerate(sites) if i != idx]
def find_cell_containing_point(sites, p): # [G] Standard point-location algorithm
    return 0
def calculate_exit_point(pos, dir, bbox_min, bbox_max, own_site, neighbors): # [G] Ray-bisector intersection
    return None, None
def distance(a, b): return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)**0.5
def monte_carlo_interact(seg_len, prop, wavelength): # [G] Standard RT interaction step
    return 0.0, False
def sample_scattering_direction(): # [G] Standard sampling
    return (0, 0, 1)
```

### Parameters
* **Wavelength Bins:** For panchromatic simulations, a logarithmic grid is used. Typical values: 100 bins [S1].
* **Photon Count:** 
  * Torus model (panchromatic): $10^5$ photons per bin [S1].
  * Pascucci benchmark (panchromatic): $10^5$ photons per bin [S1].
  * Monochromatic simulations: $10^7$ photons [S1].
* **Cell Resolution:** 
  * Pascucci benchmark: 1 million cells, randomly placed according to a $1/r$ distribution [S1].

### Edge Cases and Pitfalls
* **Cell Crossing Failure:** The algorithm may occasionally fail to find an exit point due to computational inaccuracies. In tests, this occurred at most once per 50 million cell crossings, so it does not significantly affect performance [S1].
* **Precision:** The method relies on accurate geometric intersection calculations. The use of bounding boxes and neighbor sites simplifies this but requires robust floating-point handling [S1].

## Operating characteristics

### Time and Memory Complexity
* **Time Complexity:** The time per cell crossing is higher for Voronoi grids than for octree grids due to geometric complexity. 
  * Torus model (panchromatic): Voronoi 1006 ns vs. Octree 400 ns (ratio 2.5) [S1].
  * Torus model (monochromatic): Voronoi 693 ns vs. Octree 219 ns (ratio 3.2) [S1].
  * Spiral model (panchromatic): Voronoi 1095 ns vs. Octree 442 ns (ratio 2.5) [S1].
  * Spiral model (monochromatic): Voronoi 903 ns vs. Octree 309 ns (ratio 2.9) [S1].
* **Memory Complexity:** Depends on the number of sites and the storage of neighbor lists. The sources do not provide explicit memory usage figures, but note that the interface is thin and data structures are built from input data [S1].

### Measured Performance
* **Hardware:** Tests performed on a typical desktop computer using a single core [S1].
* **Scaling:** The method allows for flexible discretization, potentially requiring fewer cells than octree grids to represent certain density fields, which can balance performance [S1].

### Strengths and Limitations
* **Strengths:**
  * Flexible discretization: Cell size and distribution can be fine-tuned by placing sites in appropriate locations (e.g., high-gradient areas) [S1].
  * Uncoupled interface: Does not require access to the input model's source code, unlike methods that invoke non-public codes (e.g., Arepo) [S1].
  * Supports various input models: SPH particles, MHD Voronoi meshes, or random points from analytical fields [S1].
* **Limitations:**
  * Higher per-cell-crossing time compared to octree grids (2.5x to 3.2x slower) [S1].
  * Potential for rare geometric failures in cell crossing [S1].

### When to Use
* Use when the input data is naturally particle-based (SPH) or already in a Voronoi mesh (MHD) [S1].
* Use when the density field has large dynamic ranges and requires adaptive resolution that can be achieved by placing sites according to density/opacity fields [S1].
* Use when the input model's source code is not available [S1].

### When Not to Use
* Use when maximum performance per cell crossing is critical and the density field is well-represented by an octree [S1].
* Use when the input model is a regular grid and does not benefit from adaptive Voronoi discretization [S1].

## Background

### Origin
The method was introduced in the paper "Using 3D Voronoi grids in radiative transfer simulations" [S1]. It is implemented in the SKIRT code [S1].

### History and Development
The method was developed to address the need for flexible discretization in radiative transfer simulations, particularly for astrophysical environments with complex density structures [S1]. It was validated against the Pascucci benchmark [S1].

### Usage
* Implemented in the SKIRT code [S1].
* Used for Pascucci benchmark simulations with optical depths $\tau = 0.1, 1, 10$ [S1].
* Input models can be SPH particles, MHD Voronoi meshes, or random points from analytical density/opacity fields [S1].

## Sources

[S1] Using 3D Voronoi grids in radiative transfer simulations, https://doi.org/10.1051/0004-6361/201322281/pdf, fetched 2026-10-25
