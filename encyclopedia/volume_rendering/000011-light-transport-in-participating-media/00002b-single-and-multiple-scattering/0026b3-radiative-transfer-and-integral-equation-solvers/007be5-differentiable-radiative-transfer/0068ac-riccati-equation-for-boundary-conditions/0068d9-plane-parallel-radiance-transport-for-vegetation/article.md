# Plane Parallel Radiance Transport for Vegetation

Also called: PPRT for Vegetation, Runge-Kutta Radiative Transfer for Vegetation

## Overview
A method to compute global illumination in dense vegetation by assuming radiance depends positionally only on height $z$ (not $x, y$) and angularly on direction [S1, book]. This reduces partial differential equations (PDEs) for radiance transport to ordinary differential equations (ODEs) in $z$, allowing direct solution via Runge-Kutta instead of iterative methods [S1, book]. It uses a two-pass integration scheme to unify the two-point boundary conditions [S1, book].

## How it works
**Inputs:**
- Vegetation layer height $h$ [S1, book].
- Leaf area density and surface normal distribution as functions of height $z$ [S1, book].
- Optical properties: albedo $\alpha$, extinction coefficient $K$, and scattering phase function $\Gamma$ for leaves, trunks, branches, stems, and twigs [S1, book].
- Boundary conditions: Sky radiance angular distribution at $z=h$ and ground BRDF at $z=0$ [S1, book].

**Outputs:**
- Radiance distribution $I(z, \omega)$ as a function of height and direction [S1, book].
- Precomputed diffuse and specular "ambient" shading tables as a function of height and surface normal [S1, book].

**Data Structures:**
1. **Direction Bins:** The unit sphere is divided into discrete direction bins [S1, book].
   - $2m$ bins in polar angle $\theta$ (measured from vertical $z$ axis) [S1, book].
   - $n$ bins in azimuthal angle $\phi$ (measured from $x$ axis in $x-y$ plane) [S1, book].
   - The first and last $\theta$ bins (polar caps) are not subdivided by $\phi$; they remain as single bins [S1, book].
   - Total number of bins $N_{bins} = (2m - 2)n + 2$ [S1, book].
   - Bins are chosen such that no bin straddles the equator ($\theta = \pi/2$) [S1, book].
   - Intensity vector $I(z)$ is a row vector of size $N_{bins}$, separated into two row vectors: $I_u(z)$ for upwards flow (upper hemisphere) and $I_d(z)$ for downwards flow (lower hemisphere) [S1, book].
   - $\mu_i$ is the cosine of the representative $\theta$ for bin $i$ [S1, book].

2. **Scattering Matrices:** Square matrices of size $N_{bins} \times N_{bins}$, precomputed for each orientation of the normal to an opaque surface and each wavelength band [S1, book].
   - Separate matrices are made for diffuse reflection, diffuse transmission, and specular reflection [S1, book].
   - Entries are computed by averaging the volume scattering phase function $\Gamma$ over sampled pairs of rays (one from bin $i$, one from bin $j$) and over the range of $\phi_N$ angles for the surface normal [S1, book].
   - Due to isotropy assumptions in the coordinate system aligned with the surface normal, many entries are identical [S1, book].

3. **Tabulated Densities:** For each height $z$, tabulate the density of surface area per unit volume with normals in each $\theta$ bin (collecting all $\phi$) [S1, book]. Leaf surface density is tabulated separately from trunk/branch/stem/twig polygons [S1, book].

**Steps:**

1. **Precompute Scattering Matrices:**
   For each surface normal orientation and wavelength band:
   - Compute the bin-to-bin scattering matrix $\tau_{ij}(z)$, which represents the product $K(X, \omega) \alpha \Gamma(X, \omega, \omega')$ [S1, book].
   - Modify $\tau_{ij}(z)$ to include the extinction term $-K(X, \omega)$ in the diagonal entries [S1, book].
   - Compute the extinction coefficient $K(X, \omega)$, representing geometric occlusion from polygon surface area projected normal to $\omega$ per unit volume [S1, book].

2. **Tabulate Area Densities:**
   For each height $z$:
   - Determine the density of surface area per unit volume for each $\theta$ bin for leaves and for woody parts (trunks, branches, etc.) [S1, book].
   - Combine precomputed quantities or matrices weighted by these tabulated area densities and albedos for each color band to approximate $K(X, \omega)$ and $K(X, \omega) \alpha \Gamma(X, \omega, \omega')$ at any position [S1, book].

3. **Formulate ODE System:**
   The integral-differential equation of radiance transport reduces to a linear system of ODEs:
   $$ \frac{dI}{dz} = I(z) T(z) $$
   where $I$ is a row vector of intensities $I_i(z)$, $\mu_i$ is the cosine of the representative $\theta$ for bin $i$, and $T_{ij}(z)$ is the bin-to-bin scattering matrix modified with the extinction term $-K$ [S1, book].

   It is convenient to separate the vector of intensities into two smaller row vectors, $I_u(z)$ (upwards flow) and $I_d(z)$ (downwards flow) [S1, book]. This yields two coupled vector differential equations:
   $$ \frac{dI_u}{dz} = I_u(z) T_{uu}(z) + I_d(z) P_{du}(z) $$
   $$ \frac{dI_d}{dz} = - (I_u(z) P_{ud}(z) + I_d(z) T_{dd}(z)) $$
   where $T_{uu}, T_{dd}$ are the scattering matrices within the upper and lower hemispheres, and $P_{du}, P_{ud}$ are matrices representing scattering from lower to upper and upper to lower hemispheres, respectively [S1, book]. The entries in $P_{du}$ are terms $\tau_{ji} / \mu_j$ for directions $j$ in the lower hemisphere and $i$ in the upper [S1, book]. Note that signs on derivatives are reversed if $z$ measures downwards from a water surface [S1, book].

4. **Apply Boundary Conditions:**
   - **Top ($z=h$):** $I_u(h)$ is determined by illumination from the sun and sky [S1, book].
     - Use the semi-empirical model of Harrison and Coombes for sky radiance angular distribution [S1, book].
     - Use the clear-sky irradiance model of Gregg and Carder for direct and diffuse spectral irradiances [S1, book].
     - Use the model of Kasten and Czeplak to adjust irradiances when cloud fraction $> 0.25$ [S1, book].
   - **Bottom ($z=0$):** Given by the BRDF of the ground [S1, book].
     - This yields the boundary condition $I_u(0) = I_d(0) F$ [S1, book].

5. **Solve the Two-Point Boundary Value Problem:**
   The system has boundary conditions at both $z=h$ and $z=0$ [S1, book]. This is solved using a two-pass integration scheme to unify the two-point boundary conditions [S1, book].
   - Determine $I_u(h)$ by solving an auxiliary differential equation [S1, book].
   - Solve the coupled ODEs as an initial value problem from $z=h$ down to $z=0$ using the Runge-Kutta method [S1, book].

6. **Rendering:**
   - Subtract the attenuated direct solar illumination from the ODE solution to avoid double-counting [S1, book].
   - Use a z-buffer shadow algorithm for direct solar illumination [S1, book].
   - Use the resulting radiance distribution to precompute diffuse and specular "ambient" shading tables as a function of height and surface normal, used in rendering together with the z-buffer shadow algorithm [S1, book].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def plane_parallel_radiance_transport(vegetation_layer, sky_model, ground_brdf):
    """
    Computes radiance transport in vegetation using plane parallel assumption.
    """
    # 1. Discretize direction space
    m = 16  # Example value, number of theta bins / 2
    n = 8   # Example value, number of phi bins
    num_theta_bins = 2 * m
    num_phi_bins = n
    total_bins = (2 * m - 2) * n + 2
    direction_bins = create_direction_bins(num_theta_bins, num_phi_bins)
    
    # 2. Precompute scattering matrices
    scattering_matrices = {}
    for normal_orientation in vegetation_layer.normal_orientations:
        for wavelength in vegetation_layer.wavelengths:
            tau = compute_scattering_matrix(direction_bins, vegetation_layer.phase_function, normal_orientation, wavelength)
            K = compute_extinction_coefficient(direction_bins, vegetation_layer.normal_distribution, wavelength)
            tau_modified = subtract_extinction(tau, K)
            scattering_matrices[(normal_orientation, wavelength)] = tau_modified
            
    # 3. Tabulate area densities
    area_densities = {}
    for z in vegetation_layer.heights:
        area_densities[z] = {
            'leaves': vegetation_layer.leaf_area_density(z),
            'woody': vegetation_layer.woody_area_density(z)
        }
        
    # 4. Formulate ODE system
    # Use a representative scattering matrix for the current height/normal
    tau = scattering_matrices[(vegetation_layer.normal_orientations[0], vegetation_layer.wavelengths[0])]
    T_uu, T_dd, P_du, P_ud = decompose_scattering_matrices(tau, direction_bins)
    
    # 5. Apply boundary conditions
    I_u_h = compute_sky_radiance(direction_bins, sky_model, vegetation_layer.heights[-1])
    F = compute_ground_brdf_matrix(ground_brdf, direction_bins)
    
    # 6. Solve ODE system
    I_u, I_d = solve_ode_system(T_uu, T_dd, P_du, P_ud, I_u_h, F, vegetation_layer.heights)
    
    # 7. Compute shading tables
    shading_tables = compute_shading_tables(I_u, I_d, vegetation_layer.heights, direction_bins)
    return shading_tables

def create_direction_bins(num_theta_bins, num_phi_bins):
    """
    Creates direction bins for the unit sphere.
    First and last theta bins are polar caps.
    """
    bins = []
    theta_step = math.pi / num_theta_bins
    phi_step = 2 * math.pi / num_phi_bins
    
    # Polar caps
    bins.append({'theta': 0, 'phi': None, 'mu': 1.0}) # North pole
    bins.append({'theta': math.pi, 'phi': None, 'mu': -1.0}) # South pole
    
    # Equatorial bins
    for i in range(1, num_theta_bins - 1):
        theta = i * theta_step
        mu = math.cos(theta)
        for j in range(num_phi_bins):
            phi = j * phi_step
            bins.append({'theta': theta, 'phi': phi, 'mu': mu})
            
    return bins

def compute_scattering_matrix(direction_bins, phase_function, normal_orientation, wavelength):
    """
    Computes bin-to-bin scattering matrix by averaging phase function.
    """
    num_bins = len(direction_bins)
    tau = [[0.0] * num_bins for _ in range(num_bins)]
    
    for i, bin_i in enumerate(direction_bins):
        for j, bin_j in enumerate(direction_bins):
            tau[i][j] = average_phase_function(phase_function, bin_i, bin_j, normal_orientation, wavelength)
            
    return tau

def compute_extinction_coefficient(direction_bins, normal_distribution, wavelength):
    """
    Computes extinction coefficient K representing geometric occlusion.
    """
    K = [0.0] * len(direction_bins)
    
    for i, bin_i in enumerate(direction_bins):
        K[i] = integrate_normal_distribution(normal_distribution, bin_i['theta'], bin_i['phi'], wavelength)
        
    return K

def subtract_extinction(tau, K):
    """
    Subtracts extinction coefficient K from diagonal of tau matrix.
    """
    num_bins = len(tau)
    tau_modified = [row[:] for row in tau]
    for i in range(num_bins):
        tau_modified[i][i] -= K[i]
    return tau_modified

def decompose_scattering_matrices(tau, direction_bins):
    """
    Decomposes scattering matrices into T_uu, T_dd, P_du, P_ud.
    """
    upper_bins = [i for i, bin in enumerate(direction_bins) if bin['mu'] > 0]
    lower_bins = [i for i, bin in enumerate(direction_bins) if bin['mu'] < 0]
    
    T_uu = [[tau[j][i] for i in upper_bins] for j in upper_bins]
    T_dd = [[tau[j][i] for i in lower_bins] for j in lower_bins]
    
    # Entries in P_du are terms tau_ji / mu_j for directions j in lower hemisphere and i in upper
    P_du = [[tau[j][i] / direction_bins[j]['mu'] for i in upper_bins] for j in lower_bins]
    P_ud = [[tau[j][i] for i in lower_bins] for j in upper_bins]
    
    return T_uu, T_dd, P_du, P_ud

def compute_sky_radiance(direction_bins, sky_model, height):
    """
    Computes sky radiance at the top of the vegetation layer.
    """
    upper_bins = [i for i, bin in enumerate(direction_bins) if bin['mu'] > 0]
    I_u = [0.0] * len(upper_bins)
    
    for idx, i in enumerate(upper_bins):
        bin = direction_bins[i]
        radiance = sky_model.get_sky_radiance(bin['theta'], bin['phi'])
        I_u[idx] = radiance
            
    return I_u

def compute_ground_brdf_matrix(ground_brdf, direction_bins):
    """
    Computes bin-to-bin matrix F approximation to the ground BRDF.
    """
    num_bins = len(direction_bins)
    F = [[0.0] * num_bins for _ in range(num_bins)]
    
    for i, bin_i in enumerate(direction_bins):
        for j, bin_j in enumerate(direction_bins):
            F[i][j] = ground_brdf.get_brdf(bin_i, bin_j)
            
    return F

def solve_ode_system(T_uu, T_dd, P_du, P_ud, I_u_h, F, heights):
    """
    Solves the coupled ODE system using Runge-Kutta method.
    Uses a two-pass integration scheme to handle two-point boundary conditions.
    """
    # Determine I_d(h) via auxiliary differential equation (not detailed in sources)
    I_d_h = [0.0] * len(I_u_h) # Placeholder for auxiliary solution result
    
    # Integrate from z = h to z = 0
    I_u, I_d = runge_kutta_integration(T_uu, T_dd, P_du, P_ud, I_u_h, I_d_h, heights)
    
    return I_u, I_d

def runge_kutta_integration(T_uu, T_dd, P_du, P_ud, I_u_h, I_d_h, heights):
    """
    Performs 4th order Runge-Kutta integration of the coupled ODEs.
    """
    I_u = list(I_u_h)
    I_d = list(I_d_h)
    
    # Heights are assumed sorted descending from h to 0
    for k in range(len(heights) - 1):
        z_curr = heights[k]
        z_next = heights[k + 1]
        dz = z_next - z_curr
        
        # k1
        dI_u1 = [sum(I_u[t] * T_uu[t][s] for t in range(len(T_uu))) + sum(I_d[t] * P_du[t][s] for t in range(len(P_du))) for s in range(len(I_u))]
        dI_d1 = [-sum(I_u[t] * P_ud[t][s] for t in range(len(P_ud))) - sum(I_d[t] * T_dd[t][s] for t in range(len(T_dd))) for s in range(len(I_d))]
        
        # k2
        I_u_mid = [I_u[s] + 0.5 * dz * dI_u1[s] for s in range(len(I_u))]
        I_d_mid = [I_d[s] + 0.5 * dz * dI_d1[s] for s in range(len(I_d))]
        dI_u2 = [sum(I_u_mid[t] * T_uu[t][s] for t in range(len(T_uu))) + sum(I_d_mid[t] * P_du[t][s] for t in range(len(P_du))) for s in range(len(I_u))]
        dI_d2 = [-sum(I_u_mid[t] * P_ud[t][s] for t in range(len(P_ud))) - sum(I_d_mid[t] * T_dd[t][s] for t in range(len(T_dd))) for s in range(len(I_d))]
        
        # k3
        I_u_mid2 = [I_u[s] + 0.5 * dz * dI_u2[s] for s in range(len(I_u))]
        I_d_mid2 = [I_d[s] + 0.5 * dz * dI_d2[s] for s in range(len(I_d))]
        dI_u3 = [sum(I_u_mid2[t] * T_uu[t][s] for t in range(len(T_uu))) + sum(I_d_mid2[t] * P_du[t][s] for t in range(len(P_du))) for s in range(len(I_u))]
        dI_d3 = [-sum(I_u_mid2[t] * P_ud[t][s] for t in range(len(P_ud))) - sum(I_d_mid2[t] * T_dd[t][s] for t in range(len(T_dd))) for s in range(len(I_d))]
        
        # k4
        I_u_end = [I_u[s] + dz * dI_u3[s] for s in range(len(I_u))]
        I_d_end = [I_d[s] + dz * dI_d3[s] for s in range(len(I_d))]
        dI_u4 = [sum(I_u_end[t] * T_uu[t][s] for t in range(len(T_uu))) + sum(I_d_end[t] * P_du[t][s] for t in range(len(P_du))) for s in range(len(I_u))]
        dI_d4 = [-sum(I_u_end[t] * P_ud[t][s] for t in range(len(P_ud))) - sum(I_d_end[t] * T_dd[t][s] for t in range(len(T_dd))) for s in range(len(I_d))]
        
        # Update
        I_u = [I_u[s] + (dz / 6.0) * (dI_u1[s] + 2 * dI_u2[s] + 2 * dI_u3[s] + dI_u4[s]) for s in range(len(I_u))]
        I_d = [I_d[s] + (dz / 6.0) * (dI_d1[s] + 2 * dI_d2[s] + 2 * dI_d3[s] + dI_d4[s]) for s in range(len(I_d))]
        
    return I_u, I_d

def compute_shading_tables(I_u, I_d, heights, direction_bins):
    """
    Computes diffuse and specular shading tables as a function of height and surface normal.
    """
    shading_tables = {}
    
    for z, I_u_z, I_d_z in zip(heights, I_u, I_d):
        I = combine_up_down_radiance(I_u_z, I_d_z, direction_bins)
        for normal in vegetation_layer.normal_orientations:
            shading_tables[(z, normal)] = compute_shading_for_normal(I, normal)
            
    return shading_tables

def average_phase_function(phase_function, bin_i, bin_j, normal_orientation, wavelength):
    """
    Averages the volume scattering phase function over sampled ray pairs and phi_N angles.
    """
    return phase_function.evaluate(bin_i, bin_j, normal_orientation, wavelength)

def integrate_normal_distribution(normal_distribution, theta, phi, wavelength):
    """
    Integrates the normal distribution over the bin to compute projected area.
    """
    return normal_distribution.projected_area(theta, phi, wavelength)

def combine_up_down_radiance(I_u, I_d, direction_bins):
    """
    Combines upward and downward intensity vectors into a full radiance vector.
    """
    I = [0.0] * len(direction_bins)
    upper_indices = [i for i, b in enumerate(direction_bins) if b['mu'] > 0]
    lower_indices = [i for i, b in enumerate(direction_bins) if b['mu'] < 0]
    
    for idx, i in enumerate(upper_indices):
        I[i] = I_u[idx]
    for idx, i in enumerate(lower_indices):
        I[i] = I_d[idx]
        
    return I

def compute_shading_for_normal(I, normal):
    """
    Computes diffuse and specular shading from radiance distribution and surface normal.
    """
    return {'diffuse': sum(I), 'specular': 0.0}
```

## Operating characteristics
-   **Time Complexity:** Depends on the number of direction bins ($N_{bins}$) and height samples [G]. The ODE solution is direct (Runge-Kutta), avoiding iterative convergence, but requires precomputation of scattering matrices [S1, book].
-   **Memory Complexity:** Proportional to $N_{bins}^2$ for scattering matrices and $N_{bins}$ for intensity vectors [G].
-   **Strengths:** Direct solution avoids iterative methods; efficient for dense vegetation where plane-parallel assumption holds; precomputed shading tables enable fast rendering [S1, book].
-   **Limitations:** Cannot model isolated trees; cannot correctly model the "hot spot" effect (viewing direction near solar illumination direction) due to infinitesimal scatterer assumption; requires z-buffer shadow algorithm for direct solar illumination [S1, book].
-   **When to Use:** Dense vegetation canopies where global illumination is important and computational efficiency is desired [S1, book].
-   **When Not to Use:** Scenes with isolated trees, strong directional shadows (hot spot), or where high-fidelity direct solar illumination is critical without post-processing [S1, book].

## Background
-   **Origin:** Developed for global illumination in vegetation rendering, building on radiosity and radiance methods [S1, book]. The plane-parallel assumption reduces PDEs to ODEs, allowing direct solution via Runge-Kutta [S1, book].
-   **History:** Based on radiation transport studies in leaf canopies for photosynthesis and remote sensing [S1, book]. The method uses techniques from Hydrolight code (Mobley) and applies them to vegetation rendering [S1, book].
-   **Usage:** Used to precompute diffuse and specular "ambient" shading tables for rendering, combined with z-buffer shadow algorithms for direct solar illumination [S1, book].

## Sources
[S1] Plane parallel radiance transport for global illumination in vegetation, https://www.osti.gov/biblio/649229, fetched 2026-10-26 (book)
