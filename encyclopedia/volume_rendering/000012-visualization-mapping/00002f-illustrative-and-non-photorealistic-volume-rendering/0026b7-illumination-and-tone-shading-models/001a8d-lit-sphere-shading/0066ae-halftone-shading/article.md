# Halftone Shading

Also called: Disk-based halftone

## Overview
Halftone shading is a non-photorealistic illumination technique that represents gradual lighting variations through shading patterns of varying sizes, specifically disks whose radii are inversely proportional to illumination intensity [S1, unofficial]. It is provided as an illustrative shading option within the [Lit Sphere Shading](785-lit-sphere-shading.md) framework [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D model (point cloud or polygonal mesh), light position $LP$, surface normals $n_i$, view direction, and parameters $S_{all}$, $I_{shd}$, $A_{shd}$, $n$ [S1, unofficial].
*   **Output:** A rendered image containing scaled disks representing the shading intensity [S1, unofficial].

**Data Structures:**
*   **Illumination Value:** A scalar $L_i$ computed per point or triangle midpoint [S1, unofficial].
*   **Scaling Factor:** A scalar $S_{shd}$ computed per disk to determine its size [S1, unofficial].

**Numbered Steps:**
1.  Compute the illumination intensity $L_i$ at each point or triangle midpoint using the Phong illumination model referenced in the source [S1, unofficial].
2.  Calculate the scaling factor $S_{shd}$ using the defined formula [S1, unofficial].
3.  For point models, scale each shading disk by $S_{shd}$ [S1, unofficial].
4.  For polygonal models, render scaled shading disks at triangle midpoints, oriented orthogonal to the viewing direction [S1, unofficial].

**Formulas:**
The scaling factor $S_{shd}$ is calculated as:
$$S_{shd} = S_{all} \cdot I_{shd} \cdot A_{shd} \cdot L_i^{-n}$$
where $L_i$ is the illumination defined in Equation 1 of the source [S1, unofficial].

**Parameters:**
*   $S_{all}$: Global normalization factor for the scaling factor [S1, unofficial].
*   $I_{shd}$: Parameter controlling the overall intensity (darkness) of shading [S1, unofficial].
*   $A_{shd}$: Parameter controlling the stretching of the shading [S1, unofficial].
*   $n$: Parameter controlling the transition within the shade [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero or Negative Illumination:** The term $L_i^{-n}$ becomes undefined or infinite if $L_i \le 0$ [G]. A small positive clamp (e.g., $10^{-6}$) should be applied to $L_i$ before exponentiation [G].
*   **Polygonal Orientation:** For polygonal models, disks are oriented orthogonal to the viewing direction rather than the surface normal [S1, unofficial].
*   **Parameter Constraints:** The source does not specify valid ranges or constraints for $n$, $I_{shd}$, or $A_{shd}$ beyond their described roles [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def halftone_shading(points, normals, light_position, view_direction, params):
    """
    points: List of 3D coordinates (x, y, z)
    normals: List of 3D unit vectors (nx, ny, nz)
    light_position: 3D coordinate (lx, ly, lz)
    view_direction: 3D unit vector (vx, vy, vz)
    params: Dictionary containing S_all, I_shd, A_shd, n, and illumination parameters
    """
    S_all = params['S_all']
    I_shd = params['I_shd']
    A_shd = params['A_shd']
    n = params['n']
    
    rendered_disks = []
    
    for i in range(len(points)):
        x_i = points[i]
        n_i = normals[i]
        
        # Compute illumination L_i using Phong's model as referenced in the source [S1, unofficial]
        L_i = phong_illumination(x_i, n_i, light_position, view_direction, params)
        
        # Guard against zero or negative illumination to avoid undefined exponentiation [G]
        if L_i <= 0.0:
            L_i = 1e-6
            
        # Calculate scaling factor
        S_shd = S_all * I_shd * A_shd * (L_i ** (-n))
        
        disk = {
            'position': x_i,
            'scale': S_shd,
            'normal': n_i,
            'type': 'point'
        }
        rendered_disks.append(disk)
        
    return rendered_disks

def halftone_shading_polygonal(triangles, light_position, view_direction, params):
    """
    triangles: List of triangles, each defined by 3 vertices (v1, v2, v3)
    """
    S_all = params['S_all']
    I_shd = params['I_shd']
    A_shd = params['A_shd']
    n = params['n']
    
    rendered_disks = []
    
    for tri in triangles:
        v1, v2, v3 = tri
        
        # Compute triangle midpoint
        midpoint = (
            (v1[0] + v2[0] + v3[0]) / 3.0,
            (v1[1] + v2[1] + v3[1]) / 3.0,
            (v1[2] + v2[2] + v3[2]) / 3.0
        )
        
        # Compute triangle normal
        edge1 = (v2[0]-v1[0], v2[1]-v1[1], v2[2]-v1[2])
        edge2 = (v3[0]-v1[0], v3[1]-v1[1], v3[2]-v1[2])
        normal = cross_product(edge1, edge2)
        normal = normalize(normal)
        
        # Compute illumination at midpoint
        L_i = phong_illumination(midpoint, normal, light_position, view_direction, params)
        
        # Guard against zero or negative illumination [G]
        if L_i <= 0.0:
            L_i = 1e-6
            
        S_shd = S_all * I_shd * A_shd * (L_i ** (-n))
        
        # Disks are oriented orthogonal to the viewing direction [S1, unofficial]
        disk = {
            'position': midpoint,
            'scale': S_shd,
            'normal': view_direction,
            'type': 'polygonal'
        }
        rendered_disks.append(disk)
        
    return rendered_disks

def phong_illumination(point, normal, light_position, view_direction, params):
    # Standard Phong illumination model referenced in the source [G]
    light_dir = normalize((light_position[0]-point[0], light_position[1]-point[1], light_position[2]-point[2]))
    diffuse = max(0.0, dot(normal, light_dir))
    reflect = reflect(light_dir, normal)
    specular = pow(max(0.0, dot(reflect, view_direction)), params.get('shininess', 32))
    return diffuse + specular

def cross_product(v1, v2):
    return (
        v1[1]*v2[2] - v1[2]*v2[1],
        v1[2]*v2[0] - v1[0]*v2[2],
        v1[0]*v2[1] - v1[1]*v2[0]
    )

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if mag == 0:
        return (0, 0, 0)
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def reflect(I, N):
    return (
        I[0] - 2*N[0]*dot(I, N),
        I[1] - 2*N[1]*dot(I, N),
        I[2] - 2*N[2]*dot(I, N)
    )
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Halftone shading was introduced in [S1, unofficial] as one of several illustrative shading options for expressive anatomical illustrations based on scanned patient data [S1, unofficial]. It is part of a broader set of non-photorealistic rendering methods aimed at enhancing the clarity and aesthetic appeal of medical visualizations [S1, unofficial].

## Sources
[S1] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patient data, https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)
