# Scanline Trilinear Interpolation
    Also called: Not given in the sources.
    ## Overview
    Renders a 2D projection slice of a 3D voxel grid using trilinear interpolation of voxel values along scanlines [S1, unofficial].
    ## How it works
    **Inputs:** `t` (4x4 transform matrix), `nx` (number of samples per scanline), `voxels` (3D voxel grid), `lut` (lookup table), `dest` (output buffer pointer), `y_out`, `z_out` (output coordinates defining the scanline) [G].
    **Data Structures:** `t` is a 4x4 matrix where the step vector is derived from the first column [S1, unofficial].
    **Algorithm:**
    1. Calculate start point `p0` at output position `(0, y_out, z_out)` using transform `t` [S1, unofficial].
    2. Extract `x0, y0, z0` from `p0` [S1, unofficial].
    3. Extract step sizes `dx, dy, dz` from `t.m[0][0]`, `t.m[1][0]`, `t.m[2][0]` [S1, unofficial].
    4. Loop `ix` from `0` to `nx-1`: call `trilinear(x0, y0, z0)` to get interpolated value, index `lut` with this value, write to `dest`, increment `dest`, then increment `x0, y0, z0` by `dx, dy, dz` [S1, unofficial].
    **Trilinear Interpolation Formula:** Given a point $(x, y, z)$ in voxel space, let $i = \lfloor x \rfloor, j = \lfloor y \rfloor, k = \lfloor z \rfloor$ [G]. Let $fx = x - i, fy = y - j, fz = z - k$ [G]. Let $V(i,j,k)$ be the voxel value at integer coordinates [G].
    $$
    \begin{aligned}
    c_{000} &= V(i, j, k) \\
    c_{100} &= V(i+1, j, k) \\
    c_{010} &= V(i, j+1, k) \\
    c_{110} &= V(i+1, j+1, k) \\
    c_{001} &= V(i, j, k+1) \\
    c_{101} &= V(i+1, j, k+1) \\
    c_{011} &= V(i, j+1, k+1) \\
    c_{111} &= V(i+1, j+1, k+1)
    \end{aligned}
    $$
    Interpolate along x:
    $$
    \begin{aligned}
    w_{00} &= c_{000}(1-fx) + c_{100}fx \\
    w_{10} &= c_{010}(1-fx) + c_{110}fx \\
    w_{01} &= c_{001}(1-fx) + c_{101}fx \\
    w_{11} &= c_{011}(1-fx) + c_{111}fx
    \end{aligned}
    $$
    Interpolate along y:
    $$
    \begin{aligned}
    w_0 &= w_{00}(1-fy) + w_{10}fy \\
    w_1 &= w_{01}(1-fy) + w_{11}fy
    \end{aligned}
    $$
    Interpolate along z:
    $$ v = w_0(1-fz) + w_1fz $$ [G].
    **Parameters:** `nx` is the scanline length [G]. `t` defines the projection geometry [G].
    **Edge Cases:** Coordinates outside the voxel grid bounds must be clamped or wrapped [G]. Floating-point accumulation of `x0, y0, z0` may cause drift over long scanlines; periodic re-calculation from `p0` is recommended for high precision [G].
    **Pseudocode:**
    ```python
    def transform_point(m, p):
        return [
            m[0][0]*p[0] + m[0][1]*p[1] + m[0][2]*p[2] + m[0][3],
            m[1][0]*p[0] + m[1][1]*p[1] + m[1][2]*p[2] + m[1][3],
            m[2][0]*p[0] + m[2][1]*p[1] + m[2][2]*p[2] + m[2][3],
            m[3][0]*p[0] + m[3][1]*p[1] + m[3][2]*p[2] + m[3][3]
        ]

    def trilinear(voxels, x, y, z):
        ix, iy, iz = int(x), int(y), int(z)
        fx, fy, fz = x - ix, y - iy, z - iz
        # Clamp indices to valid bounds [G]
        ix = max(0, min(ix, voxels.W - 2))
        iy = max(0, min(iy, voxels.H - 2))
        iz = max(0, min(iz, voxels.D - 2))
        c000 = voxels[ix, iy, iz]
        c100 = voxels[ix+1, iy, iz]
        c010 = voxels[ix, iy+1, iz]
        c110 = voxels[ix+1, iy+1, iz]
        c001 = voxels[ix, iy, iz+1]
        c101 = voxels[ix+1, iy, iz+1]
        c011 = voxels[ix, iy+1, iz+1]
        c111 = voxels[ix+1, iy+1, iz+1]
        w00 = c000*(1-fx) + c100*fx
        w10 = c010*(1-fx) + c110*fx
        w01 = c001*(1-fx) + c101*fx
        w11 = c011*(1-fx) + c111*fx
        w0 = w00*(1-fy) + w10*fy
        w1 = w01*(1-fy) + w11*fy
        return w0*(1-fz) + w1*fz

    def scanline_trilinear_interpolation(t, nx, voxels, lut, dest, y_out, z_out):
        p0 = transform_point(t, (0, y_out, z_out))
        x0, y0, z0 = p0[0], p0[1], p0[2]
        dx = t[0][0]
        dy = t[1][0]
        dz = t[2][0]
        for ix in range(nx):
            v = trilinear(voxels, x0, y0, z0)
            dest.write(lut[v])
            x0 += dx
            y0 += dy
            z0 += dz
    ```
    ## Subtopics
    ### Layered Volume Rendering
    Approximates a 3D volume by rendering a series of parallel 2D slices perpendicular to the viewing direction and blending them together. It visualizes volumetric data without full ray-marching by leveraging pre-sampled 3D textures. When to choose: When full volumetric blending is needed instead of a simple 2D projection. Link: [Layered Volume Rendering](24361-layered-volume-rendering.md).
    ## Operating characteristics
    Not given in the sources.
    ## Background
    Not given in the sources.
    ## Sources
    [S1, unofficial] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
