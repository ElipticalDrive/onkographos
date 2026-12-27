# vtkMultiSurfaceWriterOF7

`vtkMultiSurfaceWriterOF7` is a custom sampled surface writer for OpenFOAM-7. It adds a new surface output format named `vtkMulti`, which writes multiple sampled scalar fields into a single VTK file for each sampled surface and output time.

This is useful when using the `surfaces` function object to sample cutting planes, iso-surfaces, or other sampled surfaces, while keeping all requested fields in one VTK file for easier visualization in ParaView.

## Features

* Adds a new surface format: `vtkMulti`
* Writes multiple scalar fields into one `.vtk` file
* Compatible with OpenFOAM-7 sampling function objects
* Supports ParaView reading through the legacy VTK format
* Keeps the original OpenFOAM `vtk` writer unchanged

## Directory Structure

```text
vtkMultiSurfaceWriterOF7/
├── Make/
│   ├── files
│   └── options
├── vtkMultiSurfaceWriter.C
├── vtkMultiSurfaceWriter.H
├── README.md
└── LICENSE.md
```

## Compilation

Load the OpenFOAM-7 environment first, then compile the library:

```bash
cd vtkMultiSurfaceWriterOF7
wclean
wmake
```

After successful compilation, the shared library will be generated in:

```bash
$FOAM_USER_LIBBIN/libsamplingMultiVTK.so
```

## Usage

Add the custom library and set `surfaceFormat` to `vtkMulti` in `system/controlDict`.

Example:

```cpp
functions
{
    surfaceSampling
    {
        type            surfaces;
        libs            ("libsampling.so" "libsamplingMultiVTK.so");

        enabled         true;
        writeControl    outputTime;

        interpolationScheme cellPoint;
        surfaceFormat   vtkMulti;

        fields
        (
            C7H16
            p
            T
            rho
            O2
            OH
            H2O
            N2
        );

        surfaces
        (
            Xplane
            {
                type cuttingPlane;
                planeType pointAndNormal;

                pointAndNormalDict
                {
                    normalVector (1 0 0);
                    basePoint    (0 0 0);
                }
            }
        );
    }
}
```

The output file will be written as a single VTK file for each sampled surface and output time, for example:

```text
postProcessing/surfaceSampling/0.001/Xplane.vtk
```

The generated VTK file contains the sampled geometry and all requested scalar fields in one file.

## Notes

* The writer currently targets scalar fields.
* The output uses legacy ASCII VTK format.
* Field data are written as `double` values.
* The original OpenFOAM `vtk` surface writer is not modified.
* The new format name is `vtkMulti`.

## License

This code is intended for use with OpenFOAM-7 and follows the licensing requirements of OpenFOAM-derived code. See `LICENSE.md` for details.
