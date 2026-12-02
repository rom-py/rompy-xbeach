=======
History
=======

rompy-xbeach sets up and runs the XBeach coastal model from Python or YAML. It is
the XBeach plugin of rompy. See the documentation at
https://rom-py.github.io/rompy-xbeach/.


********
Releases
********

0.3.0 (2026-12-02)
___________________

This release rewrites the package. ``Config`` is now built from components that
cover most of the XBeach parameters, the generated workspaces are tested against
current XBeach, and there are new docs. Configurations written for 0.2.0 must be
rewritten: see the `documentation <https://rom-py.github.io/rompy-xbeach/>`_ for
the new layout.

Breaking Changes
----------------
* The model settings that were fields of ``Config`` (for example ``breaktype``,
  ``cf``, ``morfac``, ``tintg`` and ``front``) have moved into components:
  ``physics``, ``sediment``, ``output``, ``flow_boundary``, ``tide_boundary``,
  ``hotstart`` and ``mpi``. ``Config.physics`` and its wave model are required.
* The data classes have moved from ``rompy_xbeach.boundary``, ``rompy_xbeach.data``
  and ``rompy_xbeach.forcing`` into the ``rompy_xbeach.data`` package (``bathy``,
  ``boundary``, ``wind`` and ``waterlevel``). Imports from the old modules must
  change.
* The wave boundaries with JONSWAP spectra write files named ``parametric-*.txt``,
  after the XBeach ``wbctype``.
* Requires rompy 0.6.0 or later.

New Features
------------
* **Physics**: the wave model (stationary, surfbeat or non-hydrostatic) with its
  breaking, roller and friction options; bed friction; wave-current interaction;
  vegetation; wind; viscosity; Coriolis; and the flow and wave numerics.
* **Sediment**: sediment transport, morphology, bed composition, bed update and
  groundwater.
* **Output**: the global, mean and point variables, the output locations, and the
  output times as intervals or files.
* **Boundaries**: the flow and tide boundary conditions, and new wave boundaries
  from files (JONSWAP, JONSWAP tables and SWAN spectra), constant parameters,
  parameter tables, time series, a previous run (``reuse``) and none (``off``).
* **Water levels**: ``CombinedWaterLevel`` combines tide constituents and a water
  level series.
* **Hotstart and MPI**: start a run from the end of another one, and set the MPI
  domain decomposition.
* **Validation**: options that XBeach refuses together are rejected when the
  configuration is created, for example a wave boundary type that the chosen wave
  model does not accept.
* **Docker**: public images ``ghcr.io/rom-py/xbeach``, with serial and MPI builds.
* **Documentation**: a new site with a user guide, a tutorial, examples and an
  index of every XBeach parameter and the field that sets it.

Bug Fixes
---------
* The left lateral extension of the bathymetry is fixed.
* The field descriptions give the defaults of XBeach, checked against its source.


0.2.0 (2025-05-22)
___________________

* ``rompy-binary-datasources`` is an optional dependency, installed with the
  ``extra`` extra.
* Pins rompy to 0.3.1.


0.1.0 (2025-04-09)
___________________

* First release on PyPI.
