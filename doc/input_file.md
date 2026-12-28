---
layout: default
parent: Run
title: Input file
nav_order: 1
usemathjax: true
---

# Input file
*adamantine* supports Boost INFO format and json. The input file is assumed to use the INFO format unless the file extension is `.json`.
The following options are available:

## boundary (required)
* **type**: type of boundary: `adiabatic`, `radiative`, `convective` and <span style="color:green">since 1.1</span> `clamped` and `traction_free`. Multiple types
can be chosen simultaneously by separating them by comma (required)
* **boundary\_X**: property tree describing the boundary condition of the faces with a boundary id of X (optional, <span style="color:green">since 1.1</span>)
* **boundary\_X.type**: type of the boundary (required if the property tree boundary\_X is present)
  In addition to the types listed above, an explicit `boundary_X` block can use
  `displacement` to prescribe one or more displacement components. Specify at
  most one mechanical type per boundary. If thermal physics is enabled, also
  include a thermal type, for example `adiabatic,displacement`. `displacement`
  is available <span style="color:green">since 1.2</span>.
* **boundary\_X.displacement**: required when `boundary_X.type` includes
  `displacement`. Set at least one component (`x` or `z` in 2D; `x`, `y` or `z`
  in 3D) to a nonempty formula giving the displacement in meters. The formulas
  can use the position (`x`, `z` in 2D; `x`, `y`, `z` in 3D) and the time `t`
  in seconds. For example, `boundary.boundary_0.displacement.z` can be
  `0.0001*t`. Unspecified components are not constrained by this condition.
  Use an explicit boundary ID, not `boundary.type` or `printed_surface.type`.
* **printed\_surface**: property tree describing the boundary condition of the surface being printed (optional, <span style="color:green">since 1.1</span>)
* **printed\_surface.type**: type of the boundary (required if the property tree printed\_surface is present). 
  This boundary condition is only applied to the thermal physics. The mechanical
  physics is always `traction_free` on this boundary.

## discretization (required):
* **thermal** (required if *physics.thermal* is true):
  * **fe\_degree**: degree of the finite element used (required)
  * **quadrature**: quadrature used: `gauss` or `lobatto` (default value: `gauss`)
* **mechanical** (required if *physics.mechanical* is true):
  * **fe\_degree**: degree of the finite element used (required)

## geometry (required):
* **dim**: the dimension of the problem (2 or 3, required)
* **import\_mesh**: true or false (required)
* if import\_mesh is true:
  * **mesh\_file**: The filename for the mesh file (required)
  * **mesh\_format**: `abaqus`, `assimp`, `unv`, `ucd`, `dbmesh`, `gmsh`, `tecplot`, `xda`, `vtk`,
  `vtu`, `exodus`, or `default`, i.e., use the file suffix to try to determine the
  mesh format (required)
  * **mesh\_scale\_factor**: Apply a uniform scaling factor to the mesh (e.g. if the mesh is defined
  in mm or inches instead of m) (default value: 1, <span style="color:red">removed in 1.1, use `units.mesh` instead</span>)
  * **reset\_material\_id**: Clear the material IDs defined in the mesh and set them all to zero so 
    all material properties are given by the `material_0` input block: true or false (default value: false)
* if import\_mesh is false:
  * **length**: the length of the domain in meters (required)
  * **height**: the height of the domain in meters (required)
  * **width**: the width of the domain in meters (only in 3D)
  * **length\_origin**: the reference location in the length direction (default value: 0)
  * **height\_origin**: the reference location in the height direction (default value: 0)
  * **width\_origin**: the reference location in the width direction (only in 3D) (default value: 0)
  * **length\_divisions**: number of cell layers in length (default value: 10)
  * **height\_divisions**: number of cell layers in the height (default value: 10)
  * **width\_divisions**: number of cell layers in width (only in 3D) (default value: 10)
* **material\_height**: global z coordinate in meters below which cells initially
  contain material. The test uses the cell center, not the top face of the cell,
  and is independent of `height_origin` (default value: 1e9)
height the domain is empty. The height is in meters (default value: 1e9)
* **use\_powder**: the additive manufacturing process use powder: true or false
(default value: false)
* if use\_powder is true:
  * **powder\_layer**: thickness of the initial layer of powder in meters (required)
* **material\_deposition**: material is deposed during the simulation: true or
false (default value: false)
* if material\_deposition is true:
  * **material\_deposition\_method**: `file` or `scan_paths`
  * if material\_deposition\_method is file:
      * **material\_deposition\_file**: material deposition filename
  * if material\_deposition\_method is scan\_paths:
      * **deposition\_length**: length of material deposition boxes along the scan direction in meters (required)
      * **deposition\_width**: width of material deposition boxes (in the plane of the material, normal to the scan direction, 3D only) in meters (required)
      * **deposition\_height**: height of material deposition boxes (out of the plane of the material) in meters (required)
      * **deposition\_lead\_time**: amount of time before the scan path reaches a point that the material is added in seconds (required)
      * **deposition\_time**: add the material in bigger lumps in seconds (optional)

## materials (required):
* **n\_materials**: number of materials (required)
* **property\_format**: format of the material property: `table` or `polynomial`. For `table`, the format of the material properties is as follows: `temperature_1,value_1|temperature_2,value_2|...` with `temperature_1 < temperature_2`. For `polynomial`, the format is as follows: `coeff_0,coeff_1,coeff_2` where `coeff_0` is the coefficient of `T^0`, `coeff_1` is the coefficient of `T^1`, etc (required)
* **initial\_temperature**: initial temperature of all the materials in kelvins (default value: 300)
* **new\_material\_temperature**: temperature of all the material that is being added during the process in kelvins (default value: 300)
* **material\_X**: property tree for the material with number X
* **material\_X.Y**: property tree where Y is either liquid, powder, or solid
(one is required)
* **material\_X.Y.Z**: Z can be (all the properties are optional):
  * **density** in kg/m^3 
  * **specific_heat** in J/(K\*kg)
  * **thermal_conductivity_x**, resp. `y` or `z`, in the direction `x`, resp. `y` or `z` (in 2D only `x` and `z` are used), in W/(m\*K)
  * **emissivity** in W/(m^2\*K)
  * **convection_heat_transfer_coef** in W/(m^2\*K)
  * **lame_first_parameter** in Pa
  * **lame_second_parameter** in Pa
  * **thermal_expansion_coef** in 1/K
  * **plastic_modulus** in Pa
  * **isotropic_hardening**, a coefficients coefficient between 0 (no isotropic hardening) and 1 (no kinematic hardening)
  * **elastic_limit** in Pa
* **material\_X.A**: A is either `solidus` in kelvins, `liquidus` in kelvins, `latent_heat`
in `J/kg`, `radiation_temperature_infty` in kelvins, or `convection_temperature_infty`
  in kelvins (optional)

## physics (required):
* **thermal**: thermal simulation: true or false (required)
* **mechanical**: mechanical simulation: true or false (required)
* if both thermal and mechanical parameters are true, solve a coupled thermo-mechanics problem

## post\_processor (required):
* **filename\_prefix**: prefix of output files (required)
* **time\_steps\_between\_output**: number of time steps between the fields being written to the output files (default value: 1)
* **additional\_output\_refinement**: additional levels of refinement for the output (default value: 0)
* **output\_on\_data\_assimilation**: output fields just before and just after data assimilation (default value: true, <span style="color:green">since 1.1</span>)
* **adios2\_visualization\_output**: write a BP5 visualization time series in
  `<filename_prefix>.bp` instead of the usual `.vtu`, `.pvtu`, and `.pvd` files
  (default value: false, <span style="color:green">since 1.2</span>, require an [ADIOS2-enabled build](install.html#optional-adios2-output)). Open the
  dataset in a ParaView build with a BP5-capable ADIOS2 VTX reader.
* **adios2\_raw\_output**: also write the native finite-element data in BP5,
  one `<filename_prefix>.<time_step>.<rank>.raw.bp` dataset per output step and
  MPI rank (default value: false, <span style="color:green">since 1.2</span>, require an [ADIOS2-enabled build](install.html#optional-adios2-output)).
  This includes mesh and DoF metadata, solution coefficients, quadrature data,
  and material state. Mechanical output also includes stress and equivalent
  plastic strain. Floating-point values are stored as doubles without the
  visualization resampling. Use an ADIOS2 reader for benchmarking or analysis.

## refinement (required):
* **n\_refinements**: number of times the cells on the paths of the beams
are refined (default value: 2)
* **beam\_cutoff**: the cutoff value of the heat source terms above which beam-based refinement occurs (default value: 1e-15, <span style="color:red">removed in 1.1</span>)
* **coarsen\_after\_beam**: whether to coarsen cells where the beam has already passed (default value: false)
* **time\_steps\_between\_refinement**: number of time steps after which the
  refinement process is performed (default value: 10)

## sources (required):
* **n\_beams**: number of heat source beams (required)
* **print\_heat\_input**: print the total heat input absorbed by the object at each time step (default value: false, <span style="color:green">since 1.1</span>)
* **beam\_X**: property tree for the beam with number X
* **beam\_X.type**: type of heat source: `goldak`, `electron_beam`, `gaussian`,
    or `cube` (required)
* **beam\_X.scan\_path\_file**: scan path filename (required)
* **beam\_X.scan\_path\_file\_format**: format of the scan path: `segment` or
`event_series` (required)
* **beam\_X.max\_power**: maximum power of the beam in watts (required)
* **beam\_X.depth**: maximum depth reached by the heat source in meters (required)
* **beam\_X.absorption\_efficiency**: absorption efficiency of the beam equivalent
to `energy_conversion_efficiency * control_efficiency` for electron beam. Number
between 0 and 1 (required).
* **beam\_X.diameter**: diameter of the beam in meters (default value: 2e-3)
* **beam\_X.A**: coefficient controlling the dependence of the Gaussian heat
  source's axial shape exponent on the depth-to-radius aspect ratio (required
  for `gaussian`)
* **beam\_X.B**: offset in the Gaussian heat source's axial shape exponent
  (required for `gaussian`)

For a `gaussian` heat source, the axial shape exponent is calculated as
$$k = 2^{\operatorname{clamp}(A\log_2(\max(1,d/r)) + B, 0, 9)}$$, where $$d$$
is the heat-source depth and $$r$$ is its radius.

## time\_stepping (required):
* **method**: name of the method to use for the time integration: `forward_euler`,
`rk_third_order`, or `rk_fourth_order` (required)
* **scan\_path\_for\_duration**: if the flag is true, the duration of the simulation is determined by the duration of the scan path. In this case the scan path file needs to contain SCAN\_PATH\_END to terminate the simulation. If the flag is false, the duration of the simulation is determined by the duration input. Note that if the scan path file is using the [segment format]({{site.baseurl}}/doc/scan_path.html#segment-format), the value of the number of path segments in the scan path file must be at least equal to the number of segments plus one (default value: false, <span style="color:green">since 1.1</span>)
* **duration**: duration of the simulation in seconds (<span style="color:red">required for 1.0,</span> <span style="color:green">since 1.1 only required if scan\_path\_for\_duration is false</span>)
* **time\_step**: length of the time steps used for the simulation in seconds (required)
* **mechanical\_time\_step\_factor**: Allow mechanical simulation time step to be a multiple of the thermal time step. The mechanical and thermal simulations are also synchronized at every output interval (default value: 1 <span style="color:green">since 1.2</span>)

## body\_forces (optional, <span style="color:green">since 1.2</span>)
* **gravity**: whether to add gravity during mechanical simulation (`true` or `false`) (required if `body_forces` is present)

## checkpoint (optional):
* **time\_steps\_between\_checkpoint**: number of time steps after which checkpointing is performed (required)
* **filename\_prefix**: prefix of the checkpoint files (required)
* **overwrite\_files**: if true the checkpoint files are overwritten by newer ones. If false, the time steps is added to the filename prefix (required)

## data\_assimilation (optional):
* **assimilate\_data**: whether to perform data assimilation (default value: false)
* **localization\_cutoff\_function**: function used to decrease the sample covariance as the relevant points become farther away: gaspari\_cohn, step\_function, none (default: none)
* **localization\_cutoff\_distance**: distance at which sample covariance entries are set to zero (default: infinity)
* **augment\_with\_beam\_0\_absorption**: whether to augment the state vector with the beam 0 absorption efficiency (default: false)
* **augment\_with\_beam\_0\_max_power**: whether to augment the state vector with the beam 0 max power (default: false)
* **solver**:
  * **max\_number\_of\_temp\_vectors**: maximum number of temporary vectors for the GMRES solve (optional)
  * **max\_iterations**: maximum number of iterations for the GMRES solve (optional)
  * **convergence\_tolerance**: convergence tolerance for the GMRES solve (optional)

## ensemble (optional):
* **ensemble\_simulation**: whether to perform an ensemble of simulations (default value: false)
* **ensemble\_size**: number of ensemble members for the ensemble Kalman filter (EnKF) (default value: 5)
* **initial\_temperature\_stddev**: standard deviation for the initial temperature of the material (default value: 0.0, <span style="color:red">removed in 1.1</span>)
* **new\_material\_temperature\_stddev**: standard deviation for the temperature of material added during the process (default value: 0.0, <span style="color:red">removed in 1.1</span>)
* **beam\_0\_max\_power\_stddev**: standard deviation for the max power for beam 0 (if it exists) (default value: 0.0, <span style="color:red">removed in 1.1</span>)
* **beam\_0\_absorption\_efficiency\_stddev**: standard deviation for the absorption efficiency for beam 0 (if it exists) (default value: 0.0, <span style="color:red">removed in 1.1</span>)
* **variable_stddev**: standard deviation associated to `variable`. `variable` is an other entry in the input file, for instance `sources.beam_0.max_power`. The input file accepts multiple `variable_stddev` at once. Note that this only works for scalar value and therefore it does not work for temperature dependent variables (<span style="color:green">since 1.1</span>).

## experiment (optional):
* **read\_in\_experimental\_data**: whether to read in experimental data (default: false)
* **file**: format of the file names. The format is pretty arbitrary, the keywords \#frame
and \#camera are replaced by the frame and the camera number. The format of
the file itself should be csv. (required)
* **format**: format of the experimental data, either `point_cloud`, with
    `(x, y, z, temperature)` per line, or `ray`, with `(pt0_x, pt0_y, pt0_z,
     pt1_x, pt1_y, pt1_z, temperature)` per line, where the ray starts at `pt0`
    and passes through `pt1`. For both the format, the first line is an
    arbitrary header that is ignored (required)
* **first\_frame**: number associated to the first frame (default value: 0)
* **last\_frame**: number associated to the last frame (required)
* **first\_camera\_id**: number associated to the first camera (required)
* **last\_camera\_id**: number associated to the last camera (required)
* **log\_filename**: the (full) filename of the log file that lists the timestamps for each frame from each camera. The format of file is `frame_id, frame time of the first camera, frame time of the second camera, etc.` Note that the timestamps are not assumed to match the simulation time frame. The `first_frame_temporal_offset` parameter controls the simulation time corresponding to the first camera frame (required)
* **first\_frame\_temporal\_offset**: a uniform shift to the timestamps from all cameras to match the simulation time (default value: 0.0)
* **estimated\_uncertainty**: the estimate of the uncertainty in the experimental data points as given by a standard deviation 
  (under the simplifying assumption that the error is normally distributed and independent for each data point) (default value: 0.0).
* **output\_experiment\_on\_mesh**: whether to output the experimental data
    projected onto the simulation mesh at each experiment time stamp (default: true)

## memory\_space (optional): 
* `device` (use GPU if Kokkos was compiled with GPU support) or `host` (use CPU) (default value: host)

## microstructure (optional): 
* **filename\_prefix**: prefix of the output file of the temperature gradient, the cooling rate, and the interface velocity at the liquidus. The format of the file is x y (z) temperature gradient (K/m) cooling rate (K/s) the inteface velocity (m/s)  (required, <span style="color:green">since 1.1</span>)

## profiling (optional):
* **timer**: output timing information (default value: false)
* **caliper**: configuration string for Caliper (optional)

## restart (optional):
* **filename\_prefix**: prefix of the restart files (required)

## units (optional): 
* **mesh**: coordinate unit for imported meshes and STL files. Either millimeter,
  centimeter, inch, or meter. Enter generated box dimensions and origins in meters.
  This option does not rescale material height, experimental point coordinates, or 
  file-based deposition boxes (default value: meter).
* **heat\_source** (optional):
  * **power**: unit used for the power of the heat sources. Either milliwatt or
    watt (default value: watt)
  * **velocity**: unit used for the velocity of the heat sources. Either
    millimeter/second, centimeter/second, or meter/second (default value: meter/second)
  * **dimension**: unit used for the dimension of the heat sources. Either
    millimeter, centimeter, inch, or meter (default value: meter)
  * **scan\_path**: unit used for the scan path of the heat sources. Either
    millimeter, centimeter, inch, or meter (default value: meter)

## verbose\_output (optional): 
* true or false (default value: false)
