---
layout: page
title: Installation
nav_order: 3
---

# Installation

## Docker
You can pull the [Docker](https://en.wikipedia.org/wiki/Docker_(software)) image containing the version of *adamantine* on master using:
``` bash
docker pull rombur/adamantine:latest
```
The release versions are also available. To get the `1.1` release, use:
``` bash
docker pull rombur/adamantine:1.1
```
To start an interactive container, use:
``` bash
docker run --rm -it rombur/adamantine:latest bash
```
or
``` bash
docker run --rm -it rombur/adamantine:1.1 bash
```

You will find *adamantine* in `/home/adamantine/bin`. More `docker run` options 
can be found in the Docker [documentation](https://docs.docker.com/reference/cli/docker/container/run/).

There are two methods to move file to/from the Docker container:
1. Mount a volume using the option `-v`. You launch the container using:
``` bash
docker run --rm -it -v /path/to/computer/folder:/path/to/image/folder rombur/adamantine:1.0 bash
```
Every file in `/path/to/computer/folder` (resp. `/path/to/image/folder`) will 
be visible in `/path/to/image/folder` (resp. `/path/to/computer/folder`). Note
that any file created inside the Docker container is created as *root* not as
a regular user. To run as you current host user, use `--user "$(id -u):$(id
-g)`.
2. Use `docker cp` to copy the files (see
   [here](https://docs.docker.com/reference/cli/docker/container/cp/)).

The Docker images cannot use GPUs.

## NIX
You can use [NIX](https://nixos.org) to install the development version and the
latest release of *adamantine*. You need to enable [Flakes](https://nixos.wiki/wiki/Flakes). 
To get a shell with adamantine temporarily installed, run:
``` bash
nix shell github:adamantine-sim/adamantine
```

To install this permanently, run:
``` bash
nix profile install github:adamantine-sim/adamantine
```

To get the latest stable release, use:
``` bash
nix shell github:adamantine-sim/adamantine#adamantine.versions.stable
```
Additional documentation can be found [here](https://github.com/adamantine-sim/adamantine/blob/master/NIX.md).

For the development build with ADIOS2 enabled, use the separate flake output:
```bash
nix shell github:adamantine-sim/adamantine#adamantine-adios2
```
If you are building from a checkout, `nix develop .#adios2` opens the
corresponding development shell. Pass `-DADAMANTINE_ENABLE_ADIOS2=ON` when
configuring your own build in that shell.

## Build from source
Installing *adamantine* requires:
* MPI
* A compiler that support C++17
* CMake: 3.15 or later
* Boost: 1.70.0 or later
* ArborX: 1.4.1 or later
* Trilinos: 14.4.0 or later
* deal.II: 
  - 9.5 for the 1.0 release 
  - 9.6 for the 1.1 release 
  - 9.8 for the development code on master

You need to compile ArborX with MPI support and deal.II with MPI, p4est, ArborX, and Trilinos support. If you want to use Exodus file, you also need Trilinos with SEACAS support.
*adamantine* also optionally supports profiling through [Caliper](https://github.com/llnl/Caliper).

An example on how to install all the dependencies can be found in
`ci/Dockerfile`. They can also be installed through
[spack](https://github.com/spack/spack).

To configure *adamantine* use:
```CMake
cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DDEAL_II_DIR=/path/to/dealii \
  -DBOOST_DIR=/path/to/boost \
/path/to/source/dir
```
Then simply use `make`. This will compile *adamantine* and create an executable
in a newly created `bin` subdirectory. You will find in this subdirectory the
executable and an example of input files.

The list of configuration options is:
* ADAMANTINE\_ENABLE\_ADIAK=ON/OFF
* ADAMANTINE\_ENABLE\_ADIOS2=ON/OFF (default: OFF)
* ADAMANTINE\_ENABLE\_CALIPER=ON/OFF
* ADAMANTINE\_ENABLE\_COVERAGE=ON/OFF
* ADAMANTINE\_ENABLE\_TESTS=ON/OFF
* BOOST\_DIR=/path/to/boost
* CMAKE\_BUILD\_TYPE=Debug/Release
* CALIPER\_DIR=/path/to/caliper (only if you enabled CALIPER)
* DEAL\_II\_DIR=/path/to/dealii
* ADIOS2\_DIR=/path/to/adios2/ (only if you enabled ADIOS2)

### Optional ADIOS2 output

ADIOS2 support is off by default. Enable it to write BP5 visualization or raw
finite-element data (see [post-processing input options](input_file.html#adios2-output)).

Install [ADIOS2](https://adios2.readthedocs.io/en/latest/setting_up/setting_up.html)
with MPI enabled (`-DADIOS2_USE_MPI=ON` when building ADIOS2 from source). Use
the same MPI implementation as your *adamantine* and deal.II builds. Configure
*adamantine* as above, adding these options:

```bash
-DADAMANTINE_ENABLE_ADIOS2=ON \
-DADIOS2_DIR=/path/to/adios2/lib/cmake/adios2
```

`ADIOS2_DIR` is the directory containing the ADIOS2 CMake package configuration; omit it if
CMake already finds the MPI-enabled installation. The configure output reports
the selected directory as `Found ADIOS2`. Build *adamantine* as usual.
