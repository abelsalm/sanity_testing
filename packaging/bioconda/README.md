# Bioconda recipe (draft)

`meta.yaml` and `build.sh` are the recipe for the `sanity` package on [Bioconda](https://bioconda.github.io).
The recipe that Bioconda builds is the copy in `recipes/sanity/` of
[bioconda/bioconda-recipes](https://github.com/bioconda/bioconda-recipes); this folder is where it is drafted and tested.
It needs a release of Sanity that has the Makefile of this branch (`CXX`, `CXXFLAGS`, `make install`) and the GPU fit: 3.2.0.

## What the package is

* `Sanity`, `Sanity_distance` and `Sanity_gene_correlation` in the `bin` folder of the conda environment.
* linux-64, linux-aarch64, osx-64 and osx-arm64.
* x86-64 builds are compiled with `-march=x86-64-v3` and need a CPU with AVX2.
* The linux-64 build has the GPU fit, with the CUDA runtime linked statically (CUDA 12.9): the package depends on no
  CUDA package, needs only the NVIDIA driver to use a GPU, and fits on the CPU where there is none.
  The other platforms fit on the CPU.

## Before the pull request to Bioconda

1. Tag the release `v3.2.0`, then set the `sha256` of the release tarball in `meta.yaml`
   (`curl -L <url> | sha256sum`); `version` is 3.2.0 already.
2. Everyone under `recipe-maintainers` agrees to be listed: Bioconda pings them on the pull request and on
   every later update of the recipe.
3. Build and test on macOS (see below); so far only linux-64 has been built.

## Building it locally

`build_local.sh` builds the package from this checkout (the tracked files, with their uncommitted changes) and runs
the tests of the recipe. It needs an environment with `bioconda-utils`, on Linux or macOS (Intel or Apple Silicon):

```
mamba create -n bioconda -c conda-forge -c bioconda bioconda-utils
mamba activate bioconda
packaging/bioconda/build_local.sh
```

It ends with `BUILD SUCCESS` and the command that installs the built package into a new environment. To compare the
results of that installation with the references, add `numpy` to that environment, activate it, and run
`tests/compare.py` (see [tests/README.md](../../tests/README.md)) on the installed program, which the script looks
for in `bin`:

```
mkdir -p bin && ln -sf "$(command -v Sanity)" bin/Sanity
cd tests && python3 compare.py
```

On macOS, conda builds with clang and libc++, not with the GCC of Homebrew that the Makefile looks for by default.
If the build fails there, send the whole output: the likely places are the flags that `build.sh` adds for macOS.

## Checking the recipe as Bioconda does

In a clone of bioconda-recipes:

```
cp -r packaging/bioconda path/to/bioconda-recipes/recipes/sanity
cd path/to/bioconda-recipes
bioconda-utils lint recipes config.yml --packages sanity
bioconda-utils build recipes config.yml --packages sanity
```

With Docker, add `--docker --mulled-test` to build in Bioconda's own build image and test the package in an
otherwise empty container, as Bioconda's CI does. On a Mac with Docker this builds the Linux package of the Mac's
architecture, which is the only way to try linux-aarch64 before the pull request.
