#!/bin/bash
# Builds the sanity conda package from this checkout (the tracked files, with their uncommitted changes)
# instead of a release, and runs the tests of the recipe. Run it in an environment with bioconda-utils.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "${here}/../.." && pwd)
version=$(sed -n 's/.*SANITY_VERSION\[\] = "\(.*\)";.*/\1/p' "${repo}/src/Version.h")
work=$(mktemp -d)
trap 'rm -rf "${work}"' EXIT

mkdir -p "${work}/source" "${work}/recipes/sanity"
(cd "${repo}" && git ls-files -z | tar --null -T - -cf -) | tar -xf - -C "${work}/source"

cp "${here}/build.sh" "${here}/run_test.sh" "${work}/recipes/sanity/"
# The source of the recipe becomes the copy of this checkout, and the version the one of src/Version.h
awk -v version="${version}" -v path="${work}/source" '
    /^{% set version/ { print "{% set version = \"" version "\" %}"; next }
    /^  url:/         { print "  path: " path; next }
    /^  sha256:/      { next }
    { print }' "${here}/meta.yaml" > "${work}/recipes/sanity/meta.yaml"
printf 'channels:\n    - conda-forge\n    - bioconda\n' > "${work}/config.yml"

bioconda-utils build "${work}/recipes" "${work}/config.yml" --packages sanity --force
echo "Built sanity ${version}. The package is in ${CONDA_PREFIX:-the environment of bioconda-utils}/conda-bld; install it with"
echo "    conda create -n sanity-test -c ${CONDA_PREFIX:-<environment>}/conda-bld -c conda-forge -c bioconda sanity"
