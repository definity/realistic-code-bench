# MultiPL-E evaluators (vendored)

`src/` is `evaluation/src/` from [nuprl/MultiPL-E](https://github.com/nuprl/MultiPL-E) at commit
`5d60ac014ea0e8567d7f24b8c733f129c6c5891c`, unmodified except that the
`safe_subprocess/evil_programs/` test samples were left out.

It is used as-is to score answers inside the kit's scorer image
(`docker/scorer/Dockerfile`), which installs toolchains for Python, C++ and Go only.

This directory is under MultiPL-E's license (`LICENSE`): BSD 3-clause with an added clause
that its contents may not be used as training data for machine-learning models. The rest of
this repository is MIT-licensed.
