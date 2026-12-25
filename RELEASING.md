# Release checks

## Local verification

From a clean checkout with an empty `dist/` directory, run the following
commands in a virtual environment. The smoke check installs each distribution
in a separate temporary environment and needs access to a package index.

```sh
python -m pip install build twine ".[test]"
python -m pytest -q
python -m build
python -m twine check --strict dist/*
python scripts/check_dist.py
python scripts/smoke_dist.py
```

The build produces a source distribution and builds the wheel from it.
The manifest check compares both archives with the tracked Python modules
and a list of allowed metadata files. The smoke check runs the function and
source selection examples with base dependencies, checks the missing plotting
extra, then installs the sklearn extra and runs the model search example.

## Publisher settings

Before any upload, confirm project ownership and the publisher settings on
[PyPI](https://pypi.org/manage/project/hyponic/settings/publishing/) and
[TestPyPI](https://test.pypi.org/manage/project/hyponic/settings/publishing/).
These are separate accounts and project permissions.

Use [Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
with repository owner `slewie`, repository `HypONIC` and workflow filename
`publish-to-pypi.yml`. Match the publisher environment to the index exactly,
`testpypi` or `pypi`. Restrict both GitHub environments to `main` and configure
reviewers before enabling publication. Only the publish job requests an OIDC
token. The workflow does not use a stored package index token.

## Separate approvals

1. Check that Tests and Build and verify distributions passed on the same
   `main` commit. Record the distributions run ID, attempt and SHA-256 values.
   A retry of the install job uses the original build artifact. Enter the
   successful workflow attempt for publication. The verifier checks the run
   and finds the latest successful build job using the
   [workflow jobs API](https://docs.github.com/en/rest/actions/workflow-jobs).
   A full rerun creates new files that need fresh verification.
2. With approval for TestPyPI, manually run Publish verified distributions
   from `main` with that run ID, attempt and target `testpypi`. Check the published
   file hashes against the build log and verify installation.
3. With separate approval for PyPI, dispatch the same workflow with the
   same run ID, attempt and target `pypi`. Confirm that the commit and attempt match
   the tested files. Check the resulting hashes and version on PyPI.

A new main commit, expired artifact or new build requires a fresh verification.
Creating a GitHub release does not upload packages. See the
[Python packaging guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
for the build and publishing workflow.
