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
and a list of allowed metadata files. Run the smoke check on Python 3.10,
3.11 and 3.13 to cover the minimum and the test matrix. Each archive starts
in a fresh environment. The check runs Python in isolated mode, verifies
the import location, runs `pip check` after each installation and prints
the installed versions.

| Installation stage | Check outside the source tree |
| --- | --- |
| Base | Check the nine pairs, constrained search and missing `parallel` and `plot` hints. Run the function and source selection examples. Resume the [memory walkthrough](docs/finite-search.md#memory-budget-walkthrough) after seven trials and verify the decision at both caps. |
| Add `parallel` | Compare process and async results, reopen the SQLite journal and check the recorded trials. |
| Add `sklearn` | Use shared folds, count the cached refit and evaluate on a held-out test set. |
| Add `plot` | Render fitness and timing figures with the non-interactive Agg backend. |

The function search and plotting snippets run directly against the installed
package. The smoke check copies the scripts from `examples/` into the temporary
directory. These scripts and the benchmark data require a checkout to obtain.

Build the documentation with warnings treated as errors in a separate
Python 3.11 environment using the pinned documentation requirements.

```sh
python -m pip install -r documentations/requirements.txt
python -m sphinx -W -E -b html documentations/source documentations/build/html
```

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

Record the project role, publisher match and GitHub environment protections
for each index separately. If a setting is missing or cannot be inspected,
mark that index as blocked. Repository access alone cannot establish upload
rights. Keep credentials and session data out of release records.

## Test the workflow filters offline

The distributions build runs this check before packaging, with read-only
repository access. To repeat it in a disposable environment, install the
Python bindings for jq and a YAML parser.

```sh
python -m pip install jq PyYAML
python scripts/check_release_workflow.py
```

The check reads `distributions.yml` and `publish-to-pypi.yml`. It checks
artifact names and attempt outputs for build, installation and publication.
It runs the verifier's jq filters on synthetic runs and paginated job lists
using the configured build job name. It makes no API calls and executes
no workflow shell steps. Check environment protections and publisher
bindings separately.

For example, if attempt 1 built the files and attempt 2 only retried
installation, record `build_attempt=2` and artifact `distributions-1`.
If attempt 2 rebuilt the files, verify `distributions-2` instead.
A failed or unfinished latest build blocks selection of an older artifact.

## Verify the candidate from main

Use a clean checkout of the exact reviewed `main` SHA. Record the links
and conclusions of Tests and Build and verify distributions for that SHA.
Check the push event, workflow path, latest successful run attempt and
build job as described above. Record the artifact name and expiry. Stop
if the artifact has expired or the current main SHA has changed.

Start with an empty `dist/`. Set `RUN_ID` to the distributions run ID and
`BUILD_JOB_ATTEMPT` to the attempt that built the files. Copy the two
individual SHA-256 values from that job's `sha256sum dist/*` log lines
into `WHEEL_SHA256` and `SDIST_SHA256`. The artifact ZIP has a separate
digest. For 0.2.0 run the following checks from the repository root.

```sh
gh run download "$RUN_ID" -n "distributions-$BUILD_JOB_ATTEMPT" -D dist
python scripts/check_dist.py --verify-release 0.2.0 "$WHEEL_SHA256" "$SDIST_SHA256"
python -m twine check --strict dist/*
python scripts/smoke_dist.py
```

In release mode, `check_dist.py` reads the selected Git commit (`HEAD`)
directly. Match the printed SHA to the workflow run. The check compares
both sets of Python modules, licenses, package descriptions and the source
distribution's README, changelog, manifest and pyproject.toml with that
commit. It normalizes CRLF and LF and tolerates final newline differences
in generated descriptions. Build timestamps and generated metadata can
vary across rebuilds. Keep the run ID, attempts and original hashes even
when the source contents match.

Check each command's exit status before continuing. Record filenames,
verified hashes, the regression results and any remaining blockers.
Keep local builds separate. Review the migration notes and examples
against the downloaded files. Record technical readiness, publisher
access and approval for each index separately.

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
