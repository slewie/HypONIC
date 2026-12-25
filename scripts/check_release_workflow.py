"""Check artifact handoffs and run the actual release filters on local fixtures."""

import os
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import jq
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
RUN_ATTEMPT = "${{ github.run_attempt }}"
RUN = {
    "event": "push",
    "head_branch": "main",
    "head_sha": "a" * 40,
    "conclusion": "success",
    "run_attempt": 2,
    "path": ".github/workflows/distributions.yml",
}


def load_jobs(filename):
    return yaml.safe_load((WORKFLOWS / filename).read_text(encoding="utf-8"))["jobs"]


def artifact_inputs(job, action):
    (step,) = [
        step
        for step in job["steps"]
        if step.get("uses", "").startswith(f"actions/{action}-artifact@")
    ]
    return step["with"]


class ReleaseWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dist = load_jobs("distributions.yml")
        cls.release = load_jobs("publish-to-pypi.yml")
        (cls.verifier,) = [
            step for step in cls.release["verify"]["steps"] if step.get("id") == "run"
        ]
        workflow = cls.verifier["run"]
        env = patch.dict(os.environ, GITHUB_SHA=RUN["head_sha"], ATTEMPT="2")
        env.start()
        cls.addClassCleanup(env.stop)
        # Read the actual filters. Fail if the workflow no longer exposes both.
        (run,) = re.findall(r"jq -e '([^']+)' run\.json", workflow)
        (jobs,) = re.findall(r"jq -er '([^']+)' jobs\.json", workflow)
        cls.eligible = jq.compile(run)
        cls.select_build = jq.compile(jobs)

    def build(self, attempt, conclusion="success"):
        # Feed the selector the name emitted by the build workflow.
        name = self.dist["build"]["name"].replace(RUN_ATTEMPT, str(attempt))
        return {"name": name, "conclusion": conclusion}

    def test_build_and_install_use_the_same_artifact(self):
        build, install = self.dist["build"], self.dist["install"]
        upload = artifact_inputs(build, "upload")
        download = artifact_inputs(install, "download")
        self.assertEqual(build["name"], "Build distributions-" + RUN_ATTEMPT)
        self.assertEqual(build["outputs"]["attempt"], RUN_ATTEMPT)
        self.assertEqual(upload["name"], "distributions-" + RUN_ATTEMPT)
        self.assertEqual(install["needs"], "build")
        self.assertEqual(
            download["name"], "distributions-${{ needs.build.outputs.attempt }}"
        )

    def test_publish_downloads_the_verified_build(self):
        verify, publish = self.release["verify"], self.release["publish"]
        download = artifact_inputs(publish, "download")
        self.assertEqual(self.verifier["env"]["RUN_ID"], "${{ inputs.build_run }}")
        self.assertEqual(self.verifier["env"]["ATTEMPT"], "${{ inputs.build_attempt }}")
        self.assertIn('echo "attempt=$build" >> "$GITHUB_OUTPUT"', self.verifier["run"])
        self.assertEqual(
            verify["outputs"]["attempt"], "${{ steps.run.outputs.attempt }}"
        )
        self.assertEqual(publish["needs"], "verify")
        self.assertEqual(download["run-id"], "${{ inputs.build_run }}")
        self.assertEqual(
            download["name"], "distributions-${{ needs.verify.outputs.attempt }}"
        )

    def test_exact_run(self):
        self.assertEqual(self.eligible.input_value(RUN).all(), [True])
        for key, wrong in (
            ("event", "pull_request"),
            ("head_branch", "feature"),
            ("head_sha", "b" * 40),
            ("conclusion", "failure"),
            ("conclusion", "cancelled"),
            ("conclusion", None),
            ("run_attempt", 1),
            ("run_attempt", 3),
            ("path", ".github/workflows/tests.yml"),
        ):
            with self.subTest(key=key, wrong=wrong):
                record = RUN | {key: wrong}
                self.assertEqual(self.eligible.input_value(record).all(), [False])

    def test_retry_uses_the_most_recent_successful_build(self):
        install = {"name": "install (ubuntu-latest)", "conclusion": "success"}
        pages = [{"jobs": [install]}, {"jobs": [self.build(1)]}]
        self.assertEqual(self.select_build.input_value(pages).all(), [1])
        pages[0]["jobs"].append(self.build(2))
        self.assertEqual(self.select_build.input_value(pages).all(), [2])

    def test_no_fallback_to_stale_files(self):
        build = self.build
        for jobs in (
            [],
            [build(0)],
            [build(1), build(2, "failure")],
            [build(1), build(2, None)],
            [build(1), build(3)],
        ):
            with self.subTest(jobs=jobs):
                self.assertEqual(
                    self.select_build.input_value([{"jobs": jobs}]).all(), []
                )


if __name__ == "__main__":
    unittest.main()
