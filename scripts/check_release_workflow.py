"""Exercise the publish workflow's jq filters on local GitHub Actions fixtures."""

import os
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import jq

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/publish-to-pypi.yml"
RUN = {
    "event": "push",
    "head_branch": "main",
    "head_sha": "a" * 40,
    "conclusion": "success",
    "run_attempt": 2,
    "path": ".github/workflows/distributions.yml",
}


def build(attempt, conclusion="success"):
    return {"name": f"Build distributions-{attempt}", "conclusion": conclusion}


class ReleaseWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        env = patch.dict(os.environ, GITHUB_SHA=RUN["head_sha"], ATTEMPT="2")
        env.start()
        cls.addClassCleanup(env.stop)
        # Read the actual filters. Fail if the workflow no longer exposes both.
        (run,) = re.findall(r"jq -e '([^']+)' run\.json", workflow)
        (jobs,) = re.findall(r"jq -er '([^']+)' jobs\.json", workflow)
        cls.eligible = jq.compile(run)
        cls.select_build = jq.compile(jobs)

    def test_exact_run(self):
        self.assertIs(self.eligible.input_value(RUN).first(), True)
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
                self.assertIs(self.eligible.input_value(record).first(), False)

    def test_retry_uses_the_most_recent_successful_build(self):
        install = {"name": "install (ubuntu-latest)", "conclusion": "success"}
        pages = [{"jobs": [install]}, {"jobs": [build(1)]}]
        self.assertEqual(self.select_build.input_value(pages).all(), [1])
        pages[0]["jobs"].append(build(2))
        self.assertEqual(self.select_build.input_value(pages).all(), [2])

    def test_no_fallback_to_stale_files(self):
        for jobs in (
            [],
            [build(0)],
            [build(1), build(2, "failure")],
            [build(1), build(2, None)],
            [build(1), build(3)],
        ):
            with self.subTest(jobs=jobs):
                self.assertEqual(self.select_build.input_value([{"jobs": jobs}]).all(), [])


if __name__ == "__main__":
    unittest.main()
