import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench


class DockerChecks(unittest.TestCase):
    @patch("bench.subprocess.run")
    def test_setup_stops_before_checkout(self, run):
        for error, message in [
            (FileNotFoundError(), "CLI missing"),
            (subprocess.TimeoutExpired("docker", 10), "10 seconds"),
            (subprocess.CalledProcessError(1, "docker"), "daemon"),
        ]:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as root:
                cache = Path(root) / ".bench"
                run.reset_mock()
                run.side_effect = error
                with patch.object(bench, "CACHE", cache), self.assertRaisesRegex(SystemExit, message):
                    bench.setup()
                run.assert_called_once_with(["docker", "info"], capture_output=True,
                                            check=True, timeout=10)
                self.assertFalse(cache.exists())

    def test_run_checks_before_work(self):
        with tempfile.TemporaryDirectory() as root, patch.object(bench, "ROOT", Path(root)), \
                patch.object(bench, "check_docker", side_effect=SystemExit("offline")) as check, \
                patch.object(bench, "speed", return_value={"metrics": {}}) as speed, \
                patch.object(bench, "quality") as quality:
            args = SimpleNamespace(label="test", model="demo", resume=False, suite="both")
            for args.suite in ("both", "quality"):
                with self.assertRaisesRegex(SystemExit, "offline"):
                    bench.run(args)
            speed.assert_not_called()
            quality.assert_not_called()
            self.assertFalse((Path(root) / "results").exists())
            args.suite = "speed"
            bench.run(args)
            self.assertEqual(check.call_count, 2)
            speed.assert_called_once()
