import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tool.scripts import sr_common as sr


def build_product(stage, content):
    (stage / "product.txt").write_text(content, encoding="utf-8")
    return {"complete": True}


class Task2Acceptance(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.product = self.base / "product"

    def child(self, code):
        return subprocess.run(
            [sys.executable, "-B", "-c", code, str(self.product)],
            cwd=self.base,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def publish(self):
        self.assertTrue(sr.run_stage(self.product, "old", lambda p: build_product(p, "old")))

    def test_crash_during_build_releases_lock_and_retries_cleanly(self):
        self.publish()
        crashed = self.child(
            """
import os
import sys
from pathlib import Path
from tool.scripts import sr_common as sr

def build(stage):
    (stage / "partial.txt").write_text("incomplete")
    os._exit(39)

sr.run_stage(Path(sys.argv[1]), "new", build)
"""
        )
        self.assertEqual(crashed.returncode, 39, crashed.stderr)
        self.assertTrue(sr.valid_stage(self.product, "old"))
        self.assertTrue(sr.run_stage(self.product, "new", lambda p: build_product(p, "new")))
        self.assertTrue(sr.valid_stage(self.product, "new"))
        self.assertFalse((self.product / "partial.txt").exists())
        stamp = (self.product / "product.txt").stat().st_mtime_ns
        self.assertFalse(sr.run_stage(self.product, "new", lambda _: self.fail("rebuilt a valid stage")))
        self.assertEqual((self.product / "product.txt").stat().st_mtime_ns, stamp)

    def test_crash_between_renames_restores_previous_publication(self):
        self.publish()
        crashed = self.child(
            """
import os
import sys
from pathlib import Path
from tool.scripts import sr_common as sr

root = Path(sys.argv[1])
replace = os.replace

def crash_after_move(source, target):
    replace(source, target)
    if Path(source) == root:
        os._exit(43)

os.replace = crash_after_move
def build(stage):
    (stage / "product.txt").write_text("new")
    return {"complete": True}

sr.run_stage(root, "new", build)
"""
        )
        self.assertEqual(crashed.returncode, 43, crashed.stderr)
        self.assertFalse(sr.run_stage(self.product, "old", lambda _: self.fail("lost previous product")))
        self.assertTrue(sr.valid_stage(self.product, "old"))
        self.assertEqual((self.product / "product.txt").read_text(encoding="utf-8"), "old")

    def test_external_process_cannot_build_same_stage_concurrently(self):
        def build(stage):
            contender = self.child(
                """
import sys
from pathlib import Path
from tool.scripts import sr_common as sr

try:
    sr.run_stage(Path(sys.argv[1]), "contender", lambda _: sys.exit(51))
except sr.LockBusy:
    sys.exit(52)
"""
            )
            self.assertEqual(contender.returncode, 52, contender.stderr)
            return build_product(stage, "winner")

        self.assertTrue(sr.run_stage(self.product, "winner", build))
        self.assertTrue(sr.valid_stage(self.product, "winner"))

    def test_matching_fingerprint_requires_complete_provenance(self):
        self.publish()
        marker = self.product / "_SUCCESS.json"
        record = json.loads(marker.read_text(encoding="utf-8"))
        for field in ("gates", "tools"):
            with self.subTest(field=field):
                incomplete = {key: value for key, value in record.items() if key != field}
                marker.write_text(json.dumps(incomplete), encoding="utf-8")
                self.assertFalse(sr.valid_stage(self.product, "old"), f"accepted record without {field}")

    def test_gate_requires_boolean_pass(self):
        self.publish()
        marker = self.product / "_SUCCESS.json"
        record = json.loads(marker.read_text(encoding="utf-8"))
        record["gates"]["complete"] = "false"
        marker.write_text(json.dumps(record), encoding="utf-8")
        self.assertFalse(sr.valid_stage(self.product, "old"), "accepted a non-boolean gate result")

    def test_invalid_build_gate_preserves_previous_publication(self):
        self.publish()

        def build(stage):
            build_product(stage, "unvalidated")
            return {"complete": "false"}

        with self.assertRaises(sr.StageError):
            sr.run_stage(self.product, "new", build)
        self.assertTrue(sr.valid_stage(self.product, "old"))

    def test_config_anchors_paths_and_rejects_missing_dataset(self):
        config_dir = self.base / "dataset with spaces" / "sr"
        config_dir.mkdir(parents=True)
        config = config_dir / "config.yaml"
        config.write_text("dataset: ..\nparams: landuse_params.yaml\n", encoding="utf-8")
        parsed = sr.load_config(config)
        self.assertEqual(parsed["dataset"], config_dir.parent)
        self.assertEqual(parsed["sr_root"], config_dir)
        self.assertEqual(parsed["params"], config_dir / "landuse_params.yaml")
        config.write_text("dataset: ./missing\n", encoding="utf-8")
        with self.assertRaises(sr.ConfigError):
            sr.load_config(config)

    def test_config_copied_outside_dataset_uses_dataset_sr_root(self):
        dataset = self.base / "dataset with spaces"
        sr_root = dataset / "sr"
        sr_root.mkdir(parents=True)
        original = sr_root / "config.yaml"
        original.write_text(
            f"dataset: {json.dumps(str(dataset))}\nparams: landuse_params.yaml\n",
            encoding="utf-8",
        )
        copy = self.base / "detached config" / "config.yaml"
        copy.parent.mkdir()
        shutil.copyfile(original, copy)
        config = sr.load_config(copy)
        self.assertEqual(config["dataset"], dataset)
        self.assertEqual(config["sr_root"], sr_root)
        self.assertEqual(config["params"], copy.parent / "landuse_params.yaml")

    def test_numpy_boolean_does_not_pass_gate(self):
        import numpy as np

        self.publish()

        def build(stage):
            build_product(stage, "unvalidated")
            return {"complete": np.bool_(True)}

        with self.assertRaisesRegex(sr.StageError, "gate failed"):
            sr.run_stage(self.product, "new", build)
        self.assertTrue(sr.valid_stage(self.product, "old"))

    def test_empty_directory_does_not_count_as_output(self):
        self.publish()

        def build(stage):
            (stage / "empty").mkdir()
            return {"complete": True}

        with self.assertRaisesRegex(sr.StageError, "no output files"):
            sr.run_stage(self.product, "new", build)
        self.assertTrue(sr.valid_stage(self.product, "old"))

    def test_copied_success_marker_does_not_count_as_output(self):
        self.publish()

        def build(stage):
            shutil.copyfile(self.product / "_SUCCESS.json", stage / "_SUCCESS.json")
            return {"complete": True}

        try:
            published = sr.run_stage(self.product, "new", build)
        except sr.StageError:
            self.assertTrue(sr.valid_stage(self.product, "old"))
        else:
            self.fail(
                f"marker-only build returned {published}, "
                f"previous stage valid={sr.valid_stage(self.product, 'old')}, "
                f"new stage valid={sr.valid_stage(self.product, 'new')}"
            )

    def test_unrecorded_file_requires_rebuild(self):
        self.publish()
        extra = self.product / "leftover.txt"
        extra.write_text("unrecorded", encoding="utf-8")
        self.assertTrue(sr.run_stage(self.product, "old", lambda p: build_product(p, "clean")))
        self.assertFalse(extra.exists())
        self.assertTrue(sr.valid_stage(self.product, "old"))

    def test_output_join_rejects_lexical_escape(self):
        self.product.mkdir()
        with self.assertRaises(sr.ConfigError):
            sr.safe_join(self.product, "../sibling/result.txt")

    def test_output_join_rejects_existing_link_outside_root(self):
        self.product.mkdir()
        sibling = self.base / "sibling"
        sibling.mkdir()
        try:
            (self.product / "linked").symlink_to(sibling, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"directory links unavailable: {exc}")
        with self.assertRaises(sr.ConfigError):
            sr.safe_join(self.product, "linked/result.txt")

    def test_event_id_is_portable_between_windows_and_linux(self):
        for name in ("CON", "nul.txt", "obs_20260308T1800Z."):
            with self.subTest(name=name):
                with self.assertRaises(sr.ConfigError):
                    sr.safe_id(name)


if __name__ == "__main__":
    unittest.main()
