import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from kaggle_inputs import resolve_kaggle_inputs


class KaggleInputsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.mount = Path(temp.name)
        self.export = "zone_99_2019_cloud20_halo32"
        self.config = SimpleNamespace(
            region_subdirs={},
            gedi_folder={"zone_99": f"data/{self.export}/GEDI"},
            sentinel_folder={"zone_99": f"data/{self.export}/Sentinel"},
        )

    def add_export(self, name):
        root = self.mount / "datasets" / "owner" / name
        for kind in ("GEDI", "Sentinel"):
            (root / kind / "zone_99").mkdir(parents=True)
        return root

    def test_slug_and_custom_override(self):
        root = self.add_export(self.export.replace("_", "-"))
        resolve_kaggle_inputs(self.config, ["zone_99"], self.mount)
        self.assertEqual(Path(self.config.gedi_folder["zone_99"]), root / "GEDI")
        self.assertEqual(Path(self.config.sentinel_folder["zone_99"]), root / "Sentinel")
        self.config.gedi_folder["zone_99"] = "custom"
        resolve_kaggle_inputs(self.config, ["zone_99"], self.mount)
        self.assertEqual(self.config.gedi_folder["zone_99"], "custom")

    def test_missing_and_duplicate_exports(self):
        self.add_export("unrelated")
        with self.assertRaisesRegex(FileNotFoundError, "Attach"):
            resolve_kaggle_inputs(self.config, ["zone_99"], self.mount)
        self.add_export(self.export)
        self.add_export(self.export.replace("_", "-"))
        with self.assertRaisesRegex(FileNotFoundError, "Expected one"):
            resolve_kaggle_inputs(self.config, ["zone_99"], self.mount)
