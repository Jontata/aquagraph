import copy
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from aquagraph.config import DEFAULT_CONFIG_PATH, load_runoff_model
from aquagraph.preparation.surfaces import add_surface_areas
from aquagraph.runoff import curve_number_runoff_mm
from aquagraph.terrain import SurfaceAreas, build_depression_map

SOIL_LABELS = ("A", "B", "C", "D")


class CurveNumberTests(unittest.TestCase):
    def test_metric_runoff_matches_independent_rational_reference_values(self):
        for cn, expected in (
            (49, 7.129866901422763),
            (79, 48.57698165060495),
            (80, 50.53905835543767),
            (98, 94.0375972179121),
        ):
            with self.subTest(cn=cn):
                self.assertAlmostEqual(curve_number_runoff_mm(100, cn), expected, places=12)

    def test_initial_abstraction_threshold_and_custom_ratio(self):
        for rainfall in (0, 10, 50.8):
            self.assertEqual(curve_number_runoff_mm(rainfall, 50), 0)
        self.assertGreater(curve_number_runoff_mm(50.800001, 50), 0)
        self.assertAlmostEqual(
            curve_number_runoff_mm(10, 50, initial_abstraction_ratio=0),
            100 / 264,
        )

    def test_cn_one_hundred_is_exactly_full_runoff_including_zero(self):
        for rainfall in (0, 0.1, 52, 1000, np.float32(10)):
            self.assertEqual(curve_number_runoff_mm(rainfall, 100), rainfall)

    def test_large_finite_rainfall_does_not_overflow_when_squared(self):
        runoff = curve_number_runoff_mm(1e200, 80)
        self.assertTrue(math.isfinite(runoff))
        self.assertLessEqual(runoff, 1e200)
        self.assertGreater(runoff, 0)

    def test_invalid_rainfall_curve_numbers_and_ratios_raise(self):
        for rainfall in (-1, np.nan, np.inf, -np.inf, True, "52", None):
            with self.subTest(rainfall=rainfall), self.assertRaises(ValueError):
                curve_number_runoff_mm(rainfall, 80)
        for cn in (0, -1, 101, np.nan, None, True):
            with self.subTest(cn=cn), self.assertRaises(ValueError):
                curve_number_runoff_mm(52, cn)
        for ratio in (-0.1, 1.1, np.inf, None, True):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                curve_number_runoff_mm(52, 80, initial_abstraction_ratio=ratio)


class CatchmentRunoffTests(unittest.TestCase):
    def setUp(self):
        self.depressions = build_depression_map(
            [[5] * 5, [5, 0, 2, 1, 5], [5] * 5],
            minimum_volume_m3=0.5, pixel_area_m2=1,
        )
        self.graph = add_surface_areas(
            self.depressions, np.ones((3, 5), dtype=np.uint8),
        ).capacity_graph
        self.model = load_runoff_model()

    def test_unknown_runoff_converts_mm_to_m3_and_excludes_parent_areas(self):
        self.assertEqual(self.model.leaf_volumes_m3(self.graph, 1000), {1: 2, 2: 1})
        self.assertEqual(self.model.leaf_volumes_m3(self.graph, 0), {1: 0, 2: 0})

    def test_classes_are_evaluated_separately_before_summing_volumes(self):
        mixed = SurfaceAreas(
            house_area_m2=100, street_area_m2=50,
            soil_areas_m2={"A": 1000, "C": 500}, unknown_area_m2=10,
        )
        empty = SurfaceAreas(0, 0, {}, 0)
        graph = replace(self.graph, nodes=tuple(
            replace(node, surface_areas=mixed if node.node_id == 1 else empty)
            for node in self.graph.nodes
        ))
        expected = (
            150 * 94.0375972179121 + 1000 * 7.129866901422763
            + 500 * 48.57698165060495 + 10 * 100
        ) / 1000
        volumes = self.model.leaf_volumes_m3(graph, 100)
        self.assertAlmostEqual(volumes[1], expected, places=12)
        self.assertEqual(volumes[2], 0)
        self.assertEqual(set(volumes), {1, 2})

    def test_sewered_and_nonsewered_partitions_use_their_own_curve_numbers_once(self):
        mixed = SurfaceAreas(
            house_area_m2=100, street_area_m2=50,
            soil_areas_m2={"A": 1000, "C": 500}, unknown_area_m2=10,
            sewered_house_area_m2=40, sewered_street_area_m2=10,
        )
        graph = replace(self.graph, nodes=tuple(
            replace(node, surface_areas=mixed if node.node_id == 1 else SurfaceAreas(0, 0, {}, 0))
            for node in self.graph.nodes
        ))
        model = replace(
            self.model, sewered_house_curve_number=49, sewered_street_curve_number=79,
        )
        expected = (
            100 * 94.0375972179121 + 40 * 7.129866901422763
            + 10 * 48.57698165060495 + 1000 * 7.129866901422763
            + 500 * 48.57698165060495 + 10 * 100
        ) / 1000
        volumes = model.leaf_volumes_m3(graph, 100)
        self.assertAlmostEqual(volumes[1], expected, places=12)
        self.assertEqual(volumes[2], 0)
        self.assertEqual(model.leaf_volumes_m3(graph, 0), {1: 0, 2: 0})

    def test_paved_and_sewered_paved_use_their_own_curve_numbers(self):
        paved = SurfaceAreas(0, 0, {}, 0, paved_area_m2=100, sewered_paved_area_m2=40)
        graph = replace(self.graph, nodes=tuple(
            replace(node, surface_areas=paved if node.node_id == 1 else SurfaceAreas(0, 0, {}, 0))
            for node in self.graph.nodes
        ))
        model = replace(self.model, paved_curve_number=79, sewered_paved_curve_number=49)
        expected = (60 * 48.57698165060495 + 40 * 7.129866901422763) / 1000
        self.assertAlmostEqual(model.leaf_volumes_m3(graph, 100)[1], expected, places=12)
        depths = model.class_depths_mm(100, ("A",))
        self.assertEqual(len(depths), 8)
        self.assertAlmostEqual(depths[5], 48.57698165060495, places=12)  # paved
        self.assertAlmostEqual(depths[6], 7.129866901422763, places=12)  # sewered_paved
        self.assertAlmostEqual(depths[7], 7.129866901422763, places=12)  # soil A, CN 49

    def test_paved_ratio_override_is_its_own_class(self):
        paved = SurfaceAreas(0, 0, {}, 0, paved_area_m2=1000)
        graph = replace(self.graph, nodes=tuple(
            replace(node, surface_areas=paved) if node.node_id == 1 else node
            for node in self.graph.nodes
        ))
        model = replace(self.model, paved_curve_number=50, street_curve_number=50)
        self.assertEqual(model.leaf_volumes_m3(graph, 10)[1], 0)
        model = replace(model, initial_abstraction_ratio_by_class={"paved": 0})
        self.assertAlmostEqual(model.leaf_volumes_m3(graph, 10)[1], 100 / 264)
        self.assertEqual(model.class_depths_mm(10, ())[3], 0)  # street keeps the global ratio

    def test_default_effective_cn_reduces_sewered_runoff_and_handles_dry_events(self):
        mapping = np.ones((3, 5), dtype=np.uint16)
        mapping[1, 1:4] = [256, 257, 6]
        graph = add_surface_areas(self.depressions, mapping, SOIL_LABELS).capacity_graph
        volumes = self.model.leaf_volumes_m3(graph, 52)
        self.assertAlmostEqual(volumes[1] * 1000, 2 * 21.079687, places=5)
        mapping[1, 1:3] = [2, 3]
        unsewered = add_surface_areas(self.depressions, mapping, SOIL_LABELS).capacity_graph
        other = self.model.leaf_volumes_m3(unsewered, 52)
        self.assertLess(volumes[1], other[1])
        self.assertEqual(volumes[2], other[2])
        self.assertEqual(self.model.leaf_volumes_m3(graph, 0), {1: 0, 2: 0})

    def test_street_ratio_override_changes_leaf_and_class_runoff(self):
        streets = SurfaceAreas(0, 1000, {}, 0)
        graph = replace(self.graph, nodes=tuple(
            replace(node, surface_areas=streets) if node.node_id == 1 else node
            for node in self.graph.nodes
        ))
        model = replace(
            self.model, street_curve_number=50,
            initial_abstraction_ratio_by_class={"street": 0},
        )
        volumes = model.leaf_volumes_m3(graph, 10)
        self.assertAlmostEqual(volumes[1], 100 / 264)
        self.assertAlmostEqual(model.class_depths_mm(10, ())[3], 100 / 264)  # mm on the street class

    def test_soil_override_applies_to_every_soil_group(self):
        soils = {1: SurfaceAreas(0, 0, {"A": 1000}, 0), 2: SurfaceAreas(0, 0, {"C": 1000}, 0)}
        graph = replace(self.graph, nodes=tuple(
            replace(node, surface_areas=soils[node.node_id]) if node.node_id in soils else node
            for node in self.graph.nodes
        ))
        model = replace(self.model, soil_curve_numbers={"A": 50, "C": 40})
        self.assertEqual(model.leaf_volumes_m3(graph, 10), {1: 0, 2: 0})
        model = replace(model, initial_abstraction_ratio_by_class={"soil": 0})
        volumes = model.leaf_volumes_m3(graph, 10)
        self.assertAlmostEqual(volumes[1], 100 / 264)
        self.assertAlmostEqual(volumes[2], 100 / 391)

    def test_sewered_area_must_be_a_finite_nonnegative_subset_of_its_surface(self):
        for field in ("sewered_house_area_m2", "sewered_street_area_m2", "sewered_paved_area_m2"):
            for value in (-1, 11, np.nan, np.inf, "2", True):
                areas = replace(SurfaceAreas(10, 10, {}, 0, paved_area_m2=10), **{field: value})
                graph = replace(self.graph, nodes=(
                    replace(self.graph.nodes[0], surface_areas=areas), *self.graph.nodes[1:],
                ))
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.model.leaf_volumes_m3(graph, 52)

    def test_unclassified_or_unconfigured_soil_is_not_silently_assumed_unknown(self):
        with self.assertRaisesRegex(ValueError, "surface-area"):
            self.model.leaf_volumes_m3(self.depressions.capacity_graph, 52)
        mapping = np.ones((3, 5), dtype=np.uint8)
        mapping[1, 1] = 7  # Soil class D, rather than unknown ground.
        graph = add_surface_areas(self.depressions, mapping, SOIL_LABELS).capacity_graph
        model = replace(self.model, soil_curve_numbers={"A": 49, "B": 69, "C": 79})
        with self.assertRaisesRegex(ValueError, r"soil classes \['D'\]"):
            model.leaf_volumes_m3(graph, 52)

    def test_invalid_area_and_rainfall_without_any_watersheds_still_raise(self):
        bad = replace(
            self.graph.nodes[0], surface_areas=SurfaceAreas(-1, 0, {}, 0),
        )
        graph = replace(self.graph, nodes=(bad, *self.graph.nodes[1:]))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.model.leaf_volumes_m3(graph, 52)
        empty = build_depression_map(
            np.ones((3, 3)), minimum_volume_m3=1, pixel_area_m2=1,
        ).capacity_graph
        self.assertEqual(self.model.leaf_volumes_m3(empty, 52), {})
        with self.assertRaises(ValueError):
            self.model.leaf_volumes_m3(empty, -1)


class RunoffConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "runoff.yaml"
        self.config = yaml.safe_load(
            DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"),
        )

    def test_override_uses_its_curve_numbers_groups_and_abstraction_ratio(self):
        runoff = self.config["runoff"]
        runoff["initial_abstraction_ratio"] = 0
        runoff["curve_numbers"]["house"] = 100
        runoff["curve_numbers"]["sewered_house"] = 60
        runoff["curve_numbers"]["sewered_street"] = 75
        runoff["curve_numbers"]["soil_by_class"]["A"] = 80
        runoff["curve_numbers"]["soil_by_class"]["coarse sand"] = 60
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        model = load_runoff_model(self.path)
        self.assertEqual(model.house_curve_number, 100)
        self.assertEqual(model.soil_curve_numbers["A"], 80)
        self.assertEqual(model.soil_curve_numbers["coarse sand"], 60)
        self.assertEqual(model.initial_abstraction_ratio, 0)
        self.assertEqual(model.sewered_house_curve_number, 60)
        self.assertEqual(model.sewered_street_curve_number, 75)

    def test_paved_curve_numbers_default_to_street_values_and_can_be_overridden(self):
        model = load_runoff_model()
        self.assertEqual(model.paved_curve_number, model.street_curve_number)
        self.assertEqual(model.sewered_paved_curve_number, model.sewered_street_curve_number)
        runoff = self.config["runoff"]
        runoff["curve_numbers"].update(paved=90, sewered_paved=70)
        runoff["initial_abstraction_ratio_by_class"] = {"paved": 0.05, "sewered_paved": 0.1}
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        model = load_runoff_model(self.path)
        self.assertEqual((model.paved_curve_number, model.sewered_paved_curve_number), (90, 70))
        self.assertEqual(model.initial_abstraction_ratio_for("paved"), 0.05)
        self.assertEqual(model.initial_abstraction_ratio_for("sewered_paved"), 0.1)

    def test_override_without_paved_curve_numbers_uses_street_values(self):
        numbers = self.config["runoff"]["curve_numbers"]
        del numbers["paved"], numbers["sewered_paved"]
        numbers.update(street=95, sewered_street=80)
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        model = load_runoff_model(self.path)
        self.assertEqual((model.paved_curve_number, model.sewered_paved_curve_number), (95, 80))

    def test_loads_class_ratios_and_uses_global_ratio_for_omitted_classes(self):
        runoff = self.config["runoff"]
        runoff["initial_abstraction_ratio"] = 0.3
        overrides = {"street": 0, "sewered_street": 1, "soil": 0.1}
        runoff["initial_abstraction_ratio_by_class"] = overrides
        self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        model = load_runoff_model(self.path)
        self.assertEqual(model.initial_abstraction_ratio_by_class, overrides)
        self.assertEqual(model.initial_abstraction_ratio_for("house"), 0.3)

    def test_invalid_class_ratios_raise_explicitly(self):
        key = "initial_abstraction_ratio_by_class"
        for overrides, message in (
            (None, rf"{key} must be a mapping"),
            ({"vegetation": 0.2}, rf"{key}.*unknown runoff class 'vegetation'"),
            ({"street": "0.2"}, rf"{key}\.street must be a finite number"),
            ({"soil": 1.1}, rf"{key}\.soil must be between 0 and 1"),
        ):
            with self.subTest(overrides=overrides):
                self.config["runoff"][key] = overrides
                self.path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_runoff_model(self.path)

    def test_invalid_or_unsupported_configuration_raises_explicitly(self):
        modifications = [
            lambda r: r.update(method="other"),
            lambda r: r.update(rainfall_depth_unit="in"),
            lambda r: r.update(runoff_depth_unit="m"),
            lambda r: r.update(antecedent_moisture_condition="III"),
            lambda r: r.update(initial_abstraction_ratio=-1),
            lambda r: r["curve_numbers"].update(house=101),
            lambda r: r["curve_numbers"].update(unknown=None),
            lambda r: r["curve_numbers"].update(sewered_house=101),
            lambda r: r["curve_numbers"].update(sewered_street=0),
            lambda r: r["curve_numbers"].pop("sewered_house"),
            lambda r: r["curve_numbers"].pop("sewered_street"),
            lambda r: r["curve_numbers"].update(paved=101),
            lambda r: r["curve_numbers"].update(sewered_paved=0),
            lambda r: r["curve_numbers"].update(soil_by_class=None),
            lambda r: r["curve_numbers"]["soil_by_class"].update(A=101),
            lambda r: r["curve_numbers"]["soil_by_class"].update({1: 50}),
        ]
        for index, modify in enumerate(modifications):
            config = copy.deepcopy(self.config)
            modify(config["runoff"])
            self.path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.subTest(index=index), self.assertRaises(ValueError):
                load_runoff_model(self.path)
        self.path.write_text("null\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "mapping"):
            load_runoff_model(self.path)
        with self.assertRaises(FileNotFoundError):
            load_runoff_model(self.path.with_name("missing.yaml"))


if __name__ == "__main__":
    unittest.main()
