# Copyright (c) 2026 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / 'examples' / 'compare_voxel_detection.py'
SPEC = importlib.util.spec_from_file_location('voxel_detection_benchmark', SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


class TestVoxelDetectionBenchmark(unittest.TestCase):
    def run_benchmark(self, arguments=(), payload=None, frame_offset=0,
                      error=None, argument_error=False, ground=-0.5, tail=b'', pad=True):
        # The blueprint exposes only current sensor attributes. Payloads are
        # the given label prefix, padded with empty voxels to the grid size
        # unless pad is false, followed by the instance tail.
        attributes = {'front_limit': 50.0, 'back_limit': -50.0, 'left_limit': -50.0,
                      'right_limit': 50.0, 'voxel_size': 0.5, 'lower_limit': -5.0,
                      'upper_limit': 10.0, 'tile_x': 32, 'tile_y': 32, 'tile_z': 128,
                      'draw_debug': False,
                      'show_calculation_time': False, 'use_complex_collision': True,
                      'ignore_self': False, 'instance_ids': False}
        blueprint = mock.Mock()

        def set_attribute(name, value):
            kind = type(attributes[name])
            attributes[name] = value.lower() == 'true' if kind is bool else kind(value)

        def get_attribute(name):
            value = attributes[name]
            return SimpleNamespace(type=type(value), as_bool=lambda: value,
                                   as_int=lambda: value, as_float=lambda: value,
                                   as_str=lambda: value)

        blueprint.set_attribute.side_effect = set_attribute
        blueprint.get_attribute.side_effect = get_attribute
        blueprint.has_attribute.side_effect = attributes.__contains__
        original_settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)
        settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)
        transform = SimpleNamespace(location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                                    rotation=SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0))
        world = mock.Mock()
        world.get_blueprint_library.return_value.find.return_value = blueprint
        world.get_actors.return_value.filter.return_value = []
        world.get_settings.side_effect = [original_settings, settings]
        world.get_map.return_value = SimpleNamespace(
            name='FakeTown', get_spawn_points=lambda: [transform])
        world.ground_projection.return_value = (
            None if ground is None else SimpleNamespace(location=SimpleNamespace(z=ground)))
        sensors = []

        def spawn_actor(_blueprint, spawn_transform):
            sensor = mock.Mock(id=len(sensors) + 1, emitted_frames=[], transform=spawn_transform)
            sensors.append(sensor)
            return sensor

        def label_count():
            count = 1
            for low, high in (('back_limit', 'front_limit'), ('left_limit', 'right_limit'),
                              ('lower_limit', 'upper_limit')):
                count *= benchmark.grid_size(attributes[low], attributes[high],
                                             attributes['voxel_size'])
            return count

        def tick(_timeout):
            frame = world.tick.call_count
            for sensor in sensors:
                sensor.emitted_frames.append(frame)
                raw_data = payload if payload is not None else (
                    b'\x02\x03\x04' if frame == 1 else b'\x00\x01\x00')
                if raw_data and pad:
                    raw_data = raw_data + bytes(label_count() - len(raw_data)) + tail
                sensor.listen.call_args.args[0](SimpleNamespace(
                    frame=frame + frame_offset, raw_data=raw_data))
            return frame

        world.spawn_actor.side_effect = spawn_actor
        world.tick.side_effect = tick
        carla = SimpleNamespace(Client=mock.Mock(), ActorAttributeType=SimpleNamespace(
            Bool=bool, Int=int, Float=float, String=str),
            Location=lambda x, y, z: SimpleNamespace(x=x, y=y, z=z))
        carla.Client.return_value.get_world.return_value = world
        printed = io.StringIO()
        command = [str(SCRIPT), '--frames', '2', '--warmup', '1', '--json'] + list(arguments)
        with mock.patch.dict(sys.modules, {'carla': carla}):
            with mock.patch.object(sys, 'argv', command), contextlib.redirect_stdout(printed):
                if argument_error:
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                        benchmark.main()
                    self.assertEqual(error.exception.code, 2)
                elif error:
                    with self.assertRaisesRegex(RuntimeError, error):
                        benchmark.main()
                else:
                    benchmark.main()
        for sensor in sensors:
            sensor.stop.assert_called_once_with()
            sensor.destroy.assert_called_once_with()
        if argument_error:
            self.assertFalse(sensors)
            world.apply_settings.assert_not_called()
        else:
            self.assertIs(world.apply_settings.call_args.args[0], original_settings)
        output = printed.getvalue()
        result = None if error or argument_error else json.loads(output.splitlines()[-1])
        return sensors, result, output

    def test_benchmark_measures_one_sensor_and_excludes_warmup(self):
        sensors, result, output = self.run_benchmark()
        self.assertEqual(len(sensors), 1)
        self.assertEqual(sensors[0].emitted_frames, [1, 2, 3])
        self.assertEqual(result['frames'], 2)
        self.assertEqual(result['warmup'], 1)
        self.assertEqual(result['grid_size'], [200, 200, 30])
        self.assertEqual(result['voxel_count'], 1200000)
        self.assertEqual(result['occupied_voxels'], 1.0)
        self.assertIsNone(result['instance_voxels'])
        self.assertEqual(result['tiles'], [32, 32, 128])
        self.assertIs(result['attributes']['use_complex_collision'], True)
        self.assertIn('Capture latency:', output)

    def test_simbev_preset_and_attribute_override_remain_typed(self):
        _, result, _ = self.run_benchmark(
            ['--preset', 'simbev', '--attribute', 'use_complex_collision=false'])
        self.assertEqual(result['attributes']['front_limit'], 64.0)
        self.assertEqual(result['attributes']['left_limit'], -64.0)
        self.assertEqual(result['attributes']['voxel_size'], 0.1)
        self.assertEqual(result['tiles'], [32, 32, 128])
        self.assertIs(result['attributes']['use_complex_collision'], False)

    def test_empty_payload_and_future_frame_restore_settings_and_destroy_sensor(self):
        for options in ({'payload': b'', 'error': 'empty voxel payload'},
                        {'frame_offset': 1, 'error': 'another client may be ticking'}):
            with self.subTest(options=options):
                sensors, _, _ = self.run_benchmark(**options)
                self.assertEqual(len(sensors), 1)
                self.assertEqual(sensors[0].emitted_frames, [1])

    def test_receive_frame_discards_stale_samples_and_reports_timeout(self):
        queue = benchmark.Queue()
        queue.put(SimpleNamespace(frame=2))
        expected = SimpleNamespace(frame=3)
        queue.put(expected)
        self.assertIs(benchmark.receive_frame(queue, 3, 0.01), expected)
        with self.assertRaisesRegex(RuntimeError, 'Timed out waiting for sensor frame 4'):
            benchmark.receive_frame(queue, 4, 0)

    def test_invalid_grid_is_rejected_before_changing_world_settings(self):
        # 1.00000001 m passes the ordering check but is 1 m as a float32, as on
        # the server, which gives that axis no voxels.
        for attribute in ('voxel_size=0', 'voxel_size=-0.2', 'tile_z=0', 'front_limit=-60',
                          'front_limit=-49.99999999'):
            with self.subTest(attribute=attribute):
                self.run_benchmark(['--attribute', attribute], argument_error=True)

    def test_small_positive_interval_does_not_round_down_to_zero(self):
        self.assertEqual(benchmark.grid_size(50, 50.00001, 0.1), 1)
        self.assertEqual(benchmark.grid_size(-50.00001, -50, 0.1), 1)
        self.assertEqual(benchmark.grid_size(50, 50.00000001, 0.1), 0)
        self.assertEqual(benchmark.grid_size(0, 1, float('inf')), 0)
        self.assertEqual(benchmark.grid_size(0, float('inf'), 0.1), 0)

    def test_ground_offset_places_sensor_relative_to_projected_ground(self):
        sensors, result, output = self.run_benchmark(['--ground-offset', '-0.537'], ground=-0.5)
        self.assertAlmostEqual(sensors[0].transform.location.z, 0.037)
        self.assertAlmostEqual(result['ground_offset'], -0.537)
        self.assertIn('Ground: -0.537 m relative to the sensor', output)
        self.assertNotIn('outside the voxel grid', output)

    def test_ground_outside_grid_warns(self):
        # The default 2 m height puts the road below the simbev grid's -1 m floor.
        _, result, output = self.run_benchmark(['--preset', 'simbev'])
        self.assertAlmostEqual(result['ground_offset'], -2.5)
        self.assertIn('outside the voxel grid', output)

    def test_missing_ground_is_reported(self):
        _, result, output = self.run_benchmark(ground=None)
        self.assertIsNone(result['ground_offset'])
        self.assertIn('no ground found', output)

    def test_height_and_ground_offset_are_exclusive(self):
        self.run_benchmark(['--height', '1', '--ground-offset', '-0.5'], argument_error=True)

    def test_saved_payloads_round_trip_and_mismatches_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_benchmark(['--save-payloads', directory])
            self.assertEqual(sorted(path.name for path in Path(directory).iterdir()),
                             ['frame_000.bin', 'frame_001.bin', 'frame_002.bin', 'meta.json'])
            _, result, output = self.run_benchmark(['--diff-saved', directory])
            self.assertEqual(result['diff_mismatches'], 0)
            self.assertIn('0 mismatched voxels over 3 frames', output)
            self.run_benchmark(['--diff-saved', directory], payload=b'\x02\x03\x05',
                               error='Payloads differ')

    def test_save_cannot_overwrite_comparison_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / 'baseline'
            baseline.mkdir()
            reference = baseline / 'meta.json'
            reference.write_text('original')
            for output in (baseline, Path(directory) / 'alias'):
                with self.subTest(output=output):
                    if output != baseline:
                        try:
                            output.symlink_to(baseline, target_is_directory=True)
                        except (NotImplementedError, OSError) as error:
                            self.skipTest('Cannot create directory symlink: %s' % error)
                    self.run_benchmark(['--diff-saved', str(baseline), '--save-payloads', str(output)],
                                       argument_error=True)
                    self.assertEqual(reference.read_text(), 'original')
                    self.assertEqual(list(baseline.iterdir()), [reference])

    def test_missing_diff_directory_is_rejected_before_changing_world_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_benchmark(['--diff-saved', str(Path(directory) / 'missing')],
                               argument_error=True)

    def test_diff_payloads_counts_and_reports_examples(self):
        first = bytes(3 << 20)
        second = bytearray(first)
        second[5] = 7
        second[(2 << 20) + 1] = 9
        mismatches, examples, instance_mismatches, _, _ = benchmark.diff_payloads(
            first, bytes(second), 3 << 20)
        self.assertEqual(mismatches, 2)
        self.assertEqual(examples, [(5, 0, 7), ((2 << 20) + 1, 0, 9)])
        self.assertEqual(instance_mismatches, 0)
        with self.assertRaisesRegex(RuntimeError, 'does not hold 2 labels'):
            benchmark.diff_payloads(b'\x00', b'\x00\x00', 2)

    def test_diff_payloads_compares_instances_by_voxel_index(self):
        labels = bytes([0, 14, 14, 0])

        def pairs(*items):
            return b''.join(benchmark.INSTANCE_PAIR.pack(*item) for item in items)

        # The same pairs in another order are equal.
        first = labels + pairs((1, 100), (2, 200))
        mismatches, _, instance_mismatches, _, renumbered = benchmark.diff_payloads(
            first, labels + pairs((2, 200), (1, 100)), 4)
        self.assertEqual((mismatches, instance_mismatches, renumbered), (0, 0, False))
        # IDs renumbered one to one, as between server sessions, match.
        _, _, instance_mismatches, _, renumbered = benchmark.diff_payloads(
            first, labels + pairs((1, 7), (2, 5)), 4)
        self.assertEqual((instance_mismatches, renumbered), (0, True))
        # A missing pair differs, and so does a renumbered voxel whose
        # instance no longer matches its first instance's.
        mismatches, _, instance_mismatches, examples, _ = benchmark.diff_payloads(
            first, labels + pairs((2, 201)), 4)
        self.assertEqual((mismatches, instance_mismatches), (0, 1))
        self.assertEqual(examples, [(1, 100, None)])
        two = bytes([14, 14, 14, 14])
        _, _, instance_mismatches, examples, _ = benchmark.diff_payloads(
            two + pairs((0, 1), (1, 1), (2, 1), (3, 2)), two + pairs((0, 5), (1, 5), (2, 6), (3, 6)), 4)
        # 1 -> 5 holds for two voxels, so voxel 2 differs; 2 -> 6 holds.
        self.assertEqual(instance_mismatches, 1)
        self.assertEqual(examples, [(2, 1, 6)])
        # Two first instances cannot share one second instance.
        _, _, instance_mismatches, _, _ = benchmark.diff_payloads(
            two + pairs((0, 1), (1, 1), (2, 2)), two + pairs((0, 5), (1, 5), (2, 5)), 4)
        self.assertEqual(instance_mismatches, 1)
        with self.assertRaisesRegex(RuntimeError, 'two instance pairs'):
            benchmark.diff_payloads(first, labels + pairs((1, 100), (1, 100)), 4)
        with self.assertRaisesRegex(RuntimeError, 'whole instance pairs'):
            benchmark.diff_payloads(first, labels + b'\x00', 4)
        with self.assertRaisesRegex(RuntimeError, 'past the 4 labels'):
            benchmark.diff_payloads(first, labels + pairs((4, 100)), 4)
        # Within one session IDs must be equal, so a renumbering differs.
        _, _, instance_mismatches, _, renumbered = benchmark.diff_payloads(
            first, labels + pairs((1, 7), (2, 5)), 4, exact_ids=True)
        self.assertEqual((instance_mismatches, renumbered), (2, False))

    def test_grid_size_matches_the_server(self):
        # Float rounding of the centimeter values no longer adds a layer.
        self.assertEqual(benchmark.grid_size(-0.3, 0.3, 0.1), 6)
        self.assertEqual(benchmark.grid_size(-3.0, 3.0, 0.03), 200)
        self.assertEqual(benchmark.grid_size(-64.0, 64.0, 0.1), 1280)
        self.assertEqual(benchmark.grid_size(-1.0, 7.0, 0.1), 80)
        # Past ~2^21 voxels the rounding exceeds a voxel; whole counts stay.
        self.assertEqual(benchmark.grid_size(-200000.0, 200000.0, 0.1), 4000000)
        self.assertEqual(benchmark.grid_size(0.0, 3.0, 1e-6), 3000000)
        # A partial voxel still adds one.
        self.assertEqual(benchmark.grid_size(0.0, 0.35, 0.1), 4)
        self.assertEqual(benchmark.grid_size(1.0, 0.0, -0.2), 0)
        self.assertEqual(benchmark.grid_size(0.0, 1.0, 0.0), 0)

    def test_instance_tail_is_counted_and_excluded_from_labels(self):
        tail = b''.join(
            benchmark.INSTANCE_PAIR.pack(index, 5) for index in (0, 1))
        _, result, output = self.run_benchmark(
            ['--attribute', 'instance_ids=true'], payload=b'\x0e\x0e', tail=tail)
        self.assertEqual(result['voxel_count'], 1200000)
        self.assertEqual(result['occupied_voxels'], 2.0)
        self.assertEqual(result['instance_voxels'], 2.0)
        self.assertIn('Mean voxels with an instance: 2.0', output)

    def test_saved_instances_in_another_order_match(self):
        def pairs(*indices):
            return b''.join(benchmark.INSTANCE_PAIR.pack(index, 7) for index in indices)

        with tempfile.TemporaryDirectory() as directory:
            options = ['--attribute', 'instance_ids=true']
            self.run_benchmark(options + ['--save-payloads', directory],
                               payload=b'\x0e\x0e', tail=pairs(0, 1))
            _, result, _ = self.run_benchmark(options + ['--diff-saved', directory],
                                              payload=b'\x0e\x0e', tail=pairs(1, 0))
            self.assertEqual((result['diff_mismatches'], result['diff_instance_mismatches']), (0, 0))
            self.run_benchmark(options + ['--diff-saved', directory], payload=b'\x0e\x0e',
                               tail=pairs(0), error='Payloads differ')

    def test_payload_of_the_wrong_size_is_rejected(self):
        for options in ({'pad': False}, {'tail': b'\x00' * 16}):
            with self.subTest(options=options):
                self.run_benchmark(error='does not hold 1200000 labels', **options)


if __name__ == '__main__':
    unittest.main()
