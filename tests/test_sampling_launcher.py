"""Exercise launcher sampling options without initializing a TPU."""
import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tpu_scripts'))
from train_tpu import parse_launch_args


class SamplingFlagsTest(unittest.TestCase):
    def test_modes(self):
        config = ['--config-name', 'robotwin_harness']
        for flags, expected in [
            ([], []),
            (['--schedule', 'upstream_random'], ['chunk_window_schedule=upstream_random', 'force_window_size=None']),
            (['--schedule', 'det_v1'], ['chunk_window_schedule=det_v1', 'force_window_size=None']),
            (['--schedule', 'det_v1', '--window-size', '64'], ['chunk_window_schedule=det_v1', 'force_window_size=64']),
        ]:
            with self.subTest(flags=flags):
                _, argv = parse_launch_args([*flags, '--', *config])
                self.assertEqual(argv, config + [s for value in expected for s in ('--set', value)])

    def test_conflicts(self):
        for flags in [
            ['--schedule', 'upstream_random', '--window-size', '64'],
            ['--schedule', 'det_v1', '--window-size', '65'],
            ['--window-size', '4'],
            ['--schedule', 'det_v1', '--', '--set', 'chunk_window_schedule=upstream_random'],
            ['--schedule', 'upstream_random', '--', '--set=force_window_size=64'],
        ]:
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_launch_args(flags)


if __name__ == '__main__':
    unittest.main()
