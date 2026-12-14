import json
import math
import os
import unittest
import warnings

from crypto_analyzer.oracle import analytics_fixtures

SPEC_FIXTURES = os.path.join(os.path.dirname(__file__), '..', '..', 'portofolio-be', 'spec', 'fixtures')
VERSIONS = (1, 2)
FLOAT_REL_TOL = 1e-9
FLOAT_ABS_TOL = 1e-12


def build_quietly(version):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return analytics_fixtures.build(version)


def assert_json_close(
    actual,
    expected,
    *,
    rel_tol=FLOAT_REL_TOL,
    abs_tol=FLOAT_ABS_TOL,
    path='$',
):
    if isinstance(actual, bool) or isinstance(expected, bool):
        if type(actual) is not bool or type(expected) is not bool:
            raise AssertionError(
                f'Type mismatch at {path}: actual={actual!r} ({type(actual).__name__}), '
                f'expected={expected!r} ({type(expected).__name__})'
            )
        if actual != expected:
            raise AssertionError(
                f'Boolean mismatch at {path}: actual={actual!r}, expected={expected!r}'
            )
        return

    if isinstance(actual, dict) or isinstance(expected, dict):
        if type(actual) is not dict or type(expected) is not dict:
            raise AssertionError(
                f'Type mismatch at {path}: actual={actual!r} ({type(actual).__name__}), '
                f'expected={expected!r} ({type(expected).__name__})'
            )
        actual_keys = set(actual.keys())
        expected_keys = set(expected.keys())
        if actual_keys != expected_keys:
            missing_keys = sorted(expected_keys - actual_keys, key=repr)
            extra_keys = sorted(actual_keys - expected_keys, key=repr)
            raise AssertionError(
                f'Dict key mismatch at {path}: missing={missing_keys!r}, extra={extra_keys!r}'
            )
        for key in expected:
            assert_json_close(
                actual[key],
                expected[key],
                rel_tol=rel_tol,
                abs_tol=abs_tol,
                path=f'{path}.{key}',
            )
        return

    if isinstance(actual, list) or isinstance(expected, list):
        if type(actual) is not list or type(expected) is not list:
            raise AssertionError(
                f'Type mismatch at {path}: actual={actual!r} ({type(actual).__name__}), '
                f'expected={expected!r} ({type(expected).__name__})'
            )
        if len(actual) != len(expected):
            raise AssertionError(
                f'List length mismatch at {path}: actual_length={len(actual)}, '
                f'expected_length={len(expected)}'
            )
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            assert_json_close(
                actual_item,
                expected_item,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
                path=f'{path}[{index}]',
            )
        return

    if isinstance(actual, float) or isinstance(expected, float):
        if type(actual) is not float or type(expected) is not float:
            raise AssertionError(
                f'Type mismatch at {path}: actual={actual!r} ({type(actual).__name__}), '
                f'expected={expected!r} ({type(expected).__name__})'
            )
        if not (math.isfinite(actual) and math.isfinite(expected)):
            raise AssertionError(
                f'Non-finite float at {path}: actual={actual!r}, expected={expected!r}'
            )
        if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
            raise AssertionError(
                f'Float mismatch at {path}: actual={actual!r}, expected={expected!r} '
                f'(rel_tol={rel_tol}, abs_tol={abs_tol})'
            )
        return

    if type(actual) is not type(expected):
        raise AssertionError(
            f'Type mismatch at {path}: actual={actual!r} ({type(actual).__name__}), '
            f'expected={expected!r} ({type(expected).__name__})'
        )

    if actual is None or isinstance(actual, (str, int)):
        if actual != expected:
            raise AssertionError(
                f'Value mismatch at {path}: actual={actual!r}, expected={expected!r}'
            )
        return

    raise AssertionError(
        f'Unsupported JSON type at {path}: actual={actual!r} ({type(actual).__name__}), '
        f'expected={expected!r} ({type(expected).__name__})'
    )


class TestAnalyticsFixture(unittest.TestCase):
    def test_build_is_deterministic(self):
        for version in VERSIONS:
            with self.subTest(version=version):
                self.assertEqual(build_quietly(version), build_quietly(version))

    def test_matches_spec_file(self):
        for version in VERSIONS:
            with self.subTest(version=version):
                path = os.path.join(SPEC_FIXTURES, f'analytics-v{version}.json')
                if not os.path.exists(path):
                    self.skipTest(f'{path} tidak ada di sebelah repo ini')
                with open(path, encoding='utf-8') as fixture_file:
                    expected_fixture = json.load(fixture_file)
                assert_json_close(build_quietly(version), expected_fixture)


class TestAssertJsonClose(unittest.TestCase):
    def test_passes_within_relative_and_near_zero_tolerances(self):
        actual_payload = {
            'version': 2,
            'name': 'sample',
            'empty': None,
            'flags': [True, False],
            'values': [
                1.0 + 5e-10,
                1000.0 + 5e-7,
                -0.0115 * (1.0 + 5e-10),
                5e-13,
                -5e-13,
                0.0,
            ],
        }
        expected_payload = {
            'version': 2,
            'name': 'sample',
            'empty': None,
            'flags': [True, False],
            'values': [
                1.0,
                1000.0,
                -0.0115,
                0.0,
                0.0,
                -0.0,
            ],
        }
        assert_json_close(actual_payload, expected_payload)

    def test_fails_when_float_relative_difference_exceeds_tolerance(self):
        with self.assertRaises(AssertionError) as error_context:
            assert_json_close({'metric': 1.0 + 2e-9}, {'metric': 1.0})
        message = str(error_context.exception)
        self.assertIn('$.metric', message)
        self.assertIn(repr(1.0 + 2e-9), message)
        self.assertIn(repr(1.0), message)

        with self.assertRaises(AssertionError):
            assert_json_close(1000.0 + 2e-6, 1000.0)

    def test_fails_when_float_near_zero_exceeds_abs_tol(self):
        for actual_value in (2e-12, -2e-12):
            with self.subTest(actual_value=actual_value):
                with self.assertRaises(AssertionError) as error_context:
                    assert_json_close({'near_zero': actual_value}, {'near_zero': 0.0})
                message = str(error_context.exception)
                self.assertIn('$.near_zero', message)
                self.assertIn(repr(actual_value), message)
                self.assertIn('0.0', message)

    def test_fails_on_int_vs_float_mismatch(self):
        mismatched_pairs = (
            (1, 1.0),
            (1.0, 1),
            (0, 0.0),
            (0.0, 0),
        )
        for actual_value, expected_value in mismatched_pairs:
            with self.subTest(actual=actual_value, expected=expected_value):
                with self.assertRaises(AssertionError):
                    assert_json_close(actual_value, expected_value)

    def test_fails_on_bool_vs_int_or_float_or_bool_mismatch(self):
        mismatched_pairs = (
            (True, 1),
            (1, True),
            (False, 0),
            (0, False),
            (True, 1.0),
            (False, 0.0),
            (True, False),
            (False, True),
        )
        for actual_value, expected_value in mismatched_pairs:
            with self.subTest(actual=actual_value, expected=expected_value):
                with self.assertRaises(AssertionError):
                    assert_json_close(actual_value, expected_value)

    def test_fails_on_string_none_dict_keys_and_list_length_differences(self):
        with self.assertRaises(AssertionError) as string_error:
            assert_json_close({'label': 'alpha'}, {'label': 'beta'})
        self.assertIn('$.label', str(string_error.exception))

        for actual_value, expected_value in (
            (None, 'none'),
            (None, 0),
            (None, False),
            (0.0, None),
        ):
            with self.subTest(actual=actual_value, expected=expected_value):
                with self.assertRaises(AssertionError):
                    assert_json_close(actual_value, expected_value)

        with self.assertRaises(AssertionError) as missing_key_error:
            assert_json_close({'root': {'present': 1}}, {'root': {'present': 1, 'absent': 2}})
        self.assertIn('$.root', str(missing_key_error.exception))
        self.assertIn('absent', str(missing_key_error.exception))

        with self.assertRaises(AssertionError) as extra_key_error:
            assert_json_close({'root': {'present': 1, 'unexpected': 2}}, {'root': {'present': 1}})
        self.assertIn('$.root', str(extra_key_error.exception))
        self.assertIn('unexpected', str(extra_key_error.exception))

        with self.assertRaises(AssertionError) as length_error:
            assert_json_close({'series': [1.0, 2.0]}, {'series': [1.0]})
        self.assertIn('$.series', str(length_error.exception))

        with self.assertRaises(AssertionError) as nested_error:
            assert_json_close(
                {'cases': [{'expected': [1.0, 2.0001]}]},
                {'cases': [{'expected': [1.0, 2.0]}]},
            )
        self.assertIn('$.cases[0].expected[1]', str(nested_error.exception))

    def test_fails_on_nan_and_inf(self):
        non_finite_pairs = (
            (float('nan'), float('nan')),
            (float('nan'), 0.0),
            (0.0, float('nan')),
            (float('inf'), float('inf')),
            (float('-inf'), float('-inf')),
            (float('inf'), float('-inf')),
            (float('inf'), 1.0),
            (1.0, float('-inf')),
        )
        for actual_value, expected_value in non_finite_pairs:
            with self.subTest(actual=actual_value, expected=expected_value):
                with self.assertRaises(AssertionError) as error_context:
                    assert_json_close({'number': actual_value}, {'number': expected_value})
                self.assertIn('$.number', str(error_context.exception))
