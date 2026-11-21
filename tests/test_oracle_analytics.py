import json
import os
import unittest
import warnings

from crypto_analyzer.oracle import analytics_fixtures

SPEC_FIXTURES = os.path.join(os.path.dirname(__file__), '..', '..', 'portofolio-be', 'spec', 'fixtures')
VERSIONS = (1, 2)


def build_quietly(version):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return analytics_fixtures.build(version)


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
                with open(path, encoding='utf-8') as f:
                    self.assertEqual(json.load(f), build_quietly(version))
