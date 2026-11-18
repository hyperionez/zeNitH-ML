"""
Test fixture analytics: deterministik dan sama dengan file di spec BE.
Semua angka karangan. Tidak menyentuh jaringan maupun data asli.
"""
import json
import os
import unittest
import warnings

from crypto_analyzer.oracle import analytics_fixtures

SPEC_FIXTURE = os.path.join(os.path.dirname(__file__), '..', '..', 'portofolio-be',
                            'spec', 'fixtures', 'analytics-v1.json')


def build_quietly():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return analytics_fixtures.build()


class TestAnalyticsFixture(unittest.TestCase):
    def test_build_is_deterministic(self):
        self.assertEqual(build_quietly(), build_quietly())

    def test_matches_spec_file(self):
        if not os.path.exists(SPEC_FIXTURE):
            self.skipTest(f'{SPEC_FIXTURE} tidak ada di sebelah repo ini')
        with open(SPEC_FIXTURE, encoding='utf-8') as f:
            self.assertEqual(json.load(f), build_quietly())
