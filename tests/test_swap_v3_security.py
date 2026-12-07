import json
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal as D
from uuid import UUID

from crypto_analyzer.oracle import vectors
from crypto_analyzer.oracle.hashing import (
    GENESIS,
    HASH_VERSION_V1,
    HASH_VERSION_V2,
    HashingError,
    UnsupportedEventForVersion,
    UnsupportedVersion,
    canonical_payload,
    chain_hash,
    is_supported_hash_version,
    keccak,
    leaf_hash,
    merkle_proof,
    merkle_root,
    verify_proof,
)
from crypto_analyzer.oracle.ledger import (
    Event,
    LedgerError,
    replay,
    swap,
    trade,
)

EXPECTED_V2_KEYS = [
    'amount_usd',
    'asset',
    'event_id',
    'fee_usd',
    'note',
    'occurred_at',
    'price_usd',
    'quantity',
    'recorded_at',
    'reverses_seq',
    'seq',
    'source',
    'to_asset',
    'to_quantity',
    'type',
    'v',
]


def opening_events(held_asset='ETH'):
    return [
        Event(1, 'DEPOSIT', D(5000)),
        trade(2, 'BUY', held_asset, D(2), D(1000)),
    ]


def valid_swap(seq=3, **changes):
    base = swap(seq, 'ETH', D(1), 'BTC', D('0.02'), D(1200), D('2.4'))
    return replace(base, **changes)


def stamped_event(base_event, source='manual'):
    moment = datetime(2026, 6, 1, 12, 0, 0, base_event.seq, tzinfo=UTC)
    return replace(
        base_event,
        event_id=UUID(int=base_event.seq),
        occurred_at=moment,
        recorded_at=moment,
        source=source,
    )


class TestSwapSymbolBypass(unittest.TestCase):
    def test_rejects_usdt_case_and_whitespace_variants_on_either_leg(self):
        variants = ('USDT', 'usdt', 'Usdt', 'uSdT', ' USDT ', 'USDT\n', '\tUSDT')
        for bad_symbol in variants:
            with (
                self.subTest(leg='to_asset', symbol=bad_symbol),
                self.assertRaises(LedgerError),
            ):
                replay(opening_events() + [valid_swap(to_asset=bad_symbol)])
            with (
                self.subTest(leg='asset', symbol=bad_symbol),
                self.assertRaises(LedgerError),
            ):
                replay(opening_events(bad_symbol) + [valid_swap(asset=bad_symbol, to_asset='BTC')])

    def test_rejects_case_and_whitespace_self_swap(self):
        variants = ('ETH', 'eth', 'Eth', 'eTh', ' ETH ', 'ETH\n', ' eth')
        for bad_target in variants:
            with self.subTest(to_asset=bad_target), self.assertRaises(LedgerError):
                replay(opening_events() + [valid_swap(to_asset=bad_target)])

    def test_rejects_blank_whitespace_and_control_char_symbols(self):
        bad_symbols = (None, '', ' ', '   ', '\t', '\n', 'BTC\n', 'BTC\x00', ' BTC', 'BTC ')
        for bad_symbol in bad_symbols:
            with (
                self.subTest(leg='to_asset', symbol=bad_symbol),
                self.assertRaises(LedgerError),
            ):
                replay(opening_events() + [valid_swap(to_asset=bad_symbol)])
            with (
                self.subTest(leg='asset', symbol=bad_symbol),
                self.assertRaises(LedgerError),
            ):
                events = (
                    opening_events(bad_symbol)
                    if isinstance(bad_symbol, str) and bad_symbol
                    else opening_events()
                )
                replay(events + [valid_swap(asset=bad_symbol, to_asset='SOL')])

    def test_rejects_non_string_symbols(self):
        for bad_symbol in (123, ['BTC'], True, False):
            with self.subTest(symbol=bad_symbol):
                with self.assertRaises(LedgerError):
                    replay(opening_events() + [valid_swap(to_asset=bad_symbol)])
                with self.assertRaises(LedgerError):
                    replay(opening_events() + [valid_swap(asset=bad_symbol)])


class TestSwapNumericAndPrecisionAbuse(unittest.TestCase):
    def test_rejects_invalid_fee_values(self):
        bad_fees = (
            D(1200),
            D('1200.00000001'),
            D('-0.00000001'),
            D('-0'),
            D('0.000000001'),
            D('NaN'),
            D('sNaN'),
            D('Infinity'),
            D('-Infinity'),
            0.5,
            1,
            None,
        )
        for bad_fee in bad_fees:
            with self.subTest(fee_usd=bad_fee), self.assertRaises(LedgerError):
                replay(opening_events() + [valid_swap(fee_usd=bad_fee)])

    def test_rejects_invalid_amount_and_quantities(self):
        bad_numbers = (
            D(0),
            D('-0'),
            D(-1),
            D('NaN'),
            D('sNaN'),
            D('Infinity'),
            D('-Infinity'),
            1.5,
            None,
        )
        for field_name in ('amount_usd', 'quantity', 'to_quantity'):
            for bad_value in bad_numbers:
                overrides = {field_name: bad_value}
                if field_name == 'amount_usd':
                    overrides['fee_usd'] = D(0)
                with (
                    self.subTest(field=field_name, value=bad_value),
                    self.assertRaises(LedgerError),
                ):
                    replay(opening_events() + [valid_swap(**overrides)])

        with self.assertRaises(LedgerError):
            replay(opening_events() + [valid_swap(amount_usd=D('1200.000000001'))])
        with self.assertRaises(LedgerError):
            replay(opening_events() + [valid_swap(quantity=D('0.0000000000000000001'))])
        with self.assertRaises(LedgerError):
            replay(opening_events() + [valid_swap(to_quantity=D('0.0000000000000000001'))])

    def test_rejects_extreme_exponents_with_ledger_error_not_invalid_operation(self):
        extreme_cases = (
            {'amount_usd': D('1e25'), 'fee_usd': D(0)},
            {'amount_usd': D('1e25'), 'fee_usd': D('1e24')},
            {'quantity': D('1e10')},
            {'to_quantity': D('1e10')},
        )
        for overrides in extreme_cases:
            with self.subTest(overrides=overrides), self.assertRaises(LedgerError):
                replay(opening_events() + [valid_swap(**overrides)])

    def test_rejects_swap_exceeding_position_by_smallest_unit(self):
        with self.assertRaises(LedgerError):
            replay(opening_events() + [valid_swap(quantity=D('2.000000000000000001'))])

    def test_chained_micro_swaps_preserve_exact_invariant_without_dust(self):
        events = [
            Event(1, 'DEPOSIT', D(1000)),
            trade(2, 'BUY', 'AAA', D(3), D('33.33333333')),
        ]
        seq = 3
        for _ in range(15):
            events.append(
                swap(
                    seq,
                    'AAA',
                    D('0.000000000000000001'),
                    'BBB',
                    D('0.000000000000000001'),
                    D('0.00000002'),
                    D('0.00000001'),
                )
            )
            seq += 1
        remaining_aaa = D(3) - D('0.000000000000000015')
        events.append(
            swap(
                seq,
                'AAA',
                remaining_aaa,
                'CCC',
                D('0.333333333333333333'),
                D('100.00000001'),
                D('0.00000001'),
            )
        )
        seq += 1
        events.append(
            swap(seq, 'BBB', D('0.000000000000000015'), 'CCC', D('0.1'), D('0.00000005'), D(0))
        )

        for prefix in range(1, len(events) + 1):
            state = replay(events[:prefix])
            self.assertEqual(state.cost_basis, state.capital + state.realized_pnl)
            self.assertGreaterEqual(state.cash, D(0))

        final_state = replay(events)
        self.assertNotIn('AAA', final_state.positions)
        self.assertNotIn('BBB', final_state.positions)
        self.assertEqual(final_state.cash, replay(events[:2]).cash)
        self.assertEqual(final_state.capital, D(1000))


class TestSwapFieldInjection(unittest.TestCase):
    def test_rejects_to_fields_on_all_eleven_legacy_event_types(self):
        base = opening_events()
        legacy_events = (
            Event(3, 'DEPOSIT', D(100)),
            Event(3, 'WITHDRAW', D(100)),
            Event(3, 'LOSS', D(10), note='uji'),
            Event(3, 'PROFIT', D(10), note='uji'),
            trade(3, 'BUY', 'BTC', D('0.01'), D(50000)),
            trade(3, 'SELL', 'ETH', D('0.5'), D(1100)),
            Event(3, 'REVERSAL', note='uji', reverses_seq=2),
            trade(3, 'FIAT_BUY', 'BTC', D('0.01'), D(50000)),
            trade(3, 'FIAT_SELL', 'ETH', D('0.5'), D(1100)),
            replace(trade(3, 'AIRDROP', 'SOL', D(5), D(20)), note='uji'),
            replace(trade(3, 'COIN_LOSS', 'ETH', D('0.5'), D(1000)), note='uji'),
        )
        injections = (
            {'to_asset': 'SOL'},
            {'to_quantity': D(1)},
            {'to_asset': 'SOL', 'to_quantity': D(1)},
        )
        for legacy in legacy_events:
            for injected in injections:
                with (
                    self.subTest(event_type=legacy.type, injected=injected),
                    self.assertRaises(LedgerError),
                ):
                    replay(base + [replace(legacy, **injected)])

    def test_rejects_price_usd_and_reverses_seq_on_swap(self):
        for overrides in (
            {'price_usd': D(1200)},
            {'price_usd': D(0)},
            {'reverses_seq': 1},
            {'reverses_seq': 2},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(LedgerError):
                replay(opening_events() + [valid_swap(**overrides)])


class TestSwapReversalAbuse(unittest.TestCase):
    def test_double_reversal_of_swap_is_rejected(self):
        events = opening_events() + [
            valid_swap(3),
            Event(4, 'REVERSAL', note='batal pertama', reverses_seq=3),
            Event(5, 'REVERSAL', note='batal kedua', reverses_seq=3),
        ]
        with self.assertRaises(LedgerError):
            replay(events)

    def test_reversing_reversal_of_swap_is_rejected(self):
        events = opening_events() + [
            valid_swap(3),
            Event(4, 'REVERSAL', note='batal swap', reverses_seq=3),
            Event(5, 'REVERSAL', note='batal reversal', reverses_seq=4),
        ]
        with self.assertRaises(LedgerError):
            replay(events)

    def test_reversing_swap_after_selling_or_swapping_to_asset_is_rejected(self):
        sold_target = opening_events() + [
            valid_swap(3),
            trade(4, 'SELL', 'BTC', D('0.01'), D(62000)),
            Event(5, 'REVERSAL', note='batal terlambat', reverses_seq=3),
        ]
        with self.assertRaises(LedgerError):
            replay(sold_target)

        chained_target = opening_events() + [
            valid_swap(3),
            swap(4, 'BTC', D('0.01'), 'SOL', D(5), D(610)),
            Event(5, 'REVERSAL', note='batal terlambat', reverses_seq=3),
        ]
        with self.assertRaises(LedgerError):
            replay(chained_target)

    def test_reversal_restores_exact_pre_swap_state(self):
        base = opening_events()
        reversed_history = base + [
            valid_swap(3),
            Event(4, 'REVERSAL', note='koreksi uji', reverses_seq=3),
        ]
        state = replay(reversed_history)
        self.assertEqual(state, replay(base))
        self.assertEqual(state.cost_basis, state.capital + state.realized_pnl)


class TestHashingV2Security(unittest.TestCase):
    def test_tampering_to_asset_or_to_quantity_breaks_leaf_chain_and_proof(self):
        first = stamped_event(Event(1, 'DEPOSIT', D(5000)))
        second = stamped_event(trade(2, 'BUY', 'ETH', D(1), D(1000)))
        third = stamped_event(swap(3, 'ETH', D(1), '牛来', D('0.01996'), D(1200), D('2.4')))

        events = [first, second, third]
        salts = [keccak(b'security-salt-%d' % item.seq) for item in events]
        leaves = [
            leaf_hash(salt, canonical_payload(item, HASH_VERSION_V2))
            for item, salt in zip(events, salts, strict=True)
        ]
        root = merkle_root(leaves)
        proof, mask = merkle_proof(leaves, 2)
        self.assertTrue(verify_proof(leaves[2], proof, mask, root))

        expected_chain = GENESIS
        for leaf in leaves:
            expected_chain = chain_hash(expected_chain, leaf)

        tampered_variants = (
            replace(third, to_asset='牛來'),
            replace(third, to_asset='BTC'),
            replace(third, to_quantity=D('0.019960000000000001')),
        )
        for tampered in tampered_variants:
            with self.subTest(tampered=tampered):
                bad_payload = canonical_payload(tampered, HASH_VERSION_V2)
                bad_leaf = leaf_hash(salts[2], bad_payload)
                self.assertNotEqual(bad_leaf, leaves[2])
                self.assertFalse(verify_proof(bad_leaf, proof, mask, root))
                bad_chain = chain_hash(
                    chain_hash(chain_hash(GENESIS, leaves[0]), leaves[1]), bad_leaf
                )
                self.assertNotEqual(bad_chain, expected_chain)

    def test_rejects_forged_and_non_int_hash_versions(self):
        target = stamped_event(Event(1, 'DEPOSIT', D(100)))
        for bad_version in (0, -1, 3, 99, True, False, None, '1', '2', 2.0, D(2)):
            with self.subTest(version=bad_version):
                self.assertFalse(is_supported_hash_version(bad_version))
                with self.assertRaises(UnsupportedVersion):
                    canonical_payload(target, bad_version)

    def test_rejects_downgrade_to_v1_for_swap_or_to_fields(self):
        cases = (
            stamped_event(valid_swap(3)),
            stamped_event(Event(3, 'SWAP', D(100))),
            stamped_event(replace(trade(2, 'BUY', 'ETH', D(1), D(1000)), to_asset='BTC')),
            stamped_event(replace(trade(2, 'BUY', 'ETH', D(1), D(1000)), to_quantity=D(1))),
            stamped_event(replace(Event(1, 'DEPOSIT', D(100)), to_asset='')),
        )
        for event in cases:
            with self.subTest(event=event), self.assertRaises(UnsupportedEventForVersion):
                canonical_payload(event, HASH_VERSION_V1)

    def test_v2_canonical_json_key_order_compact_and_raw_unicode(self):
        event = stamped_event(
            swap(3, 'ETH', D('1.5'), '牛来', D('0.01996'), D(1200), D('2.4'), note='uji "a\\b"\né')
        )
        raw = canonical_payload(event, HASH_VERSION_V2)
        text = raw.decode('utf-8')
        parsed = json.loads(text)

        self.assertEqual(list(parsed.keys()), EXPECTED_V2_KEYS)
        self.assertEqual(parsed['v'], 2)
        self.assertEqual(parsed['to_asset'], '牛来')
        self.assertEqual(parsed['to_quantity'], '0.019960000000000000')
        self.assertIsNone(parsed['price_usd'])
        self.assertIn('"to_asset":"牛来"'.encode(), raw)
        self.assertNotIn(b'\\u', raw)
        self.assertEqual(
            text,
            json.dumps(parsed, sort_keys=True, separators=(',', ':'), ensure_ascii=False),
        )

    def test_domain_separation_between_v1_and_v2_for_identical_event(self):
        event = stamped_event(trade(2, 'BUY', 'ETH', D(1), D(1000), D('0.5')))
        salt = keccak(b'domain-sep-salt')
        payload_v1 = canonical_payload(event, HASH_VERSION_V1)
        payload_v2 = canonical_payload(event, HASH_VERSION_V2)
        leaf_v1 = leaf_hash(salt, payload_v1)
        leaf_v2 = leaf_hash(salt, payload_v2)

        self.assertNotEqual(payload_v1, payload_v2)
        self.assertNotEqual(leaf_v1, leaf_v2)
        self.assertNotEqual(chain_hash(GENESIS, leaf_v1), chain_hash(GENESIS, leaf_v2))

    def test_hashing_v2_rejects_invalid_and_extreme_to_quantity(self):
        for bad_quantity in (
            D(-1),
            D('-0'),
            D('NaN'),
            D('sNaN'),
            D('Infinity'),
            D('-Infinity'),
            D('0.0000000000000000001'),
            D('1e10'),
            1.5,
        ):
            event = stamped_event(valid_swap(3, to_quantity=bad_quantity))
            with self.subTest(to_quantity=bad_quantity), self.assertRaises(HashingError):
                canonical_payload(event, HASH_VERSION_V2)

    def test_mixed_v1_v2_chain_tamper_on_v1_breaks_downstream_v2_and_merkle(self):
        built = vectors.build(HASH_VERSION_V2)
        mixed = next(chain for chain in built['chains'] if chain['name'] == 'campuran-v1-v2')
        records = mixed['records']
        leaves = [bytes.fromhex(rec['leaf_hash'][2:]) for rec in records]

        tampered_payload = records[1]['payload'].replace('"AAA"', '"AAB"').encode()
        tampered_leaf = leaf_hash(bytes.fromhex(records[1]['salt'][2:]), tampered_payload)
        self.assertNotEqual(tampered_leaf, leaves[1])

        recomputed_chain = GENESIS
        for index, leaf in enumerate(leaves):
            current = tampered_leaf if index == 1 else leaf
            recomputed_chain = chain_hash(recomputed_chain, current)
        self.assertNotEqual('0x' + recomputed_chain.hex(), records[-1]['chain_hash'])

        cross_batch = next(batch for batch in mixed['batches'] if batch['to_seq'] == 8)
        root = bytes.fromhex(cross_batch['merkle_root'][2:])
        v2_record_in_batch = cross_batch['proofs'][4]
        proof = [bytes.fromhex(item[2:]) for item in v2_record_in_batch['proof']]
        v2_leaf = leaves[7]
        self.assertTrue(verify_proof(v2_leaf, proof, v2_record_in_batch['sibling_on_left'], root))
        flipped_v2_leaf = bytes([v2_leaf[0] ^ 1]) + v2_leaf[1:]
        self.assertFalse(
            verify_proof(flipped_v2_leaf, proof, v2_record_in_batch['sibling_on_left'], root)
        )

    def test_vectors_build_rejects_bool_and_unsupported_versions(self):
        for bad_version in (True, False, 0, -1, 3, '2', None):
            with self.subTest(version=bad_version), self.assertRaises(ValueError):
                vectors.build(bad_version)


if __name__ == '__main__':
    unittest.main()
