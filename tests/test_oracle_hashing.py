"""
Test hashing v1 stream 0: keccak, payload kanonik, hash chain, Merkle + proof,
dan kecocokan dengan test vector di spec. Semua angka karangan.
"""
import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from uuid import UUID

from crypto_analyzer.oracle import vectors
from crypto_analyzer.oracle.hashing import (
    CURRENT_HASH_VERSION,
    GENESIS,
    HASH_VERSION,
    HASH_VERSION_V1,
    HASH_VERSION_V2,
    SUPPORTED_HASH_VERSIONS,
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
from crypto_analyzer.oracle.ledger import Event, swap

UTC = timezone.utc
# shortcut: dibaca dari folder BE di sebelah, dilewati kalau tidak ada (mis. CI);
# ganti ke vendor/spec/ lewat sync-spec.sh begitu BE punya tag rilis (plan §3.1).
SPEC_VECTORS = os.path.join(os.path.dirname(__file__), '..', '..', 'portofolio-be',
                            'spec', 'test-vectors', 'stream0-v1.json')


def event(**changes):
    base = dict(seq=1, type='DEPOSIT', amount_usd=D('1.5'), event_id=UUID(int=1),
                occurred_at=datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=UTC),
                recorded_at=datetime(2026, 1, 2, 3, 4, 6, tzinfo=UTC), source='manual')
    return Event(**{**base, **changes})


def reference_root(leaves):
    """Algoritma acuan, disalin dari PROJECT_PLAN §5."""
    level = leaves
    while len(level) > 1:
        nxt = [keccak(b'\x01' + level[i] + level[i + 1])
               for i in range(0, len(level) - 1, 2)]
        if len(level) % 2 == 1:
            nxt.append(level[-1])
        level = nxt
    return level[0]


class TestKeccak(unittest.TestCase):
    def test_digest_yang_sudah_dikenal(self):
        # keccak256 (Ethereum), BUKAN sha3_256 dari hashlib.
        self.assertEqual(keccak(b'').hex(),
                         'c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470')
        self.assertEqual(keccak(b'abc').hex(),
                         '4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45')


class TestPayloadKanonik(unittest.TestCase):
    def test_bentuk_persis(self):
        self.assertEqual(
            canonical_payload(event()).decode('utf-8'),
            '{"amount_usd":"1.50000000","asset":null,'
            '"event_id":"00000000-0000-0000-0000-000000000001","fee_usd":"0.00000000",'
            '"note":null,"occurred_at":"2026-01-02T03:04:05.000006Z","price_usd":null,'
            '"quantity":null,"recorded_at":"2026-01-02T03:04:06.000000Z",'
            '"reverses_seq":null,"seq":1,"source":"manual","type":"DEPOSIT","v":1}')

    def test_skala_tetap_untuk_trade(self):
        p = json.loads(canonical_payload(event(
            type='BUY', asset='AAA', quantity=D('2'), price_usd=D('1E+1'),
            amount_usd=D('20'), fee_usd=D('0.1'))))
        self.assertEqual(p['quantity'], '2.000000000000000000')
        self.assertEqual(p['price_usd'], '10.00000000')
        self.assertEqual(p['fee_usd'], '0.10000000')

    def test_escape_dan_non_ascii(self):
        raw = canonical_payload(event(type='LOSS', note='a"b\\c\nd 牛来'))
        self.assertIn('"note":"a\\"b\\\\c\\nd 牛来"'.encode('utf-8'), raw)

    def test_zona_waktu_dinormalkan_ke_utc(self):
        wib = timezone(timedelta(hours=7))
        local = datetime(2026, 1, 2, 10, 4, 5, 6, tzinfo=wib)
        self.assertEqual(canonical_payload(event(occurred_at=local)), canonical_payload(event()))

    def test_input_tidak_sah_ditolak(self):
        for bad in (dict(occurred_at=datetime(2026, 1, 2)),        # tanpa zona waktu
                    dict(amount_usd=D('1.000000001')),             # lebih dari 8 desimal
                    dict(amount_usd=D('-0')),
                    dict(amount_usd=1.5),
                    dict(event_id='bukan-uuid'),
                    dict(source='')):
            with self.subTest(bad=bad), self.assertRaises(HashingError):
                canonical_payload(event(**bad))


class TestLeafDanChain(unittest.TestCase):
    def test_rumus(self):
        salt, payload = bytes(range(32)), b'{}'
        leaf = leaf_hash(salt, payload)
        self.assertEqual(leaf, keccak(b'\x00' + salt + payload))
        self.assertEqual(chain_hash(GENESIS, leaf), keccak(bytes(32) + leaf))

    def test_salt_harus_32_byte(self):
        with self.assertRaises(HashingError):
            leaf_hash(b'pendek', b'{}')


class TestMerkle(unittest.TestCase):
    LEAVES = [keccak(bytes([i])) for i in range(9)]

    def test_root_sama_dengan_algoritma_acuan(self):
        for n in range(1, 10):
            self.assertEqual(merkle_root(self.LEAVES[:n]), reference_root(self.LEAVES[:n]))

    def test_batch_satu_record(self):
        self.assertEqual(merkle_root(self.LEAVES[:1]), self.LEAVES[0])
        self.assertEqual(merkle_proof(self.LEAVES[:1], 0), ([], 0))

    def test_node_yang_dinaikkan_tidak_menghasilkan_elemen_proof(self):
        # 3 leaf: leaf terakhir naik sendiri di tingkat 0, baru punya saudara di tingkat 1.
        proof, mask = merkle_proof(self.LEAVES[:3], 2)
        self.assertEqual(len(proof), 1)
        self.assertEqual(mask, 1)

    def test_semua_proof_lolos_dan_yang_diubah_gagal(self):
        for n in range(1, 10):
            batch = self.LEAVES[:n]
            root = merkle_root(batch)
            for i, leaf in enumerate(batch):
                with self.subTest(n=n, i=i):
                    proof, mask = merkle_proof(batch, i)
                    self.assertTrue(verify_proof(leaf, proof, mask, root))
                    flipped = bytes([leaf[0] ^ 1]) + leaf[1:]
                    self.assertFalse(verify_proof(flipped, proof, mask, root))
                    if proof:
                        bad = [bytes([proof[0][0] ^ 1]) + proof[0][1:]] + proof[1:]
                        self.assertFalse(verify_proof(leaf, bad, mask, root))
                        self.assertFalse(verify_proof(leaf, proof, mask ^ 1, root))

    def test_batch_kosong_dan_index_di_luar_ditolak(self):
        with self.assertRaises(HashingError):
            merkle_root([])
        with self.assertRaises(HashingError):
            merkle_proof(self.LEAVES[:3], 3)


class TestVectors(unittest.TestCase):
    def test_konsisten_di_dalam(self):
        v = vectors.build()
        self.assertEqual(v, vectors.build())                # deterministik
        prev = bytes.fromhex(v['genesis'][2:])
        leaves = []
        for r in v['records']:
            leaf = leaf_hash(bytes.fromhex(r['salt'][2:]), r['payload'].encode('utf-8'))
            prev = chain_hash(prev, leaf)
            self.assertEqual('0x' + leaf.hex(), r['leaf_hash'])
            self.assertEqual('0x' + prev.hex(), r['chain_hash'])
            leaves.append(leaf)
        self.assertEqual([b['to_seq'] for b in v['batches']], [1, 2, 3, 5])
        for b in v['batches']:
            root = bytes.fromhex(b['merkle_root'][2:])
            self.assertEqual(b['head_hash'], v['records'][b['to_seq'] - 1]['chain_hash'])
            for p in b['proofs']:
                proof = [bytes.fromhex(h[2:]) for h in p['proof']]
                self.assertTrue(verify_proof(leaves[p['index']], proof, p['sibling_on_left'], root))

    @unittest.skipUnless(os.path.exists(SPEC_VECTORS), 'spec BE tidak ada di sebelah repo ini')
    def test_sama_dengan_file_di_spec(self):
        with open(SPEC_VECTORS, encoding='utf-8') as f:
            raw_text = f.read()
        built = vectors.build()
        self.assertEqual(json.loads(raw_text), built)
        expected_text = json.dumps(built, ensure_ascii=False, indent=2) + '\n'
        self.assertEqual(raw_text.encode(), expected_text.encode())


class TestCanonicalPayloadV2(unittest.TestCase):
    def swap_event(self, **changes):
        base = swap(
            200,
            'ETH',
            D(1),
            'BTC',
            D('0.01996'),
            D(1200),
            D('2.4'),
        )
        stamped = {
            **base.__dict__,
            'event_id': UUID(int=200),
            'occurred_at': datetime(2026, 12, 7, 0, 0, 0, 0, tzinfo=UTC),
            'recorded_at': datetime(2026, 12, 7, 0, 0, 1, 0, tzinfo=UTC),
            'source': 'manual',
            **changes,
        }
        return Event(**stamped)

    def test_version_constants_and_support_predicate(self):
        self.assertEqual(HASH_VERSION_V1, 1)
        self.assertEqual(HASH_VERSION_V2, 2)
        self.assertEqual(HASH_VERSION, HASH_VERSION_V1)
        self.assertEqual(CURRENT_HASH_VERSION, HASH_VERSION_V2)
        self.assertEqual(SUPPORTED_HASH_VERSIONS, (1, 2))
        self.assertTrue(is_supported_hash_version(1))
        self.assertTrue(is_supported_hash_version(2))
        for unsupported in (0, 3, -1, True, False, 1.0, '1', '2', None):
            with self.subTest(version=unsupported):
                self.assertFalse(is_supported_hash_version(unsupported))

    def test_v2_swap_payload_exact_alphabetical_16_fields(self):
        payload = canonical_payload(self.swap_event(), version=HASH_VERSION_V2)
        expected = (
            '{"amount_usd":"1200.00000000","asset":"ETH",'
            '"event_id":"00000000-0000-0000-0000-0000000000c8","fee_usd":"2.40000000",'
            '"note":null,"occurred_at":"2026-12-07T00:00:00.000000Z","price_usd":null,'
            '"quantity":"1.000000000000000000","recorded_at":"2026-12-07T00:00:01.000000Z",'
            '"reverses_seq":null,"seq":200,"source":"manual","to_asset":"BTC",'
            '"to_quantity":"0.019960000000000000","type":"SWAP","v":2}'
        )
        self.assertEqual(payload.decode('utf-8'), expected)
        parsed = json.loads(payload)
        self.assertEqual(
            list(parsed.keys()),
            [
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
            ],
        )

    def test_v2_non_swap_payload_has_null_swap_fields(self):
        payload = canonical_payload(event(), version=HASH_VERSION_V2)
        parsed = json.loads(payload)
        self.assertEqual(len(parsed), 16)
        self.assertEqual(parsed['v'], 2)
        self.assertIsNone(parsed['to_asset'])
        self.assertIsNone(parsed['to_quantity'])

    def test_v2_preserves_non_ascii_to_asset_and_note(self):
        payload = canonical_payload(
            self.swap_event(to_asset='牛来', note='swap 牛来 "ok" \\ line\nnext'),
            version=HASH_VERSION_V2,
        )
        self.assertIn('"to_asset":"牛来"'.encode(), payload)
        self.assertIn('"note":"swap 牛来 \\"ok\\" \\\\ line\\nnext"'.encode(), payload)

    def test_v1_rejects_swap_and_swap_fields(self):
        with self.assertRaises(UnsupportedEventForVersion):
            canonical_payload(self.swap_event(), version=HASH_VERSION_V1)
        with self.assertRaises(UnsupportedEventForVersion):
            canonical_payload(self.swap_event())
        with self.assertRaises(UnsupportedEventForVersion):
            canonical_payload(event(to_asset='BTC'), version=HASH_VERSION_V1)
        with self.assertRaises(UnsupportedEventForVersion):
            canonical_payload(event(to_quantity=D(1)), version=HASH_VERSION_V1)

    def test_unsupported_versions_rejected(self):
        for unsupported in (0, 3, -1, True, False, 1.0, '2', None):
            with self.subTest(version=unsupported), self.assertRaises(UnsupportedVersion):
                canonical_payload(event(), version=unsupported)

    def test_v2_rejects_invalid_to_quantity(self):
        for invalid_quantity in (
            D('0.0000000000000000001'),
            D(-1),
            D('-0'),
            D('NaN'),
            1.5,
        ):
            with self.subTest(to_quantity=invalid_quantity), self.assertRaises(HashingError):
                canonical_payload(
                    self.swap_event(to_quantity=invalid_quantity),
                    version=HASH_VERSION_V2,
                )


class TestVectorsV2(unittest.TestCase):
    def assert_chain_consistent(self, genesis_bytes, chain_data):
        previous_hash = genesis_bytes
        leaves = []
        records = chain_data['records']
        for record in records:
            version = record['hash_version']
            parsed_event = json.loads(record['payload'])
            self.assertEqual(parsed_event, record['event'])
            self.assertEqual(parsed_event['v'], version)
            expected_key_count = 14 if version == HASH_VERSION_V1 else 16
            self.assertEqual(len(parsed_event), expected_key_count)
            salt_bytes = bytes.fromhex(record['salt'][2:])
            payload_bytes = record['payload'].encode('utf-8')
            computed_leaf = leaf_hash(salt_bytes, payload_bytes)
            previous_hash = chain_hash(previous_hash, computed_leaf)
            self.assertEqual('0x' + computed_leaf.hex(), record['leaf_hash'])
            self.assertEqual('0x' + previous_hash.hex(), record['chain_hash'])
            leaves.append(computed_leaf)
        for batch in chain_data['batches']:
            start_index = batch['from_seq'] - 1
            end_index = batch['to_seq']
            batch_leaves = leaves[start_index:end_index]
            root = bytes.fromhex(batch['merkle_root'][2:])
            self.assertEqual(root, merkle_root(batch_leaves))
            self.assertEqual(batch['head_hash'], records[end_index - 1]['chain_hash'])
            for proof_entry in batch['proofs']:
                proof = [bytes.fromhex(node[2:]) for node in proof_entry['proof']]
                leaf = batch_leaves[proof_entry['index']]
                mask = proof_entry['sibling_on_left']
                self.assertTrue(verify_proof(leaf, proof, mask, root))
                tampered_leaf = bytes([leaf[0] ^ 1]) + leaf[1:]
                self.assertFalse(verify_proof(tampered_leaf, proof, mask, root))

    def test_v2_vectors_deterministic_and_mixed_chain_valid(self):
        first_build = vectors.build(HASH_VERSION_V2)
        second_build = vectors.build(HASH_VERSION_V2)
        self.assertEqual(
            json.dumps(first_build, ensure_ascii=False, indent=2).encode(),
            json.dumps(second_build, ensure_ascii=False, indent=2).encode(),
        )
        self.assertEqual(first_build['stream'], 0)
        self.assertEqual(first_build['hash_version'], HASH_VERSION_V2)
        genesis_bytes = bytes.fromhex(first_build['genesis'][2:])
        self.assertEqual(genesis_bytes, GENESIS)

        chains = {chain['name']: chain for chain in first_build['chains']}
        self.assertEqual(set(chains.keys()), {'v2-murni', 'campuran-v1-v2'})

        pure_v2 = chains['v2-murni']
        self.assertEqual(len(pure_v2['records']), 5)
        self.assertTrue(all(rec['hash_version'] == HASH_VERSION_V2 for rec in pure_v2['records']))
        self.assertEqual([batch['to_seq'] for batch in pure_v2['batches']], [1, 2, 3, 5])
        self.assert_chain_consistent(genesis_bytes, pure_v2)

        mixed = chains['campuran-v1-v2']
        self.assertEqual(len(mixed['records']), 10)
        self.assertEqual([rec['hash_version'] for rec in mixed['records']], [1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
        self.assertEqual([batch['from_seq'] for batch in mixed['batches']], [4, 4, 4, 4])
        self.assertEqual([batch['to_seq'] for batch in mixed['batches']], [4, 5, 6, 8])
        self.assert_chain_consistent(genesis_bytes, mixed)

        v1_records = vectors.build(HASH_VERSION_V1)['records']
        for mixed_record, v1_record in zip(mixed['records'][:5], v1_records, strict=True):
            self.assertEqual(mixed_record['hash_version'], HASH_VERSION_V1)
            for field_name in ('event', 'salt', 'payload', 'leaf_hash', 'chain_hash'):
                self.assertEqual(mixed_record[field_name], v1_record[field_name])

        crossing_batches = [batch for batch in mixed['batches'] if batch['to_seq'] >= 6]
        self.assertEqual(len(crossing_batches), 2)
        for batch in crossing_batches:
            versions_in_batch = {
                mixed['records'][seq - 1]['hash_version']
                for seq in range(batch['from_seq'], batch['to_seq'] + 1)
            }
            self.assertEqual(versions_in_batch, {HASH_VERSION_V1, HASH_VERSION_V2})

    def test_vectors_rejects_unsupported_version(self):
        for unsupported in (0, 3, True, False):
            with self.subTest(version=unsupported), self.assertRaises(ValueError):
                vectors.build(unsupported)


if __name__ == '__main__':
    unittest.main()
