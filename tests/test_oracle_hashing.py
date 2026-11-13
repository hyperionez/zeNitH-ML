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
from crypto_analyzer.oracle.hashing import (GENESIS, HashingError, canonical_payload,
                                            chain_hash, keccak, leaf_hash, merkle_proof,
                                            merkle_root, verify_proof)
from crypto_analyzer.oracle.ledger import Event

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
            self.assertEqual(json.load(f), vectors.build())


if __name__ == '__main__':
    unittest.main()
