"""
Generator test vector hashing v1 stream 0, untuk zeNitH-BE/spec/test-vectors/.

    uv run python -m crypto_analyzer.oracle.vectors <path-keluaran.json>

Semua nilai karangan dan deterministik (termasuk salt, yang di produksi acak).
Rust, TypeScript, dan Solidity harus menghasilkan byte yang sama dari file ini.
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from uuid import UUID

from .hashing import (GENESIS, HASH_VERSION, HASH_VERSION_V1, HASH_VERSION_V2,
                      canonical_payload, chain_hash, is_supported_hash_version, keccak,
                      leaf_hash, merkle_proof, merkle_root)
from .ledger import Event, replay, swap, trade

BATCH_SIZES = (1, 2, 3, 5)      # 3 dan 5 mencakup node ganjil yang dinaikkan
MIXED_BATCH_FROM_SEQ = 4
SPECIAL_NOTE = 'konversi "uji" \\ jalur C:\\x\nbaris kedua\t— 牛来 é'


def _hex(data: bytes) -> str:
    return '0x' + data.hex()


def _stamp(rows):
    t0 = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=timezone.utc)
    wib = timezone(timedelta(hours=7))
    events = []
    for e, source in rows:
        occurred = t0 + timedelta(days=e.seq, microseconds=e.seq)
        events.append(Event(**{
            **e.__dict__,
            'event_id': UUID(int=e.seq),
            # Zona non-UTC di input: payload harus tetap UTC.
            'occurred_at': occurred.astimezone(wib),
            'recorded_at': occurred + timedelta(seconds=90),
            'source': source,
        }))
    replay(events)                  # vektor harus berupa riwayat yang sah
    return events


def _v1_rows():
    return [
        (Event(1, 'DEPOSIT', D('5000')), 'manual'),
        (trade(2, 'BUY', 'AAA', D('0.123456789012345678'), D('12345.67890123'),
               fee_usd=D('0.1')), 'bybit'),
        (Event(3, 'LOSS', D('1.5'),
               note='fee "tersembunyi" \\ jalur C:\\x\nbaris kedua\t— 牛来 é'), 'manual'),
        (trade(4, 'SELL', 'AAA', D('0.1'), D('13000')), 'import:fills.csv'),
        (Event(5, 'REVERSAL', note='salah input', reverses_seq=3), 'manual'),
    ]


def _events():
    return _stamp(_v1_rows())


def _v2_only_rows():
    return [
        (Event(1, 'DEPOSIT', D(5000)), 'manual'),
        (trade(2, 'BUY', 'AAA', D('0.123456789012345678'), D('12345.67890123'),
               fee_usd=D('0.1')), 'bybit'),
        (swap(3, 'AAA', D('0.1'), '牛来', D('1234.5'), D(1300), D('2.6'),
              note=SPECIAL_NOTE), 'bybit'),
        (swap(4, '牛来', D('1234.5'), 'BBB', D('0.5'), D(1250)), 'manual'),
        (Event(5, 'REVERSAL', note='salah input', reverses_seq=4), 'manual'),
    ]


def _mixed_v2_rows():
    return [
        (Event(6, 'DEPOSIT', D(250)), 'manual'),
        (trade(7, 'BUY', 'BBB', D(2), D(50), fee_usd=D('0.25')), 'bybit'),
        (swap(8, 'AAA', D('0.023456789012345678'), '牛来', D(100), D(300), D('0.3'),
              note=SPECIAL_NOTE), 'bybit'),
        (swap(9, 'BBB', D(1), 'AAA', D('0.01'), D(55)), 'import:convert.csv'),
        (Event(10, 'REVERSAL', note='salah input', reverses_seq=9), 'manual'),
    ]


def _salt(prefix, seq):
    return keccak(prefix + b'%d' % seq)


def _records(entries, with_version):
    records, leaves, chain = [], [], [GENESIS]
    for e, version, salt in entries:
        payload = canonical_payload(e, version)
        leaf = leaf_hash(salt, payload)
        leaves.append(leaf)
        chain.append(chain_hash(chain[-1], leaf))
        record = {
            'event': json.loads(payload),
            'salt': _hex(salt),
            'payload': payload.decode('utf-8'),
            'leaf_hash': _hex(leaf),
            'chain_hash': _hex(chain[-1]),
        }
        if with_version:
            record = {'hash_version': version, **record}
        records.append(record)
    return records, leaves, chain


def _batches(leaves, chain, from_seq):
    batches = []
    for size in BATCH_SIZES:
        start = from_seq - 1
        batch = leaves[start:start + size]
        proofs = []
        for index in range(size):
            proof, mask = merkle_proof(batch, index)
            proofs.append({'index': index, 'proof': [_hex(p) for p in proof],
                           'sibling_on_left': mask})
        batches.append({'from_seq': from_seq, 'to_seq': from_seq + size - 1,
                        'merkle_root': _hex(merkle_root(batch)),
                        'head_hash': _hex(chain[start + size]), 'proofs': proofs})
    return batches


def _build_v1() -> dict:
    v1_salt = b'zenith-test-vector-salt-'
    entries = [(e, HASH_VERSION_V1, _salt(v1_salt, e.seq)) for e in _events()]
    records, leaves, chain = _records(entries, with_version=False)
    return {'stream': 0, 'hash_version': HASH_VERSION, 'genesis': _hex(GENESIS),
            'records': records, 'batches': _batches(leaves, chain, 1)}


def _chain_json(name, entries, batch_from_seq):
    records, leaves, chain = _records(entries, with_version=True)
    return {'name': name, 'records': records,
            'batches': _batches(leaves, chain, batch_from_seq)}


def _build_v2() -> dict:
    v1_salt = b'zenith-test-vector-salt-'
    v2_salt = b'zenith-test-vector-v2-salt-'
    v2_only = [(e, HASH_VERSION_V2, _salt(v2_salt, e.seq)) for e in _stamp(_v2_only_rows())]
    mixed_events = _stamp(_v1_rows() + _mixed_v2_rows())
    mixed = [(e, HASH_VERSION_V1 if e.seq <= len(_v1_rows()) else HASH_VERSION_V2,
              _salt(v1_salt if e.seq <= len(_v1_rows()) else v2_salt, e.seq))
             for e in mixed_events]
    return {'stream': 0, 'hash_version': HASH_VERSION_V2, 'genesis': _hex(GENESIS),
            'chains': [_chain_json('v2-murni', v2_only, 1),
                       _chain_json('campuran-v1-v2', mixed, MIXED_BATCH_FROM_SEQ)]}


def build(version=HASH_VERSION_V1) -> dict:
    if not is_supported_hash_version(version):
        raise ValueError(f'hash_version {version!r} tidak punya test vector')
    if version == HASH_VERSION_V1:
        return _build_v1()
    if version == HASH_VERSION_V2:
        return _build_v2()
    raise ValueError(f'hash_version {version!r} tidak punya test vector')


if __name__ == '__main__':
    version = int(sys.argv[2]) if len(sys.argv) > 2 else HASH_VERSION_V1
    with open(sys.argv[1], 'w', encoding='utf-8', newline='\n') as f:
        json.dump(build(version), f, ensure_ascii=False, indent=2)
        f.write('\n')
