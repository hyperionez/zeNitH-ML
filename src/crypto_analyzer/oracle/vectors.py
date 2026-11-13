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

from .hashing import (GENESIS, HASH_VERSION, canonical_payload, chain_hash, keccak,
                      leaf_hash, merkle_proof, merkle_root)
from .ledger import Event, replay, trade

BATCH_SIZES = (1, 2, 3, 5)      # 3 dan 5 mencakup node ganjil yang dinaikkan


def _hex(data: bytes) -> str:
    return '0x' + data.hex()


def _events():
    t0 = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=timezone.utc)
    wib = timezone(timedelta(hours=7))
    rows = [
        (Event(1, 'DEPOSIT', D('5000')), 'manual'),
        (trade(2, 'BUY', 'AAA', D('0.123456789012345678'), D('12345.67890123'),
               fee_usd=D('0.1')), 'bybit'),
        (Event(3, 'LOSS', D('1.5'),
               note='fee "tersembunyi" \\ jalur C:\\x\nbaris kedua\t— 牛来 é'), 'manual'),
        (trade(4, 'SELL', 'AAA', D('0.1'), D('13000')), 'import:fills.csv'),
        (Event(5, 'REVERSAL', note='salah input', reverses_seq=3), 'manual'),
    ]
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


def build() -> dict:
    records, leaves, chain = [], [], [GENESIS]
    for e in _events():
        salt = keccak(b'zenith-test-vector-salt-%d' % e.seq)
        payload = canonical_payload(e)
        leaf = leaf_hash(salt, payload)
        leaves.append(leaf)
        chain.append(chain_hash(chain[-1], leaf))
        records.append({
            'event': json.loads(payload),
            'salt': _hex(salt),
            'payload': payload.decode('utf-8'),
            'leaf_hash': _hex(leaf),
            'chain_hash': _hex(chain[-1]),
        })

    batches = []
    for size in BATCH_SIZES:
        batch = leaves[:size]
        proofs = []
        for index in range(size):
            proof, mask = merkle_proof(batch, index)
            proofs.append({'index': index, 'proof': [_hex(p) for p in proof],
                           'sibling_on_left': mask})
        batches.append({'from_seq': 1, 'to_seq': size,
                        'merkle_root': _hex(merkle_root(batch)),
                        'head_hash': _hex(chain[size]), 'proofs': proofs})

    return {'stream': 0, 'hash_version': HASH_VERSION, 'genesis': _hex(GENESIS),
            'records': records, 'batches': batches}


if __name__ == '__main__':
    with open(sys.argv[1], 'w', encoding='utf-8', newline='\n') as f:
        json.dump(build(), f, ensure_ascii=False, indent=2)
        f.write('\n')
