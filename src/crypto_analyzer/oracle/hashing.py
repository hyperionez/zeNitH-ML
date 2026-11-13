"""
Hashing v1 untuk stream 0 / ledger (PROJECT_PLAN §5.1-5.2).

    leaf_hash_n  = keccak256(0x00 || salt_n || canonical_payload_n)
    chain_hash_0 = 32 byte nol
    chain_hash_n = keccak256(chain_hash_{n-1} || leaf_hash_n)
    node         = keccak256(0x01 || left || right)

Spesifikasi ini BEKU setelah Fase 1: mengubah satu byte keluaran membuat anchor
lama tidak bisa diverifikasi. Perubahan = versi baru, bukan edit di sini.
"""
import json
from datetime import datetime, timezone
from decimal import Decimal
from uuid import UUID

from Crypto.Hash import keccak as _keccak

from .ledger import QTY_PLACES, USD_PLACES

HASH_VERSION = 1
GENESIS = bytes(32)


class HashingError(ValueError):
    pass


def keccak(data: bytes) -> bytes:
    return _keccak.new(digest_bits=256, data=data).digest()


def _decimal(value, places):
    """String desimal skala tetap. Menolak daripada membulatkan diam-diam."""
    if value is None:
        return None
    if (not isinstance(value, Decimal) or not value.is_finite() or value.is_signed()
            or value != round(value, places)):
        raise HashingError(f'desimal tidak sah untuk skala {places}: {value!r}')
    return f'{value:.{places}f}'


def _timestamp(value):
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise HashingError(f'timestamp harus datetime ber-zona waktu, bukan {value!r}')
    return value.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def canonical_payload(e) -> bytes:
    """JSON UTF-8: key terurut, tanpa spasi, non-ASCII tidak di-escape, kosong = null."""
    if not isinstance(e.event_id, UUID):
        raise HashingError(f'#{e.seq}: event_id harus UUID')
    if not e.source:
        raise HashingError(f'#{e.seq}: source wajib diisi')
    payload = {
        'v': HASH_VERSION,
        'seq': e.seq,
        'event_id': str(e.event_id),
        'type': e.type,
        'occurred_at': _timestamp(e.occurred_at),
        'recorded_at': _timestamp(e.recorded_at),
        'asset': e.asset,
        'quantity': _decimal(e.quantity, QTY_PLACES),
        'price_usd': _decimal(e.price_usd, USD_PLACES),
        'amount_usd': _decimal(e.amount_usd, USD_PLACES),
        'fee_usd': _decimal(e.fee_usd, USD_PLACES),
        'source': e.source,
        'note': e.note,
        'reverses_seq': e.reverses_seq,
    }
    return json.dumps(payload, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False).encode('utf-8')


def leaf_hash(salt: bytes, payload: bytes) -> bytes:
    if len(salt) != 32:
        raise HashingError('salt harus 32 byte')
    return keccak(b'\x00' + salt + payload)


def chain_hash(previous: bytes, leaf: bytes) -> bytes:
    return keccak(previous + leaf)


def _next_level(level):
    nxt = [keccak(b'\x01' + level[i] + level[i + 1]) for i in range(0, len(level) - 1, 2)]
    if len(level) % 2 == 1:
        nxt.append(level[-1])           # node ganjil dinaikkan, bukan diduplikasi
    return nxt


def merkle_root(leaves) -> bytes:
    if not leaves:
        raise HashingError('batch kosong tidak punya root')
    level = list(leaves)
    while len(level) > 1:
        level = _next_level(level)
    return level[0]


def merkle_proof(leaves, index):
    """
    Bukti untuk leaves[index]: (daftar hash saudara, bitmask arah).
    Bit i = 1 bila saudara ke-i ada di KIRI. Tingkat tempat node dinaikkan
    tanpa saudara tidak menghasilkan elemen, jadi bit mengindeks elemen proof,
    bukan tingkat pohon.
    """
    if not 0 <= index < len(leaves):
        raise HashingError(f'index {index} di luar batch berukuran {len(leaves)}')
    level, proof, mask = list(leaves), [], 0
    while len(level) > 1:
        sibling = index ^ 1
        if sibling < len(level):
            if sibling < index:
                mask |= 1 << len(proof)
            proof.append(level[sibling])
        level = _next_level(level)
        index //= 2
    return proof, mask


def verify_proof(leaf: bytes, proof, sibling_on_left: int, root: bytes) -> bool:
    """Sama dengan LedgerAnchor.verifyLeaf di kontrak (§6.3)."""
    h = leaf
    for i, sibling in enumerate(proof):
        if (sibling_on_left >> i) & 1:
            h = keccak(b'\x01' + sibling + h)
        else:
            h = keccak(b'\x01' + h + sibling)
    return h == root
