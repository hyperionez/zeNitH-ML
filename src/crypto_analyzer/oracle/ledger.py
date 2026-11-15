"""
Oracle ledger: fungsi murni replay(events) -> State, memakai Decimal.

Acuan kebenaran untuk port Rust (PROJECT_PLAN §3.2, §4, Fase 0-1). Tanpa I/O,
tanpa jam, tanpa angka acak: input yang sama selalu memberi output yang sama.

Aturan pembukuan (average cost, USDT = kas):
  DEPOSIT  kas + amount, modal + amount
  WITHDRAW kas - amount, modal - amount
  BUY      kas - (amount + fee), cost posisi + amount, realized - fee
  SELL     kas + (amount - fee), cost posisi - cost_dilepas,
           realized + (amount - cost_dilepas) - fee
  LOSS     kas - amount, realized - amount
  PROFIT   kas + amount, realized + amount
  REVERSAL event sasarannya dianggap tidak pernah terjadi

dengan amount = qty x harga untuk BUY/SELL. Fee langsung jadi rugi, tidak masuk
cost basis. Invariant yang selalu berlaku SECARA EKSAK:

    kas + jumlah cost posisi = modal disetor + realized PnL

Pembulatan: setiap nilai USD dibulatkan half-even ke 8 desimal dari hasil
hitung eksak (pecahan), sekali per nilai. Posisi menyimpan (qty, cost), bukan
harga rata-rata, karena cost / qty bisa berupa desimal tak berujung yang
dipotong berbeda oleh tiap bahasa.
"""
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from uuid import UUID

ZERO = Decimal(0)
USD_PLACES = 8      # NUMERIC(28,8)
QTY_PLACES = 18     # NUMERIC(28,18)
TYPES = ('BUY', 'SELL', 'DEPOSIT', 'WITHDRAW', 'LOSS', 'PROFIT', 'REVERSAL',
         'FIAT_BUY', 'FIAT_SELL', 'AIRDROP', 'COIN_LOSS')
POSITION_TYPES = ('BUY', 'SELL', 'FIAT_BUY', 'FIAT_SELL', 'AIRDROP', 'COIN_LOSS')
NOTE_REQUIRED_TYPES = ('LOSS', 'PROFIT', 'REVERSAL', 'AIRDROP', 'COIN_LOSS')


class LedgerError(ValueError):
    pass


def usd(value) -> Decimal:
    """Bulatkan nilai eksak ke 8 desimal, half-even (round() atas Fraction)."""
    return Decimal(round(Fraction(value) * 10 ** USD_PLACES)).scaleb(-USD_PLACES)


@dataclass(frozen=True)
class Event:
    seq: int
    type: str
    amount_usd: Decimal = ZERO          # BUY/SELL: qty x harga; REVERSAL: 0
    asset: str | None = None
    quantity: Decimal | None = None
    price_usd: Decimal | None = None
    fee_usd: Decimal = ZERO
    note: str | None = None
    reverses_seq: int | None = None
    # Identitas: tidak memengaruhi replay, tapi ikut di-hash (oracle/hashing.py).
    event_id: UUID | None = None
    occurred_at: datetime | None = None
    recorded_at: datetime | None = None
    source: str | None = None


def trade(seq, type, asset, quantity, price_usd, fee_usd=ZERO) -> Event:
    """BUY / SELL dengan amount_usd dihitung dari qty x harga."""
    return Event(seq, type, usd(Fraction(quantity) * Fraction(price_usd)),
                 asset, quantity, price_usd, fee_usd)


@dataclass
class Position:
    qty: Decimal = ZERO
    cost: Decimal = ZERO


@dataclass
class State:
    cash: Decimal = ZERO
    capital: Decimal = ZERO             # modal disetor bersih
    realized_pnl: Decimal = ZERO
    positions: dict = field(default_factory=dict)   # asset -> Position

    @property
    def cost_basis(self) -> Decimal:
        return self.cash + sum((p.cost for p in self.positions.values()), ZERO)


def _positive(e, name, places):
    v = getattr(e, name)
    if not isinstance(v, Decimal) or not v.is_finite() or v <= 0:
        raise LedgerError(f'#{e.seq}: {name} harus Decimal positif, bukan {v!r}')
    if v != round(v, places):
        raise LedgerError(f'#{e.seq}: {name} melebihi {places} desimal')


def _validate(e, by_seq, reversed_seqs):
    if e.type not in TYPES:
        raise LedgerError(f'#{e.seq}: type tidak dikenal {e.type!r}')
    if e.type in NOTE_REQUIRED_TYPES and not (e.note and e.note.strip()):
        raise LedgerError(f'#{e.seq}: {e.type} wajib punya note')
    if (e.type == 'REVERSAL') != (e.reverses_seq is not None):
        raise LedgerError(f'#{e.seq}: reverses_seq hanya (dan wajib) untuk REVERSAL')

    if e.type == 'REVERSAL':
        target = by_seq.get(e.reverses_seq)
        if target is None:
            raise LedgerError(f'#{e.seq}: sasaran #{e.reverses_seq} tidak ada sebelum event ini')
        if target.type == 'REVERSAL':
            raise LedgerError(f'#{e.seq}: REVERSAL tidak bisa di-reverse')
        if e.reverses_seq in reversed_seqs:
            raise LedgerError(f'#{e.seq}: #{e.reverses_seq} sudah pernah di-reverse')
        return

    _positive(e, 'amount_usd', USD_PLACES)
    if e.type in POSITION_TYPES:
        if not e.asset:
            raise LedgerError(f'#{e.seq}: {e.type} wajib punya asset')
        _positive(e, 'quantity', QTY_PLACES)
        _positive(e, 'price_usd', USD_PLACES)
        if e.fee_usd < 0 or e.fee_usd != round(e.fee_usd, USD_PLACES):
            raise LedgerError(f'#{e.seq}: fee_usd tidak sah {e.fee_usd!r}')
        if e.amount_usd != usd(Fraction(e.quantity) * Fraction(e.price_usd)):
            raise LedgerError(f'#{e.seq}: amount_usd tidak sama dengan qty x harga')
        if e.type in ('AIRDROP', 'COIN_LOSS') and e.fee_usd != 0:
            raise LedgerError(f'#{e.seq}: {e.type} tidak boleh punya fee')
        if e.type == 'FIAT_SELL' and e.fee_usd > e.amount_usd:
            raise LedgerError(f'#{e.seq}: fee_usd melebihi amount_usd')


def _add_to_position(state, event):
    position = state.positions.setdefault(event.asset, Position())
    position.qty += event.quantity
    position.cost += event.amount_usd


def _release_from_position(state, event):
    position = state.positions.get(event.asset)
    if position is None or event.quantity > position.qty:
        raise LedgerError(f'#{event.seq}: {event.type} {event.quantity} {event.asset}, '
                          f'hanya {position.qty if position else 0} dipegang')
    released_cost = position.cost if event.quantity == position.qty else usd(
        Fraction(position.cost) * Fraction(event.quantity) / Fraction(position.qty))
    position.qty -= event.quantity
    position.cost -= released_cost
    if position.qty == 0:
        del state.positions[event.asset]
    return released_cost


def _apply(s, e):
    if e.type == 'DEPOSIT':
        s.cash += e.amount_usd
        s.capital += e.amount_usd
    elif e.type == 'WITHDRAW':
        s.cash -= e.amount_usd
        s.capital -= e.amount_usd
    elif e.type == 'LOSS':
        s.cash -= e.amount_usd
        s.realized_pnl -= e.amount_usd
    elif e.type == 'PROFIT':
        s.cash += e.amount_usd
        s.realized_pnl += e.amount_usd
    elif e.type == 'BUY':
        _add_to_position(s, e)
        s.cash -= e.amount_usd + e.fee_usd
        s.realized_pnl -= e.fee_usd
    elif e.type == 'SELL':
        released_cost = _release_from_position(s, e)
        s.cash += e.amount_usd - e.fee_usd
        s.realized_pnl += e.amount_usd - released_cost - e.fee_usd
    elif e.type == 'FIAT_BUY':
        _add_to_position(s, e)
        s.capital += e.amount_usd + e.fee_usd
        s.realized_pnl -= e.fee_usd
    elif e.type == 'FIAT_SELL':
        released_cost = _release_from_position(s, e)
        s.capital -= e.amount_usd - e.fee_usd
        s.realized_pnl += e.amount_usd - released_cost - e.fee_usd
    elif e.type == 'AIRDROP':
        _add_to_position(s, e)
        s.realized_pnl += e.amount_usd
    elif e.type == 'COIN_LOSS':
        s.realized_pnl -= _release_from_position(s, e)

    if s.cash < 0:
        raise LedgerError(f'#{e.seq}: kas jadi minus ({s.cash})')


def replay(events) -> State:
    """
    Fold seluruh event menjadi State. Gagal keras (LedgerError, dengan nomor
    seq) kalau riwayat tidak sah: seq berlubang, field salah, kas minus, jual
    melebihi yang dipegang, atau REVERSAL yang membuat riwayat mustahil.
    """
    by_seq, reversed_seqs = {}, set()
    for i, e in enumerate(events, start=1):
        if e.seq != i:
            raise LedgerError(f'seq harus berurutan dari 1 tanpa lubang: posisi {i} berisi #{e.seq}')
        _validate(e, by_seq, reversed_seqs)
        by_seq[e.seq] = e
        if e.type == 'REVERSAL':
            reversed_seqs.add(e.reverses_seq)

    state = State()
    for e in events:
        if e.type != 'REVERSAL' and e.seq not in reversed_seqs:
            _apply(state, e)
    return state
