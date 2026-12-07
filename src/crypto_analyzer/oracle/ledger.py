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
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from uuid import UUID

ZERO = Decimal(0)
USD_PLACES = 8      # NUMERIC(28,8)
QTY_PLACES = 18     # NUMERIC(28,18)
TYPES = ('BUY', 'SELL', 'DEPOSIT', 'WITHDRAW', 'LOSS', 'PROFIT', 'REVERSAL',
         'FIAT_BUY', 'FIAT_SELL', 'AIRDROP', 'COIN_LOSS', 'SWAP')
CASH_ASSET = 'USDT'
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
    to_asset: str | None = None
    to_quantity: Decimal | None = None


def trade(seq, type, asset, quantity, price_usd, fee_usd=ZERO) -> Event:
    """BUY / SELL dengan amount_usd dihitung dari qty x harga."""
    return Event(seq, type, usd(Fraction(quantity) * Fraction(price_usd)),
                 asset, quantity, price_usd, fee_usd)


def swap(seq, asset, quantity, to_asset, to_quantity, amount_usd, fee_usd=ZERO,
         note=None) -> Event:
    return Event(seq, 'SWAP', amount_usd, asset, quantity, None, fee_usd, note,
                 to_asset=to_asset, to_quantity=to_quantity)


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


def _fits_places(value, places):
    try:
        return value == round(value, places)
    except InvalidOperation:
        return False


def _positive(e, name, places):
    v = getattr(e, name)
    if not isinstance(v, Decimal) or not v.is_finite() or v <= 0:
        raise LedgerError(f'#{e.seq}: {name} harus Decimal positif, bukan {v!r}')
    if not _fits_places(v, places):
        raise LedgerError(f'#{e.seq}: {name} melebihi {places} desimal atau batas presisi')


def _validate(e, by_seq, reversed_seqs):
    if e.type not in TYPES:
        raise LedgerError(f'#{e.seq}: type tidak dikenal {e.type!r}')
    if e.type in NOTE_REQUIRED_TYPES and not (e.note and e.note.strip()):
        raise LedgerError(f'#{e.seq}: {e.type} wajib punya note')
    if (e.type == 'REVERSAL') != (e.reverses_seq is not None):
        raise LedgerError(f'#{e.seq}: reverses_seq hanya (dan wajib) untuk REVERSAL')
    if e.type != 'SWAP' and (e.to_asset is not None or e.to_quantity is not None):
        raise LedgerError(f'#{e.seq}: to_asset dan to_quantity hanya untuk SWAP')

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
    if e.type == 'SWAP':
        _validate_swap(e)
    if e.type in POSITION_TYPES:
        if not e.asset:
            raise LedgerError(f'#{e.seq}: {e.type} wajib punya asset')
        _positive(e, 'quantity', QTY_PLACES)
        _positive(e, 'price_usd', USD_PLACES)
        if e.fee_usd < 0 or not _fits_places(e.fee_usd, USD_PLACES):
            raise LedgerError(f'#{e.seq}: fee_usd tidak sah {e.fee_usd!r}')
        if e.amount_usd != usd(Fraction(e.quantity) * Fraction(e.price_usd)):
            raise LedgerError(f'#{e.seq}: amount_usd tidak sama dengan qty x harga')
        if e.type in ('AIRDROP', 'COIN_LOSS') and e.fee_usd != 0:
            raise LedgerError(f'#{e.seq}: {e.type} tidak boleh punya fee')
        if e.type == 'FIAT_SELL' and e.fee_usd > e.amount_usd:
            raise LedgerError(f'#{e.seq}: fee_usd melebihi amount_usd')


def _unsafe_symbol(symbol):
    return any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in symbol)


def _validate_swap(e):
    for name in ('asset', 'to_asset'):
        symbol = getattr(e, name)
        if not isinstance(symbol, str) or not symbol:
            raise LedgerError(f'#{e.seq}: SWAP wajib punya {name}')
        if symbol != symbol.strip() or _unsafe_symbol(symbol):
            raise LedgerError(f'#{e.seq}: {name} SWAP memuat spasi atau karakter kontrol')
        if symbol.upper() == CASH_ASSET:
            raise LedgerError(f'#{e.seq}: SWAP tidak boleh memakai {CASH_ASSET} sebagai {name}; '
                              f'pakai BUY atau SELL')
    if e.asset.upper() == e.to_asset.upper():
        raise LedgerError(f'#{e.seq}: SWAP butuh to_asset yang berbeda dari asset')
    _positive(e, 'quantity', QTY_PLACES)
    _positive(e, 'to_quantity', QTY_PLACES)
    if e.price_usd is not None:
        raise LedgerError(f'#{e.seq}: SWAP tidak boleh punya price_usd')
    fee = e.fee_usd
    if (not isinstance(fee, Decimal) or not fee.is_finite() or fee < 0 or fee.is_signed()
            or not _fits_places(fee, USD_PLACES)):
        raise LedgerError(f'#{e.seq}: fee_usd tidak sah {fee!r}')
    if fee >= e.amount_usd:
        raise LedgerError(f'#{e.seq}: fee_usd SWAP harus lebih kecil dari amount_usd')


def _add_to_position(state, event):
    _add_holding(state, event.asset, event.quantity, event.amount_usd)


def _add_holding(state, asset, quantity, cost):
    position = state.positions.setdefault(asset, Position())
    position.qty += quantity
    position.cost += cost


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
    elif e.type == 'SWAP':
        released_cost = _release_from_position(s, e)
        _add_holding(s, e.to_asset, e.to_quantity, e.amount_usd - e.fee_usd)
        s.realized_pnl += e.amount_usd - released_cost - e.fee_usd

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
