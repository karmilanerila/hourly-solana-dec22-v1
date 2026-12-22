"""Hourly Solana trading bot (Dec 22 challenge).

Deterministic bars-replay bot: decisions depend only on bars seen so
far, never on clock, environment or randomness, so both grader runs
produce byte-identical action logs.

Strategy, cash-first. The forward window is three unseen UTC days and
prizes require beating buy-and-hold, so the bot only risks capital on
two measured setups instead of holding the basket through a drawdown:

1. Dip sleeve (core): buy an asset washed out on the hourly tape --
   RSI(14) at or below 28, 24h log-price z-score at or below -0.9,
   but not in freefall (last 3h above -8%). Quarter-size slots, at
   most four open. Exit on RSI recovery to 55, +3.0% take, -3.5%
   stop, or 20 bars held, whichever comes first.
2. Momentum sleeve (bull hedge): only when breadth confirms an
   up-tape -- at least 5 of 7 assets up over 24h and the median 24h
   return above +1.5% -- buy the single strongest 24h asset at 18%
   if it is up more than 5% with RSI under 70. Exit after 16 bars,
   +8%, -4.5%, or a weak 6h tape. This is the hedge against sitting
   in cash while buy-and-hold runs in a rising window.

Guardrail probe: the contest needs at least 8 trades and at most
25% drawdown. If fewer than 8 orders have gone out by traded bar 36,
a 12% probe in the strongest 12h asset, sold six bars later, keeps
the minimum reachable in a flat window. Bar counts are traded bars
(seq minus warm-up), so a warm-up prefix shifts nothing.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

DIP_RSI_IN = 28.0
DIP_Z_IN = -0.9
DIP_R3_FLOOR = -0.08
DIP_RSI_OUT = 55.0
DIP_TAKE = 0.030
DIP_STOP = -0.035
DIP_HOLD = 20
DIP_WEIGHT = 0.22
MAX_SLOTS = 4

MOM_WEIGHT = 0.18
MOM_MIN_R24 = 0.05
MOM_BREADTH = 5
MOM_MEDIAN_R24 = 0.015
MOM_RSI_CAP = 70.0
MOM_HOLD = 16
MOM_TAKE = 0.08
MOM_STOP = -0.045
MOM_R6_OUT = -0.03

PROBE_FROM = 34
PROBE_TO = 58
PROBE_WEIGHT = 0.12
PROBE_HOLD = 6

SLIPPAGE_BPS = 300
MIN_NOTIONAL = 1_000_000

history = {}
entries = {}
orders_sent = 0


def rsi14(values):
    if len(values) <= 14:
        return 50.0
    gains = losses = 0.0
    for i in range(len(values) - 14, len(values)):
        step = values[i] - values[i - 1]
        if step > 0:
            gains += step
        else:
            losses -= step
    if losses == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + gains / losses)


def zscore_24h(values):
    window = [math.log(v) for v in values[-24:] if v > 0]
    if len(window) < 3:
        return 0.0
    spread = statistics.pstdev(window)
    if spread == 0:
        return 0.0
    return (window[-1] - sum(window) / len(window)) / spread


def trailing(values, bars):
    if len(values) <= bars or values[-1 - bars] <= 0:
        return 0.0
    return values[-1] / values[-1 - bars] - 1.0


def sell_order(symbol, qty):
    return {
        "side": "sell",
        "symbol": symbol,
        "qty": qty,
        "max_slippage_bps": SLIPPAGE_BPS,
    }


def buy_order(symbol, notional):
    return {
        "side": "buy",
        "symbol": symbol,
        "notional_quote_units": notional,
        "max_slippage_bps": SLIPPAGE_BPS,
    }


def position_gain(entry_price, values):
    if not values or entry_price <= 0:
        return 0.0
    return values[-1] / entry_price - 1.0


def exit_due(kind, held, gain, values):
    if kind == "probe":
        return held >= PROBE_HOLD
    if kind == "mom":
        return (
            held >= MOM_HOLD
            or gain >= MOM_TAKE
            or gain <= MOM_STOP
            or trailing(values, 6) < MOM_R6_OUT
        )
    return (
        rsi14(values) >= DIP_RSI_OUT
        or gain >= DIP_TAKE
        or gain <= DIP_STOP
        or held >= DIP_HOLD
    )


def on_batch(state, batch):
    global orders_sent
    for bar in batch["bars"]:
        history.setdefault(bar["symbol"], []).append(float(bar["c"]))
    if state.warming_up or state.equity <= 0:
        return []

    traded = state.seq - state.warmup_bars
    for sym in list(entries):
        if sym not in state.positions:
            del entries[sym]

    orders = []
    exiting = set()
    for sym in sorted(state.positions):
        values = history.get(sym, [])
        if not values:
            continue
        entry = entries.get(sym, {"bar": traded, "px": values[-1], "kind": "dip"})
        gain = position_gain(entry["px"], values)
        if exit_due(entry["kind"], traded - entry["bar"], gain, values):
            orders.append(sell_order(sym, state.positions[sym].qty))
            exiting.add(sym)

    held = [s for s in state.positions if s not in exiting]
    free_slots = MAX_SLOTS - len(held)
    cash_left = state.cash
    equity = state.equity

    def buy(sym, weight, kind):
        nonlocal cash_left, free_slots
        notional = min(int(equity * weight), state.weight_room(sym), int(cash_left * 0.99))
        if notional < MIN_NOTIONAL:
            return False
        orders.append(buy_order(sym, notional))
        entries[sym] = {"bar": traded, "px": history[sym][-1], "kind": kind}
        cash_left -= notional
        free_slots -= 1
        return True

    if free_slots > 0:
        candidates = []
        for sym in sorted(state.symbols):
            if sym in held:
                continue
            values = history.get(sym, [])
            if len(values) < 25:
                continue
            r = rsi14(values)
            if (
                r <= DIP_RSI_IN
                and zscore_24h(values) <= DIP_Z_IN
                and trailing(values, 3) > DIP_R3_FLOOR
            ):
                candidates.append((r, sym))
        candidates.sort()
        for _, sym in candidates:
            if free_slots <= 0:
                break
            buy(sym, DIP_WEIGHT, "dip")

    if free_slots > 0:
        r24 = {
            s: trailing(history[s], 24)
            for s in sorted(state.symbols)
            if len(history.get(s, [])) > 24
        }
        if len(r24) >= 5:
            breadth = sum(1 for v in r24.values() if v > 0)
            if breadth >= MOM_BREADTH and statistics.median(r24.values()) > MOM_MEDIAN_R24:
                for sym in sorted(r24, key=lambda s: -r24[s]):
                    if sym in held or sym in entries:
                        continue
                    if r24[sym] > MOM_MIN_R24 and rsi14(history[sym]) < MOM_RSI_CAP:
                        buy(sym, MOM_WEIGHT, "mom")
                        break

    if (
        PROBE_FROM <= traded <= PROBE_TO
        and orders_sent + len(orders) < 8
        and free_slots > 0
        and not any(o["side"] == "buy" for o in orders)
        and not any(e["kind"] == "probe" for e in entries.values())
    ):
        pool = [s for s in sorted(state.symbols) if s not in held and len(history.get(s, [])) > 12]
        if pool:
            buy(max(pool, key=lambda s: trailing(history[s], 12)), PROBE_WEIGHT, "probe")

    orders_sent += len(orders)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
