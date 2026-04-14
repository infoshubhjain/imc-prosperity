"""
IMC Prosperity - Round 1 Trading Algorithm
Products: ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT

═══ DATA ANALYSIS FINDINGS (3 days historical) ═══

  OSMIUM (ASH_COATED_OSMIUM):
    - Fair value = 10000 (constant; no drift across all days, mean=10000.2)
    - Tick-to-tick autocorrelation = -0.495 → very strong mean reversion
    - Market makers quote FV±8 on average (spread ~16); bids at 9989-9996, asks at 10005-10012
    - Trades cluster at FV±5 to FV±13 (bots crossing market makers)
    - Residual range: ±23 (99th pct ±15), so FV=10000 fixed is robust

  PEPPER (INTARIAN_PEPPER_ROOT):
    - Fair value = day_base + timestamp × 0.001  (perfect linear trend)
      day_base: 10000 (day -2), 11000 (day -1), 12000 (day 0), 13000 (day 1), ...
    - Slope = +0.001/tick = +1.0/sec = +1000/day  (regression R² ≈ 1.000)
    - Residual std ~2.2, max ~10 across all 3 days
    - Market makers quote FV±6 (65%), FV±5 (16%), FV±8 (10%)
    - Tick autocorrelation = -0.495 (same mean-reverting noise as osmium)
    - state.timestamp resets 0-999900 each day → day_base inferred from mid-price

═══ STRATEGY ═══

  1. AGGRESSIVE: take any ask < FV, hit any bid > FV (lock in immediate profit)
  2. PASSIVE:    post bid just below FV, ask just above FV
                 → tighter than all market makers, always captures bot flow
  3. INVENTORY SKEW (asymmetric):
     - When long:  lower bid (discourage more buys), keep ask at FV+1 (sell normally)
     - When short: raise ask (discourage more sells), keep bid at FV-1 (buy normally)
     - Guarantees: bid < FV always, ask > FV always — no buying above FV or selling below FV

═══ KEY FIXES vs NAIVE APPROACHES ═══

  Fix 1: state.timestamp is within-day (0-999900), NOT global.
          day_base inferred as round((mid - ts×0.001) / 1000) × 1000 — robust to ±499 noise.

  Fix 2: Passive quote suppression bug (common mistake):
          bid = min(FV-1, best_bid+1) evaluates to FV-5 typically → wrong!
          Correct: bid = FV-1 always (we are always tighter than the market).

  Fix 3: Clamp bug: bid_px = min(bid_px, best_ask-1) suppresses bid after aggressive take.
          If we took best_ask=9999, clamp sets bid to 9998 instead of 9999.
          This clamp is unnecessary (our bid < FV < remaining best_ask by construction)
          and harmful → removed.

  Fix 4: Pepper bid precision: FV = day_base + ts×0.001 has fractional part in {0.0..0.9}.
          When frac > 0, int(FV) < FV → we CAN bid at int(FV) and still be below FV.
          int(FV)-1 leaves 1 extra tick of edge uncaptured half the time.
          Correct: bid = int(FV) if FV%1 != 0 else int(FV)-1

  Fix 5: Symmetric skew crosses FV: bid -= skew & ask -= skew with large skew
          can push bid above FV (bad: we'd overpay). Use asymmetric skew instead.
"""

from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import json


class Trader:

    POSITION_LIMITS = {
        "ASH_COATED_OSMIUM": 50,
        "INTARIAN_PEPPER_ROOT": 50,
    }

    def run(self, state: TradingState) -> tuple[Dict[str, List[Order]], int, str]:
        result: Dict[str, List[Order]] = {}

        trader_data: dict = {}
        if state.traderData:
            try:
                trader_data = json.loads(state.traderData)
            except Exception:
                trader_data = {}

        for product, order_depth in state.order_depths.items():
            position = state.position.get(product, 0)
            limit = self.POSITION_LIMITS.get(product, 50)

            if product == "ASH_COATED_OSMIUM":
                result[product] = self._trade_osmium(order_depth, position, limit)
            elif product == "INTARIAN_PEPPER_ROOT":
                result[product], trader_data = self._trade_pepper(
                    order_depth, position, limit, state.timestamp, trader_data
                )

        return result, 0, json.dumps(trader_data)

    # ──────────────────────────────────────────────────────────────────
    # ASH_COATED_OSMIUM — Fair value = 10000 (constant)
    # ──────────────────────────────────────────────────────────────────
    def _trade_osmium(self, od: OrderDepth, position: int, limit: int) -> List[Order]:
        orders: List[Order] = []
        FV = 10000

        buy_cap = limit - position   # max we can still buy
        sell_cap = limit + position  # max we can still sell (short)

        # ── Step 1: Aggressive takes ──────────────────────────────────
        # Buy every ask level that is strictly below FV (guaranteed profit vs FV).
        if od.sell_orders and buy_cap > 0:
            for px in sorted(od.sell_orders.keys()):
                if px >= FV:
                    break
                qty = min(buy_cap, -od.sell_orders[px])
                if qty > 0:
                    orders.append(Order("ASH_COATED_OSMIUM", px, qty))
                    buy_cap -= qty
                if buy_cap <= 0:
                    break

        # Sell every bid level that is strictly above FV.
        if od.buy_orders and sell_cap > 0:
            for px in sorted(od.buy_orders.keys(), reverse=True):
                if px <= FV:
                    break
                qty = min(sell_cap, od.buy_orders[px])
                if qty > 0:
                    orders.append(Order("ASH_COATED_OSMIUM", px, -qty))
                    sell_cap -= qty
                if sell_cap <= 0:
                    break

        # ── Step 2: Passive quotes with asymmetric inventory skew ─────
        # skew ∈ [-7, +6] for position ∈ [-50, +50]
        # bid = FV-1 - max(0, skew): only moves DOWN when long (never above FV-1)
        # ask = FV+1 - min(0, skew): only moves UP  when short (never below FV+1)
        # → We never buy ≥ FV or sell ≤ FV, even when aggressively unwinding inventory.
        skew = position // 8
        bid_px = FV - 1 - max(0, skew)
        ask_px = FV + 1 - min(0, skew)
        # Note: no safety clamp needed. After taking all asks < FV, remaining
        # best_ask ≥ FV > FV-1 ≥ bid_px by construction.

        if buy_cap > 0:
            orders.append(Order("ASH_COATED_OSMIUM", bid_px, buy_cap))
        if sell_cap > 0:
            orders.append(Order("ASH_COATED_OSMIUM", ask_px, -sell_cap))

        return orders

    # ──────────────────────────────────────────────────────────────────
    # INTARIAN_PEPPER_ROOT — Fair value = day_base + timestamp × 0.001
    # ──────────────────────────────────────────────────────────────────
    def _trade_pepper(
        self,
        od: OrderDepth,
        position: int,
        limit: int,
        timestamp: int,
        trader_data: dict,
    ) -> tuple[List[Order], dict]:
        orders: List[Order] = []

        # ── Infer day_base from observed mid-price ─────────────────────
        # FV = day_base + ts×0.001. Rounding (mid - ts×0.001) to nearest 1000
        # correctly recovers day_base for any mid within ±499 of FV.
        # day_base ∈ {10000, 11000, 12000, 13000, ...}
        mid = self._mid(od)
        if mid is not None:
            inferred_base = round((mid - timestamp * 0.001) / 1000) * 1000
            stored_base = trader_data.get("pep_base")
            if stored_base is None or abs(inferred_base - stored_base) >= 500:
                trader_data["pep_base"] = inferred_base

        day_base = trader_data.get("pep_base")
        if day_base is None:
            return orders, trader_data

        FV = day_base + timestamp * 0.001   # e.g. 10000.0, 10000.1, ..., 10999.9

        buy_cap = limit - position
        sell_cap = limit + position

        # ── Step 1: Aggressive takes ──────────────────────────────────
        if od.sell_orders and buy_cap > 0:
            for px in sorted(od.sell_orders.keys()):
                if px >= FV:
                    break
                qty = min(buy_cap, -od.sell_orders[px])
                if qty > 0:
                    orders.append(Order("INTARIAN_PEPPER_ROOT", px, qty))
                    buy_cap -= qty
                if buy_cap <= 0:
                    break

        if od.buy_orders and sell_cap > 0:
            for px in sorted(od.buy_orders.keys(), reverse=True):
                if px <= FV:
                    break
                qty = min(sell_cap, od.buy_orders[px])
                if qty > 0:
                    orders.append(Order("INTARIAN_PEPPER_ROOT", px, -qty))
                    sell_cap -= qty
                if sell_cap <= 0:
                    break

        # ── Step 2: Passive quotes ─────────────────────────────────────
        # FV steps by 0.1 per tick (integer prices only).
        # Optimal bid: int(FV) when FV has a non-zero fractional part
        #              (int(FV) < FV, so we're still below FV),
        #              int(FV)-1 when FV is exactly integer (can't bid AT FV).
        # Optimal ask: int(FV)+1 always (int(FV)+1 > FV always, since FV < int(FV)+1).
        fv_int = int(FV)
        bid_base = fv_int if FV % 1 != 0.0 else fv_int - 1
        ask_base = fv_int + 1

        skew = position // 8
        bid_px = bid_base - max(0, skew)  # asymmetric: only lower bid when long
        ask_px = ask_base - min(0, skew)  # asymmetric: only raise ask when short

        if buy_cap > 0:
            orders.append(Order("INTARIAN_PEPPER_ROOT", bid_px, buy_cap))
        if sell_cap > 0:
            orders.append(Order("INTARIAN_PEPPER_ROOT", ask_px, -sell_cap))

        return orders, trader_data

    # ──────────────────────────────────────────────────────────────────
    def _mid(self, od: OrderDepth):
        if od.buy_orders and od.sell_orders:
            return (max(od.buy_orders.keys()) + min(od.sell_orders.keys())) / 2.0
        if od.buy_orders:
            return float(max(od.buy_orders.keys()))
        if od.sell_orders:
            return float(min(od.sell_orders.keys()))
        return None
