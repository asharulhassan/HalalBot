#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Halal Algo-Investor Core Bot (OKX Spot + Native OCO) - Robust Version (UPDATED)

Features:
 - Reads ML signals JSON (default: /home/ubuntu/halal_algo_bot/data/ml_signals.json)
 - Uses OKX via CCXT. Places MARKET BUY using 'quote allocation' converted to base amount.
 - Respects market precision/minNotional/min amount and does retries/backoff for buys and OCO.
 - When orders are placed but returned filled=None/0, we poll order status briefly before giving up.
 - Places OKX native OCO (ordType='oco' via params) with multiple param variants and detailed HTTP/CCXT logging.
 - If OCO ultimately fails, logs exact TP/SL (trigger & limit) prices and suggested base qty to sell.
 - Detailed logging to console and logs/main_bot.log
 - CLI: --once, --loop (default behavior is loop), --interval-seconds, --allocation-usdt, --debug, --dry-run
 - NOTE: existing crontab runs ml_predictor every 6 minutes and trainer every 4 hours — this file won't change those.
"""

import os
import sys
import json
import time
import argparse
import logging
import traceback
import uuid
from datetime import datetime
from decimal import Decimal, ROUND_DOWN, InvalidOperation
from typing import Dict, Any, List, Tuple, Optional

# -------------------- Logging Setup --------------------
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
LOGS_DIR = os.path.join(ROOT_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOGS_DIR, "main_bot.log")

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="a")
    ]
)
log = logging.getLogger("halal_algo_bot")

# -------------------- Imports (ccxt) --------------------
try:
    import ccxt
except Exception as e:
    log.critical("ccxt not installed. Run `pip install ccxt`. Error: %s", e)
    sys.exit(1)

# -------------------- Config --------------------
DEFAULT_ML_SIGNALS_path = os.path.join(ROOT_DIR, "data", "ml_signals.json")
DEFAULT_ML_SIGNALS_PATH = DEFAULT_ML_SIGNALS_path  # keep both names consistent for callers
QUOTE = "USDT"
DEFAULT_ALLOCATION_USDT = Decimal("10.20")

# ORACLE FREE TIER OPTIMIZATION: Smart caching to reduce API calls and CPU usage
CACHE_DURATION = 30  # seconds
_price_cache = {}
_cache_timestamps = {}

# Performance tracking and self-learning
PERFORMANCE_FILE = os.path.join(ROOT_DIR, "data", "trading_performance.json")
TRADE_HISTORY_FILE = os.path.join(ROOT_DIR, "data", "trade_history.json")
STRATEGY_OPTIMIZATION_FILE = os.path.join(ROOT_DIR, "data", "strategy_optimization.json")

# Self-learning parameters
MIN_TRADES_FOR_OPTIMIZATION = 10
PERFORMANCE_LOOKBACK_DAYS = 30
TP_SL_OPTIMIZATION_ENABLED = True
POSITION_SIZING_ENABLED = True

# safety / rounding / retries
SAFETY_QTY_FACTOR = Decimal("0.9985")  # shrink a tiny bit to avoid insufficient-balance rounding issues
MARKET_BUY_RETRIES = 5
OCO_RETRIES = 6
TP_RETRIES = 6
RETRY_DELAYS = [2, 3, 5, 6, 8, 10, 12]  # will slice to attempts
MIN_NOTIONAL_BUFFER = Decimal("1.002")  # small buffer to attempt to reach min notional

# symbol universe (can override via CLI)
DEFAULT_BUY_SYMBOLS = [
    'BTC-USDT','ETH-USDT','SOL-USDT','XRP-USDT','DOGE-USDT','BNB-USDT','ADA-USDT',
    'TRX-USDT','DOT-USDT','AVAX-USDT','LINK-USDT','LTC-USDT','XLM-USDT',
    'ETC-USDT','ALGO-USDT','ATOM-USDT','HBAR-USDT','APT-USDT','OP-USDT'
]

# Global dry-run flag (set from CLI)
DRY_RUN = False

# Duplicate order prevention
ACTIVE_ORDERS_FILE = os.path.join(ROOT_DIR, "data", "active_orders.json")
ORDER_COOLDOWN_SECONDS = 10  # 10 seconds for testing (was 300)

# -------------------- Decimal Helpers --------------------
def D(x) -> Decimal:
    """Create Decimal safely from string/float/int; returns Decimal('0') on invalid input."""
    try:
        if isinstance(x, Decimal):
            return x
        if isinstance(x, float):
            # Convert via str to avoid binary float issues
            return Decimal(str(x))
        if isinstance(x, (int, str)):
            return Decimal(str(x))
        return Decimal(str(x))
    except (InvalidOperation, ValueError, TypeError):
        return Decimal("0")

def quantize_down(value: Decimal, prec: Optional[int]) -> Decimal:
    """Round down to given number of decimal places (prec >= 0)."""
    if prec is None:
        return value
    try:
        # Convert prec to int first to avoid float->Decimal issues
        # Handle scientific notation like 1e-06 -> 6 decimal places
        if isinstance(prec, float) and prec < 1:
            # Convert scientific notation to decimal places
            prec_int = int(-Decimal(str(prec)).as_tuple().exponent)
        else:
            prec_int = int(prec) if prec is not None else None
            
        if prec_int is None or prec_int < 0:
            return value
        
        q = Decimal(1).scaleb(-prec_int)
        try:
            # floor-like operation using integer division
            return (value // q) * q
        except Exception:
            try:
                fmt = Decimal(1).scaleb(-prec_int)
                return value.quantize(fmt, rounding=ROUND_DOWN)
            except Exception:
                return value
    except Exception:
        return value

def to_ccxt_str(x: Decimal) -> str:
    """
    Convert Decimal to plain string for CCXT order args.
    Ensures we don't pass Python float to ccxt which can trigger Decimal(float) internally.
    """
    if isinstance(x, Decimal):
        # remove exponent, use plain fixed representation
        return format(x.normalize(), "f") if x == x.quantize(Decimal(1)) else format(x, "f")
    return str(x)

# -------------------- Dry-run simulation helpers --------------------
def _simulated_order_id(prefix: str = "dry") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"

def simulate_market_buy_response(ccxt_symbol: str, base_amount: Decimal, price: Decimal) -> Dict[str, Any]:
    """Return a simulated 'order' dict similar to CCXT's market buy order response"""
    filled = base_amount
    avg_price = price
    cost = (filled * avg_price)
    return {
        "id": _simulated_order_id("market"),
        "symbol": ccxt_symbol,
        "type": "market",
        "side": "buy",
        "filled": float(filled),
        "amount": float(filled),
        "average": float(avg_price),
        "price": float(avg_price),
        "cost": float(cost),
        "status": "closed",
        "info": {"simulated": True}
    }

def simulate_limit_order_response(ccxt_symbol: str, qty: Decimal, price: Decimal, side: str = "sell") -> Dict[str, Any]:
    """Return a simulated 'limit' order dict"""
    return {
        "id": _simulated_order_id("limit"),
        "symbol": ccxt_symbol,
        "type": "limit",
        "side": side,
        "filled": 0.0,
        "amount": float(qty),
        "average": 0.0,
        "price": float(price),
        "cost": 0.0,
        "status": "open",
        "info": {"simulated": True}
    }

def simulate_oco_response(ccxt_symbol: str, qty: Decimal, tp: Decimal, sl_trigger: Decimal, sl_limit: Decimal) -> Dict[str, Any]:
    """Return a simulated 'oco' response dict"""
    return {
        "id": _simulated_order_id("oco"),
        "symbol": ccxt_symbol,
        "type": "oco",
        "side": "sell",
        "amount": float(qty),
        "info": {
            "simulated": True,
            "tp": float(tp),
            "sl_trigger": float(sl_trigger),
            "sl_limit": float(sl_limit)
        },
        "status": "open"
    }

# -------------------- Market / Exchange Helpers --------------------
def get_okx_env() -> Dict[str, Any]:
    return {
        "key": os.getenv("OKX_API_KEY", ""),
        "secret": os.getenv("OKX_API_SECRET", ""),
        "password": os.getenv("OKX_API_PASSPHRASE", ""),
        "testnet": os.getenv("OKX_TESTNET", "false").lower() == "true"
    }

def build_okx_client(debug: bool = False) -> ccxt.okx:
    env = get_okx_env()
    if not env["key"] or not env["secret"] or not env["password"]:
        log.critical("Missing OKX env vars. Need OKX_API_KEY, OKX_API_SECRET, OKX_API_PASSPHRASE.")
        sys.exit(1)

    ex = ccxt.okx({
        "apiKey": env["key"],
        "secret": env["secret"],
        "password": env["password"],
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })
    if debug:
        try:
            ex.verbose = True
            log.warning("CCXT verbose logging ENABLED (debug mode).")
        except Exception:
            log.warning("Failed to enable ccxt.verbose; continuing without verbose HTTP logs.")

    if env["testnet"]:
        try:
            ex.set_sandbox_mode(True)
            log.warning("OKX sandbox mode ENABLED.")
        except Exception:
            log.warning("Failed to enable sandbox mode; continuing.")

    try:
        ex.load_markets()
    except Exception as e:
        log.warning("Failed to load markets during build: %s", e)
    return ex

def okx_symbol_from_ml(ml_sym: str) -> str:
    """Convert ML key form 'ETH-USDT' -> OKX CCXT 'ETH/USDT'."""
    s = ml_sym.strip().upper()
    if "/" in s:
        return s
    if "-" in s and s.endswith("USDT"):
        # Convert ETH-USDT to ETH/USDT
        return s.replace("-", "/")
    if s.endswith("USDT"):
        # Fallback for ETHUSDT format
        return s[:-4] + "/USDT"
    return s

def market_meta(ex: ccxt.okx, ccxt_symbol: str) -> Dict[str, Any]:
    mk = ex.markets.get(ccxt_symbol)
    if not mk:
        try:
            ex.load_markets()
            mk = ex.markets.get(ccxt_symbol)
        except Exception:
            pass
    if not mk:
        raise RuntimeError(f"Market metadata not found for {ccxt_symbol}. Did you call load_markets()? Available: {list(ex.markets.keys())[:10]}")
    return mk

def clamp_price_amount(ex: ccxt.okx, mk: Dict[str, Any], price: Decimal, amount: Decimal) -> Tuple[Decimal, Decimal]:
    pprec = mk.get("precision", {}).get("price")
    aprec = mk.get("precision", {}).get("amount")

    if pprec is not None:
        price = quantize_down(price, pprec)
    if aprec is not None:
        amount = quantize_down(amount, aprec)

    limits = mk.get("limits") or {}
    amt_min = D(limits.get("amount", {}).get("min") or 0)
    price_min = D(limits.get("price", {}).get("min") or 0)
    cost_min = D(limits.get("cost", {}).get("min") or 0)

    if amt_min > 0 and amount < amt_min:
        amount = amt_min
    if price_min > 0 and price < price_min:
        price = price_min

    # Ensure min cost / notional
    if cost_min > 0:
        notional = amount * price
        if notional < cost_min:
            desired_amount = (cost_min / max(price, Decimal("0.00000001"))) * MIN_NOTIONAL_BUFFER
            amount = desired_amount
            if aprec is not None:
                amount = quantize_down(amount, aprec)

    return price, amount

# -------------------- Performance Tracking & Self-Learning --------------------
def load_performance_data() -> Dict[str, Any]:
    """Load trading performance data for self-learning."""
    try:
        if os.path.exists(PERFORMANCE_FILE):
            with open(PERFORMANCE_FILE, "r") as f:
                return json.load(f)
    except Exception as e:
        log.warning("Failed to load performance data: %s", e)
    return {"trades": [], "performance": {}, "optimizations": {}}

def save_performance_data(data: Dict[str, Any]) -> None:
    """Save trading performance data."""
    try:
        os.makedirs(os.path.dirname(PERFORMANCE_FILE), exist_ok=True)
        with open(PERFORMANCE_FILE, "w") as f:
            json.dump(data, f, indent=2, default=str)
    except Exception as e:
        log.error("Failed to save performance data: %s", e)

def record_trade(symbol: str, entry_price: Decimal, exit_price: Decimal, 
                qty: Decimal, side: str, pnl: Decimal, strategy: str) -> None:
    """Record a completed trade for performance analysis."""
    try:
        data = load_performance_data()
        trade = {
            "timestamp": datetime.now().isoformat(),
            "symbol": symbol,
            "entry_price": float(entry_price),
            "exit_price": float(exit_price),
            "qty": float(qty),
            "side": side,
            "pnl": float(pnl),
            "strategy": strategy,
            "roi": float((exit_price - entry_price) / entry_price * 100)
        }
        data["trades"].append(trade)
        
        # Update symbol performance
        if symbol not in data["performance"]:
            data["performance"][symbol] = {"wins": 0, "losses": 0, "total_pnl": 0.0, "avg_roi": 0.0}
        
        perf = data["performance"][symbol]
        if pnl > 0:
            perf["wins"] += 1
        else:
            perf["losses"] += 1
        
        perf["total_pnl"] += float(pnl)
        perf["avg_roi"] = perf["total_pnl"] / (perf["wins"] + perf["losses"])
        
        save_performance_data(data)
        log.info("Trade recorded: %s %s qty=%s entry=%s exit=%s PnL=%s ROI=%.2f%%", 
                symbol, side, f"{qty}", f"{entry_price}", f"{exit_price}", f"{pnl}", trade["roi"])
    except Exception as e:
        log.error("Failed to record trade: %s", e)

def optimize_tp_sl(symbol: str, base_tp: float, base_sl: float) -> Tuple[float, float]:
    """Self-learning TP/SL optimization based on historical performance."""
    if not TP_SL_OPTIMIZATION_ENABLED:
        return base_tp, base_sl
    
    try:
        data = load_performance_data()
        symbol_perf = data["performance"].get(symbol, {})
        
        if symbol_perf.get("wins", 0) + symbol_perf.get("losses", 0) < MIN_TRADES_FOR_OPTIMIZATION:
            return base_tp, base_sl
        
        # Analyze recent performance and adjust
        win_rate = symbol_perf.get("wins", 0) / max(1, symbol_perf.get("wins", 0) + symbol_perf.get("losses", 0))
        avg_roi = symbol_perf.get("avg_roi", 0)
        
        # Optimize based on performance
        if win_rate > 0.6 and avg_roi > 2.0:
            # High performer - increase TP, tighten SL
            optimized_tp = min(base_tp * 1.2, 0.08)  # Max 8% TP
            optimized_sl = max(base_sl * 0.8, 0.005)  # Min 0.5% SL
        elif win_rate < 0.4 or avg_roi < -1.0:
            # Underperformer - tighten TP, widen SL
            optimized_tp = max(base_tp * 0.8, 0.015)  # Min 1.5% TP
            optimized_sl = min(base_sl * 1.2, 0.02)   # Max 2% SL
        else:
            # Neutral - keep base values
            optimized_tp, optimized_sl = base_tp, base_sl
        
        log.info("TP/SL optimized for %s: base(%.2f%%, %.2f%%) -> optimized(%.2f%%, %.2f%%)", 
                symbol, base_tp*100, base_sl*100, optimized_tp*100, optimized_sl*100)
        return optimized_tp, optimized_sl
        
    except Exception as e:
        log.error("TP/SL optimization failed for %s: %s", symbol, e)
        return base_tp, base_sl

def calculate_dynamic_allocation(symbol: str, base_allocation: Decimal) -> Decimal:
    """Dynamic position sizing based on historical performance."""
    if not POSITION_SIZING_ENABLED:
        return base_allocation
    
    try:
        data = load_performance_data()
        symbol_perf = data["performance"].get(symbol, {})
        
        if symbol_perf.get("wins", 0) + symbol_perf.get("losses", 0) < MIN_TRADES_FOR_OPTIMIZATION:
            return base_allocation
        
        win_rate = symbol_perf.get("wins", 0) / max(1, symbol_perf.get("wins", 0) + symbol_perf.get("losses", 0))
        avg_roi = symbol_perf.get("avg_roi", 0)
        
        # Scale allocation based on performance
        if win_rate > 0.7 and avg_roi > 3.0:
            # High performer - increase allocation
            multiplier = min(1.5, 1.0 + (win_rate - 0.7) * 2.0)
        elif win_rate < 0.3 or avg_roi < -2.0:
            # Underperformer - decrease allocation
            multiplier = max(0.5, 1.0 - (0.5 - win_rate) * 1.0)
        else:
            # Neutral - keep base allocation
            multiplier = 1.0
        
        optimized_allocation = base_allocation * Decimal(str(multiplier))
        log.info("Allocation optimized for %s: base=%s -> optimized=%s (multiplier=%.2f)", 
                symbol, f"{base_allocation}", f"{optimized_allocation}", multiplier)
        return optimized_allocation
        
    except Exception as e:
        log.error("Allocation optimization failed for %s: %s", symbol, e)
        return base_allocation

def load_active_orders() -> Dict[str, Any]:
    """Load active orders to prevent duplicates."""
    try:
        if os.path.exists(ACTIVE_ORDERS_FILE):
            with open(ACTIVE_ORDERS_FILE, "r") as f:
                return json.load(f)
    except Exception as e:
        log.warning("Failed to load active orders: %s", e)
    return {}

def save_active_orders(orders: Dict[str, Any]) -> None:
    """Save active orders."""
    try:
        os.makedirs(os.path.dirname(ACTIVE_ORDERS_FILE), exist_ok=True)
        with open(ACTIVE_ORDERS_FILE, "w") as f:
            json.dump(orders, f, indent=2, default=str)
    except Exception as e:
        log.error("Failed to save active orders: %s", e)

def can_place_order(symbol: str) -> bool:
    """Check if we can place an order for this symbol (duplicate prevention)."""
    try:
        orders = load_active_orders()
        symbol_key = symbol.replace("/", "")
        
        if symbol_key not in orders:
            return True
        
        last_order_time = orders[symbol_key].get("timestamp", 0)
        time_since_last = time.time() - float(last_order_time)
        
        if time_since_last < ORDER_COOLDOWN_SECONDS:
            log.info("Skipping %s: cooldown active (%.0fs remaining)", 
                    symbol, ORDER_COOLDOWN_SECONDS - time_since_last)
            return False
        
        return True
    except Exception as e:
        log.error("Error checking order cooldown for %s: %s", symbol, e)
        return True  # Allow order if check fails

def record_order_placed(symbol: str, order_id: str, order_type: str) -> None:
    """Record that an order was placed to prevent duplicates."""
    try:
        orders = load_active_orders()
        symbol_key = symbol.replace("/", "")
        
        orders[symbol_key] = {
            "timestamp": time.time(),
            "order_id": order_id,
            "order_type": order_type,
            "symbol": symbol
        }
        
        save_active_orders(orders)
        log.info("Order recorded for %s: %s (%s)", symbol, order_id, order_type)
    except Exception as e:
        log.error("Failed to record order for %s: %s", symbol, e)

# -------------------- ML Signals --------------------
def load_ml_signals(path: str) -> Dict[str, Any]:
    """Load and normalize ML JSON to keys like 'ETHUSDT'."""
    try:
        if not os.path.exists(path):
            log.warning("ML signals file not found: %s. Using empty signals.", path)
            return {}
        
        with open(path, "r") as f:
            raw = json.load(f)
        
        if not raw:
            log.warning("ML signals file is empty: %s. Using empty signals.", path)
            return {}
            
        normalized = {}
        for k, v in raw.items():
            key = k.strip().upper().replace("/", "")
            normalized[key] = v
        return normalized
    except Exception as e:
        log.error("Failed to load ML signals from %s: %s. Using empty signals.", path, e)
        return {}

# -------------------- Balance Helpers --------------------
def fetch_usdt_free(ex: ccxt.okx) -> Decimal:
    try:
        bal = ex.fetch_balance()
        free = bal.get("free", {}) or {}
        return D(free.get(QUOTE, 0))
    except Exception as e:
        log.error("Failed to fetch balance: %s. last_http_response=%s", repr(e), getattr(ex, "last_http_response", None))
        return Decimal("0")

def get_cached_price(ex: ccxt.okx, symbol: str) -> Optional[Decimal]:
    """Get cached price or fetch new one to reduce API calls for Oracle free tier"""
    import time
    current_time = time.time()
    
    # Check if we have a valid cached price
    if symbol in _price_cache and symbol in _cache_timestamps:
        if current_time - _cache_timestamps[symbol] < CACHE_DURATION:
            return _price_cache[symbol]
    
    # Fetch new price
    try:
        ticker = ex.fetch_ticker(symbol)
        price = Decimal(str(ticker.get('last', 0)))
        if price > 0:
            _price_cache[symbol] = price
            _cache_timestamps[symbol] = current_time
            return price
    except Exception as e:
        log.debug("Failed to fetch price for %s: %s", symbol, e)
    
    return None

# -------------------- Helpers: Poll order status if ID returned but filled missing --------------------
def poll_order_for_fill(ex: ccxt.okx, ccxt_symbol: str, order_id: str, max_polls: int = 4, poll_delay: float = 0.6) -> Tuple[Optional[Decimal], Optional[Decimal], Optional[Dict[str, Any]]]:
    """
    If an order is returned with an id but filled/average are None, poll fetch_order for a short time to see if it fills.
    Returns (filled, avg_price, full_order) or (None, None, last_order).
    """
    try:
        for p in range(max_polls):
            try:
                ord_det = ex.fetch_order(id=order_id, symbol=ccxt_symbol)
            except Exception as e:
                # Some CCXT implementations require different arg names; try fallback
                try:
                    ord_det = ex.fetch_order(order_id)
                except Exception:
                    ord_det = None

            if ord_det:
                filled = D(ord_det.get("filled") or ord_det.get("amount") or 0)
                avg_price = D(ord_det.get("average") or ord_det.get("price") or 0)
                if filled > 0:
                    return filled, avg_price, ord_det
            time.sleep(poll_delay)
    except Exception as e:
        log.debug("poll_order_for_fill exception: %s", e)
    return None, None, None

# -------------------- Market Buy (quote allocation -> base amount) --------------------
def place_market_buy_with_retries(
    ex: ccxt.okx,
    ccxt_symbol: str,
    allocation_usdt: Decimal,
    attempts: int = MARKET_BUY_RETRIES
) -> Tuple[Optional[Decimal], Optional[Decimal], Optional[Dict[str, Any]]]:
    """
    Attempt to buy base asset using ~allocation_usdt.
    Returns (filled_base_qty Decimal or None, avg_price Decimal or None, raw_order dict or None)
    """
    mk = market_meta(ex, ccxt_symbol)

    # Extract limits for protective checks
    limits = mk.get("limits", {}) or {}
    amt_min = D(limits.get("amount", {}).get("min") or 0)
    price_min = D(limits.get("price", {}).get("min") or 0)
    cost_min = D(limits.get("cost", {}).get("min") or 0)

    delays = RETRY_DELAYS[:attempts] if attempts <= len(RETRY_DELAYS) else RETRY_DELAYS + [12] * (attempts - len(RETRY_DELAYS))
    last_err = None

    # quick pre-check: can our allocation meet min notional? if not, skip
    if cost_min > 0 and allocation_usdt < cost_min:
        log.warning("Skipping %s: allocation_usdt=%s < exchange min notional=%s. Increase allocation or skip symbol.",
                    ccxt_symbol, f"{allocation_usdt}", f"{cost_min}")
        return None, None, None

    for i in range(attempts):
        try:
            ticker = ex.fetch_ticker(ccxt_symbol)
            # Fix the Decimal conversion issue by handling the ticker data properly
            last_price_raw = ticker.get("last") or ticker.get("close") or ticker.get("ask") or ticker.get("bid") or 0
            if not last_price_raw or last_price_raw <= 0:
                raise RuntimeError(f"Bad market price for {ccxt_symbol}: {ticker}")
            
            # Convert to string first to avoid float->Decimal issues
            last_price = D(str(last_price_raw))
            
            # compute base amount we want to buy from allocation
            raw_base = allocation_usdt / last_price
            # clamp to precision and minima
            _, base_amount = clamp_price_amount(ex, mk, price=last_price, amount=raw_base)
            base_amount = quantize_down(base_amount * SAFETY_QTY_FACTOR, mk.get("precision", {}).get("amount", None))

            # after clamp, ensure we still meet amount and cost mins
            if amt_min > 0 and base_amount < amt_min:
                log.warning("Computed base_amount (%s) < market.min amount (%s) for %s. Skipping symbol.", f"{base_amount}", f"{amt_min}", ccxt_symbol)
                return None, None, None

            notional = base_amount * last_price
            if cost_min > 0 and notional < cost_min:
                log.warning("Computed notional (%s) < market.min cost (%s) for %s. Skipping symbol or increase allocation.", f"{notional}", f"{cost_min}", ccxt_symbol)
                return None, None, None

            if base_amount <= 0:
                raise RuntimeError(f"Computed base amount <= 0 for {ccxt_symbol} (raw {raw_base})")

            log.info("Attempting MARKET BUY try %s/%s: %s quote_alloc=%s -> base_amount=%s @ price=%s",
                     i+1, attempts, ccxt_symbol, f"{allocation_usdt}", f"{base_amount}", f"{last_price}")

            if DRY_RUN:
                log.warning("[DRY RUN] Simulating MARKET BUY for %s qty=%s @ price=%s", ccxt_symbol, f"{base_amount}", f"{last_price}")
                simulated = simulate_market_buy_response(ccxt_symbol, base_amount, last_price)
                filled = D(simulated.get("filled") or simulated.get("amount") or 0)
                avg_price = D(simulated.get("average") or simulated.get("price") or 0)
                return filled, avg_price, simulated

            # IMPORTANT: pass strings (not floats) to ccxt where possible to avoid Decimal(float) issues
            amount_arg = to_ccxt_str(base_amount)
            # Many CCXT implementations accept amount as numeric or string; string avoids conversion problems.
            order = None
            try:
                order = ex.create_market_buy_order(ccxt_symbol, amount_arg, params={"tdMode": "cash"})
            except Exception as e:
                # Some CCXT variants expect float; try fallback with float but keep defensive
                try:
                    order = ex.create_market_buy_order(ccxt_symbol, float(base_amount), params={"tdMode": "cash"})
                except Exception:
                    raise

            # Parse order
            filled = D(order.get("filled") or order.get("amount") or 0)
            avg_price = D(order.get("average") or order.get("price") or 0)

            # If order returned an id but filled is None/0, poll for a short time
            if (filled == 0 or filled is None) and order and order.get("id"):
                order_id = order.get("id")
                log.info("Order placed (id=%s) but filled==0. Polling order status for %s shortly...", order_id, ccxt_symbol)
                pfilled, pavg, polled_order = poll_order_for_fill(ex, ccxt_symbol, order_id, max_polls=4, poll_delay=0.5)
                if pfilled and pfilled > 0:
                    filled, avg_price, order = pfilled, pavg, polled_order

            # If still zero fill, handle according to attempt count but do not block other symbols indefinitely
            if filled <= 0:
                # If the exchange reports an 'order placed' but no fill (often happens with market orders on OKX spot),
                # try a small number of immediate re-attempts and then skip this symbol to let other trades proceed.
                log.warning("Buy order returned filled=0 for %s on attempt %s. order=%s last_http_response=%s",
                            ccxt_symbol, i+1, order, getattr(ex, "last_http_response", None))
                last_err = RuntimeError("Buy resulted in 0 fill")
                # If we've tried multiple times, bail early for this symbol to move on
                # Use a more aggressive skip: after 2 attempts where order placed but not filled, skip symbol
                if i >= 1:
                    log.warning("Multiple buy attempts returned 0 fill for %s; skipping this symbol to preserve capital for others.", ccxt_symbol)
                    return None, None, order
                time.sleep(delays[i])
                continue

            if avg_price == 0 and filled > 0:
                # try compute avg via cost/filled if available
                cost = D(order.get("cost") or 0)
                if cost > 0:
                    try:
                        avg_price = (cost / filled)
                    except Exception:
                        avg_price = last_price
                else:
                    avg_price = last_price

            log.info("Market BUY filled: %s %s @ avg %s (raw order id=%s)", f"{filled}", mk.get("base"), f"{avg_price}", order.get("id"))
            return filled, avg_price, order

        except Exception as e:
            last_err = e
            # If the error clearly indicates min-size or notional, surface it nicely
            msg = repr(e)
            if "min" in msg.lower() or "notional" in msg.lower() or "minimum" in msg.lower():
                log.warning("Market buy attempt %s for %s failed due to min size/notional: %s. last_http_response=%s",
                            i+1, ccxt_symbol, msg, getattr(ex, "last_http_response", None))
                return None, None, None
            log.warning("Market buy attempt %s for %s failed: %s. last_http_response=%s", i+1, ccxt_symbol, msg, getattr(ex, "last_http_response", None))
            time.sleep(delays[i])

    log.error("Market BUY failed for %s after %s attempts. Last error: %s", ccxt_symbol, attempts, last_err)
    return None, None, None

# -------------------- OKX Native OCO (algo order) - ROBUST VERSION --------------------
def create_native_oco_okx(
    ex: ccxt.okx,
    ccxt_symbol: str,
    side: str,
    base_qty: Decimal,
    tp_limit: Decimal,
    sl_trigger: Decimal,
    sl_limit: Decimal,
    entry_price: Decimal,
    attempts: int = OCO_RETRIES
) -> Optional[Dict[str, Any]]:
    """
    Improved/robust attempt to create OKX native OCO (algo) using multiple param styles.
    If native OCO fails, this will attempt a fallback: TP-only limit + SL conditional.
    Returns the first successful order dict or None.
    """
    try:
        mk = market_meta(ex, ccxt_symbol)
        
        # CRITICAL FIX: Validate prices against OKX limits to prevent order failures
        current_price = Decimal(str(mk.get('info', {}).get('last', 0)))
        if current_price > 0:
            # Get price limits from market info
            price_limits = mk.get('limits', {}).get('price', {})
            min_price = Decimal(str(price_limits.get('min', current_price * 0.5)))
            max_price = Decimal(str(price_limits.get('max', current_price * 2)))
            
            # Validate and adjust prices
            if tp_limit < min_price:
                log.warning("%s: TP price %.2f below minimum %.2f, adjusting", ccxt_symbol, tp_limit, min_price)
                tp_limit = min_price
            if sl_trigger < min_price:
                log.warning("%s: SL trigger %.2f below minimum %.2f, adjusting", ccxt_symbol, sl_trigger, min_price)
                sl_trigger = min_price
            if sl_limit < min_price:
                log.warning("%s: SL limit %.2f below minimum %.2f, adjusting", ccxt_symbol, sl_limit, min_price)
                sl_limit = min_price
                
    except Exception as e:
        log.exception("market_meta missing for %s: %s", ccxt_symbol, e)
        return None

    delays = RETRY_DELAYS[:attempts] if attempts <= len(RETRY_DELAYS) else RETRY_DELAYS + [12] * (attempts - len(RETRY_DELAYS))
    last_err = None

    # Fix: Use the actual calculated prices, not clamped prices for OCO parameters
    tp_q = tp_limit  # Use the actual TP price
    sl_trigger_q = sl_trigger  # Use the actual SL trigger price  
    sl_limit_q = sl_limit  # Use the actual SL limit price
    
    # Only clamp for quantity calculation
    _, q1 = clamp_price_amount(ex, mk, price=tp_limit, amount=base_qty)
    _, q2 = clamp_price_amount(ex, mk, price=sl_trigger, amount=base_qty)
    _, q3 = clamp_price_amount(ex, mk, price=sl_limit, amount=base_qty)

    qty = min(q1, q2, q3) * SAFETY_QTY_FACTOR
    qty = clamp_price_amount(ex, mk, price=tp_q, amount=qty)[1]

    if qty <= 0:
        log.error("Computed qty<=0 for OCO on %s after clamps.", ccxt_symbol)
        return None

    # If dry-run, simulate and return immediately
    if DRY_RUN:
        log.warning("[DRY RUN] Simulating native OCO for %s qty=%s TP=%s SL(trigger/limit)=%s/%s", ccxt_symbol, f"{qty}", f"{tp_q}", f"{sl_trigger_q}", f"{sl_limit_q}")
        return simulate_oco_response(ccxt_symbol, qty, tp_q, sl_trigger_q, sl_limit_q)

    # Convert tp/sl to strings for params where needed
    tp_q_str = to_ccxt_str(tp_q)
    sl_trigger_q_str = to_ccxt_str(sl_trigger_q)
    sl_limit_q_str = to_ccxt_str(sl_limit_q)
    qty_str = to_ccxt_str(qty)

    # According to OKX docs, for spot trading we need to place separate TP and SL orders
    # No single OCO order type exists for spot
    log.info("OKX spot trading detected - placing separate TP and SL orders instead of OCO")
    
    # Place Take Profit order first
    try:
        tp_order = ex.create_order(
            symbol=ccxt_symbol, 
            type="limit", 
            side="sell", 
            amount=qty_str, 
            price=tp_q_str, 
            params={"tdMode": "cash", "timeInForce": "GTC"}
        )
        log.info("TP order placed successfully for %s: %s @ $%.6f (+%.2f%%)", ccxt_symbol, tp_order.get("id"), tp_limit, (tp_limit/entry_price - 1)*100)
    except Exception as e:
        log.error("Failed to place TP order for %s: %s", ccxt_symbol, e)
        tp_order = None
    
    # Place Stop Loss order
    try:
        sl_order = ex.create_order(
            symbol=ccxt_symbol, 
            type="stop", 
            side="sell", 
            amount=qty_str, 
            price=sl_limit_q_str, 
            params={
                "tdMode": "cash", 
                "stopPrice": sl_trigger_q_str,
                "timeInForce": "GTC"
            }
        )
        log.info("SL order placed successfully for %s: %s @ $%.6f (-%.2f%%)", ccxt_symbol, sl_order.get("id"), sl_trigger, (1 - sl_trigger/entry_price)*100)
    except Exception as e:
        log.error("Failed to place SL order for %s: %s", ccxt_symbol, e)
        sl_order = None
    
    # Return success if both orders were placed
    if tp_order and sl_order:
        log.info("Both TP and SL orders placed successfully for %s - Waiting for execution", ccxt_symbol)
        return {"tp_order": tp_order, "sl_order": sl_order, "type": "separate_orders"}
    else:
        log.error("Failed to place both TP and SL orders for %s", ccxt_symbol)
        return None

    # The function now returns early with separate TP/SL orders
    # No need for the old OCO variant loop

    # --- FALLBACK: try to place TP-only limit + SL conditional order separately ---
    try:
        log.warning("Attempting fallback: place TP limit sell first, then SL conditional order for %s", ccxt_symbol)
        tp_order = place_tp_limit_only_with_retries(ex, ccxt_symbol, qty, tp_limit, attempts=TP_RETRIES)
        if tp_order:
            log.warning("Fallback TP placed OK for %s id=%s", ccxt_symbol, tp_order.get("id"))
            # Only place SL if TP was successfully placed
            try:
                sl_params_variants = [
                    {"tdMode":"cash", "ordType":"conditional", "triggerPrice": sl_trigger_q_str, "algoType":"stop"},
                    {"tdMode":"cash", "ordType":"conditional", "triggerPrice": sl_trigger_q_str, "stopLossPrice": sl_limit_q_str},
                    {"tdMode":"cash", "triggerPrice": sl_trigger_q_str, "stopLossPrice": sl_limit_q_str},
                ]
                sl_order_result = None
                for sp in sl_params_variants:
                    try:
                        log.info("Trying SL fallback params for %s: %s", ccxt_symbol, sp)
                        sl_order_result = ex.create_order(symbol=ccxt_symbol, type="limit", side="sell", amount=qty_str, price=sl_limit_q_str, params=sp)
                        log.info("SL fallback order response for %s: id=%s info=%s", ccxt_symbol, sl_order_result.get("id"), ("present" if sl_order_result.get("info") else "none"))
                        if sl_order_result and (sl_order_result.get("id") or sl_order_result.get("info")):
                            break
                    except Exception as e:
                        log.warning("SL fallback variant failed for %s: %s last_http_response=%s", ccxt_symbol, e, getattr(ex, "last_http_response", None))
                        continue

                if sl_order_result:
                    log.warning("Placed SL fallback for %s (linked to TP): %s", ccxt_symbol, sl_order_result.get("id"))
                else:
                    log.error("All SL fallback attempts failed for %s", ccxt_symbol)

            except Exception as e:
                log.exception("Failed SL fallback for %s: %s", ccxt_symbol, e)
        else:
            log.error("Fallback TP failed for %s - NOT placing SL to avoid orphaned orders", ccxt_symbol)

    except Exception as e:
        log.exception("Fallback (TP-only/SL conditional) failed: %s", e)

    return None

# -------------------- TP LIMIT helper (unchanged with logging) --------------------
def place_tp_limit_only_with_retries(
    ex: ccxt.okx,
    ccxt_symbol: str,
    base_qty: Decimal,
    tp_limit: Decimal,
    attempts: int = TP_RETRIES
) -> Optional[Dict[str, Any]]:
    mk = market_meta(ex, ccxt_symbol)
    tp_limit_q, qty = clamp_price_amount(ex, mk, price=tp_limit, amount=base_qty)
    qty = qty * SAFETY_QTY_FACTOR
    tp_limit_q, qty = clamp_price_amount(ex, mk, price=tp_limit_q, amount=qty)

    delays = RETRY_DELAYS[:attempts] if attempts <= len(RETRY_DELAYS) else RETRY_DELAYS + [12]*(attempts - len(RETRY_DELAYS))
    last_err = None

    tp_limit_q_str = to_ccxt_str(tp_limit_q)
    qty_str = to_ccxt_str(qty)

    for i in range(attempts):
        try:
            log.info("Placing TP LIMIT (%s/%s) %s qty=%s @ %s", i+1, attempts, ccxt_symbol, f"{qty}", f"{tp_limit_q}")

            if DRY_RUN:
                log.warning("[DRY RUN] Simulating TP LIMIT for %s qty=%s @ %s", ccxt_symbol, f"{qty}", f"{tp_limit_q}")
                return simulate_limit_order_response(ccxt_symbol, qty, tp_limit_q, side="sell")

            # pass strings to CCXT (some CCXT builds accept it)
            try:
                order = ex.create_limit_sell_order(ccxt_symbol, qty_str, tp_limit_q_str, params={"tdMode":"cash", "timeInForce":"GTC"})
            except Exception:
                # fallback to numeric values if string fails
                order = ex.create_limit_sell_order(ccxt_symbol, float(qty), float(tp_limit_q), params={"tdMode":"cash", "timeInForce":"GTC"})

            log.info("TP LIMIT OK for %s id=%s status=%s", ccxt_symbol, order.get("id"), order.get("status"))
            return order
        except Exception as e:
            last_err = e
            log.warning("TP limit attempt %s for %s failed: %s. last_http_response=%s", i+1, ccxt_symbol, repr(e), getattr(ex, "last_http_response", None))
            time.sleep(delays[i])
    log.error("TP LIMIT failed for %s after %s attempts. Last error: %s", ccxt_symbol, attempts, last_err)
    return None

# -------------------- Monitoring Helpers (optional) --------------------
def fetch_open_orders(ex: ccxt.okx, ccxt_symbol: str) -> List[Dict[str, Any]]:
    try:
        return ex.fetch_open_orders(symbol=ccxt_symbol) or []
    except Exception as e:
        log.debug("Failed fetch open orders for %s: %s", ccxt_symbol, e)
        return []

def log_completed_trades(ex: ccxt.okx):
    """Check for recently completed TP/SL orders and log trade exits"""
    try:
        # Get all open orders to see what's still pending
        all_open_orders = ex.fetch_open_orders()
        open_symbols = set(order['symbol'] for order in all_open_orders)
        
        # Check recent trades for any completed orders
        for symbol in open_symbols:
            try:
                recent_trades = ex.fetch_my_trades(symbol=symbol, limit=5)
                for trade in recent_trades:
                    # Check if this is a sell order (TP/SL execution)
                    if trade['side'] == 'sell' and trade['timestamp'] > (time.time() - 3600) * 1000:  # Last hour
                        log.info("=== TRADE EXIT === Symbol: %s | Side: %s | Qty: %.8f | Price: $%.6f | P&L: $%.2f | Time: %s", 
                                symbol, trade['side'], trade['amount'], trade['price'], 
                                trade['cost'], trade['datetime'])
            except Exception as e:
                log.debug("Failed to check trades for %s: %s", symbol, e)
    except Exception as e:
        log.debug("Failed to check completed trades: %s", e)

# -------------------- Main Run Once --------------------
def run_once(
    ex: ccxt.okx,
    ml_signals_path: str,
    symbols_ml_keys: List[str],
    allocation_usdt: Decimal
) -> None:
    log.info("--- Halal Algo-Investor (OKX) cycle started ---")

    try:
        ml = load_ml_signals(ml_signals_path)
        log.info("ML signals loaded from %s", ml_signals_path)
    except Exception as e:
        log.error("Failed to load ml_signals.json: %s", e)
        return

    buy_list = []
    for s in symbols_ml_keys:
        k = s.strip().upper().replace("/", "")
        ent = ml.get(k, {})
        if str(ent.get("signal", "")).upper() == "BUY":
            try:
                tp = float(ent.get("target_profit_percentage", 0.02))
            except Exception:
                tp = 0.02
            try:
                sl = float(ent.get("stop_loss_percentage", 0.007))
            except Exception:
                sl = 0.007
            buy_list.append((k, tp, sl))

    log.info("ML buy signals found: %s", [s for s,_,_ in buy_list])

    usdt_free = fetch_usdt_free(ex)
    log.info("USDT Balance: %s", f"{usdt_free:.8f}")

    if usdt_free < allocation_usdt:
        log.info("Insufficient USDT to start new trades (need >= %s).", f"{allocation_usdt}")

    for ml_sym, tp_pct, sl_pct in buy_list:
        # re-check balance each symbol to avoid overspending
        cur_free = fetch_usdt_free(ex)
        if cur_free < allocation_usdt:
            log.info("USDT left less than allocation; stopping buys. balance=%s alloc=%s", f"{cur_free}", f"{allocation_usdt}")
            break

        ccxt_symbol = okx_symbol_from_ml(ml_sym)
        
        # Check duplicate order prevention
        if not can_place_order(ccxt_symbol):
            continue
            
        # Apply self-learning optimizations
        optimized_tp, optimized_sl = optimize_tp_sl(ml_sym, tp_pct, sl_pct)
        dynamic_allocation = calculate_dynamic_allocation(ml_sym, allocation_usdt)
        
        log.info("Self-learning applied for %s: TP %.2f%%->%.2f%%, SL %.2f%%->%.2f%%, Allocation %s->%s", 
                ml_sym, tp_pct*100, optimized_tp*100, sl_pct*100, optimized_sl*100, 
                f"{allocation_usdt}", f"{dynamic_allocation}")
        
        try:
            filled_base, avg_price, raw_buy_order = place_market_buy_with_retries(ex, ccxt_symbol, dynamic_allocation, attempts=MARKET_BUY_RETRIES)
            if not filled_base or filled_base <= 0:
                log.error("Buy filled 0 for %s; skipping OCO and moving on.", ccxt_symbol)
                continue

            # Record the order to prevent duplicates
            if raw_buy_order and raw_buy_order.get("id"):
                record_order_placed(ccxt_symbol, raw_buy_order.get("id"), "market_buy")

            # Ensure avg_price computed
            entry_price = avg_price if avg_price > 0 else D(raw_buy_order.get("price") or 0)
            if entry_price == 0:
                # fallback to ticker last if order didn't provide avg price
                try:
                    ticker = ex.fetch_ticker(ccxt_symbol)
                    entry_price = D(ticker.get("last") or ticker.get("close") or 0)
                except Exception:
                    entry_price = D("0")
            
            # CRITICAL FIX: If entry_price is still 0, get current price from market
            if entry_price <= 0:
                try:
                    current_price = get_cached_price(ex, ccxt_symbol)
                    if current_price and current_price > 0:
                        entry_price = current_price
                        log.warning("Using cached current price %.8f for %s TP/SL calculation", entry_price, ccxt_symbol)
                    else:
                        log.error("Cannot calculate TP/SL for %s: no valid price available", ccxt_symbol)
                        continue
                except Exception as e:
                    log.error("Failed to get current price for %s: %s", ccxt_symbol, e)
                    continue

            tp_price = entry_price * D(1 + optimized_tp)
            sl_trigger = entry_price * D(1 - optimized_sl)
            sl_limit = sl_trigger * D("0.9990")

            log.info("Bought %s qty=%s @ %s. TP=%s (+%.2f%%) SL(trigger/limit)=%s/%s (-%.2f%%)",
                     ccxt_symbol, f"{filled_base:.8f}", f"{entry_price:.8f}",
                     f"{tp_price:.8f}", tp_pct*100.0,
                     f"{sl_trigger:.8f}", f"{sl_limit:.8f}", sl_pct*100.0)
            
            # ENHANCED LOGGING: Log trade entry for performance tracking
            log.info("=== TRADE ENTRY === Symbol: %s | Entry: $%.6f | Qty: %.8f | TP: $%.6f | SL: $%.6f | Allocation: $%.2f", 
                     ccxt_symbol, entry_price, filled_base, tp_price, sl_trigger, allocation_usdt)

            try:
                open_before = fetch_open_orders(ex, ccxt_symbol)
                if open_before:
                    log.info("Found %s open orders for %s; cancelling to avoid conflicts.", len(open_before), ccxt_symbol)
                    for o in open_before:
                        try:
                            if DRY_RUN:
                                log.warning("[DRY RUN] Would cancel open order id=%s for %s", o.get("id"), ccxt_symbol)
                            else:
                                ex.cancel_order(id=o.get("id"), symbol=ccxt_symbol)
                                log.info("Canceled open order id=%s for %s", o.get("id"), ccxt_symbol)
                        except Exception as ce:
                            log.warning("Failed to cancel open order id=%s: %s", o.get("id"), ce)
            except Exception:
                log.debug("Skipping cancel open orders due to error.")

            oco = create_native_oco_okx(
                ex=ex,
                ccxt_symbol=ccxt_symbol,
                side="sell",
                base_qty=filled_base,
                tp_limit=tp_price,
                sl_trigger=sl_trigger,
                sl_limit=sl_limit,
                entry_price=entry_price,
                attempts=OCO_RETRIES
            )

            if oco is None:
                suggested_tp = tp_price
                suggested_sl_trigger = sl_trigger
                suggested_sl_limit = sl_limit
                suggested_qty = (filled_base * SAFETY_QTY_FACTOR).quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)

                log.critical(
                    "OCO FAILED for %s. MANUAL ACTION SUGGESTION:\n"
                    "  - TAKE-PROFIT LIMIT: price=%s\n"
                    "  - STOP LOSS TRIGGER / LIMIT: %s / %s\n"
                    "  - Suggested sell qty (base): ~%s\n"
                    "  - last_http_response (if any): %s",
                    ccxt_symbol,
                    f"{suggested_tp:.8f}",
                    f"{suggested_sl_trigger:.8f}",
                    f"{suggested_sl_limit:.8f}",
                    f"{suggested_qty}",
                    getattr(ex, "last_http_response", None)
                )

                tp_only = place_tp_limit_only_with_retries(ex, ccxt_symbol, filled_base, suggested_tp, attempts=TP_RETRIES)
                if tp_only:
                    log.warning("Placed TP-only fallback for %s id=%s", ccxt_symbol, tp_only.get("id"))
                else:
                    log.error("TP-only fallback also failed for %s", ccxt_symbol)

            else:
                log.info("OCO successfully placed for %s. ccxt response id=%s", ccxt_symbol, oco.get("id"))

            time.sleep(0.5)

        except Exception as e:
            log.exception("Trade flow failed for %s: %s\nTraceback:%s", ccxt_symbol, e, traceback.format_exc())
            continue

    # Performance summary and self-learning insights
    try:
        data = load_performance_data()
        total_trades = len(data.get("trades", []))
        if total_trades > 0:
            recent_trades = [t for t in data["trades"] if 
                           (datetime.now() - datetime.fromisoformat(t["timestamp"])).days <= 7]
            
            if recent_trades:
                recent_wins = sum(1 for t in recent_trades if t["pnl"] > 0)
                recent_total_pnl = sum(t["pnl"] for t in recent_trades)
                recent_win_rate = recent_wins / len(recent_trades) * 100
                
                log.info("=== PERFORMANCE SUMMARY (Last 7 days) ===")
                log.info("Total trades: %d | Wins: %d | Win rate: %.1f%% | Total PnL: %.2f USDT", 
                        len(recent_trades), recent_wins, recent_win_rate, recent_total_pnl)
                
                # Top performers
                symbol_perf = data.get("performance", {})
                if symbol_perf:
                    top_performers = sorted(symbol_perf.items(), 
                                          key=lambda x: x[1].get("avg_roi", 0), reverse=True)[:3]
                    log.info("Top performers: %s", 
                            [(s, f"{p.get('avg_roi', 0):.2f}%") for s, p in top_performers])
                    
                    # Self-learning insights
                    for symbol, perf in top_performers:
                        if perf.get("wins", 0) + perf.get("losses", 0) >= MIN_TRADES_FOR_OPTIMIZATION:
                            log.info("Self-learning insight for %s: Win rate %.1f%%, Avg ROI %.2f%%", 
                                    symbol, 
                                    perf.get("wins", 0) / (perf.get("wins", 0) + perf.get("losses", 0)) * 100,
                                    perf.get("avg_roi", 0))
    except Exception as e:
        log.error("Failed to generate performance summary: %s", e)

    # ENHANCED LOGGING: Check for completed trades
    log_completed_trades(ex)
    
    log.info("--- Cycle finished ---")

# -------------------- Loop Wrapper --------------------
def run_loop(ex, ml_signals_path: str, symbols_ml_keys: List[str], allocation_usdt: Decimal, interval_seconds: int):
    log.info("Entering continuous loop: interval=%ss", interval_seconds)
    try:
        while True:
            try:
                run_once(ex, ml_signals_path, symbols_ml_keys, allocation_usdt)
            except Exception as e:
                log.exception("Top-level loop error: %s", e)
            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        log.warning("Interrupted by user; exiting loop.")
    except Exception as e:
        log.exception("Unexpected loop termination: %s", e)

# -------------------- CLI --------------------
def parse_args():
    p = argparse.ArgumentParser(description="Halal Algo-Investor Core (OKX Spot + Native OCO) - Robust")
    p.add_argument("--ml-signals", default=DEFAULT_ML_SIGNALS_PATH, type=str, help="Path to ml_signals.json")
    p.add_argument("--symbols", default=",".join(DEFAULT_BUY_SYMBOLS), type=str,
                   help="Comma-separated symbol universe in ML style (ETHUSDT,BTCUSDT).")
    p.add_argument("--allocation-usdt", default=str(DEFAULT_ALLOCATION_USDT), type=str, help="USDT to spend per BUY")
    p.add_argument("--once", action="store_true", help="Run single cycle and exit")
    p.add_argument("--loop", action="store_true", help="Run continuously")
    p.add_argument("--interval-seconds", default=20, type=int, help="Loop sleep seconds (default 20)")
    p.add_argument("--debug", action="store_true", help="Enable debug mode (ccxt verbose HTTP logging)")
    p.add_argument("--dry-run", action="store_true", help="Simulate orders without placing real trades")
    return p.parse_args()

def main():
    global DRY_RUN
    args = parse_args()
    allocation = D(args.allocation_usdt)
    if allocation <= 0:
        log.critical("Invalid allocation-usdt: %s", args.allocation_usdt)
        sys.exit(2)

    DRY_RUN = bool(args.dry_run)
    if DRY_RUN:
        log.warning("DRY-RUN mode ENABLED. No real orders will be placed.")

    ex = build_okx_client(debug=args.debug)

    symbols_ml_keys = [s.strip().upper().replace("/", "") for s in args.symbols.split(",") if s.strip()]

    # Default behavior: if --once set -> run single cycle; if --loop set -> run loop.
    # If neither provided, default to continuous loop (user can ctrl-c to stop).
    if args.once:
        run_once(ex, args.ml_signals, symbols_ml_keys, allocation)
    else:
        # loop by default or when --loop provided
        run_loop(ex, args.ml_signals, symbols_ml_keys, allocation, interval_seconds=int(args.interval_seconds))

if __name__ == "__main__":
    main()
