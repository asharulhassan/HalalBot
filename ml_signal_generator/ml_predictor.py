#!/usr/bin/env python3
"""
ml_predictor.py - Loads latest trained models per-symbol and generates ML signals.

Features:
- Loads latest versioned model folder per symbol (TRAINED_MODELS_DIR/<SYMBOL>/<timestamp>/)
- Recomputes features using the same function as trainer
- Uses per-symbol scaler + models to predict: signal (BUY/HOLD), TP, SL
- Writes primary ml_signals.json; updates Firestore optionally
- Supports live Binance WebSocket 4H klines to trigger predictions on closed candles
- CLI: --symbols, --primary-output, --dry-run
"""

import os
import sys
import json
import time
import argparse
import logging
import joblib
import gc
import threading
import queue
from datetime import datetime
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import ccxt

# Optional Firebase admin
try:
    import firebase_admin
    from firebase_admin import credentials, firestore, initialize_app
    FIREBASE_AVAILABLE = True
except Exception:
    FIREBASE_AVAILABLE = False

# ------------------- CONFIG (match trainer) -------------------
# FIXED: Handle both cases - running from ml_signal_generator/ or from project root
if os.path.basename(os.path.dirname(os.path.abspath(__file__))) == 'ml_signal_generator':
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))                      # .../ml_signal_generator
    PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))               # .../halal_algo_bot
else:
    PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))                  # .../halal_algo_bot
    BASE_DIR = PROJECT_ROOT

CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
TRAINED_MODELS_DIR = os.path.join(PROJECT_ROOT, "trained_models")

os.makedirs(LOGS_DIR, exist_ok=True)

# Default outputs (primary expected by trading bot)
DEFAULT_PRIMARY_OUTPUT = os.path.join(PROJECT_ROOT, "data", "ml_signals.json")

# Candidate symbols (OKX format - must match trainer)
DEFAULT_CANDIDATES = [
    'BTC-USDT','ETH-USDT','SOL-USDT','XRP-USDT','DOGE-USDT','BNB-USDT','ADA-USDT',
    'TRX-USDT','DOT-USDT','AVAX-USDT','LINK-USDT','LTC-USDT','XLM-USDT',
    'ETC-USDT','ALGO-USDT','ATOM-USDT','HBAR-USDT','APT-USDT','OP-USDT'
]

KLINES_FETCH_LIMIT_PREDICTION = 200

# Indicator params (must match trainer)
RSI_PERIOD = 14
MACD_FAST_PERIOD = 12
MACD_SLOW_PERIOD = 26
MACD_SIGNAL_PERIOD = 9
BOLLINGER_PERIOD = 20
BOLLINGER_STD_DEV = 2
ATR_PERIOD = 14
STOCH_K_PERIOD = 14
STOCH_D_PERIOD = 3
ADX_PERIOD = 14

# TP/SL clipping bounds - REVERTED TO ORIGINAL (let ML predict naturally)
MIN_TP = 0.01   # 1% minimum TP
MAX_TP = 0.05   # 5% maximum TP (original range)
MIN_SL = 0.003  # 0.3% minimum SL (original range)
MAX_SL = 0.015  # 1.5% maximum SL (original range)

# Firebase service account path (same place trainer expects)
FIREBASE_SERVICE_ACCOUNT_PATH = os.path.join(CONFIG_DIR, "firebase_service_account.json")
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "cryptobotcontrol")

# Logging
LOG_FILE = os.path.join(LOGS_DIR, "ml_predictor.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_FILE)]
)
logger = logging.getLogger("ml_predictor")

# OKX API keys from environment
OKX_API_KEY = os.getenv("OKX_API_KEY")
OKX_API_SECRET = os.getenv("OKX_API_SECRET")
OKX_PASSPHRASE = os.getenv("OKX_PASSPHRASE")

def init_okx_client():
    """Initialize OKX client for data fetching"""
    try:
        exchange = ccxt.okx({
            'apiKey': OKX_API_KEY,
            'secret': OKX_API_SECRET,
            'password': OKX_PASSPHRASE,
            'sandbox': False,
            'enableRateLimit': True
        })
        
        # Test connection
        try:
            exchange.load_markets()
            logger.info("OKX client initialized successfully")
            return exchange
        except Exception:
            logger.debug("OKX markets load failed (non-fatal)")
            return exchange
            
    except Exception as e:
        logger.exception("Failed to initialize OKX client: %s", e)
        raise

okx_client = None
try:
    okx_client = init_okx_client()
except Exception:
    logger.warning("Continuing - OKX client not available. Predictions requiring live klines will fail.")

# ------------------- FIRESTORE -------------------
db = None
BOT_STATUS_DOC_REF = None
BOT_LOGS_COLLECTION_REF = None
FIREBASE_ENABLED = False

def init_firestore_if_available():
    global db, BOT_STATUS_DOC_REF, BOT_LOGS_COLLECTION_REF, FIREBASE_ENABLED
    if not FIREBASE_AVAILABLE:
        logger.info("Firebase admin SDK not installed; Firestore disabled.")
        return False
    if not os.path.exists(FIREBASE_SERVICE_ACCOUNT_PATH):
        logger.info(f"Firebase service account not found at {FIREBASE_SERVICE_ACCOUNT_PATH}; Firestore disabled.")
        return False
    try:
        cred = credentials.Certificate(FIREBASE_SERVICE_ACCOUNT_PATH)
        initialize_app(cred, {"projectId": FIREBASE_PROJECT_ID})
        db = firestore.client()
        BOT_STATUS_DOC_REF = db.collection('artifacts').document('default-app-id') \
            .collection('public').document('data').collection('bot_status').document('main_status')
        BOT_LOGS_COLLECTION_REF = db.collection('artifacts').document('default-app-id') \
            .collection('public').document('data').collection('bot_logs')
        FIREBASE_ENABLED = True
        logger.info("Firestore initialized successfully.")
        return True
    except Exception as e:
        logger.exception("Failed to initialize Firestore: %s", e)
        return False

if FIREBASE_AVAILABLE:
    init_firestore_if_available()

def log_to_firestore(message: str, level: str = "INFO"):
    if not FIREBASE_ENABLED or BOT_LOGS_COLLECTION_REF is None:
        return
    try:
        BOT_LOGS_COLLECTION_REF.add({
            "timestamp": firestore.SERVER_TIMESTAMP,
            "message": message,
            "level": level,
            "source": "ml_predictor.py"
        })
    except Exception:
        logger.exception("Failed to write log to Firestore.")

# ------------------- HELPERS -------------------
def now_str():
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

def find_latest_model_dir(symbol: str) -> str:
    symbol_dir = os.path.join(TRAINED_MODELS_DIR, symbol)
    if not os.path.exists(symbol_dir):
        return ""
    versions = [d for d in os.listdir(symbol_dir) if os.path.isdir(os.path.join(symbol_dir, d))]
    if not versions:
        return ""
    versions_sorted = sorted(versions)
    latest = versions_sorted[-1]
    return os.path.join(symbol_dir, latest)

def safe_load_joblib(path: str):
    try:
        return joblib.load(path)
    except Exception as e:
        logger.exception("Failed to load joblib at %s: %s", path, e)
        return None

# ------------------- INDICATORS (match trainer) -------------------
def calculate_advanced_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['close','high','low'])
    if df.empty:
        return df

    # RSI
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(window=RSI_PERIOD).mean()
    loss = -delta.clip(upper=0).rolling(window=RSI_PERIOD).mean()
    rs = gain / (loss.replace(0, np.nan))
    df['rsi'] = 100 - (100 / (1 + rs))
    df['rsi'] = df['rsi'].fillna(50)

    # MACD
    exp1 = df['close'].ewm(span=MACD_FAST_PERIOD, adjust=False).mean()
    exp2 = df['close'].ewm(span=MACD_SLOW_PERIOD, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=MACD_SIGNAL_PERIOD, adjust=False).mean()
    df['macd'] = macd
    df['macd_signal'] = signal
    df['macd_hist'] = (macd - signal).fillna(0)

    # Bollinger Bands
    df['sma_bb'] = df['close'].rolling(window=BOLLINGER_PERIOD).mean()
    std_bb = df['close'].rolling(window=BOLLINGER_PERIOD).std().fillna(0)
    df['upper_band'] = df['sma_bb'] + std_bb * BOLLINGER_STD_DEV
    df['lower_band'] = df['sma_bb'] - std_bb * BOLLINGER_STD_DEV
    df['bb_width'] = (df['upper_band'] - df['lower_band']) / df['sma_bb']
    df['bb_position'] = (df['close'] - df['lower_band']) / (df['upper_band'] - df['lower_band'])

    # ATR
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.ewm(span=ATR_PERIOD, adjust=False).mean().bfill()

    # Stochastic
    low_min = df['low'].rolling(window=STOCH_K_PERIOD).min()
    high_max = df['high'].rolling(window=STOCH_K_PERIOD).max()
    denom = (high_max - low_min).replace(0, np.nan)
    df['stoch_k'] = (100 * ((df['close'] - low_min) / denom)).fillna(50)
    df['stoch_d'] = df['stoch_k'].rolling(window=STOCH_D_PERIOD).mean().fillna(50)

    # ADX simplified
    df['tr1'] = (df['high'] - df['low']).abs()
    df['tr2'] = (df['high'] - df['close'].shift()).abs()
    df['tr3'] = (df['low'] - df['close'].shift()).abs()
    df['tr'] = df[['tr1','tr2','tr3']].max(axis=1)
    df['atr_adx'] = df['tr'].ewm(span=ADX_PERIOD, adjust=False).mean().replace(0, np.nan)
    plus_dm = df['high'].diff().where(lambda x: x>0, 0)
    minus_dm = -df['low'].diff().where(lambda x: x<0, 0)
    plus_di = 100 * plus_dm.ewm(span=ADX_PERIOD, adjust=False).mean() / df['atr_adx']
    minus_di = 100 * minus_dm.ewm(span=ADX_PERIOD, adjust=False).mean() / df['atr_adx']
    sum_di = plus_di.abs() + minus_di.abs()
    df['dx'] = (100 * (plus_di - minus_di).abs() / sum_di).fillna(0)
    df['adx'] = df['dx'].ewm(span=ADX_PERIOD, adjust=False).mean().fillna(0)

    # Williams %R
    highest_high = df['high'].rolling(window=14).max()
    lowest_low = df['low'].rolling(window=14).min()
    df['williams_r'] = -100 * (highest_high - df['close']) / (highest_high - lowest_low)
    df['williams_r'] = df['williams_r'].fillna(-50)

    # CCI (Commodity Channel Index)
    typical_price = (df['high'] + df['low'] + df['close']) / 3
    sma_tp = typical_price.rolling(window=20).mean()
    mad = typical_price.rolling(window=20).apply(lambda x: np.mean(np.abs(x - x.mean())))
    df['cci'] = (typical_price - sma_tp) / (0.015 * mad)
    df['cci'] = df['cci'].fillna(0)

    # OBV (On-Balance Volume)
    df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
    df['obv_sma'] = df['obv'].rolling(window=20).mean()

    # VWAP (Volume Weighted Average Price)
    df['vwap'] = (df['close'] * df['volume']).rolling(window=20).sum() / df['volume'].rolling(window=20).sum()
    df['vwap_ratio'] = df['close'] / df['vwap']

    # Returns and volatility
    df['ret_1'] = df['close'].pct_change(1).fillna(0)
    df['ret_4'] = df['close'].pct_change(4).fillna(0)
    df['volatility_12'] = df['ret_1'].rolling(window=12).std().fillna(0)

    # Market regime features
    df['trend_strength'] = df['adx'].fillna(0)
    df['volatility_regime'] = df['volatility_12'].rolling(window=20).mean().fillna(0)
    df['momentum'] = df['close'].pct_change(5).fillna(0)

    # Lag features for better prediction
    for indicator in ['rsi', 'macd', 'macd_hist', 'stoch_k', 'adx', 'atr', 'williams_r', 'cci']:
        for lag in [1, 2, 3]:
            df[f'{indicator}_lag{lag}'] = df[indicator].shift(lag).fillna(0)

    df = df.drop(columns=['tr1','tr2','tr3','tr','atr_adx'], errors='ignore')
    return df.dropna()

# ------------------- PREDICTION LOGIC -------------------
def predict_for_symbol(symbol: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Generate ML prediction for a symbol using WORLD-CLASS models"""
    fallback = {"signal": "HOLD", "target_profit_percentage": 0.015, "stop_loss_percentage": 0.007}  # 1.5% TP, 0.7% SL (original)
    
    try:
        # Find latest model
        model_dir = find_latest_model_dir(symbol)
        if not model_dir:
            logger.warning("%s: No trained models found. Using fallback.", symbol)
            return fallback

        # Load models and scaler
        signal_model_path = os.path.join(model_dir, "signal_model.joblib")
        tp_model_path = os.path.join(model_dir, "tp_model.joblib")
        sl_model_path = os.path.join(model_dir, "sl_model.joblib")
        scaler_path = os.path.join(model_dir, "scaler.joblib")

        if not all(os.path.exists(p) for p in [signal_model_path, tp_model_path, sl_model_path, scaler_path]):
            logger.warning("%s: Missing model files. Using fallback.", symbol)
            return fallback

        signal_model = safe_load_joblib(signal_model_path)
        tp_model = safe_load_joblib(tp_model_path)
        sl_model = safe_load_joblib(sl_model_path)
        scaler = safe_load_joblib(scaler_path)

        if any(m is None for m in [signal_model, tp_model, sl_model, scaler]):
            logger.warning("%s: Failed to load models. Using fallback.", symbol)
            return fallback

        # Calculate advanced indicators
        df_features = calculate_advanced_indicators(df.copy())
        if df_features.empty:
            logger.warning("%s: Indicators calculation yielded empty dataframe. Fallback.", symbol)
            return fallback

        # CRITICAL FIX: Get feature list from model metadata to ensure consistency
        metadata_path = os.path.join(model_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            logger.error("%s: No metadata.json found. Cannot determine features. Using fallback.", symbol)
            return fallback
        
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                # Check both 'features' and 'feature_cols' for compatibility
                required_features = metadata.get('features', metadata.get('feature_cols', []))
                if not required_features:
                    logger.error("%s: No features in metadata. Using fallback.", symbol)
                    return fallback
                logger.info("%s: Using %d features from metadata", symbol, len(required_features))
        except Exception as e:
            logger.error("%s: Failed to read metadata: %s. Using fallback.", symbol, e)
            return fallback

        # Ensure all required features exist in our dataframe
        missing_features = [f for f in required_features if f not in df_features.columns]
        if missing_features:
            logger.warning("%s: Missing features: %s. Using fallback.", symbol, missing_features[:5])
            return fallback

        # Get the exact features in the exact order from training
        latest = df_features.loc[:, required_features].iloc[[-1]].fillna(0)

        try:
            latest_scaled = scaler.transform(latest)
        except Exception as e:
            logger.exception("%s: scaler.transform failed: %s", symbol, e)
            return fallback

        try:
            sig_raw = signal_model.predict(latest_scaled)[0]
            tp_pred = float(tp_model.predict(latest_scaled)[0])
            sl_pred = float(sl_model.predict(latest_scaled)[0])
        except Exception as e:
            logger.exception("%s: model prediction failed: %s", symbol, e)
            return fallback

        sig_label = "BUY" if int(sig_raw) == 1 else "HOLD"
        tp_pred = float(np.clip(tp_pred, MIN_TP, MAX_TP))
        sl_pred = float(np.clip(sl_pred, MIN_SL, MAX_SL))

        logger.info("ML Prediction for %s: Signal=%s, TP=%.2f%%, SL=%.2f%%", symbol, sig_label, tp_pred*100, sl_pred*100)
        log_to_firestore(f"ML Predictor: Prediction for {symbol}: Signal={sig_label}, TP={tp_pred:.4f}, SL={sl_pred:.4f}") if FIREBASE_ENABLED else None

        return {"signal": sig_label, "target_profit_percentage": tp_pred, "stop_loss_percentage": sl_pred}

    except Exception as e:
        logger.exception("Unexpected error in prediction for %s: %s", symbol, e)
        return fallback

def generate_ml_signals(symbols: List[str], primary_output: str, dry_run: bool=False) -> Dict[str, Any]:
    """
    Bulk prediction flow (legacy batch mode using REST API to fetch klines)
    """
    logger.info("=== Starting ML Signal Prediction Cycle (Batch Mode) ===")
    log_to_firestore("ML Predictor: Starting ML Signal Prediction Cycle.") if FIREBASE_ENABLED else None

    signals: Dict[str, Dict[str, Any]] = {}

    for symbol in symbols:
        try:
            if okx_client is None:
                logger.error("OKX client not initialized; cannot fetch klines for %s", symbol)
                signals[symbol] = {"signal":"HOLD","target_profit_percentage":0.015,"stop_loss_percentage":0.007}
                continue

            # Fetch 4H klines from OKX
            try:
                ohlcv = okx_client.fetch_ohlcv(symbol, '4h', limit=KLINES_FETCH_LIMIT_PREDICTION)
                if not ohlcv:
                    logger.warning("%s: No klines returned by OKX. Fallback.", symbol)
                    signals[symbol] = {"signal":"HOLD","target_profit_percentage":0.015,"stop_loss_percentage":0.007}
                    continue

                # Convert to DataFrame
                df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df['open_time'] = pd.to_datetime(df['timestamp'], unit='ms')
                df['close_time'] = df['open_time'] + pd.Timedelta(hours=4)
                df = df.sort_values('open_time').reset_index(drop=True)

                signals[symbol] = predict_for_symbol(symbol, df)

            except Exception as e:
                logger.warning("%s: Failed to fetch OKX klines: %s. Using fallback.", symbol, e)
                signals[symbol] = {"signal":"HOLD","target_profit_percentage":0.015,"stop_loss_percentage":0.007}

        except Exception as e:
            logger.exception("Unexpected error while processing %s: %s", symbol, e)
            signals[symbol] = {"signal":"HOLD","target_profit_percentage":0.015,"stop_loss_percentage":0.007}
            continue
        finally:
            gc.collect()

    # Write outputs (primary)
    try:
        if not dry_run:
            primary_dir = os.path.dirname(primary_output) or "/home/ubuntu/halal_algo_bot/data"
            os.makedirs(primary_dir, exist_ok=True)
            with open(primary_output, "w") as pf:
                json.dump(signals, pf, indent=4)
            logger.info("Saved primary ML signals to %s", primary_output)
            log_to_firestore("ML Predictor: Saved primary ML signals.") if FIREBASE_ENABLED else None
    except Exception as e:
        logger.exception("Failed to write primary ML signals file: %s", e)

    # Firestore update: lastPredictionTime & mlPredictions
    if FIREBASE_ENABLED and BOT_STATUS_DOC_REF and not dry_run:
        try:
            serializable_signals = {sym: {k:(float(v) if isinstance(v, (np.floating, np.integer)) else v) for k,v in data.items()} for sym,data in signals.items()}
            BOT_STATUS_DOC_REF.set({
                "lastPredictionTime": now_str(),
                "mlPredictions": serializable_signals
            }, merge=True)
            logger.info("Updated Firestore lastPredictionTime and mlPredictions.")
        except Exception:
            logger.exception("Failed to update Firestore with predictions.")

    logger.info("=== ML Signal Prediction Cycle Finished ===")
    return {"generated": len(signals), "signals": signals}

# ------------------- SIMPLIFIED PREDICTION -------------------

# ------------------- CLI & ENTRY -------------------
def parse_args():
    p = argparse.ArgumentParser(description="ML Predictor for halal_algo_bot (OKX)")
    p.add_argument("--symbols", type=str, default=",".join(DEFAULT_CANDIDATES), help="Comma separated symbols to predict")
    p.add_argument("--primary-output", type=str, default=DEFAULT_PRIMARY_OUTPUT, help="Primary output JSON for ml_signals")
    p.add_argument("--dry-run", action="store_true", help="Do not write files or update Firestore")
    return p.parse_args()

def main():
    args = parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    logger.info("Starting ML Predictor in batch mode for symbols: %s", symbols)
    try:
        res = generate_ml_signals(symbols=symbols, primary_output=args.primary_output, dry_run=args.dry_run)
        logger.info("Prediction summary: %s", json.dumps({k: v['signal'] for k,v in res['signals'].items()}, indent=2))
    except Exception:
        logger.exception("Unexpected top-level error in ml_predictor.")
        sys.exit(1)
    finally:
        gc.collect()

if __name__ == "__main__":
    main()

