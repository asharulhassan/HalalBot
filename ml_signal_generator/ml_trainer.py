#!/usr/bin/env python3
"""
ml_trainer.py - Comprehensive ML training pipeline for Halal Algo Bot

Features:
- Downloads historical 4H klines for a list of symbols from Binance
- Robust technical feature engineering (RSI, MACD, Bollinger, ATR, Stoch, ADX, plus lag features)
- Time-series-aware target creation (future window high/low) and clipping
- Uses TimeSeriesSplit for validation and backtest-like evaluation
- Handles class imbalance (class_weight, sample weighting)
- Hyperparameter tuning via RandomizedSearchCV for classifier and regressors
- Saves per-symbol models + scaler + metadata/version in TRAINED_MODELS_DIR/<SYMBOL>/<timestamp>/
- Logs to console and file; optional Firestore updates if service-account found
- Model versioning and retention policy (keep last N)
- Basic simulated backtest to estimate P&L behavior
- Safe defaults and graceful fallbacks if data insufficient

Usage:
    python3 ml_trainer.py                # run one training cycle
    python3 ml_trainer.py --symbols BTCUSDT,ETHUSDT  # limit symbols
    python3 ml_trainer.py --dry-run      # dry run (no file writes / firestore updates)
    python3 ml_trainer.py --log-level DEBUG  # verbose logging
"""

import os
import sys
import json
import time
import traceback
import argparse
import logging
import math
import joblib
import gc
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional, Union

import numpy as np
import pandas as pd
import ccxt

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
from sklearn.utils import class_weight

try:
    import firebase_admin
    from firebase_admin import credentials, firestore, initialize_app
    FIREBASE_AVAILABLE = True
except Exception:
    FIREBASE_AVAILABLE = False

try:
    from tqdm import tqdm
except ImportError:
    # fallback if tqdm is not installed
    def tqdm(iterable, **kwargs):
        return iterable

# ----------------------- CONFIG -----------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))                      # .../halal_algo_bot/ml_signal_generator
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))               # .../halal_algo_bot
CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
TRAINED_MODELS_DIR = os.path.join(BASE_DIR, "trained_models")

os.makedirs(TRAINED_MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# OKX API keys from environment
OKX_API_KEY: Optional[str] = os.getenv("OKX_API_KEY")
OKX_API_SECRET: Optional[str] = os.getenv("OKX_API_SECRET")
OKX_PASSPHRASE: Optional[str] = os.getenv("OKX_PASSPHRASE")

# Candidate symbols (OKX format)
DEFAULT_CANDIDATES = [
    'BTC-USDT','ETH-USDT','SOL-USDT','XRP-USDT','DOGE-USDT','BNB-USDT','ADA-USDT',
    'TRX-USDT','DOT-USDT','AVAX-USDT','LINK-USDT','LTC-USDT','XLM-USDT',
    'ETC-USDT','ALGO-USDT','ATOM-USDT','HBAR-USDT','APT-USDT','OP-USDT'
]

KLINES_FETCH_LIMIT_TRAINING: int = 900  # Increased for better ML performance (3 batches of 300)  # OPTIMIZED: Increased from 540 to 750 for better ML performance while staying within Oracle free tier limits

# Indicator parameters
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

# Target parameters
FUTURE_CANDLES_FOR_TARGET = 5
PROFIT_TARGET_THRESHOLD = 0.02  # 2%
MIN_TP = 0.01
MAX_TP = 0.05
MIN_SL = 0.003
MAX_SL = 0.015

# Training hyperparams - OPTIMIZED FOR ORACLE FREE TIER
RANDOM_SEED = 42
N_JOBS = 1  # Force single-threaded to prevent CPU overload
TIME_SERIES_SPLITS = 3  # Reduced from 5 to 3 to save CPU
MIN_SAMPLES_TO_TRAIN = 200  # OKX limits us to 300 candles max, so we need realistic expectations
KEEP_MODEL_VERSIONS = 3

# Firebase config
FIREBASE_SERVICE_ACCOUNT_PATH = os.path.join(CONFIG_DIR, "firebase_service_account.json")
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "cryptobotcontrol")

# Log file path - will be updated by CLI arg later
LOG_FILE = os.path.join(LOGS_DIR, "ml_trainer.log")

# ----------------------- LOGGER SETUP -----------------------
logger = logging.getLogger("ml_trainer")


def setup_logging(log_level: Union[str, int]) -> None:
    """
    Setup logging format and level.
    """
    global logger, LOG_FILE

    logger.setLevel(log_level)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    # Clear previous handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(LOG_FILE)
    fh.setFormatter(formatter)
    logger.addHandler(fh)


# ----------------------- FIRESTORE -----------------------
db: Optional[firestore.Client] = None
BOT_STATUS_DOC_REF = None
BOT_LOGS_COLLECTION_REF = None


def init_firestore() -> bool:
    global db, BOT_STATUS_DOC_REF, BOT_LOGS_COLLECTION_REF
    if not FIREBASE_AVAILABLE:
        logger.info("Firebase admin not installed; Firestore disabled.")
        return False
    if not os.path.exists(FIREBASE_SERVICE_ACCOUNT_PATH):
        logger.info(f"Firebase service account not found at {FIREBASE_SERVICE_ACCOUNT_PATH}; Firestore disabled.")
        return False
    try:
        cred = credentials.Certificate(FIREBASE_SERVICE_ACCOUNT_PATH)
        initialize_app(cred, {"projectId": FIREBASE_PROJECT_ID})
        db = firestore.client()
        BOT_STATUS_DOC_REF = (
            db.collection("artifacts")
            .document("default-app-id")
            .collection("public")
            .document("data")
            .collection("bot_status")
            .document("main_status")
        )
        BOT_LOGS_COLLECTION_REF = (
            db.collection("artifacts")
            .document("default-app-id")
            .collection("public")
            .document("data")
            .collection("bot_logs")
        )
        logger.info("Firestore initialized successfully.")
        return True
    except Exception as e:
        logger.exception("Failed to initialize Firestore: %s", e)
        return False


FIREBASE_ENABLED = init_firestore()


def log_to_firestore(message: str, level: str = "INFO") -> None:
    if not FIREBASE_ENABLED or BOT_LOGS_COLLECTION_REF is None:
        return
    try:
        BOT_LOGS_COLLECTION_REF.add(
            {
                "timestamp": firestore.SERVER_TIMESTAMP,
                "message": message,
                "level": level,
                "source": "ml_trainer.py",
            }
        )
    except Exception:
        logger.exception("Failed to write log to Firestore.")


# ----------------------- OKX CLIENT -----------------------
def init_okx_client() -> ccxt.Exchange:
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


okx_client = init_okx_client()

# ----------------------- UTILITIES -----------------------
def now_iso() -> str:
    return datetime.utcnow().isoformat()


def fetch_klines_with_retry(
    symbol: str, interval: str, limit: int, retries: int = 3, sleep_s: float = 1.0
) -> List[List[Any]]:
    # OKX limits us to 300 candles max, so we need to fetch multiple batches
    max_per_batch = 300
    all_klines = []
    
    for attempt in range(1, retries + 1):
        try:
            logger.info("Fetching %s data (attempt %d/%d, target: %d candles)...", symbol, attempt, retries, limit)
            
            # Fetch first batch
            ohlcv = okx_client.fetch_ohlcv(symbol, interval, limit=max_per_batch)
            if not ohlcv or len(ohlcv) == 0:
                logger.warning("No data returned for %s", symbol)
                return []
            
            all_klines = ohlcv
            logger.info("Successfully fetched %d candles for %s (batch 1)", len(ohlcv), symbol)
            
            # If we need more data, fetch additional batches
            if limit > max_per_batch:
                batches_needed = (limit + max_per_batch - 1) // max_per_batch
                for batch_num in range(2, min(batches_needed + 1, 5)):  # Max 5 batches to avoid API limits
                    try:
                        # Calculate the timestamp for the next batch (go back in time)
                        last_timestamp = ohlcv[0][0]  # First candle timestamp
                        batch_start = last_timestamp - (max_per_batch * 4 * 60 * 60 * 1000)  # 4h intervals
                        
                        # Fetch next batch
                        time.sleep(0.5)  # Rate limiting
                        ohlcv_batch = okx_client.fetch_ohlcv(symbol, interval, limit=max_per_batch, since=batch_start)
                        if ohlcv_batch and len(ohlcv_batch) > 0:
                            # Remove overlap with previous batch
                            ohlcv_batch = [candle for candle in ohlcv_batch if candle[0] < last_timestamp]
                            all_klines = ohlcv_batch + all_klines  # Prepend older data
                            logger.info("Successfully fetched %d additional candles for %s (batch %d)", len(ohlcv_batch), symbol, batch_num)
                        else:
                            break
                    except Exception as e:
                        logger.warning("Failed to fetch batch %d for %s: %s", batch_num, symbol, e)
                        break
            
            logger.info("Total fetched %d candles for %s", len(all_klines), symbol)
            return all_klines
            
        except Exception as e:
            logger.warning("fetch_ohlcv %s failed (attempt %d/%d): %s", symbol, attempt, retries, e)
            if attempt < retries:
                time.sleep(sleep_s)
    logger.error("fetch_ohlcv %s failed after %d attempts.", symbol, retries)
    return []


# ----------------------- FEATURE ENGINEERING -----------------------
def calculate_advanced_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate WORLD-CLASS technical indicators for maximum profits!"""
    df = df.copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["close", "high", "low"])
    if df.empty:
        return df

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(window=RSI_PERIOD).mean()
    loss = -delta.clip(upper=0).rolling(window=RSI_PERIOD).mean()
    rs = gain / (loss.replace(0, np.nan))
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(50)

    # MACD
    exp1 = df["close"].ewm(span=MACD_FAST_PERIOD, adjust=False).mean()
    exp2 = df["close"].ewm(span=MACD_SLOW_PERIOD, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=MACD_SIGNAL_PERIOD, adjust=False).mean()
    df["macd"] = macd
    df["macd_signal"] = signal
    df["macd_hist"] = (macd - signal).fillna(0)

    # Bollinger Bands with advanced features
    df["sma_bb"] = df["close"].rolling(window=BOLLINGER_PERIOD).mean()
    std_bb = df["close"].rolling(window=BOLLINGER_PERIOD).std().fillna(0)
    df["upper_band"] = df["sma_bb"] + std_bb * BOLLINGER_STD_DEV
    df["lower_band"] = df["sma_bb"] - std_bb * BOLLINGER_STD_DEV
    df["bb_width"] = (df["upper_band"] - df["lower_band"]) / df["sma_bb"]
    df["bb_position"] = (df["close"] - df["lower_band"]) / (df["upper_band"] - df["lower_band"])

    # ATR
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = tr.ewm(span=ATR_PERIOD, adjust=False).mean().bfill()

    # Stochastic
    low_min = df["low"].rolling(window=STOCH_K_PERIOD).min()
    high_max = df["high"].rolling(window=STOCH_K_PERIOD).max()
    denom = (high_max - low_min).replace(0, np.nan)
    df["stoch_k"] = (100 * ((df["close"] - low_min) / denom)).fillna(50)
    df["stoch_d"] = df["stoch_k"].rolling(window=STOCH_D_PERIOD).mean().fillna(50)

    # ADX
    df["tr1"] = (df["high"] - df["low"]).abs()
    df["tr2"] = (df["high"] - df["close"].shift()).abs()
    df["tr3"] = (df["low"] - df["close"].shift()).abs()
    df["tr"] = df[["tr1", "tr2", "tr3"]].max(axis=1)
    df["atr_adx"] = df["tr"].ewm(span=ADX_PERIOD, adjust=False).mean().replace(0, np.nan)
    plus_dm = df["high"].diff().where(lambda x: x > 0, 0)
    minus_dm = -df["low"].diff().where(lambda x: x < 0, 0)
    plus_di = 100 * plus_dm.ewm(span=ADX_PERIOD, adjust=False).mean() / df["atr_adx"]
    minus_di = 100 * minus_dm.ewm(span=ADX_PERIOD, adjust=False).mean() / df["atr_adx"]
    sum_di = plus_di.abs() + minus_di.abs()
    df["dx"] = (100 * (plus_di - minus_di).abs() / sum_di).fillna(0)
    df["adx"] = df["dx"].ewm(span=ADX_PERIOD, adjust=False).mean().fillna(0)

    # Williams %R
    highest_high = df["high"].rolling(window=14).max()
    lowest_low = df["low"].rolling(window=14).min()
    df["williams_r"] = -100 * (highest_high - df["close"]) / (highest_high - lowest_low)
    df["williams_r"] = df["williams_r"].fillna(-50)

    # CCI (Commodity Channel Index)
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    sma_tp = typical_price.rolling(window=20).mean()
    mad = typical_price.rolling(window=20).apply(lambda x: np.mean(np.abs(x - x.mean())))
    df["cci"] = (typical_price - sma_tp) / (0.015 * mad)
    df["cci"] = df["cci"].fillna(0)

    # OBV (On-Balance Volume)
    df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
    df["obv_sma"] = df["obv"].rolling(window=20).mean()

    # VWAP (Volume Weighted Average Price)
    df["vwap"] = (df["close"] * df["volume"]).rolling(window=20).sum() / df["volume"].rolling(window=20).sum()
    df["vwap_ratio"] = df["close"] / df["vwap"]

    # Returns and volatility
    df["ret_1"] = df["close"].pct_change(1).fillna(0)
    df["ret_4"] = df["close"].pct_change(4).fillna(0)
    df["volatility_12"] = df["ret_1"].rolling(window=12).std().fillna(0)

    # Market regime features
    df["trend_strength"] = df["adx"].fillna(0)
    df["volatility_regime"] = df["volatility_12"].rolling(window=20).mean().fillna(0)
    df["momentum"] = df["close"].pct_change(5).fillna(0)

    # Lag features for better prediction
    for indicator in ["rsi", "macd", "macd_hist", "stoch_k", "adx", "atr", "williams_r", "cci"]:
        for lag in [1, 2, 3]:
            df[f'{indicator}_lag{lag}'] = df[indicator].shift(lag).fillna(0)

    df = df.drop(columns=["tr1", "tr2", "tr3", "tr", "atr_adx"], errors="ignore")

    return df.dropna()


# ----------------------- TARGET CREATION -----------------------
def create_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if len(df) < FUTURE_CANDLES_FOR_TARGET + 2:
        return pd.DataFrame()

    df["future_high"] = df["high"].shift(-FUTURE_CANDLES_FOR_TARGET).rolling(
        window=FUTURE_CANDLES_FOR_TARGET, closed="left"
    ).max()
    df["future_low"] = df["low"].shift(-FUTURE_CANDLES_FOR_TARGET).rolling(
        window=FUTURE_CANDLES_FOR_TARGET, closed="left"
    ).min()
    df = df.dropna(subset=["future_high", "future_low"])
    df["potential_profit"] = (df["future_high"] - df["close"]) / df["close"]
    df["potential_loss"] = (df["close"] - df["future_low"]) / df["close"]

    df["signal_target"] = (df["potential_profit"] >= PROFIT_TARGET_THRESHOLD).astype(int)
    df["tp_target"] = np.where(df["signal_target"] == 1, df["potential_profit"], 0.02)
    df["sl_target"] = np.where(df["signal_target"] == 1, df["potential_loss"], 0.007)

    df["tp_target"] = np.clip(df["tp_target"], MIN_TP, MAX_TP)
    df["sl_target"] = np.clip(df["sl_target"], MIN_SL, MAX_SL)

    return df.dropna()


# ----------------------- EVALUATION & BACKTEST -----------------------
def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Add overfitting detection
    result = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
    
    # Flag unrealistic performance (likely overfitting) - stricter thresholds for limited data
    if acc > 0.85:  # Reduced from 0.95 to 0.85 for limited data
        result["overfitting_warning"] = f"Accuracy {acc:.3f} is suspiciously high - possible overfitting"
        result["overfitting_rejected"] = True
    if f1 > 0.85:  # Reduced from 0.95 to 0.85 for limited data
        result["overfitting_warning"] = f"F1-score {f1:.3f} is suspiciously high - possible overfitting"
        result["overfitting_rejected"] = True
        
    return result


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    return {"rmse": rmse}


def simple_backtest(
    df: pd.DataFrame, predictions: pd.Series, tp_col: str = "tp_target", sl_col: str = "sl_target"
) -> Dict[str, Any]:
    df = df.copy()
    df["pred_buy"] = predictions
    buys = df[df["pred_buy"] == 1]
    if buys.empty:
        return {"trades": 0}

    wins = buys[buys["potential_profit"] >= buys[tp_col]]
    losses = buys[buys["potential_profit"] < buys[tp_col]]
    win_rate = len(wins) / len(buys)
    avg_win = wins["potential_profit"].mean() if not wins.empty else 0.0
    avg_loss = losses["potential_loss"].mean() if not losses.empty else 0.0
    expected = win_rate * avg_win - (1 - win_rate) * avg_loss
    return {
        "trades": len(buys),
        "win_rate": win_rate,
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "expected_return": float(expected),
    }


# ----------------------- MODEL TRAINING -----------------------
def train_for_symbol(symbol: str, dry_run: bool = False) -> Dict[str, Any]:
    logger.info("=== TRAINING: %s ===", symbol)
    if FIREBASE_ENABLED:
        log_to_firestore(f"Training started for {symbol}")

    try:
        klines = fetch_klines_with_retry(symbol, "4h", KLINES_FETCH_LIMIT_TRAINING)
        if not klines:
            logger.warning("%s: No klines fetched. Skipping.", symbol)
            return {"symbol": symbol, "status": "no_data"}
    except Exception as e:
        logger.error("%s: Failed to fetch data: %s. Skipping.", symbol, e)
        return {"symbol": symbol, "status": "fetch_error", "error": str(e)}

    # Convert to DataFrame (OKX format)
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['open_time'] = pd.to_datetime(df['timestamp'], unit='ms')
    df['close_time'] = df['open_time'] + pd.Timedelta(hours=4)
    df = df.sort_values('open_time').reset_index(drop=True)
    df["symbol"] = symbol

    features_df = calculate_advanced_indicators(df)
    if features_df.empty:
        logger.warning("%s: indicators empty. Skipping.", symbol)
        return {"symbol": symbol, "status": "no_features"}

    combined = create_targets(features_df)
    if combined.empty:
        logger.warning("%s: no targets available after creating targets. Skipping.", symbol)
        return {"symbol": symbol, "status": "no_targets"}

    feature_cols = [
        "rsi", "macd", "macd_signal", "macd_hist", "sma_bb", "upper_band", "lower_band",
        "atr", "stoch_k", "stoch_d", "adx", "bb_width", "bb_position", "williams_r",
        "cci", "obv_sma", "vwap_ratio", "ret_1", "ret_4", "volatility_12",
        "trend_strength", "volatility_regime", "momentum"
    ]
    
    # Add lag features
    for lf in ["rsi", "macd", "macd_hist", "stoch_k", "adx", "atr", "williams_r", "cci"]:
        for l in (1, 2, 3):
            cn = f"{lf}_lag{l}"
            if cn in combined.columns:
                feature_cols.append(cn)

    X = combined[feature_cols].replace([np.inf, -np.inf], np.nan).dropna()
    if X.empty or len(X) < MIN_SAMPLES_TO_TRAIN:
        logger.warning(
            "%s: insufficient samples after feature cleanup (%d). Need >= %d. Skipping.",
            symbol,
            len(X),
            MIN_SAMPLES_TO_TRAIN,
        )
        return {"symbol": symbol, "status": "insufficient_data", "samples": len(X)}

    y_signal = combined.loc[X.index, "signal_target"]
    y_tp = combined.loc[X.index, "tp_target"]
    y_sl = combined.loc[X.index, "sl_target"]

    tscv_splits = min(TIME_SERIES_SPLITS, max(2, int(len(X) / 20)))
    tscv = TimeSeriesSplit(n_splits=tscv_splits)
    logger.info("%s: Using TimeSeriesSplit with %d splits for CV.", symbol, tscv.get_n_splits())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cw = class_weight.compute_class_weight("balanced", classes=np.unique(y_signal), y=y_signal)
    class_weights = {cls: float(w) for cls, w in zip(np.unique(y_signal), cw)}
    logger.debug("%s: class_weights=%s", symbol, class_weights)

    classifier = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1)
    # OPTIMIZED FOR ORACLE FREE TIER - Reduced complexity to prevent CPU overload
    clf_param_dist = {
        "n_estimators": [50, 100, 150],  # Reduced from [100, 200, 400]
        "max_depth": [6, 10, 15],       # Reduced from [6, 10, 15, None]
        "min_samples_split": [2, 4],     # Reduced from [2, 4, 8]
        "min_samples_leaf": [1, 2],      # Reduced from [1, 2, 4]
        "class_weight": [class_weights, "balanced", None],
        # Add regularization to prevent overfitting
        "max_features": ["sqrt", "log2", 0.8],  # Feature sampling
        "bootstrap": [True],             # Bootstrap sampling
    }

    regressor_tp = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=1)
    reg_param_dist = {
        "n_estimators": [50, 100, 150],  # Reduced from [100, 200, 400]
        "max_depth": [6, 10, 15],       # Reduced from [6, 10, 15, None]
        "min_samples_split": [2, 4],     # Reduced from [2, 4, 8]
        "min_samples_leaf": [1, 2],      # Reduced from [1, 2, 4]
        # Add regularization to prevent overfitting
        "max_features": ["sqrt", "log2", 0.8],  # Feature sampling
        "bootstrap": [True],             # Bootstrap sampling
    }

    n_iter_search = 8  # Reduced from 12 to 8 for Oracle free tier
    rng = np.random.RandomState(RANDOM_SEED)

    logger.info("%s: Starting RandomizedSearchCV for classifier (this may take a bit)...", symbol)
    try:
        clf_search = RandomizedSearchCV(
            estimator=classifier,
            param_distributions=clf_param_dist,
            n_iter=n_iter_search,
            scoring="f1",
            cv=tscv,
            random_state=RANDOM_SEED,
            n_jobs=1,
            verbose=0,
        )
        clf_search.fit(X_scaled, y_signal)
        best_clf = clf_search.best_estimator_
        logger.info("%s: Best classifier params: %s", symbol, clf_search.best_params_)
    except Exception as e:
        logger.exception("%s: Classifier search failed: %s. Falling back to default classifier.", symbol, e)
        best_clf = classifier.set_params(n_estimators=200, class_weight="balanced")
        try:
            best_clf.fit(X_scaled, y_signal)
        except Exception as ee:
            logger.exception("%s: Classifier fallback training failed: %s", symbol, ee)
            return {"symbol": symbol, "status": "clf_train_failed"}

    idx_buy = y_signal[y_signal == 1].index
    if len(idx_buy) < max(20, int(0.05 * len(X))):
        logger.warning(
            "%s: few buy samples (%d). Training regressors on full dataset with fallback defaults.",
            symbol,
            len(idx_buy),
        )
        reg_X = X_scaled
        reg_tp_y = y_tp
        reg_sl_y = y_sl
    else:
        reg_X = scaler.transform(X.loc[idx_buy])
        reg_tp_y = y_tp.loc[idx_buy]
        reg_sl_y = y_sl.loc[idx_buy]

    # TP regressor
    logger.info("%s: Starting RandomizedSearchCV for TP regressor...", symbol)
    try:
        tp_search = RandomizedSearchCV(
            estimator=regressor_tp,
            param_distributions=reg_param_dist,
            n_iter=n_iter_search,
            scoring="neg_mean_squared_error",
            cv=tscv,
            random_state=RANDOM_SEED,
            n_jobs=1,
            verbose=0,
        )
        tp_search.fit(reg_X, reg_tp_y)
        best_tp = tp_search.best_estimator_
        logger.info("%s: Best TP regressor params: %s", symbol, tp_search.best_params_)
    except Exception as e:
        logger.exception("%s: TP regressor search failed: %s. Falling back to default TP regressor.", symbol, e)
        best_tp = regressor_tp.set_params(n_estimators=200)
        try:
            best_tp.fit(reg_X, reg_tp_y)
        except Exception as ee:
            logger.exception("%s: TP regressor fallback training failed: %s", symbol, ee)
            best_tp = None

    # SL regressor
    logger.info("%s: Starting RandomizedSearchCV for SL regressor...", symbol)
    try:
        sl_search = RandomizedSearchCV(
            estimator=regressor_tp,
            param_distributions=reg_param_dist,
            n_iter=n_iter_search,
            scoring="neg_mean_squared_error",
            cv=tscv,
            random_state=RANDOM_SEED,
            n_jobs=1,
            verbose=0,
        )
        sl_search.fit(reg_X, reg_sl_y)
        best_sl = sl_search.best_estimator_
        logger.info("%s: Best SL regressor params: %s", symbol, sl_search.best_params_)
    except Exception as e:
        logger.exception("%s: SL regressor search failed: %s. Falling back to default SL regressor.", symbol, e)
        best_sl = regressor_tp.set_params(n_estimators=200)
        try:
            best_sl.fit(reg_X, reg_sl_y)
        except Exception as ee:
            logger.exception("%s: SL regressor fallback training failed: %s", symbol, ee)
            best_sl = None

    test_metrics = {}
    try:
        splits = list(tscv.split(X_scaled))
        train_idx, val_idx = splits[-1]
        X_train_cv, X_val_cv = X_scaled[train_idx], X_scaled[val_idx]
        y_train_cv, y_val_cv = y_signal.iloc[train_idx], y_signal.iloc[val_idx]

        y_val_pred = best_clf.predict(X_val_cv)
        test_metrics["classifier"] = evaluate_classification(y_val_cv.values, y_val_pred)

        if best_tp is not None:
            tp_pred_val = best_tp.predict(X_val_cv)
            test_metrics["tp_regressor"] = evaluate_regression(y_tp.iloc[val_idx].values, tp_pred_val)
        else:
            test_metrics["tp_regressor"] = {"rmse": None}

        if best_sl is not None:
            sl_pred_val = best_sl.predict(X_val_cv)
            test_metrics["sl_regressor"] = evaluate_regression(y_sl.iloc[val_idx].values, sl_pred_val)
        else:
            test_metrics["sl_regressor"] = {"rmse": None}
    except Exception as e:
        logger.exception("%s: Evaluation on final fold failed: %s", symbol, e)
        test_metrics["error"] = str(e)

    try:
        if "val_idx" in locals():
            val_df = combined.iloc[val_idx].copy()
            val_preds = best_clf.predict(X_val_cv)
            backtest_stats = simple_backtest(val_df, pd.Series(val_preds, index=val_df.index))
            test_metrics["backtest"] = backtest_stats
            logger.info("%s: Backtest (validation) stats: %s", symbol, backtest_stats)
    except Exception:
        logger.exception("%s: Backtest failed.", symbol)

    # Check for overfitting before saving
    if test_metrics.get("classifier", {}).get("overfitting_rejected", False):
        logger.warning("%s: Model rejected due to overfitting (accuracy/f1 > 95%%)", symbol)
        return {"symbol": symbol, "status": "overfitting_rejected", "metrics": test_metrics}

    saved_path: Optional[str] = None
    if not dry_run:
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        version_dir = os.path.join(TRAINED_MODELS_DIR, symbol, timestamp)
        os.makedirs(version_dir, exist_ok=True)
        try:
            joblib.dump(best_clf, os.path.join(version_dir, "signal_model.joblib"))
            if best_tp is not None:
                joblib.dump(best_tp, os.path.join(version_dir, "tp_model.joblib"))
            if best_sl is not None:
                joblib.dump(best_sl, os.path.join(version_dir, "sl_model.joblib"))
            joblib.dump(scaler, os.path.join(version_dir, "scaler.joblib"))

            meta = {
                "symbol": symbol,
                "timestamp": timestamp,
                "features": feature_cols,  # Changed from "feature_cols" to "features"
                "samples_trained": int(len(X)),
                "test_metrics": test_metrics,
                "random_seed": RANDOM_SEED,
            }
            with open(os.path.join(version_dir, "metadata.json"), "w") as mf:
                json.dump(meta, mf, indent=2)

            saved_path = version_dir
            logger.info("%s: Models and metadata saved to %s", symbol, version_dir)
            if FIREBASE_ENABLED:
                log_to_firestore(f"ML Trainer: Models saved for {symbol} at {version_dir}")

            prune_old_versions(os.path.join(TRAINED_MODELS_DIR, symbol), KEEP_MODEL_VERSIONS)
        except Exception as e:
            logger.exception("%s: Failed saving models to disk: %s", symbol, e)
            saved_path = None
    else:
        logger.info("%s: Dry-run enabled; models not saved.", symbol)

    return {
        "symbol": symbol,
        "status": "trained" if saved_path or dry_run else "failed_save",
        "saved_path": saved_path,
        "metrics": test_metrics,
        "samples": len(X),
    }


def prune_old_versions(symbol_dir: str, keep: int = 3) -> None:
    """
    Keep the latest `keep` version directories and delete older ones.
    Version dirs are sorted by timestamp (directory name).
    """
    try:
        if not os.path.exists(symbol_dir):
            return
        versions = sorted(
            [d for d in os.listdir(symbol_dir) if os.path.isdir(os.path.join(symbol_dir, d))]
        )
        if len(versions) <= keep:
            return
        to_delete = versions[:-keep]
        import shutil

        for d in to_delete:
            p = os.path.join(symbol_dir, d)
            try:
                shutil.rmtree(p)
                logger.info("Pruned old model version: %s", p)
            except Exception:
                logger.exception("Failed to prune %s", p)
    except Exception:
        logger.exception("Prune old versions failed for %s", symbol_dir)


# ----------------------- CLI -----------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train ML models for halal_algo_bot")
    ap.add_argument(
        "--symbols",
        type=str,
        default=",".join(DEFAULT_CANDIDATES),
        help="Comma separated symbols to train (default: many)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Do not write models or update firestore")
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES_TO_TRAIN, help="Minimum samples to attempt training")
    ap.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set logging verbosity",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    global MIN_SAMPLES_TO_TRAIN, LOG_FILE
    MIN_SAMPLES_TO_TRAIN = args.min_samples
    LOG_FILE = os.path.join(LOGS_DIR, f"ml_trainer_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.log")

    setup_logging(log_level)
    logger.info("Starting ML Trainer with symbols: %s", args.symbols)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    results = []
    # Using tqdm for progress bar, fallback if not installed
    for symbol in tqdm(symbols, desc="Training symbols"):
        try:
            res = train_for_symbol(symbol, dry_run=args.dry_run)
            results.append(res)
        except Exception:
            logger.exception("Training failed for %s", symbol)
            results.append({"symbol": symbol, "status": "exception", "error": traceback.format_exc()})
        finally:
            gc.collect()
            time.sleep(0.5)

    summary_path = os.path.join(LOGS_DIR, f"ml_trainer_summary_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.json")
    try:
        with open(summary_path, "w") as sf:
            json.dump(results, sf, indent=2)
        logger.info("Saved training summary to %s", summary_path)
    except Exception:
        logger.exception("Failed to save summary.")

    if FIREBASE_ENABLED and BOT_STATUS_DOC_REF and not args.dry_run:
        try:
            basic_summary = [{"symbol": r.get("symbol"), "status": r.get("status"), "samples": r.get("samples")} for r in results]
            BOT_STATUS_DOC_REF.set({"lastTrainingTime": now_iso(), "lastTrainingSummary": basic_summary}, merge=True)
            logger.info("Updated Firestore lastTrainingTime.")
        except Exception:
            logger.exception("Failed to update Firestore summary.")

    logger.info("ML Trainer finished. Results: %s", json.dumps(results, indent=2))
    print("\nDone - see log file:", LOG_FILE)


if __name__ == "__main__":
    main()
