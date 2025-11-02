# HalalBot - Halal Algoritmic Trading Bot

A halal-compliant algorithmic trading bot for cryptocurrency markets, designed to maximize returns while adhering to Islamic finance principles.

## Features

### Core Trading Engine
- **Halal Algo Investor Core** (`halal_algo_investor_core.py`): Main trading bot with ML signal integration
- **Halal Algo Professional** (`halal_algo_professional.py`): Advanced trading system with TWAP execution, Kelly Criterion sizing, and portfolio risk management

### Machine Learning
- **ML Trainer** (`ml_signal_generator/ml_trainer.py`): Trains RandomForest models for buy/sell signals and TP/SL predictions
- **ML Predictor** (`ml_signal_generator/ml_predictor.py`): Generates real-time trading signals from ML models

### Advanced Features
- **New Coin Scanner** (`new_coin_scanner.py`): Discovers and analyzes newly listed coins
- **News Monitor** (`news_monitor.py`): Sentiment analysis based on crypto news
- **Emergency Sell** (`emergency_sell_all.py`): Quick liquidation script for risk management

## Trading Strategies

- **Take Profit / Stop Loss**: Dynamic TP/SL based on ML predictions
- **TWAP Execution**: Time-weighted average price for large orders
- **Kelly Criterion**: Position sizing based on win rate and volatility
- **Portfolio Risk Management**: Circuit breakers and correlation limits
- **Smart Order Routing**: Optimized order execution

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure environment variables (see `.env` template)

3. Train ML models:
```bash
python ml_signal_generator/ml_trainer.py
```

4. Run the bot:
```bash
python halal_algo_investor_core.py --once  # Test run
python halal_algo_investor_core.py --loop  # Continuous trading
```

## Architecture

The bot uses OKX exchange via CCXT library, implementing native OCO (One-Cancels-Other) orders for TP/SL execution. All trading adheres to Islamic finance principles (no interest/riba).

## Deployment

Currently deployed on Oracle Cloud Free Tier with 24/7 uptime monitoring.

## License

MIT License - Free for personal and commercial use
