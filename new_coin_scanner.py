#!/usr/bin/env python3
"""
New Coin Scanner & Early Investment System
==========================================

Detects new coin listings and applies early investment strategies:
- Monitor exchange announcements
- Track new token listings
- Apply aggressive investment strategies for new coins
- News sentiment analysis
"""

import requests
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import ccxt

@dataclass
class NewCoinAlert:
    symbol: str
    exchange: str
    listing_time: datetime
    initial_price: float
    volume_24h: float
    market_cap: float
    sentiment_score: float
    investment_potential: str  # HIGH, MEDIUM, LOW

class NewCoinScanner:
    """Scanner for new coin listings and opportunities"""
    
    def __init__(self, exchange: ccxt.okx):
        self.exchange = exchange
        self.logger = logging.getLogger(__name__)
        self.new_listings = []
        self.tracked_coins = set()
        
        # Investment thresholds for new coins
        self.min_volume_24h = 100000  # $100k minimum volume
        self.max_market_cap = 10000000  # $10M max market cap for early investment
        
    def scan_for_new_listings(self) -> List[NewCoinAlert]:
        """Scan for new coin listings"""
        try:
            new_alerts = []
            
            # Get all trading pairs
            markets = self.exchange.load_markets()
            current_symbols = set(markets.keys())
            
            # Find new symbols
            new_symbols = current_symbols - self.tracked_coins
            
            for symbol in new_symbols:
                try:
                    alert = self._analyze_new_coin(symbol)
                    if alert and alert.investment_potential in ['HIGH', 'MEDIUM']:
                        new_alerts.append(alert)
                        self.logger.info(f"🚀 NEW COIN ALERT: {symbol} - {alert.investment_potential}")
                        
                except Exception as e:
                    self.logger.error(f"Error analyzing {symbol}: {e}")
                    continue
            
            # Update tracked coins
            self.tracked_coins.update(current_symbols)
            
            return new_alerts
            
        except Exception as e:
            self.logger.error(f"New listing scan failed: {e}")
            return []
    
    def _analyze_new_coin(self, symbol: str) -> Optional[NewCoinAlert]:
        """Analyze a new coin for investment potential"""
        try:
            # Get market data
            ticker = self.exchange.fetch_ticker(symbol)
            market = self.exchange.market(symbol)
            
            # Calculate metrics
            volume_24h = ticker.get('quoteVolume', 0)
            market_cap = self._estimate_market_cap(symbol, ticker['last'])
            
            # Check investment criteria
            if volume_24h < self.min_volume_24h:
                return None
            
            if market_cap > self.max_market_cap:
                return None
            
            # Get sentiment score
            sentiment_score = self._get_sentiment_score(symbol)
            
            # Determine investment potential
            investment_potential = self._calculate_investment_potential(
                volume_24h, market_cap, sentiment_score
            )
            
            return NewCoinAlert(
                symbol=symbol,
                exchange='OKX',
                listing_time=datetime.now(),
                initial_price=ticker['last'],
                volume_24h=volume_24h,
                market_cap=market_cap,
                sentiment_score=sentiment_score,
                investment_potential=investment_potential
            )
            
        except Exception as e:
            self.logger.error(f"Analysis failed for {symbol}: {e}")
            return None
    
    def _estimate_market_cap(self, symbol: str, price: float) -> float:
        """Estimate market cap (simplified)"""
        try:
            # This is a simplified estimation
            # Real implementation would need circulating supply data
            base_symbol = symbol.split('/')[0]
            
            # Rough estimates based on symbol patterns
            if 'DOGE' in base_symbol or 'SHIB' in base_symbol:
                return price * 1000000000000  # 1T supply estimate
            elif 'BTC' in base_symbol or 'ETH' in base_symbol:
                return price * 21000000  # 21M supply estimate
            else:
                return price * 1000000000  # 1B supply estimate
                
        except Exception as e:
            self.logger.error(f"Market cap estimation failed: {e}")
            return 0
    
    def _get_sentiment_score(self, symbol: str) -> float:
        """Get sentiment score for new coin"""
        try:
            # This would integrate with news APIs
            # For now, return a placeholder score
            base_symbol = symbol.split('/')[0]
            
            # Simple keyword-based sentiment
            positive_keywords = ['AI', 'DEFI', 'GAMING', 'NFT', 'LAYER2', 'WEB3']
            negative_keywords = ['SCAM', 'RUG', 'FAKE', 'COPY']
            
            symbol_upper = base_symbol.upper()
            
            positive_score = sum(1 for keyword in positive_keywords if keyword in symbol_upper)
            negative_score = sum(1 for keyword in negative_keywords if keyword in symbol_upper)
            
            # Calculate sentiment (0-1 scale)
            sentiment = 0.5 + (positive_score * 0.1) - (negative_score * 0.2)
            return max(0, min(1, sentiment))
            
        except Exception as e:
            self.logger.error(f"Sentiment analysis failed: {e}")
            return 0.5
    
    def _calculate_investment_potential(self, volume: float, market_cap: float, sentiment: float) -> str:
        """Calculate investment potential"""
        try:
            score = 0
            
            # Volume score (higher volume = better)
            if volume > 1000000:  # $1M+
                score += 3
            elif volume > 500000:  # $500k+
                score += 2
            elif volume > 100000:  # $100k+
                score += 1
            
            # Market cap score (lower cap = more upside potential)
            if market_cap < 1000000:  # < $1M
                score += 3
            elif market_cap < 5000000:  # < $5M
                score += 2
            elif market_cap < 10000000:  # < $10M
                score += 1
            
            # Sentiment score
            if sentiment > 0.7:
                score += 2
            elif sentiment > 0.5:
                score += 1
            
            # Determine potential
            if score >= 6:
                return 'HIGH'
            elif score >= 4:
                return 'MEDIUM'
            else:
                return 'LOW'
                
        except Exception as e:
            self.logger.error(f"Investment potential calculation failed: {e}")
            return 'LOW'

class NewsSentimentAnalyzer:
    """Analyze news sentiment for market-moving events"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        # News API endpoints (would need API keys)
        self.news_sources = [
            'https://api.coindesk.com/v1/news',
            'https://api.coinmarketcap.com/v1/news',
            'https://api.cryptocompare.com/data/v2/news'
        ]
    
    def analyze_news_sentiment(self, symbol: str) -> Dict:
        """Analyze news sentiment for a symbol"""
        try:
            # This would integrate with real news APIs
            # For now, return mock data
            
            # Example: Solana invests $500M in AI
            if 'SOL' in symbol.upper():
                return {
                    'sentiment': 'POSITIVE',
                    'score': 0.8,
                    'headlines': [
                        'Solana announces $500M AI investment',
                        'Solana ecosystem expands with new partnerships',
                        'Major company adopts Solana blockchain'
                    ],
                    'impact_score': 0.9  # High impact
                }
            
            # Default neutral sentiment
            return {
                'sentiment': 'NEUTRAL',
                'score': 0.5,
                'headlines': [],
                'impact_score': 0.3
            }
            
        except Exception as e:
            self.logger.error(f"News sentiment analysis failed: {e}")
            return {'sentiment': 'NEUTRAL', 'score': 0.5, 'headlines': [], 'impact_score': 0.3}

class EarlyInvestmentStrategy:
    """Strategy for investing in new coins"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Investment parameters for new coins
        self.max_allocation_new_coin = 0.05  # 5% of portfolio max
        self.aggressive_tp = 0.5  # 50% take profit for new coins
        self.tight_sl = 0.2  # 20% stop loss for new coins
        self.time_limit = 24 * 60 * 60  # 24 hours max hold
    
    def should_invest_in_new_coin(self, alert: NewCoinAlert, portfolio_value: float) -> bool:
        """Determine if we should invest in a new coin"""
        try:
            # Check investment potential
            if alert.investment_potential != 'HIGH':
                return False
            
            # Check volume threshold
            if alert.volume_24h < 1000000:  # $1M minimum
                return False
            
            # Check market cap
            if alert.market_cap > 5000000:  # $5M maximum
                return False
            
            # Check sentiment
            if alert.sentiment_score < 0.6:
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Investment decision failed: {e}")
            return False
    
    def calculate_position_size(self, alert: NewCoinAlert, portfolio_value: float) -> float:
        """Calculate position size for new coin investment"""
        try:
            # Base allocation
            base_allocation = portfolio_value * self.max_allocation_new_coin
            
            # Adjust based on sentiment
            sentiment_multiplier = alert.sentiment_score
            
            # Adjust based on volume (higher volume = larger position)
            volume_multiplier = min(2.0, alert.volume_24h / 1000000)
            
            # Final position size
            position_size = base_allocation * sentiment_multiplier * volume_multiplier
            
            return min(position_size, portfolio_value * 0.1)  # Max 10% of portfolio
            
        except Exception as e:
            self.logger.error(f"Position size calculation failed: {e}")
            return portfolio_value * 0.02  # 2% fallback
    
    def get_trading_parameters(self, alert: NewCoinAlert) -> Dict:
        """Get trading parameters for new coin"""
        try:
            return {
                'take_profit': self.aggressive_tp,  # 50% TP
                'stop_loss': self.tight_sl,  # 20% SL
                'time_limit': self.time_limit,  # 24 hours
                'strategy': 'AGGRESSIVE_NEW_COIN'
            }
            
        except Exception as e:
            self.logger.error(f"Parameter calculation failed: {e}")
            return {'take_profit': 0.3, 'stop_loss': 0.15, 'time_limit': 86400}

def main():
    """Main function for new coin scanning"""
    try:
        # Initialize exchange
        exchange = ccxt.okx({
            'apiKey': os.environ['OKX_API_KEY'],
            'secret': os.environ['OKX_API_SECRET'],
            'password': os.environ['OKX_API_PASSPHRASE'],
            'sandbox': False,
            'enableRateLimit': True,
        })
        
        # Initialize components
        scanner = NewCoinScanner(exchange)
        news_analyzer = NewsSentimentAnalyzer()
        investment_strategy = EarlyInvestmentStrategy()
        
        logging.info("🚀 New Coin Scanner started")
        
        while True:
            try:
                # Scan for new listings
                new_alerts = scanner.scan_for_new_listings()
                
                for alert in new_alerts:
                    logging.info(f"📈 New Coin Found: {alert.symbol}")
                    logging.info(f"   - Volume: ${alert.volume_24h:,.0f}")
                    logging.info(f"   - Market Cap: ${alert.market_cap:,.0f}")
                    logging.info(f"   - Sentiment: {alert.sentiment_score:.2f}")
                    logging.info(f"   - Potential: {alert.investment_potential}")
                    
                    # Analyze news sentiment
                    news_data = news_analyzer.analyze_news_sentiment(alert.symbol)
                    if news_data['impact_score'] > 0.7:
                        logging.info(f"🔥 HIGH IMPACT NEWS: {news_data['headlines']}")
                    
                    # Check if we should invest
                    portfolio_value = 1000  # Mock portfolio value
                    if investment_strategy.should_invest_in_new_coin(alert, portfolio_value):
                        position_size = investment_strategy.calculate_position_size(alert, portfolio_value)
                        params = investment_strategy.get_trading_parameters(alert)
                        
                        logging.info(f"💰 INVESTMENT RECOMMENDATION:")
                        logging.info(f"   - Position Size: ${position_size:.2f}")
                        logging.info(f"   - TP: {params['take_profit']:.1%}")
                        logging.info(f"   - SL: {params['stop_loss']:.1%}")
                
                # Wait before next scan
                time.sleep(300)  # 5 minutes
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                logging.error(f"Scan error: {e}")
                time.sleep(60)
    
    except Exception as e:
        logging.error(f"New coin scanner failed: {e}")

if __name__ == "__main__":
    main()
