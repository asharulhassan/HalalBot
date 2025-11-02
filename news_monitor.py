#!/usr/bin/env python3
"""
Real-Time News Monitor & Sentiment Analysis
===========================================

Monitors crypto news and market-moving events:
- Real-time news feeds
- Sentiment analysis
- Impact scoring
- Automatic trading triggers
"""

import requests
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import re
from collections import defaultdict

@dataclass
class NewsEvent:
    title: str
    content: str
    source: str
    timestamp: datetime
    symbols: List[str]
    sentiment: str  # POSITIVE, NEGATIVE, NEUTRAL
    impact_score: float  # 0-1
    trading_signal: str  # BUY, SELL, HOLD

class NewsMonitor:
    """Monitor crypto news for trading opportunities"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.news_history = []
        self.symbol_sentiment = defaultdict(list)
        
        # High-impact keywords
        self.positive_keywords = [
            'partnership', 'investment', 'adoption', 'launch', 'upgrade',
            'integration', 'collaboration', 'expansion', 'growth', 'milestone',
            'breakthrough', 'innovation', 'funding', 'acquisition', 'listing'
        ]
        
        self.negative_keywords = [
            'hack', 'security', 'breach', 'scam', 'fraud', 'regulation',
            'ban', 'suspension', 'delisting', 'crash', 'dump', 'sell-off',
            'warning', 'investigation', 'lawsuit', 'fine', 'penalty'
        ]
        
        # High-impact companies/entities
        self.high_impact_entities = [
            'tesla', 'microsoft', 'google', 'apple', 'amazon', 'meta',
            'coinbase', 'binance', 'grayscale', 'microstrategy', 'paypal',
            'visa', 'mastercard', 'blackrock', 'fidelity', 'jpmorgan'
        ]
        
        # News sources (mock - would use real APIs)
        self.news_sources = [
            'https://coindesk.com/api/news',
            'https://cointelegraph.com/api/news',
            'https://decrypt.co/api/news',
            'https://cryptonews.com/api/news'
        ]
    
    def monitor_news(self) -> List[NewsEvent]:
        """Monitor news feeds for market-moving events"""
        try:
            news_events = []
            
            # Fetch news from sources
            for source in self.news_sources:
                try:
                    # Mock news data (would use real API calls)
                    mock_news = self._get_mock_news()
                    
                    for news_item in mock_news:
                        event = self._process_news_item(news_item)
                        if event and event.impact_score > 0.6:
                            news_events.append(event)
                            
                except Exception as e:
                    self.logger.error(f"Failed to fetch from {source}: {e}")
                    continue
            
            # Store in history
            self.news_history.extend(news_events)
            
            return news_events
            
        except Exception as e:
            self.logger.error(f"News monitoring failed: {e}")
            return []
    
    def _get_mock_news(self) -> List[Dict]:
        """Get mock news data (replace with real API calls)"""
        return [
            {
                'title': 'Solana Announces $500M AI Investment Fund',
                'content': 'Solana Foundation has announced a $500 million investment fund focused on AI and machine learning projects. This massive investment is expected to drive significant adoption and innovation in the Solana ecosystem.',
                'source': 'CoinDesk',
                'timestamp': datetime.now(),
                'url': 'https://coindesk.com/solana-ai-investment'
            },
            {
                'title': 'Tesla Adds Bitcoin to Corporate Treasury',
                'content': 'Tesla has announced the addition of $1.5 billion worth of Bitcoin to its corporate treasury. CEO Elon Musk stated this is part of the company\'s long-term strategy for digital assets.',
                'source': 'CoinTelegraph',
                'timestamp': datetime.now(),
                'url': 'https://cointelegraph.com/tesla-bitcoin'
            },
            {
                'title': 'Coinbase Lists New AI Token with 50x Potential',
                'content': 'Coinbase has announced the listing of a new AI-focused cryptocurrency that experts predict could see 50x returns. The token focuses on decentralized AI computing.',
                'source': 'Decrypt',
                'timestamp': datetime.now(),
                'url': 'https://decrypt.co/coinbase-ai-token'
            }
        ]
    
    def _process_news_item(self, news_item: Dict) -> Optional[NewsEvent]:
        """Process a news item and extract trading signals"""
        try:
            title = news_item['title'].lower()
            content = news_item['content'].lower()
            
            # Extract symbols mentioned
            symbols = self._extract_symbols(title + ' ' + content)
            
            # Analyze sentiment
            sentiment = self._analyze_sentiment(title + ' ' + content)
            
            # Calculate impact score
            impact_score = self._calculate_impact_score(title, content, sentiment)
            
            # Generate trading signal
            trading_signal = self._generate_trading_signal(sentiment, impact_score, symbols)
            
            # Create news event
            event = NewsEvent(
                title=news_item['title'],
                content=news_item['content'],
                source=news_item['source'],
                timestamp=news_item['timestamp'],
                symbols=symbols,
                sentiment=sentiment,
                impact_score=impact_score,
                trading_signal=trading_signal
            )
            
            return event
            
        except Exception as e:
            self.logger.error(f"News processing failed: {e}")
            return None
    
    def _extract_symbols(self, text: str) -> List[str]:
        """Extract cryptocurrency symbols from text"""
        try:
            symbols = []
            
            # Common symbol patterns
            symbol_patterns = [
                r'\b(btc|bitcoin)\b',
                r'\b(eth|ethereum)\b',
                r'\b(sol|solana)\b',
                r'\b(doge|dogecoin)\b',
                r'\b(ada|cardano)\b',
                r'\b(dot|polkadot)\b',
                r'\b(avax|avalanche)\b',
                r'\b(link|chainlink)\b',
                r'\b(atom|cosmos)\b',
                r'\b(matic|polygon)\b'
            ]
            
            for pattern in symbol_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    symbol = matches[0].upper()
                    if symbol == 'BTC':
                        symbols.append('BTC-USDT')
                    elif symbol == 'ETH':
                        symbols.append('ETH-USDT')
                    elif symbol == 'SOL':
                        symbols.append('SOL-USDT')
                    elif symbol == 'DOGE':
                        symbols.append('DOGE-USDT')
                    # Add more mappings as needed
            
            return list(set(symbols))  # Remove duplicates
            
        except Exception as e:
            self.logger.error(f"Symbol extraction failed: {e}")
            return []
    
    def _analyze_sentiment(self, text: str) -> str:
        """Analyze sentiment of news text"""
        try:
            positive_count = sum(1 for keyword in self.positive_keywords if keyword in text)
            negative_count = sum(1 for keyword in self.negative_keywords if keyword in text)
            
            # Check for high-impact entities
            entity_boost = 0
            for entity in self.high_impact_entities:
                if entity in text:
                    entity_boost += 1
            
            # Calculate sentiment
            if positive_count > negative_count + entity_boost:
                return 'POSITIVE'
            elif negative_count > positive_count:
                return 'NEGATIVE'
            else:
                return 'NEUTRAL'
                
        except Exception as e:
            self.logger.error(f"Sentiment analysis failed: {e}")
            return 'NEUTRAL'
    
    def _calculate_impact_score(self, title: str, content: str, sentiment: str) -> float:
        """Calculate impact score for news event"""
        try:
            score = 0.0
            
            # Base sentiment score
            if sentiment == 'POSITIVE':
                score += 0.3
            elif sentiment == 'NEGATIVE':
                score += 0.4  # Negative news often has higher impact
            
            # Keyword impact
            high_impact_keywords = ['investment', 'partnership', 'listing', 'hack', 'regulation']
            for keyword in high_impact_keywords:
                if keyword in title.lower():
                    score += 0.2
                if keyword in content.lower():
                    score += 0.1
            
            # Entity impact
            for entity in self.high_impact_entities:
                if entity in title.lower():
                    score += 0.3
                if entity in content.lower():
                    score += 0.2
            
            # Title impact (titles are more important)
            title_words = len(title.split())
            if title_words > 10:  # Longer titles often more descriptive
                score += 0.1
            
            # Numerical impact (dollar amounts, percentages)
            money_pattern = r'\$[\d,]+(?:\.\d+)?[kmbt]?'
            if re.search(money_pattern, title, re.IGNORECASE):
                score += 0.2
            
            percentage_pattern = r'\d+%|\d+x|\d+x'
            if re.search(percentage_pattern, title, re.IGNORECASE):
                score += 0.1
            
            return min(1.0, score)  # Cap at 1.0
            
        except Exception as e:
            self.logger.error(f"Impact score calculation failed: {e}")
            return 0.5
    
    def _generate_trading_signal(self, sentiment: str, impact_score: float, symbols: List[str]) -> str:
        """Generate trading signal based on news"""
        try:
            if not symbols:
                return 'HOLD'
            
            if impact_score < 0.6:
                return 'HOLD'
            
            if sentiment == 'POSITIVE':
                return 'BUY'
            elif sentiment == 'NEGATIVE':
                return 'SELL'
            else:
                return 'HOLD'
                
        except Exception as e:
            self.logger.error(f"Signal generation failed: {e}")
            return 'HOLD'
    
    def get_symbol_sentiment(self, symbol: str, hours: int = 24) -> Dict:
        """Get sentiment summary for a symbol"""
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours)
            
            recent_events = [
                event for event in self.news_history
                if symbol in event.symbols and event.timestamp > cutoff_time
            ]
            
            if not recent_events:
                return {'sentiment': 'NEUTRAL', 'score': 0.5, 'events': 0}
            
            # Calculate weighted sentiment
            total_score = 0
            total_weight = 0
            
            for event in recent_events:
                weight = event.impact_score
                if event.sentiment == 'POSITIVE':
                    score = 0.8
                elif event.sentiment == 'NEGATIVE':
                    score = 0.2
                else:
                    score = 0.5
                
                total_score += score * weight
                total_weight += weight
            
            avg_score = total_score / total_weight if total_weight > 0 else 0.5
            
            return {
                'sentiment': 'POSITIVE' if avg_score > 0.6 else 'NEGATIVE' if avg_score < 0.4 else 'NEUTRAL',
                'score': avg_score,
                'events': len(recent_events),
                'high_impact_events': len([e for e in recent_events if e.impact_score > 0.8])
            }
            
        except Exception as e:
            self.logger.error(f"Symbol sentiment calculation failed: {e}")
            return {'sentiment': 'NEUTRAL', 'score': 0.5, 'events': 0}

def main():
    """Main function for news monitoring"""
    try:
        # Initialize news monitor
        monitor = NewsMonitor()
        
        logging.info("📰 News Monitor started")
        
        while True:
            try:
                # Monitor news
                events = monitor.monitor_news()
                
                for event in events:
                    logging.info(f"📈 NEWS EVENT: {event.title}")
                    logging.info(f"   - Source: {event.source}")
                    logging.info(f"   - Symbols: {event.symbols}")
                    logging.info(f"   - Sentiment: {event.sentiment}")
                    logging.info(f"   - Impact: {event.impact_score:.2f}")
                    logging.info(f"   - Signal: {event.trading_signal}")
                    
                    # Check for high-impact events
                    if event.impact_score > 0.8:
                        logging.warning(f"🚨 HIGH IMPACT NEWS: {event.title}")
                        logging.warning(f"   - Trading Signal: {event.trading_signal}")
                        logging.warning(f"   - Affected Symbols: {event.symbols}")
                
                # Wait before next check
                time.sleep(300)  # 5 minutes
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                logging.error(f"News monitoring error: {e}")
                time.sleep(60)
    
    except Exception as e:
        logging.error(f"News monitor failed: {e}")

if __name__ == "__main__":
    main()
