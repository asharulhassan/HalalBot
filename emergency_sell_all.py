#!/usr/bin/env python3
"""
Emergency script to cancel all orders and market sell all positions
Excludes LINEA and ASP (keeps them for testing)
"""

import ccxt
import os
import time
import logging
from decimal import Decimal

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler('logs/emergency_sell.log'),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# Coins to KEEP (not sell)
KEEP_COINS = ['LINEA', 'ASP']

def emergency_sell_all():
    """Cancel all orders and market sell all positions except keep coins"""
    
    # Initialize exchange
    try:
        ex = ccxt.okx({
            'apiKey': os.environ['OKX_API_KEY'],
            'secret': os.environ['OKX_API_SECRET'],
            'password': os.environ['OKX_API_PASSPHRASE'],
            'sandbox': False,
            'enableRateLimit': True,
        })
        log.info("Exchange initialized successfully")
    except Exception as e:
        log.error("Failed to initialize exchange: %s", e)
        return
    
    log.info("=== EMERGENCY SELL ALL STARTED ===")
    log.info("Keeping coins: %s", KEEP_COINS)
    
    # Step 1: Cancel all open orders
    log.info("Step 1: Cancelling all open orders...")
    try:
        open_orders = ex.fetch_open_orders()
        log.info("Found %d open orders to cancel", len(open_orders))
        
        for order in open_orders:
            try:
                ex.cancel_order(order['id'], order['symbol'])
                log.info("Cancelled order %s for %s", order['id'], order['symbol'])
            except Exception as e:
                log.warning("Failed to cancel order %s: %s", order['id'], e)
        
        log.info("All orders cancelled")
        
    except Exception as e:
        log.error("Failed to cancel orders: %s", e)
    
    # Step 2: Get all balances
    log.info("Step 2: Checking balances...")
    try:
        balance = ex.fetch_balance()
        free_balances = balance.get('free', {})
        
        # Find all coins with non-zero balances
        coins_to_sell = []
        for coin, amount in free_balances.items():
            if amount > 0 and coin != 'USDT':  # Don't sell USDT
                # Check if we should keep this coin
                should_keep = any(keep_coin in coin.upper() for keep_coin in KEEP_COINS)
                if not should_keep:
                    coins_to_sell.append((coin, amount))
        
        log.info("Found %d coins to sell: %s", len(coins_to_sell), [f"{coin}: {amount}" for coin, amount in coins_to_sell])
        
    except Exception as e:
        log.error("Failed to fetch balances: %s", e)
        return
    
    # Step 3: Market sell all positions
    log.info("Step 3: Market selling all positions...")
    
    for coin, amount in coins_to_sell:
        try:
            # Create symbol (assuming USDT pair)
            symbol = f"{coin}/USDT"
            
            # Check if symbol exists
            try:
                market = ex.market(symbol)
            except:
                log.warning("Symbol %s not found, skipping", symbol)
                continue
            
            # Check minimum amount
            min_amount = market.get('limits', {}).get('amount', {}).get('min', 0)
            if amount < min_amount:
                log.info("Amount %s for %s below minimum %s, skipping", amount, symbol, min_amount)
                continue
            
            # Market sell
            log.info("Market selling %s %s @ %s", amount, coin, symbol)
            order = ex.create_market_sell_order(symbol, amount)
            
            if order:
                log.info("✅ Sold %s: %s %s", symbol, amount, coin)
            else:
                log.warning("❌ Failed to sell %s", symbol)
                
        except Exception as e:
            log.error("Failed to sell %s: %s", coin, e)
        
        # Small delay to avoid rate limits
        time.sleep(0.5)
    
    # Step 4: Final balance check
    log.info("Step 4: Final balance check...")
    try:
        balance = ex.fetch_balance()
        free_balances = balance.get('free', {})
        
        log.info("Final balances:")
        for coin, amount in free_balances.items():
            if amount > 0:
                log.info("  %s: %s", coin, amount)
                
    except Exception as e:
        log.error("Failed to fetch final balances: %s", e)
    
    log.info("=== EMERGENCY SELL ALL COMPLETED ===")

if __name__ == "__main__":
    emergency_sell_all()
