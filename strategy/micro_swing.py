import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from logger import logger
import pandas as pd
import pandas_ta as ta

from datetime import datetime

class MicroSwingStrategy:
    def __init__(self, broker, config):
        self.broker = broker
        self.config = config
        self.nifty50_symbol = self.config['nifty50_symbol']

        logger.info("MicroSwingStrategy initialized")

        # Download instruments data for NFO
        self.broker.download_instruments()
        self.instruments_df = self.broker.get_instruments()
        self.nfo_instruments = self.instruments_df[self.instruments_df['exchange'] == 'NFO']

        self.fno_stocks = self._get_fno_stocks()

        logger.info(f"Analyzing {len(self.fno_stocks)} F&O stock futures.")

    def _get_fno_stocks(self):
        # Filter for stock futures
        futures = self.nfo_instruments[self.nfo_instruments['instrument_type'] == 'FUT']

        # Get unique underlying stock names
        underlying_stocks = futures['name'].unique()

        fno_stocks = {}
        today = datetime.now().date()

        for stock in underlying_stocks:
            stock_futures = futures[futures['name'] == stock]

            # Find the future with the nearest expiry
            stock_futures['expiry_date'] = pd.to_datetime(stock_futures['expiry']).dt.date
            stock_futures = stock_futures[stock_futures['expiry_date'] >= today]

            if not stock_futures.empty:
                nearest_future = stock_futures.sort_values(by='expiry_date').iloc[0]
                fno_stocks[stock] = nearest_future['tradingsymbol']

        return fno_stocks

    def run(self):
        logger.info("Running MicroSwingStrategy analysis...")

        from datetime import datetime, timedelta

        # 1. Calculate date range for historical data
        to_date = datetime.now()
        from_date = to_date - timedelta(days=self.config['historical_data_period_days'])

        historical_data = {}

        # 2. Fetch historical data for NIFTY 50
        try:
            nifty_instrument = self.instruments_df[self.instruments_df['tradingsymbol'] == 'NIFTY 50'].iloc[0]
            nifty_token = nifty_instrument['instrument_token']

            logger.info(f"Fetching historical data for NIFTY 50 (Token: {nifty_token})")
            nifty_data = self.broker.kite.historical_data(nifty_token, from_date, to_date, "5minute", oi=True)
            historical_data['NIFTY 50'] = pd.DataFrame(nifty_data)
            logger.info(f"Fetched {len(nifty_data)} records for NIFTY 50.")

        except Exception as e:
            logger.error(f"Error fetching historical data for NIFTY 50: {e}")

        # 3. Fetch historical data for F&O stocks
        for stock, tradingsymbol in self.fno_stocks.items():
            try:
                instrument = self.nfo_instruments[self.nfo_instruments['tradingsymbol'] == tradingsymbol].iloc[0]
                instrument_token = instrument['instrument_token']

                logger.info(f"Fetching historical data for {stock} ({tradingsymbol}) (Token: {instrument_token})")
                stock_data = self.broker.kite.historical_data(instrument_token, from_date, to_date, "5minute", oi=True)

                if stock_data:
                    historical_data[stock] = pd.DataFrame(stock_data)
                    logger.info(f"Fetched {len(stock_data)} records for {stock}.")
                else:
                    logger.warning(f"No historical data found for {stock}.")

            except Exception as e:
                logger.error(f"Error fetching historical data for {stock}: {e}")

        # In the next step, I will use this historical_data dictionary for analysis.
        if not historical_data:
            logger.error("No historical data fetched. Exiting analysis.")
            return

        analysis_results = self._analyze_data(historical_data)

        # For now, just log the analysis results
        for stock, analysis in analysis_results.items():
            logger.info(f"Analysis for {stock}:\n{analysis.tail()}")

        market_sentiment = self._get_market_sentiment(analysis_results)
        bullish_stocks, bearish_stocks = self._select_stocks(analysis_results, market_sentiment)

        print("\n" + "="*50)
        print("Micro-swing Trading Analysis Results")
        print("="*50)
        print(f"Top {self.config['top_n']} Bullish Stocks: {bullish_stocks}")
        print(f"Top {self.config['top_n']} Bearish Stocks: {bearish_stocks}")
        print("="*50)

        logger.info(f"Top {self.config['top_n']} Bullish Stocks: {bullish_stocks}")
        logger.info(f"Top {self.config['top_n']} Bearish Stocks: {bearish_stocks}")

        logger.info("MicroSwingStrategy analysis finished.")

    def _get_market_sentiment(self, analysis_results):
        if 'NIFTY 50' not in analysis_results or analysis_results['NIFTY 50'].empty:
            logger.warning("NIFTY 50 data not available. Market sentiment will be neutral.")
            return 'NEUTRAL'

        nifty_df = analysis_results['NIFTY 50']
        latest_nifty = nifty_df.iloc[-1]

        if latest_nifty['close'] > latest_nifty['SMA_20']:
            logger.info("Market sentiment is Bullish.")
            return 'BULLISH'
        elif latest_nifty['close'] < latest_nifty['SMA_20']:
            logger.info("Market sentiment is Bearish.")
            return 'BEARISH'
        else:
            logger.info("Market sentiment is Neutral.")
            return 'NEUTRAL'

    def _select_stocks(self, analysis_results, market_sentiment):
        scores = []
        for stock, df in analysis_results.items():
            if stock == 'NIFTY 50' or df.empty or len(df) < 2:
                continue

            latest = df.iloc[-1]

            # Scoring logic with weights
            bullish_score = 0
            if latest['close'] > latest['SMA_20']: bullish_score += 1
            if latest['close'] > latest['EMA_20']: bullish_score += 1
            if latest['RSI_14'] > 60: bullish_score += 2 # Strong RSI
            elif latest['RSI_14'] > 50: bullish_score += 1
            if latest['MACD_12_26_9'] > latest['MACDs_12_26_9']: bullish_score += 2 # MACD Crossover
            if latest['volume_spike']: bullish_score += 1
            if latest['oi_change'] > 0 and latest['close'] > df.iloc[-2]['close']: bullish_score += 2 # OI confirmation

            bearish_score = 0
            if latest['close'] < latest['SMA_20']: bearish_score += 1
            if latest['close'] < latest['EMA_20']: bearish_score += 1
            if latest['RSI_14'] < 40: bearish_score += 2 # Strong RSI
            elif latest['RSI_14'] < 50: bearish_score += 1
            if latest['MACD_12_26_9'] < latest['MACDs_12_26_9']: bearish_score += 2 # MACD Crossover
            if latest['volume_spike']: bearish_score += 1
            if latest['oi_change'] > 0 and latest['close'] < df.iloc[-2]['close']: bearish_score += 2 # OI confirmation

            # Adjust scores based on market sentiment
            if market_sentiment == 'BULLISH':
                bullish_score *= 1.5
            elif market_sentiment == 'BEARISH':
                bearish_score *= 1.5

            scores.append({'stock': stock, 'bullish_score': bullish_score, 'bearish_score': bearish_score})

        # Sort by scores
        bullish_df = pd.DataFrame(scores).sort_values(by='bullish_score', ascending=False)
        bearish_df = pd.DataFrame(scores).sort_values(by='bearish_score', ascending=False)

        # Select top N
        top_bullish = bullish_df.head(self.config['top_n'])['stock'].tolist()
        top_bearish = bearish_df.head(self.config['top_n'])['stock'].tolist()

        return top_bullish, top_bearish

    def _analyze_data(self, historical_data):
        analysis_results = {}
        for stock, df in historical_data.items():
            if df.empty:
                continue

            # Calculate technical indicators using pandas_ta
            df.ta.sma(length=20, append=True)
            df.ta.ema(length=20, append=True)
            df.ta.rsi(length=14, append=True)
            df.ta.macd(fast=12, slow=26, signal=9, append=True)
            df.ta.bbands(length=20, std=2, append=True)

            # Volume Analysis
            df['volume_sma_20'] = df['volume'].rolling(window=20).mean()
            df['volume_spike'] = df['volume'] > (df['volume_sma_20'] * 2) # Spike is 2x average

            # Open Interest Analysis
            df['oi_change'] = df['oi'].diff()

            analysis_results[stock] = df

        return analysis_results


if __name__ == "__main__":
    import time
    import yaml
    import sys
    import argparse
    from brokers.zerodha import ZerodhaBroker
    from logger import logger
    from apscheduler.schedulers.blocking import BlockingScheduler

    config_file = os.path.join(os.path.dirname(__file__), "configs/micro_swing.yml")
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)['default']

    # Initialize broker
    if os.getenv("BROKER_TOTP_ENABLE") == "true":
        logger.info("Using TOTP login flow")
        broker = ZerodhaBroker(without_totp=False)
    else:
        logger.info("Using normal login flow")
        broker = ZerodhaBroker(without_totp=True)

    # Initialize strategy
    strategy = MicroSwingStrategy(broker, config)

    # Schedule the strategy to run every 5 minutes.
    scheduler = BlockingScheduler(timezone='Asia/Kolkata')
    scheduler.add_job(strategy.run, 'interval', minutes=5)

    print("Strategy scheduled to run every 5 minutes. Press Ctrl+C to exit.")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        pass
