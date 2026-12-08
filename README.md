# Stock Volatility Forecast

This project started as an attempt to predict whether a stock's price will go up or down by finding moments in the past that looked like today. After testing several versions honestly, on data from 2023–2026 that the models never trained on, the answer was clear: chart patterns could not predict direction for large US stocks any better than guessing. What they *could* predict was how much a stock is likely to move. The final model forecasts a stock's volatility over the next month for the 100 largest S&P 500 companies. It labels the month as Lower, Neutral or Higher than the stock's normal level and gives an expected price range, and on unseen data it beat standard forecasting methods.

The app lets you pick any of the 100 stocks and see its volatility forecast compared with its normal level, its latest closing price, the expected one-month move, and a short explanation based on the most similar past setups across all 100 stocks. It uses free price data from Yahoo Finance. This is an educational project and is not financial advice.

**Try the app:** [App](https://stockvolatilityforecasting.streamlit.app/)

**View the code:** [vol_pooled.py](https://github.com/angaddc/stock_volatility_forecast/)
