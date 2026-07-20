# Quantitative Investment Strategies using Supervised Learning

Two independent applications of supervised machine learning to investment decisions, using live market data pulled via `yfinance`.

## 1. Systematic Asset Allocation

A multi-label `RandomForestClassifier` predicts, month by month, which of four asset classes (SPY — equities, GLD — gold, TLT — bonds, UUP — dollar) will be among the top performers, based on historical returns and momentum. Predictions are converted into monthly portfolio allocations and backtested from 2015–2023.

**Results:** the model reached 80% validation accuracy at picking the top-performing assets, but the resulting portfolio returned ~124% cumulatively — ahead of TLT (93%) and UUP (116%), but behind GLD (168%) and SPY (269%). The honest takeaway: correct predictions didn't fully translate into returns, since splitting allocation across two assets each month smooths out gains when one asset (SPY) dominates. This tension between classification accuracy and portfolio performance is discussed in the notebook.

## 2. Systematic Trading with Technical Indicators

A `RandomForestClassifier` (tuned via `GridSearchCV`) generates Buy/Hold/Sell signals for AAPL (2018–2024) from technical indicators — Vortex, Williams %R, Keltner Channels, RSI, MACD, volume moving average.

**Results on the test period:**
- Strategy return: **59.25%** vs. **34.58%** for buy-and-hold AAPL
- Max drawdown: **-21.98%**
- Annualized Sharpe ratio: **1.46**
- Classification accuracy: **39%** — the model struggled with the "Hold" class (never predicted) and had low recall for "Buy" (23%), leaning heavily toward "Sell" predictions

The strategy beat its benchmark with a strong risk-adjusted return despite an imperfect classifier — the notebook's conclusion digs into why (class imbalance, threshold tuning, the case for time-series-aware cross-validation) as next steps.

## Tech Stack

- Python 3
- pandas, numpy — data manipulation
- scikit-learn — classification models, `GridSearchCV`
- ta — technical indicators
- matplotlib, seaborn — visualization
- yfinance — market data

## Getting Started

```bash
pip install -r requirements.txt
jupyter notebook quantitative_invest.ipynb
```

Both notebooks download data live from Yahoo Finance on each run — no local data files needed.

## License

MIT — see [LICENSE](LICENSE).

---
> Developed as part of the "Introdução à Computação no Mercado Financeiro" course.
