# USD/CAD: do oil and US interest rates predict tomorrow's move?

**Question:** do oil prices and US interest rates help predict tomorrow's USD/CAD move, after trading costs?

**Result:** no. Oil helps explain USD/CAD's move on the *same* day, but no model here beat guessing "no change" for the *next* day. Only US rates were tested, and a very small effect could be missed.

- **USD/CAD:** how many Canadian dollars one US dollar buys.
- **R²:** the share of the moves a model explains. Below zero means it did worse than guessing "no change".
- **Sharpe:** yearly return divided by yearly risk. Below zero means it lost money.

<img src="results.png" width="480" alt="Bar chart of the share of USD/CAD's daily move explained. Same day, in sample: 11.6%. Next day, in sample: 0.0%. Next day on unseen years: linear model -0.9%, boosted trees about -1.6%.">

## Numbers

Daily data from 28 November 2007 to 22 December 2026 (4,697 usable days). Each year from 2013 to 2026 was predicted by models trained only on earlier data: 3,466 predictions.

**Same day:** oil and the US 2-year yield explain 11.6% of the move in sample. Oil alone explains 11.5%. The share fell from 24% in 2007-2012 to 7% in 2020-2026.

**Test A: next-day accuracy** (1 bp = 0.01%, lower error is better)

| Prediction | Typical error (RMSE) | R² on training days | R² on unseen days |
|---|---|---|---|
| No change (baseline) | 42.58 bp | n/a | 0 |
| Linear (ridge) | 42.77 bp | 0.40% | -0.92% |
| Boosted trees | about 42.9 bp | about 4.3% | about -1.6% |

**Test B: trading** the predicted direction each day, paying 1 bp per unit bought or sold

- **Linear:** -8.6% before costs and -33.5% after. Sharpe after costs is -0.36 (95% range -0.88 to 0.14).
- **Boosted trees:** always negative after costs, from about -21% to -76% in 30 reruns. Nudging the inputs by a billionth is enough to change the total, so no single figure is meaningful.

Totals are sums of daily returns, not compounded.

**Could this test have found a signal?** An oil signal of known size was hidden in scrambled data, and the linear test was run 200 times per size:

| Share of the move the signal explains | 0% | 0.25% | 0.5% | 1% | 2% |
|---|---|---|---|---|---|
| Times the test beat "no change" | 1% | 13% | 42% | 85% | 100% |

So it would catch a steady signal of 1% or more most of the time, but often miss a smaller one. A signal that comes and goes would be harder to find. With no signal at all, a score of -0.92% or lower came up in 32% of runs, so the real score looks like noise.

## Conclusion

I wanted to know if oil and US interest rates could tell me where USD/CAD goes tomorrow. They couldn't. Oil explained about 11.5% of the move on the same day, but almost none of the next day's. No model beat simply guessing "no change", and both lost money after costs.

My best explanation is that traders react to oil news straight away, so by the end of the day it's already in the price. I didn't test that part directly. The study could also miss a very small effect, and it leaves out Canada's own interest rate, so that's what I'd add next.

## Limits

- **Canada's interest rate is not included.** Set `USE_CANADA = True` in the notebook to download it and use the Canada-US gap. The results will then change.
- **Closing times may not match.** The provider does not say when its USD/CAD day ends, and the official oil price is published days late. With all inputs one day older, or oil and rates six days older, both models still scored worse than "no change".
- **Trades are assumed to fill at the same close that gives the signal**, which is optimistic.
- Days without a signal are held flat, which adds some trading costs. Overnight interest is ignored, and the 1 bp cost is an assumption.
- The $10 cap on daily oil moves was chosen knowing about the April 2020 crash.

## Run it

You need Python and an [Alpha Vantage](https://www.alphavantage.co/support/#api-key) API key. The full USD/CAD history may need a paid plan. On a Mac, in the project folder:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ALPHAVANTAGE_API_KEY="your key"
python get_data.py
jupyter notebook usdcad.ipynb
```

Then choose Run > Run All Cells, which takes a few minutes. Your numbers will not match exactly: Alpha Vantage sent the latest 5,000 days of USD/CAD when checked on 31 December 2026, so the first day moves forward over time. In a rerun that day, cut to the same 22 December end date, the linear model's total after costs was about -36% instead of -33.5%, with the same conclusion. The tests (`pytest`) use made-up prices and need no key.

`study.py` holds the main functions, `charts.py` the charts and `test_study.py` the tests, including checks that no future data is used.

## Data

USD/CAD, WTI oil and the US 2-year yield come from Alpha Vantage. The optional Canadian yield comes from the Bank of Canada. The data is not included, because the providers' terms may limit republishing.

---

Code and write-up drafted with AI (Claude).
