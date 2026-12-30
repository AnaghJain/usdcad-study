"""Download the three Alpha Vantage files into data/.

Needs a key in the ALPHAVANTAGE_API_KEY environment variable. Never write the key in a file.
"""
import os
import time
import urllib.parse
import urllib.request

FILES = {
    "usdcad": {"function": "FX_DAILY", "from_symbol": "USD", "to_symbol": "CAD", "outputsize": "full"},
    "wti_oil": {"function": "WTI", "interval": "daily"},
    "us_2y_yield": {"function": "TREASURY_YIELD", "interval": "daily", "maturity": "2year"},
}


def check_csv(text, name):
    """Alpha Vantage sends limits and errors as normal text, so check before saving."""
    if not text.startswith("timestamp,"):
        raise SystemExit(f"{name}: Alpha Vantage did not send a table. It said:\n{text[:300]}")
    return text


def main():
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        raise SystemExit("Set ALPHAVANTAGE_API_KEY first (see README).")
    os.makedirs("data", exist_ok=True)
    for name, params in FILES.items():
        query = urllib.parse.urlencode({**params, "datatype": "csv", "apikey": key})
        with urllib.request.urlopen(f"https://www.alphavantage.co/query?{query}", timeout=60) as r:
            text = check_csv(r.read().decode(), name)
        with open(f"data/{name}.csv", "w") as f:
            f.write(text)
        print("saved", name)
        time.sleep(2)          # the free plan limits how fast you can ask


if __name__ == "__main__":
    main()
