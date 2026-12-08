"""
Stock pools used by analog_pooled.py and vol_pooled.py.

TOP_100: the 100 largest companies in the S&P 500 by index weight on 8 Dec 2026
(source: slickcharts.com/sp500). Alphabet's second share class (GOOG) is left out
so the company isn't counted twice; #101 Newmont takes its place.
Sectors use Yahoo Finance's naming.

POOL_20: the original 20-stock pool used for the results in the README.

Note: using TODAY's largest companies for the past 10 years adds "survivorship
bias" - we only look at companies that ended up big. That matters a lot for
predicting direction, much less for predicting volatility.
"""

POOL_20 = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "GOOGL": "Communication Services", "META": "Communication Services",
    "AMZN": "Consumer Cyclical", "TSLA": "Consumer Cyclical",
    "PG": "Consumer Defensive", "KO": "Consumer Defensive", "WMT": "Consumer Defensive",
    "JNJ": "Healthcare", "UNH": "Healthcare", "LLY": "Healthcare",
    "JPM": "Financial Services", "V": "Financial Services",
    "XOM": "Energy", "CVX": "Energy",
    "CAT": "Industrials", "NEE": "Utilities", "LIN": "Basic Materials",
}

TOP_100 = {
    # Technology
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology", "AVGO": "Technology",
    "MU": "Technology", "AMD": "Technology", "CSCO": "Technology", "PLTR": "Technology",
    "PANW": "Technology", "INTC": "Technology", "ORCL": "Technology", "CRWD": "Technology",
    "IBM": "Technology", "TXN": "Technology", "AMAT": "Technology", "ANET": "Technology",
    "LRCX": "Technology", "DELL": "Technology", "APH": "Technology", "KLAC": "Technology",
    "QCOM": "Technology", "ADI": "Technology", "ACN": "Technology", "CRM": "Technology",
    "MRVL": "Technology", "APP": "Technology", "UBER": "Technology", "FTNT": "Technology",
    "STX": "Technology",
    # Communication Services
    "GOOGL": "Communication Services", "META": "Communication Services",
    "NFLX": "Communication Services", "DIS": "Communication Services",
    "VZ": "Communication Services", "TMUS": "Communication Services",
    "T": "Communication Services",
    # Consumer Cyclical
    "AMZN": "Consumer Cyclical", "TSLA": "Consumer Cyclical", "HD": "Consumer Cyclical",
    "MCD": "Consumer Cyclical", "TJX": "Consumer Cyclical", "LOW": "Consumer Cyclical",
    "SBUX": "Consumer Cyclical",
    # Consumer Defensive
    "WMT": "Consumer Defensive", "COST": "Consumer Defensive", "KO": "Consumer Defensive",
    "PG": "Consumer Defensive", "PM": "Consumer Defensive", "PEP": "Consumer Defensive",
    "MO": "Consumer Defensive",
    # Healthcare
    "LLY": "Healthcare", "JNJ": "Healthcare", "ABBV": "Healthcare", "MRK": "Healthcare",
    "UNH": "Healthcare", "TMO": "Healthcare", "AMGN": "Healthcare", "GILD": "Healthcare",
    "ABT": "Healthcare", "DHR": "Healthcare", "PFE": "Healthcare", "ISRG": "Healthcare",
    "VRTX": "Healthcare", "BMY": "Healthcare", "MCK": "Healthcare", "SYK": "Healthcare",
    # Financial Services
    "BRK-B": "Financial Services", "JPM": "Financial Services", "V": "Financial Services",
    "MA": "Financial Services", "BAC": "Financial Services", "MS": "Financial Services",
    "WFC": "Financial Services", "GS": "Financial Services", "AXP": "Financial Services",
    "C": "Financial Services", "BLK": "Financial Services", "SCHW": "Financial Services",
    "CB": "Financial Services", "SPGI": "Financial Services", "PGR": "Financial Services",
    # Industrials
    "GE": "Industrials", "RTX": "Industrials", "CAT": "Industrials", "GEV": "Industrials",
    "UNP": "Industrials", "DE": "Industrials", "LMT": "Industrials", "BA": "Industrials",
    "ETN": "Industrials", "ADP": "Industrials", "PH": "Industrials",
    # Energy
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    # Utilities
    "NEE": "Utilities",
    # Real Estate
    "WELL": "Real Estate", "PLD": "Real Estate",
    # Basic Materials
    "LIN": "Basic Materials", "NEM": "Basic Materials",
}

POOLS = {"top100": TOP_100, "20": POOL_20}

assert len(TOP_100) == 100, len(TOP_100)

# Company names, in order of S&P 500 weight (largest first) on 8 Dec 2026
NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMZN": "Amazon.com",
    "GOOGL": "Alphabet (Class A)", "META": "Meta Platforms", "AVGO": "Broadcom", "TSLA": "Tesla",
    "LLY": "Eli Lilly", "BRK-B": "Berkshire Hathaway (Class B)", "WMT": "Walmart",
    "JPM": "JPMorgan Chase", "V": "Visa", "MU": "Micron Technology", "AMD": "Advanced Micro Devices",
    "XOM": "Exxon Mobil", "JNJ": "Johnson & Johnson", "MA": "Mastercard", "ABBV": "AbbVie",
    "COST": "Costco Wholesale", "CSCO": "Cisco Systems", "PLTR": "Palantir Technologies",
    "CVX": "Chevron", "KO": "Coca-Cola", "PG": "Procter & Gamble", "PANW": "Palo Alto Networks",
    "MRK": "Merck & Co.", "HD": "Home Depot", "GE": "GE Aerospace", "UNH": "UnitedHealth Group",
    "BAC": "Bank of America", "INTC": "Intel", "ORCL": "Oracle", "PM": "Philip Morris International",
    "RTX": "RTX Corporation", "MS": "Morgan Stanley", "TMO": "Thermo Fisher Scientific",
    "AMGN": "Amgen", "CAT": "Caterpillar", "CRWD": "CrowdStrike", "IBM": "IBM",
    "TXN": "Texas Instruments", "AMAT": "Applied Materials", "ANET": "Arista Networks",
    "NFLX": "Netflix", "LRCX": "Lam Research", "WFC": "Wells Fargo", "LIN": "Linde",
    "GS": "Goldman Sachs", "DIS": "Walt Disney", "GILD": "Gilead Sciences", "DELL": "Dell Technologies",
    "AXP": "American Express", "MCD": "McDonald's", "VZ": "Verizon", "GEV": "GE Vernova",
    "C": "Citigroup", "APH": "Amphenol", "PEP": "PepsiCo", "WELL": "Welltower",
    "KLAC": "KLA Corporation", "ABT": "Abbott Laboratories", "NEE": "NextEra Energy",
    "UNP": "Union Pacific", "DE": "Deere & Company", "TMUS": "T-Mobile US", "BLK": "BlackRock",
    "QCOM": "Qualcomm", "DHR": "Danaher", "ADI": "Analog Devices", "PFE": "Pfizer",
    "COP": "ConocoPhillips", "SCHW": "Charles Schwab", "TJX": "TJX Companies", "T": "AT&T",
    "ACN": "Accenture", "ISRG": "Intuitive Surgical", "CB": "Chubb", "CRM": "Salesforce",
    "LMT": "Lockheed Martin", "VRTX": "Vertex Pharmaceuticals", "SPGI": "S&P Global",
    "MRVL": "Marvell Technology", "PGR": "Progressive", "BMY": "Bristol-Myers Squibb",
    "MO": "Altria", "BA": "Boeing", "LOW": "Lowe's", "APP": "AppLovin", "ETN": "Eaton",
    "UBER": "Uber Technologies", "ADP": "Automatic Data Processing", "FTNT": "Fortinet",
    "SBUX": "Starbucks", "MCK": "McKesson", "PLD": "Prologis", "PH": "Parker-Hannifin",
    "SYK": "Stryker", "STX": "Seagate Technology", "NEM": "Newmont",
}

assert set(NAMES) == set(TOP_100), set(NAMES) ^ set(TOP_100)
