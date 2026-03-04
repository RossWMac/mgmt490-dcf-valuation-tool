# 📈 DCF Corporate Valuation Tool

**MGMT 490 — Project 1**

An interactive **Discounted Cash Flow (DCF) valuation tool** built with Python and Streamlit. Enter any stock ticker to retrieve live financial data, compute an intrinsic value estimate, and explore a sensitivity analysis across key assumptions.

---

## Features

- 🔍 **Live financial data** — revenue, EBITDA, FCF, debt, cash, beta via Yahoo Finance (no API key required)
- ⚙️ **Adjustable assumptions** — WACC, FCF growth rate, terminal value method, margin of safety
- 💰 **Key valuation outputs** — Enterprise Value, Equity Value, Intrinsic Value per Share, Upside/Downside
- 📊 **FCF projection chart** — visualizes projected and present-value cash flows over 5 or 10 years
- 🔥 **Sensitivity analysis** — color-coded heatmap showing how intrinsic value changes across WACC × terminal growth rate ranges

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate      # Mac / Linux
# .venv\Scripts\activate       # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## Project Structure

```
├── app.py             # Streamlit web UI
├── data_fetcher.py    # Pulls live data from Yahoo Finance
├── dcf_engine.py      # DCF model: WACC, FCF projections, terminal value
├── sensitivity.py     # Sensitivity grid + heatmap
├── requirements.txt   # Python dependencies
└── .gitignore
```

---

## DCF Model Overview

| Formula | Description |
|---|---|
| `Re = Rf + β × ERP` | Cost of Equity (CAPM) |
| `WACC = (E/V)·Re + (D/V)·Rd·(1−T)` | Weighted Average Cost of Capital |
| `TV = FCF_N × (1+g) / (WACC−g)` | Terminal Value (Gordon Growth) |
| `TV = EBITDA × EV/EBITDA` | Terminal Value (Exit Multiple) |
| `EV = Σ PV(FCFs) + PV(TV)` | Enterprise Value |
| `Equity Value = EV − Net Debt` | Bridge from EV to equity |

---

## Dependencies

- [Streamlit](https://streamlit.io/) — web UI
- [yfinance](https://github.com/ranaroussi/yfinance) — financial data
- [Plotly](https://plotly.com/) — interactive charts
- [Seaborn](https://seaborn.pydata.org/) / [Matplotlib](https://matplotlib.org/) — sensitivity heatmap
- [pandas](https://pandas.pydata.org/) / [NumPy](https://numpy.org/) — data processing

---

> **Disclaimer:** This tool is for educational purposes only and does not constitute investment advice.
