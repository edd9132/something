import argparse
import ast
import itertools
import os
import sys
import time
import warnings
from datetime import datetime, time as dtime

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. GLOBAL CONFIGURATION, HOLIDAY CALENDAR & RISK PARAMETERS
# ==============================================================================
IST = pytz.timezone("Asia/Kolkata")

INITIAL_CAPITAL = 100000.0       # ₹1,00,000 starting capital
RISK_PER_TRADE_PCT = 0.01        # 1% max risk per trade (₹1,000)
LEVERAGE = 1.0                   # 1.0x cash (adjust up to 5.0x for SEBI MIS margin)
ROUND_TRIP_COST_PCT = 0.0005     # ~0.05% NSE intraday STT, brokerage, taxes, stamp duty
SLIPPAGE_PCT = 0.0002            # 0.02% simulated live market-order slippage per leg
MAX_TRADES_PER_DAY = 1           # Max 1 trade per day for strict capital discipline

TRAIN_WINDOW = 20                # Walk-Forward training window (trading days)
TEST_WINDOW = 10                 # Walk-Forward out-of-sample test window (trading days)

# Output File Names
SUMMARY_FILE = "wfo_strategy_comparison_summary.csv"
FORWARD_DAILY_LOG = "live_forward_daily_log.csv"
FORWARD_MONTHLY_LOG = "live_forward_monthly_pnl.csv"

# Official NSE Weekday Trading Holidays (2026 Official + Early 2027 Tentative)
NSE_HOLIDAYS = {
    # 2026 NSE Equity Holidays
    "2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26",
    "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24",
    "2026-12-25",
    # 2027 Tentative Weekday Closures (Update after NSE official circular)
    "2027-01-26", "2027-03-10", "2027-03-22", "2027-03-26", "2027-04-14",
    "2027-04-15", "2027-04-19", "2027-05-17", "2027-06-15", "2027-10-29",
}

# Complete NIFTY 50 Constituent Tickers
NIFTY50_TICKERS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BPCL.NS",
    "BHARTIARTL.NS", "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "ETERNAL.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS",
    "HDFCLIFE.NS", "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS",
    "ITC.NS", "INDUSINDBK.NS", "INFY.NS", "JSWSTEEL.NS", "KOTAKBANK.NS",
    "LT.NS", "M&M.NS", "MARUTI.NS", "NTPC.NS", "NESTLEIND.NS",
    "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SHRIRAMFIN.NS",
    "SBIN.NS", "SUNPHARMA.NS", "TCS.NS", "TATACONSUM.NS", "TMPV.NS",
    "TATASTEEL.NS", "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS"
]

# Self-Evolving Parameter Search Grids
STRATEGY_GRIDS = {
    "ORB_VWAP": {
        "filter_thresh": [1.3, 1.6, 2.0],
        "atr_sl": [0.8, 1.0, 1.2],
        "atr_tp": [1.6, 2.0, 2.5],
    },
    "SUPERTREND_RSI": {
        "filter_thresh": [55,60],
        "atr_sl": [1.0, 1.3],
        "atr_tp": [2.0, 2.5],
    },
    "EMA_VOL_VWAP": {
        "filter_thresh": [1.3, 1.6],
        "atr_sl": [0.8, 1.0],
        "atr_tp": [1.6, 2.2],
    },
}

# ==============================================================================
# 2. NSE HOLIDAY & LIVE EXCHANGE OPEN GUARD
# ==============================================================================
def check_nse_trading_day(today_date):
    """Layer 1: Check weekends and known NSE holiday calendar."""
    if today_date.weekday() >= 5:
        return False, f"Weekend ({today_date.strftime('%A')})"
    date_str = today_date.strftime("%Y-%m-%d")
    if date_str in NSE_HOLIDAYS:
        return False, f"Declared NSE Trading Holiday ({date_str})"
    return True, "Scheduled Trading Day"

def verify_live_nse_candles(today_date):
    """Layer 2: Confirm NSE actually opened by checking benchmark intraday bars."""
    try:
        df = yf.download("RELIANCE.NS", period="2d", interval="15m", progress=False)
        if df.empty:
            return False
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = df.index.tz_convert(IST)
        return (df.index.date == today_date).any()
    except Exception:
        return False
# ==============================================================================
# 3. SHARED TECHNICAL INDICATOR ENGINE
# ==============================================================================
def compute_indicators(df):
    df = df.copy()
    df["Date"] = df.index.date

    # 1. Intraday VWAP (Resets daily)
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["TP_Vol"] = tp * df["Volume"]
    df["VWAP"] = df.groupby("Date")["TP_Vol"].cumsum() / df.groupby("Date")["Volume"].cumsum()

    # 2. ATR (14-period)
    hl = df["High"] - df["Low"]
    hc = np.abs(df["High"] - df["Close"].shift(1))
    lc = np.abs(df["Low"] - df["Close"].shift(1))
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()

    # 3. Relative Volume (20-period)
    df["RVOL"] = df["Volume"] / df["Volume"].rolling(20).mean()

    # 4. 9 EMA & 21 EMA
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

    # 5. RSI (14-period)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # 6. Supertrend (Period=10, Multiplier=3.0)
    atr10 = tr.rolling(10).mean()
    hl2 = (df["High"] + df["Low"]) / 2.0
    upper_b = (hl2 + 3.0 * atr10).values.copy()
    lower_b = (hl2 - 3.0 * atr10).values.copy()
    close_v = df["Close"].values
    st_dir = np.ones(len(df), dtype=int)

    for i in range(1, len(df)):
        if np.isnan(upper_b[i]) or np.isnan(lower_b[i]):
            continue
        if close_v[i - 1] <= upper_b[i - 1]:
            upper_b[i] = min(upper_b[i], upper_b[i - 1])
        if close_v[i - 1] >= lower_b[i - 1]:
            lower_b[i] = max(lower_b[i], lower_b[i - 1])
        if st_dir[i - 1] == 1:
            st_dir[i] = -1 if close_v[i] < lower_b[i] else 1
        else:
            st_dir[i] = 1 if close_v[i] > upper_b[i] else -1

    df["ST_Dir"] = st_dir
    return df

def check_candle_signal(row, prev, orb_high, orb_low, strategy_name, filter_thresh):
    if pd.isna(row["ATR"]) or pd.isna(row["VWAP"]):
        return None

    if strategy_name == "ORB_VWAP" and not pd.isna(row["RVOL"]):
        if row["Close"] > orb_high and row["Close"] > row["VWAP"] and row["RVOL"] >= filter_thresh:
            return ("LONG", float(row["Close"]), float(row["ATR"]))
        elif row["Close"] < orb_low and row["Close"] < row["VWAP"] and row["RVOL"] >= filter_thresh:
            return ("SHORT", float(row["Close"]), float(row["ATR"]))

    elif strategy_name == "SUPERTREND_RSI" and not pd.isna(row["RSI"]):
        if row["ST_Dir"] == 1 and prev["ST_Dir"] == -1 and row["Close"] > row["VWAP"] and row["RSI"] >= filter_thresh:
            return ("LONG", float(row["Close"]), float(row["ATR"]))
        elif row["ST_Dir"] == -1 and prev["ST_Dir"] == 1 and row["Close"] < row["VWAP"] and row["RSI"] <= (100 - filter_thresh):
            return ("SHORT", float(row["Close"]), float(row["ATR"]))

    elif strategy_name == "EMA_VOL_VWAP" and not pd.isna(row["RVOL"]):
        bull_x = (prev["EMA9"] <= prev["EMA21"]) and (row["EMA9"] > row["EMA21"])
        bear_x = (prev["EMA9"] >= prev["EMA21"]) and (row["EMA9"] < row["EMA21"])
        if bull_x and row["Close"] > row["VWAP"] and row["RVOL"] >= filter_thresh:
            return ("LONG", float(row["Close"]), float(row["ATR"]))
        elif bear_x and row["Close"] < row["VWAP"] and row["RVOL"] >= filter_thresh:
            return ("SHORT", float(row["Close"]), float(row["ATR"]))

    return None

def generate_monthly_statement(daily_df, output_csv=None):
    df = daily_df.copy()
    df["Month"] = pd.to_datetime(df["Date"]).dt.to_period("M")

    monthly = df.groupby("Month").agg(
        Trading_Days=("Date", "count"),
        Trades_Taken=("Stock", lambda x: (x != "NO_TRADE").sum()),
        Wins=("Net_PnL", lambda x: (x > 0).sum()),
        Losses=("Net_PnL", lambda x: (x < 0).sum()),
        Gross_PnL=("Gross_PnL", "sum"),
        Charges=("Charges", "sum"),
        Net_PnL=("Net_PnL", "sum"),
        Ending_Capital=("Capital", "last")
    ).reset_index()

    monthly["Gross_PnL"] = monthly["Gross_PnL"].round(2)
    monthly["Charges"] = monthly["Charges"].round(2)
    monthly["Net_PnL"] = monthly["Net_PnL"].round(2)
    monthly["Win_Rate_%"] = np.where(
        monthly["Trades_Taken"] > 0,
        (monthly["Wins"] / monthly["Trades_Taken"] * 100).round(2),
        0.0
    )
    if output_csv:
        monthly.to_csv(output_csv, index=False)
    return monthly
# ==============================================================================
# 4. MODE 1: WALK-FORWARD BACKTEST & MULTI-STRATEGY OPTIMIZER
# ==============================================================================
def get_backtest_day_signal(day_df, strategy_name, filter_thresh):
    if len(day_df) < 10:
        return None
    orb_candle = day_df.between_time("09:15", "09:15")
    if orb_candle.empty:
        return None

    orb_high = float(orb_candle["High"].iloc[0])
    orb_low = float(orb_candle["Low"].iloc[0])
    window = day_df.between_time("09:30", "14:30")

    for i in range(1, len(window)):
        sig = check_candle_signal(window.iloc[i], window.iloc[i - 1], orb_high, orb_low, strategy_name, filter_thresh)
        if sig is not None:
            direction, close_p, atr = sig
            return (window.index[i], direction, close_p, atr)
    return None

def simulate_period(all_data, days_list, strategy_name, params, start_capital):
    capital = start_capital
    logs = []
    f_thresh = params["filter_thresh"]
    sl_mult = params["atr_sl"]
    tp_mult = params["atr_tp"]

    for day in days_list:
        candidates = []
        for ticker, df in all_data.items():
            day_df = df[df["Date"] == day]
            sig = get_backtest_day_signal(day_df, strategy_name, f_thresh)
            if sig is not None:
                entry_time, direction, entry_price, atr = sig
                candidates.append((entry_time, ticker, direction, entry_price, atr))

        candidates.sort(key=lambda x: x[0])

        if not candidates:
            logs.append({
                "Date": day, "Strategy": strategy_name, "Stock": "NO_TRADE",
                "Direction": "-", "Entry_Time": "-", "Entry_Price": 0.0,
                "Exit_Time": "-", "Exit_Price": 0.0, "Exit_Reason": "No Signal",
                "Qty": 0, "Gross_PnL": 0.0, "Charges": 0.0, "Net_PnL": 0.0,
                "Capital": round(capital, 2), "Params_Used": str(params)
            })
            continue

        entry_time, ticker, direction, entry_price, atr = candidates[0]
        sl_dist = atr * sl_mult
        tp_dist = atr * tp_mult

        sl_price = entry_price - sl_dist if direction == "LONG" else entry_price + sl_dist
        tp_price = entry_price + tp_dist if direction == "LONG" else entry_price - tp_dist

        risk_amt = capital * RISK_PER_TRADE_PCT
        qty_risk = int(risk_amt // sl_dist) if sl_dist > 0 else 0
        qty_margin = int((capital * LEVERAGE) // entry_price)
        qty = min(qty_risk, qty_margin)

        if qty <= 0:
            continue

        day_df = all_data[ticker][all_data[ticker]["Date"] == day]
        post_bars = day_df[(day_df.index > entry_time) & (day_df.index.time <= dtime(15, 15))]

        exit_price = entry_price
        exit_time = entry_time
        exit_reason = "EOD_SquareOff"

        for idx, row in post_bars.iterrows():
            exit_time = idx
            if direction == "LONG":
                if row["Low"] <= sl_price:
                    exit_price, exit_reason = sl_price, "StopLoss"
                    break
                elif row["High"] >= tp_price:
                    exit_price, exit_reason = tp_price, "TakeProfit"
                    break
            else:
                if row["High"] >= sl_price:
                    exit_price, exit_reason = sl_price, "StopLoss"
                    break
                elif row["Low"] <= tp_price:
                    exit_price, exit_reason = tp_price, "TakeProfit"
                    break
            exit_price = float(row["Close"])

        gross_pnl = (exit_price - entry_price) * qty if direction == "LONG" else (entry_price - exit_price) * qty
        charges = (entry_price + exit_price) * qty * ROUND_TRIP_COST_PCT
        net_pnl = gross_pnl - charges
        capital += net_pnl

        logs.append({
            "Date": day, "Strategy": strategy_name, "Stock": ticker.replace(".NS", ""),
            "Direction": direction, "Entry_Time": entry_time.strftime("%H:%M"),
            "Entry_Price": round(entry_price, 2), "Exit_Time": exit_time.strftime("%H:%M"),
            "Exit_Price": round(exit_price, 2), "Exit_Reason": exit_reason,
            "Qty": qty, "Gross_PnL": round(gross_pnl, 2), "Charges": round(charges, 2),
            "Net_PnL": round(net_pnl, 2), "Capital": round(capital, 2),
            "Params_Used": str(params)
        })

    return pd.DataFrame(logs), capital

def run_backtest_mode():
    print("\n[BACKTEST MODE] Downloading 15-minute intraday data for NIFTY 50...")
    all_data = {}
    for ticker in NIFTY50_TICKERS:
        df = yf.download(ticker, period="59d", interval="15m", progress=False)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.index = df.index.tz_convert(IST)
            all_data[ticker] = compute_indicators(df)

    print(f"Loaded {len(all_data)} liquid NIFTY 50 stocks.")
    sample_df = next(iter(all_data.values()))
    all_days = sorted(sample_df["Date"].unique())
    print(f"Trading Sessions Available: {len(all_days)} ({all_days[0]} to {all_days[-1]})")

    if len(all_days) < TRAIN_WINDOW + 5:
        print("Error: Not enough trading days available for Walk-Forward Optimization.")
        sys.exit(1)

    comparison_rows = []

    for strategy_name, grid in STRATEGY_GRIDS.items():
        print(f"\n--- Optimizing & Testing Strategy: {strategy_name} ---")
        param_combinations = [
            {"filter_thresh": f, "atr_sl": s, "atr_tp": t}
            for f, s, t in itertools.product(grid["filter_thresh"], grid["atr_sl"], grid["atr_tp"])
        ]

        oos_logs_all = []
        current_capital = INITIAL_CAPITAL
        cursor = TRAIN_WINDOW

        while cursor < len(all_days):
            train_days = all_days[cursor - TRAIN_WINDOW : cursor]
            test_days = all_days[cursor : min(cursor + TEST_WINDOW, len(all_days))]

            best_score = -np.inf
            best_params = param_combinations[0]

            for p in param_combinations:
                train_df, _ = simulate_period(all_data, train_days, strategy_name, p, INITIAL_CAPITAL)
                trades = train_df[train_df["Stock"] != "NO_TRADE"]
                if len(trades) < 3:
                    continue

                wins = trades[trades["Net_PnL"] > 0]["Net_PnL"].sum()
                losses = abs(trades[trades["Net_PnL"] < 0]["Net_PnL"].sum())
                pf = (wins / losses) if losses > 0 else wins
                net_ret = trades["Net_PnL"].sum()
                score = net_ret * min(pf, 3.0)

                if score > best_score:
                    best_score = score
                    best_params = p

            print(f"  Train [{train_days[0]}..{train_days[-1]}] -> Winner: {best_params} | Testing [{test_days[0]}..{test_days[-1]}]")
            oos_df, current_capital = simulate_period(all_data, test_days, strategy_name, best_params, current_capital)
            oos_logs_all.append(oos_df)
            cursor += TEST_WINDOW

        full_oos_df = pd.concat(oos_logs_all, ignore_index=True)
        full_oos_df.to_csv(f"wfo_daily_logs_{strategy_name}.csv", index=False)
        generate_monthly_statement(full_oos_df, f"wfo_monthly_pnl_{strategy_name}.csv")

        executed = full_oos_df[full_oos_df["Stock"] != "NO_TRADE"]
        total_trades = len(executed)
        win_rate = round((executed["Net_PnL"] > 0).mean() * 100, 2) if total_trades > 0 else 0.0
        gross_win = executed[executed["Net_PnL"] > 0]["Net_PnL"].sum()
        gross_loss = abs(executed[executed["Net_PnL"] < 0]["Net_PnL"].sum())
        profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else round(gross_win, 2)

        equity_curve = full_oos_df["Capital"]
        max_dd_pct = round(((equity_curve - equity_curve.cummax()) / equity_curve.cummax() * 100).min(), 2)

        comparison_rows.append({
            "Strategy": strategy_name,
            "OOS_Days": len(full_oos_df),
            "Trades": total_trades,
            "Win_Rate_%": win_rate,
            "Profit_Factor": profit_factor,
            "Max_Drawdown_%": max_dd_pct,
            "Charges_INR": round(executed["Charges"].sum(), 2),
            "Net_PnL_INR": round(current_capital - INITIAL_CAPITAL, 2),
            "Final_Capital_INR": round(current_capital, 2),
            "Return_%": round(((current_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100, 2)
        })

    comparison_df = pd.DataFrame(comparison_rows).sort_values(by="Net_PnL_INR", ascending=False)
    comparison_df.to_csv(SUMMARY_FILE, index=False)

    print("\n==================================================================")
    print("WALK-FORWARD OUT-OF-SAMPLE STRATEGY LEADERBOARD (NIFTY 50)")
    print("==================================================================")
    print(comparison_df.to_string(index=False))

    top_strat = comparison_df.iloc[0]["Strategy"]
    print(f"\n--- Monthly P&L Statement for Top Strategy ({top_strat}) ---")
    print(pd.read_csv(f"wfo_monthly_pnl_{top_strat}.csv").to_string(index=False))
# ==============================================================================
# 5. MODE 2 HELPERS: CONFIG LOADER, BAR EVALUATOR & SESSION SUMMARY
# ==============================================================================
def load_best_wfo_config():
    strategy_name = "ORB_VWAP"
    params = {"filter_thresh": 1.6, "atr_sl": 1.0, "atr_tp": 2.0}

    if os.path.exists(SUMMARY_FILE):
        summary_df = pd.read_csv(SUMMARY_FILE)
        if not summary_df.empty:
            strategy_name = summary_df.iloc[0]["Strategy"]
            daily_file = f"wfo_daily_logs_{strategy_name}.csv"
            if os.path.exists(daily_file):
                daily_df = pd.read_csv(daily_file)
                if not daily_df.empty and "Params_Used" in daily_df.columns:
                    params = ast.literal_eval(daily_df.iloc[-1]["Params_Used"])
    else:
        print("Notice: 'wfo_strategy_comparison_summary.csv' not found. Using research defaults.")

    capital = INITIAL_CAPITAL
    if os.path.exists(FORWARD_DAILY_LOG):
        hist_log = pd.read_csv(FORWARD_DAILY_LOG)
        if not hist_log.empty:
            capital = float(hist_log.iloc[-1]["Capital"])

    return strategy_name, params, capital

def evaluate_live_closed_bar(df, today_date, strategy_name, filter_thresh):
    day_df = df[df["Date"] == today_date]
    if len(day_df) < 3:
        return None

    orb_bar = day_df.between_time("09:15", "09:15")
    if orb_bar.empty:
        return None

    orb_high = float(orb_bar["High"].iloc[0])
    orb_low = float(orb_bar["Low"].iloc[0])

    # Evaluate iloc[-2] (most recently COMPLETED 15-min candle)
    row = day_df.iloc[-2]
    prev = day_df.iloc[-3]
    bar_time = day_df.index[-2]

    if not (dtime(9, 30) <= bar_time.time() <= dtime(14, 30)):
        return None

    sig = check_candle_signal(row, prev, orb_high, orb_low, strategy_name, filter_thresh)
    if sig is not None:
        direction, close_p, atr = sig
        return (direction, close_p, atr, bar_time)
    return None

def append_forward_log(row_dict):
    row_df = pd.DataFrame([row_dict])
    row_df.to_csv(FORWARD_DAILY_LOG, mode="a", header=not os.path.exists(FORWARD_DAILY_LOG), index=False)
    full_log = pd.read_csv(FORWARD_DAILY_LOG)
    generate_monthly_statement(full_log, FORWARD_MONTHLY_LOG)

def print_forward_session_summary(capital):
    print("\n==================================================================")
    print("END-OF-SESSION CUMULATIVE MONTHLY PAPER-TRADING P&L STATEMENT")
    print("==================================================================")

    if not os.path.exists(FORWARD_DAILY_LOG):
        print("No forward-testing trades or session logs recorded yet.")
        return

    full_log = pd.read_csv(FORWARD_DAILY_LOG)
    monthly_df = generate_monthly_statement(full_log, FORWARD_MONTHLY_LOG)
    print(monthly_df.to_string(index=False))

    total_net_pnl = round(capital - INITIAL_CAPITAL, 2)
    total_return_pct = round((total_net_pnl / INITIAL_CAPITAL) * 100, 2)
    total_charges = round(full_log["Charges"].sum(), 2)
    total_trades = int((full_log["Stock"] != "NO_TRADE").sum())

    print("------------------------------------------------------------------")
    print(f"Initial Capital  : ₹{INITIAL_CAPITAL:,.2f}")
    print(f"Current Capital  : ₹{capital:,.2f}")
    print(f"Total Trades     : {total_trades} across {len(full_log)} logged sessions")
    print(f"Total Charges    : ₹{total_charges:,.2f}")
    print(f"Cumulative Net   : ₹{total_net_pnl:,.2f} ({total_return_pct:+.2f}%)")
    print(f"Saved Logs       : '{FORWARD_DAILY_LOG}' & '{FORWARD_MONTHLY_LOG}'")
    print("==================================================================\n")

def close_virtual_trade(pos, raw_exit, exit_dt, reason, capital, strategy_name, params):
    exit_price = raw_exit * (1 - SLIPPAGE_PCT) if pos["Direction"] == "LONG" else raw_exit * (1 + SLIPPAGE_PCT)
    qty = pos["Qty"]
    gross = (exit_price - pos["Entry_Price"]) * qty if pos["Direction"] == "LONG" else (pos["Entry_Price"] - exit_price) * qty
    charges = (pos["Entry_Price"] + exit_price) * qty * ROUND_TRIP_COST_PCT
    net = gross - charges
    new_capital = capital + net

    print(f"\n<<< PAPER EXIT ({reason}): {pos['Ticker']} @ ₹{exit_price:.2f} | Net P&L: ₹{net:,.2f} | Capital: ₹{new_capital:,.2f}")
    append_forward_log({
        "Date": pos["Date"], "Strategy": strategy_name, "Stock": pos["Ticker"].replace(".NS", ""),
        "Direction": pos["Direction"], "Entry_Time": pos["Entry_Time"], "Entry_Price": pos["Entry_Price"],
        "Exit_Time": exit_dt.strftime("%H:%M:%S"), "Exit_Price": round(exit_price, 2),
        "Exit_Reason": reason, "Qty": qty, "Gross_PnL": round(gross, 2),
        "Charges": round(charges, 2), "Net_PnL": round(net, 2),
        "Capital": round(new_capital, 2), "Params_Used": str(params)
    })
    return new_capital
# ==============================================================================
# 6. LIVE MARKET FORWARD TESTER & CLI ENTRY POINT
# ==============================================================================
def run_forward_mode():
    now_ist = datetime.now(IST)
    today_date = now_ist.date()

    # Guard 1: Exit immediately on Weekends or Declared NSE Holidays
    is_open, reason = check_nse_trading_day(today_date)
    if not is_open:
        print(f"[NSE HOLIDAY GUARD] Market closed today ({today_date}): {reason}.")
        print("Exiting cleanly without logging a false NO_TRADE row.")
        sys.exit(0)

    # Guard 2: Exit cleanly if manually triggered after market close (post 03:30 PM IST)
    if now_ist.time() >= dtime(15, 30):
        print(f"[MARKET HOURS GUARD] Current IST time ({now_ist.strftime('%H:%M:%S')}) is past NSE market close (15:30).")
        print("Exiting cleanly without logging a false NO_TRADE row.")
        sys.exit(0)

    strategy_name, params, capital = load_best_wfo_config()

    print("\n==================================================================")
    print(f"LIVE PAPER-TRADING FORWARD TESTER | DATE: {today_date}")
    print(f"Active Strategy : {strategy_name}")
    print(f"Optimal Params  : {params}")
    print(f"Starting Capital: ₹{capital:,.2f}")
    print("==================================================================")

    active_position = None
    trades_today = 0
    exchange_verified = False

    try:
        while True:
            now_ist = datetime.now(IST)
            current_t = now_ist.time()

            if current_t < dtime(9, 30):
                print(f"[{now_ist.strftime('%H:%M:%S')}] Waiting for 09:30 AM Opening Range completion...")
                time.sleep(30)
                continue

            # Guard 3: Verify live exchange ticks exist once past 09:35 AM IST
            if not exchange_verified and current_t >= dtime(9, 35):
                if verify_live_nse_candles(today_date):
                    exchange_verified = True
                    print(f"[{now_ist.strftime('%H:%M:%S')}] Live NSE market feed verified.")
                else:
                    print(f"\n[NSE HOLIDAY GUARD] No live NSE candles detected by {now_ist.strftime('%H:%M:%S')} IST.")
                    print("Exchange appears closed (unscheduled holiday). Exiting cleanly without logging NO_TRADE.")
                    sys.exit(0)

            # Forced EOD Square-Off & Summary at 03:15 PM IST
            if current_t >= dtime(15, 15):
                if active_position is not None:
                    ticker = active_position["Ticker"]
                    df = yf.download(ticker, period="2d", interval="15m", progress=False)
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    last_price = float(df["Close"].iloc[-1])
                    capital = close_virtual_trade(active_position, last_price, now_ist, "EOD_SquareOff", capital, strategy_name, params)
                    active_position = None
                elif trades_today == 0:
                    already_logged = False
                    if os.path.exists(FORWARD_DAILY_LOG):
                        existing = pd.read_csv(FORWARD_DAILY_LOG)
                        already_logged = str(today_date) in existing["Date"].astype(str).values
                    if not already_logged:
                        print(f"\n[{now_ist.strftime('%H:%M:%S')}] No valid setups triggered today. Logging NO_TRADE.")
                        append_forward_log({
                            "Date": today_date, "Strategy": strategy_name, "Stock": "NO_TRADE",
                            "Direction": "-", "Entry_Time": "-", "Entry_Price": 0.0,
                            "Exit_Time": "-", "Exit_Price": 0.0, "Exit_Reason": "No Signal",
                            "Qty": 0, "Gross_PnL": 0.0, "Charges": 0.0, "Net_PnL": 0.0,
                            "Capital": round(capital, 2), "Params_Used": str(params)
                        })
                print(f"\n[{now_ist.strftime('%H:%M:%S')}] Market session complete.")
                break

            # Monitor Open Position
            if active_position is not None:
                ticker = active_position["Ticker"]
                df = yf.download(ticker, period="2d", interval="15m", progress=False)
                if not df.empty:
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    latest_high = float(df["High"].iloc[-1])
                    latest_low = float(df["Low"].iloc[-1])
                    latest_close = float(df["Close"].iloc[-1])

                    if active_position["Direction"] == "LONG":
                        if latest_low <= active_position["SL"]:
                            capital = close_virtual_trade(active_position, active_position["SL"], now_ist, "StopLoss", capital, strategy_name, params)
                            active_position = None
                        elif latest_high >= active_position["TP"]:
                            capital = close_virtual_trade(active_position, active_position["TP"], now_ist, "TakeProfit", capital, strategy_name, params)
                            active_position = None
                    else:
                        if latest_high >= active_position["SL"]:
                            capital = close_virtual_trade(active_position, active_position["SL"], now_ist, "StopLoss", capital, strategy_name, params)
                            active_position = None
                        elif latest_low <= active_position["TP"]:
                            capital = close_virtual_trade(active_position, active_position["TP"], now_ist, "TakeProfit", capital, strategy_name, params)
                            active_position = None

                    if active_position is not None:
                        print(f"[{now_ist.strftime('%H:%M:%S')}] Holding {ticker} ({active_position['Direction']}) | LTP: ₹{latest_close:.2f} | SL: ₹{active_position['SL']:.2f} | TP: ₹{active_position['TP']:.2f}")

            # Scan NIFTY 50 for New Entries
            elif trades_today < MAX_TRADES_PER_DAY and current_t <= dtime(14, 30):
                print(f"[{now_ist.strftime('%H:%M:%S')}] Scanning NIFTY 50 closed 15-min bars...")
                for ticker in NIFTY50_TICKERS:
                    df = yf.download(ticker, period="5d", interval="15m", progress=False)
                    if df.empty:
                        continue
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    df.index = df.index.tz_convert(IST)
                    df = compute_indicators(df)

                    signal = evaluate_live_closed_bar(df, today_date, strategy_name, params["filter_thresh"])
                    if signal is not None:
                        direction, raw_price, atr, bar_time = signal
                        entry_price = raw_price * (1 + SLIPPAGE_PCT) if direction == "LONG" else raw_price * (1 - SLIPPAGE_PCT)
                        sl_dist = atr * params["atr_sl"]
                        tp_dist = atr * params["atr_tp"]

                        sl_price = entry_price - sl_dist if direction == "LONG" else entry_price + sl_dist
                        tp_price = entry_price + tp_dist if direction == "LONG" else entry_price - tp_dist

                        risk_amt = capital * RISK_PER_TRADE_PCT
                        qty = min(int(risk_amt // sl_dist), int((capital * LEVERAGE) // entry_price))

                        if qty > 0:
                            active_position = {
                                "Date": today_date,
                                "Ticker": ticker,
                                "Direction": direction,
                                "Entry_Time": now_ist.strftime("%H:%M:%S"),
                                "Entry_Price": round(entry_price, 2),
                                "SL": round(sl_price, 2),
                                "TP": round(tp_price, 2),
                                "Qty": qty
                            }
                            trades_today += 1
                            print(f"\n>>> PAPER ENTRY: {direction} {ticker} | Qty: {qty} @ ₹{entry_price:.2f} | SL: ₹{sl_price:.2f} | TP: ₹{tp_price:.2f}\n")
                            break

            time.sleep(60)

    except KeyboardInterrupt:
        print("\n[Stopped by User] Ending forward-testing session...")

    print_forward_session_summary(capital)
    sys.exit(0)

def main():
    parser = argparse.ArgumentParser(description="NIFTY 50 Intraday Walk-Forward Backtester & Live Forward Tester")
    parser.add_argument(
        "--mode",
        choices=["backtest", "forward"],
        help="Execution mode: 'backtest' for Walk-Forward Optimization, 'forward' for live paper trading."
    )
    args = parser.parse_args()

    mode = args.mode
    if not mode:
        print("\n========================================================")
        print("   NIFTY 50 INTRADAY TRADING SYSTEM (₹1,00,000 BASE)")
        print("========================================================")
        print("1. Backtest & Optimize Indicators (--mode backtest)")
        print("2. Live Forward Testing / Paper Trade (--mode forward)")
        print("3. Exit")
        choice = input("\nSelect an option [1/2/3]: ").strip()
        if choice == "1":
            mode = "backtest"
        elif choice == "2":
            mode = "forward"
        else:
            print("Exiting.")
            sys.exit(0)

    if mode == "backtest":
        run_backtest_mode()
    elif mode == "forward":
        run_forward_mode()

if __name__ == "__main__":
    main()
