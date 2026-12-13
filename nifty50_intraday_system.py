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

INITIAL_CAPITAL = 10000000.0          # ₹1,00,00,000 (1 Crore) virtual capital
RISK_PER_TRADE_PCT = 0.002            # 0.2% max stop risk per trade (₹20,000)
MAX_ALLOCATION_PER_TRADE = 200000.0   # ₹2,00,000 max notional per stock (fits all 50 at once)
LEVERAGE = 1.0                        # 1.0x cash
ROUND_TRIP_COST_PCT = 0.0005          # ~0.05% NSE intraday STT, brokerage, GST, stamp duty
SLIPPAGE_PCT = 0.0002                 # 0.02% simulated market-order slippage per leg

TRAIN_WINDOW = 20                     # Walk-Forward training window (trading days)
TEST_WINDOW = 10                      # Walk-Forward out-of-sample test window (trading days)

SUMMARY_FILE = "wfo_strategy_comparison_summary.csv"
FORWARD_DAILY_LOG = "live_forward_daily_log.csv"
FORWARD_MONTHLY_LOG = "live_forward_monthly_pnl.csv"

NSE_HOLIDAYS = {
    "2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26",
    "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24",
    "2026-12-25",
    "2027-01-26", "2027-03-10", "2027-03-22", "2027-03-26", "2027-04-14",
    "2027-04-15", "2027-04-19", "2027-05-17", "2027-06-15", "2027-10-29",
}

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

STRATEGY_GRIDS = {
    "ORB_VWAP": {
        "filter_thresh": [1.3, 1.6, 2.0],
        "atr_sl": [0.8, 1.0, 1.2],
        "atr_tp": [1.6, 2.0, 2.5],
    },
    "SUPERTREND_RSI": {
        "filter_thresh":[55, 60],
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
# 2. NSE HOLIDAY GUARD & PERFORMANCE METRICS
# ==============================================================================
def check_nse_trading_day(today_date):
    if today_date.weekday() >= 5:
        return False, f"Weekend ({today_date.strftime('%A')})"
    date_str = today_date.strftime("%Y-%m-%d")
    if date_str in NSE_HOLIDAYS:
        return False, f"Declared NSE Trading Holiday ({date_str})"
    return True, "Scheduled Trading Day"

def verify_live_nse_candles(today_date):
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

def compute_trade_stats(trades_df):
    """Returns win_rate_%, profit_factor, and net expectancy per trade (INR)."""
    if trades_df.empty:
        return 0.0, 0.0, 0.0
    pnl = trades_df["Net_PnL"]
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    n_total = len(pnl)
    win_rate = round((len(wins) / n_total) * 100.0, 2)
    gross_win = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    if gross_loss > 0:
        profit_factor = round(gross_win / gross_loss, 2)
    else:
        profit_factor = round(gross_win, 2) if gross_win > 0 else 0.0
    expectancy = round(float(pnl.mean()), 2)
    return win_rate, profit_factor, expectancy

def generate_monthly_statement(daily_df, output_csv=None):
    df = daily_df.copy()
    df["Month"] = pd.to_datetime(df["Date"]).dt.to_period("M")

    rows = []
    for month, grp in df.groupby("Month", sort=True):
        executed = grp[grp["Stock"] != "NO_TRADE"]
        win_rate, pf, expectancy = compute_trade_stats(executed)
        rows.append({
            "Month": str(month),
            "Trading_Days": int(grp["Date"].nunique()),
            "Trades_Taken": int(len(executed)),
            "Wins": int((executed["Net_PnL"] > 0).sum()),
            "Losses": int((executed["Net_PnL"] < 0).sum()),
            "Win_Rate_%": win_rate,
            "Profit_Factor": pf,
            "Expectancy_INR": expectancy,
            "Gross_PnL": round(float(grp["Gross_PnL"].sum()), 2),
            "Charges": round(float(grp["Charges"].sum()), 2),
            "Net_PnL": round(float(grp["Net_PnL"].sum()), 2),
            "Ending_Capital": round(float(grp["Capital"].iloc[-1]), 2),
        })

    monthly = pd.DataFrame(rows)
    if output_csv:
        monthly.to_csv(output_csv, index=False)
    return monthly
# ==============================================================================
# 3. TECHNICAL INDICATORS & SIGNAL LOGIC
# ==============================================================================
def compute_indicators(df):
    df = df.copy()
    df["Date"] = df.index.date

    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["TP_Vol"] = tp * df["Volume"]
    df["VWAP"] = df.groupby("Date")["TP_Vol"].cumsum() / df.groupby("Date")["Volume"].cumsum()

    hl = df["High"] - df["Low"]
    hc = np.abs(df["High"] - df["Close"].shift(1))
    lc = np.abs(df["Low"] - df["Close"].shift(1))
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()

    df["RVOL"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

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
# ==============================================================================
# 4. MODE 1: ALL-SIGNAL WALK-FORWARD BACKTEST & OPTIMIZER (₹1 CRORE BASE)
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
                entry_time, direction, raw_price, atr = sig
                candidates.append((entry_time, ticker, direction, raw_price, atr))

        if not candidates:
            logs.append({
                "Date": day, "Strategy": strategy_name, "Stock": "NO_TRADE",
                "Direction": "-", "Entry_Time": "-", "Entry_Price": 0.0,
                "Exit_Time": "-", "Exit_Price": 0.0, "Exit_Reason": "No Signal",
                "Qty": 0, "Gross_PnL": 0.0, "Charges": 0.0, "Net_PnL": 0.0,
                "Capital": round(capital, 2), "Params_Used": str(params)
            })
            continue

        day_results = []
        for entry_time, ticker, direction, raw_price, atr in candidates:
            entry_price = raw_price * (1 + SLIPPAGE_PCT) if direction == "LONG" else raw_price * (1 - SLIPPAGE_PCT)
            sl_dist = atr * sl_mult
            tp_dist = atr * tp_mult

            sl_price = entry_price - sl_dist if direction == "LONG" else entry_price + sl_dist
            tp_price = entry_price + tp_dist if direction == "LONG" else entry_price - tp_dist

            risk_amt = capital * RISK_PER_TRADE_PCT
            qty_risk = int(risk_amt // sl_dist) if sl_dist > 0 else 0
            qty_alloc = int((MAX_ALLOCATION_PER_TRADE * LEVERAGE) // entry_price)
            qty = min(qty_risk, qty_alloc)
            if qty <= 0:
                continue

            day_df = all_data[ticker][all_data[ticker]["Date"] == day]
            post_bars = day_df[(day_df.index > entry_time) & (day_df.index.time <= dtime(15, 10))]

            raw_exit = raw_price
            exit_time = entry_time
            exit_reason = "EOD_SquareOff"

            for idx, row in post_bars.iterrows():
                exit_time = idx
                if direction == "LONG":
                    if row["Low"] <= sl_price:
                        raw_exit, exit_reason = sl_price, "StopLoss"
                        break
                    elif row["High"] >= tp_price:
                        raw_exit, exit_reason = tp_price, "TakeProfit"
                        break
                else:
                    if row["High"] >= sl_price:
                        raw_exit, exit_reason = sl_price, "StopLoss"
                        break
                    elif row["Low"] <= tp_price:
                        raw_exit, exit_reason = tp_price, "TakeProfit"
                        break
                raw_exit = float(row["Close"])

            exit_price = raw_exit * (1 - SLIPPAGE_PCT) if direction == "LONG" else raw_exit * (1 + SLIPPAGE_PCT)
            gross_pnl = (exit_price - entry_price) * qty if direction == "LONG" else (entry_price - exit_price) * qty
            charges = (entry_price + exit_price) * qty * ROUND_TRIP_COST_PCT
            net_pnl = gross_pnl - charges

            day_results.append((exit_time, {
                "Date": day, "Strategy": strategy_name, "Stock": ticker.replace(".NS", ""),
                "Direction": direction, "Entry_Time": entry_time.strftime("%H:%M"),
                "Entry_Price": round(entry_price, 2), "Exit_Time": exit_time.strftime("%H:%M"),
                "Exit_Price": round(exit_price, 2), "Exit_Reason": exit_reason,
                "Qty": qty, "Gross_PnL": round(gross_pnl, 2), "Charges": round(charges, 2),
                "Net_PnL": round(net_pnl, 2), "Params_Used": str(params)
            }))

        if not day_results:
            logs.append({
                "Date": day, "Strategy": strategy_name, "Stock": "NO_TRADE",
                "Direction": "-", "Entry_Time": "-", "Entry_Price": 0.0,
                "Exit_Time": "-", "Exit_Price": 0.0, "Exit_Reason": "No Signal",
                "Qty": 0, "Gross_PnL": 0.0, "Charges": 0.0, "Net_PnL": 0.0,
                "Capital": round(capital, 2), "Params_Used": str(params)
            })
            continue

        day_results.sort(key=lambda x: x[0])
        for _, rec in day_results:
            capital += rec["Net_PnL"]
            rec["Capital"] = round(capital, 2)
            logs.append(rec)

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

    print(f"Loaded {len(all_data)} NIFTY 50 stocks.")
    sample_df = next(iter(all_data.values()))
    all_days = sorted(sample_df["Date"].unique())
    print(f"Trading Sessions Available: {len(all_days)} ({all_days[0]} to {all_days[-1]})")

    if len(all_days) < TRAIN_WINDOW + 5:
        print("Error: Not enough trading days available for Walk-Forward Optimization.")
        sys.exit(1)

    comparison_rows = []

    for strategy_name, grid in STRATEGY_GRIDS.items():
        print(f"\n--- Optimizing & Testing Strategy (All Signals): {strategy_name} ---")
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
                if len(trades) < 10:
                    continue
                _, pf, expectancy = compute_trade_stats(trades)
                score = expectancy * min(pf, 3.0)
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
        win_rate, profit_factor, expectancy = compute_trade_stats(executed)

        equity_curve = full_oos_df["Capital"]
        max_dd_pct = round(((equity_curve - equity_curve.cummax()) / equity_curve.cummax() * 100).min(), 2)

        comparison_rows.append({
            "Strategy": strategy_name,
            "OOS_Days": int(full_oos_df["Date"].nunique()),
            "Trades": int(len(executed)),
            "Win_Rate_%": win_rate,
            "Profit_Factor": profit_factor,
            "Expectancy_INR": expectancy,
            "Max_Drawdown_%": max_dd_pct,
            "Charges_INR": round(float(executed["Charges"].sum()), 2),
            "Net_PnL_INR": round(current_capital - INITIAL_CAPITAL, 2),
            "Final_Capital_INR": round(current_capital, 2),
            "Return_%": round(((current_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100, 2)
        })

    comparison_df = pd.DataFrame(comparison_rows).sort_values(by="Expectancy_INR", ascending=False)
    comparison_df.to_csv(SUMMARY_FILE, index=False)

    print("\n==================================================================")
    print("WALK-FORWARD OUT-OF-SAMPLE LEADERBOARD (RANKED BY EXPECTANCY)")
    print("==================================================================")
    print(comparison_df.to_string(index=False))

    top_strat = comparison_df.iloc[0]["Strategy"]
    print(f"\n--- Monthly P&L Statement for Top Strategy ({top_strat}) ---")
    print(pd.read_csv(f"wfo_monthly_pnl_{top_strat}.csv").to_string(index=False))
# ==============================================================================
# 5. MODE 2 HELPERS: CONFIG LOADER, BAR EVALUATOR & SESSION SUMMARY
# ==============================================================================
def load_best_wfo_config():
    strategy_name = "EMA_VOL_VWAP"
    params = {"filter_thresh": 1.3, "atr_sl": 0.8, "atr_tp": 2.2}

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
        print("Notice: 'wfo_strategy_comparison_summary.csv' not found. Using defaults.")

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

def close_virtual_trade(pos, raw_exit, exit_dt, reason, capital, strategy_name, params):
    exit_price = raw_exit * (1 - SLIPPAGE_PCT) if pos["Direction"] == "LONG" else raw_exit * (1 + SLIPPAGE_PCT)
    qty = pos["Qty"]
    gross = (exit_price - pos["Entry_Price"]) * qty if pos["Direction"] == "LONG" else (pos["Entry_Price"] - exit_price) * qty
    charges = (pos["Entry_Price"] + exit_price) * qty * ROUND_TRIP_COST_PCT
    net = gross - charges
    new_capital = capital + net

    print(f"<<< EXIT ({reason}): {pos['Ticker']} @ ₹{exit_price:.2f} | Net P&L: ₹{net:,.2f} | Capital: ₹{new_capital:,.2f}")
    append_forward_log({
        "Date": pos["Date"], "Strategy": strategy_name, "Stock": pos["Ticker"].replace(".NS", ""),
        "Direction": pos["Direction"], "Entry_Time": pos["Entry_Time"], "Entry_Price": pos["Entry_Price"],
        "Exit_Time": exit_dt.strftime("%H:%M:%S"), "Exit_Price": round(exit_price, 2),
        "Exit_Reason": reason, "Qty": qty, "Gross_PnL": round(gross, 2),
        "Charges": round(charges, 2), "Net_PnL": round(net, 2),
        "Capital": round(new_capital, 2), "Params_Used": str(params)
    })
    return new_capital

def print_forward_session_summary(capital):
    print("\n==================================================================")
    print("END-OF-SESSION CUMULATIVE MONTHLY FORWARD-TEST P&L STATEMENT")
    print("==================================================================")

    if not os.path.exists(FORWARD_DAILY_LOG):
        print("No forward-testing trades or session logs recorded yet.")
        return

    full_log = pd.read_csv(FORWARD_DAILY_LOG)
    monthly_df = generate_monthly_statement(full_log, FORWARD_MONTHLY_LOG)
    print(monthly_df.to_string(index=False))

    executed = full_log[full_log["Stock"] != "NO_TRADE"]
    win_rate, pf, expectancy = compute_trade_stats(executed)
    total_net_pnl = round(capital - INITIAL_CAPITAL, 2)
    total_return_pct = round((total_net_pnl / INITIAL_CAPITAL) * 100, 2)
    total_charges = round(float(full_log["Charges"].sum()), 2)

    print("------------------------------------------------------------------")
    print(f"Initial Capital  : ₹{INITIAL_CAPITAL:,.2f}")
    print(f"Current Capital  : ₹{capital:,.2f}")
    print(f"Executed Trades  : {len(executed)} | Win Rate: {win_rate}% | Profit Factor: {pf} | Expectancy: ₹{expectancy:,.2f}/trade")
    print(f"Total Charges    : ₹{total_charges:,.2f}")
    print(f"Cumulative Net   : ₹{total_net_pnl:,.2f} ({total_return_pct:+.2f}%)")
    print(f"Saved Logs       : '{FORWARD_DAILY_LOG}' & '{FORWARD_MONTHLY_LOG}'")
    print("==================================================================\n")
# ==============================================================================
# 6. LIVE ALL-SIGNAL FORWARD TESTER & CLI ENTRY POINT
# ==============================================================================
def run_forward_mode():
    now_ist = datetime.now(IST)
    today_date = now_ist.date()

    is_open, reason = check_nse_trading_day(today_date)
    if not is_open:
        print(f"[NSE HOLIDAY GUARD] Market closed today ({today_date}): {reason}.")
        sys.exit(0)

    if now_ist.time() >= dtime(15, 30):
        print("[MARKET HOURS GUARD] Past NSE market close (15:30 IST). Exiting cleanly.")
        sys.exit(0)

    strategy_name, params, capital = load_best_wfo_config()

    print("\n==================================================================")
    print(f"ALL-SIGNAL FORWARD TESTER | DATE: {today_date}")
    print(f"Active Strategy : {strategy_name} | Params: {params}")
    print(f"Starting Capital: ₹{capital:,.2f} (Cap/Trade: ₹{MAX_ALLOCATION_PER_TRADE:,.0f})")
    print("==================================================================")

    open_positions = {}
    traded_tickers_today = set()
    session_closed_trades = []
    exchange_verified = False

    try:
        while True:
            now_ist = datetime.now(IST)
            current_t = now_ist.time()

            if current_t < dtime(9, 30):
                print(f"[{now_ist.strftime('%H:%M:%S')}] Waiting for 09:30 AM Opening Range...")
                time.sleep(30)
                continue

            if not exchange_verified and current_t >= dtime(9, 35):
                if verify_live_nse_candles(today_date):
                    exchange_verified = True
                    print(f"[{now_ist.strftime('%H:%M:%S')}] Live NSE market feed verified.")
                else:
                    print("[NSE HOLIDAY GUARD] No live NSE candles detected. Exiting cleanly.")
                    sys.exit(0)

            if current_t >= dtime(15, 10):
                for ticker, pos in list(open_positions.items()):
                    df = yf.download(ticker, period="2d", interval="15m", progress=False)
                    if not df.empty:
                        if isinstance(df.columns, pd.MultiIndex):
                            df.columns = df.columns.get_level_values(0)
                        last_price = float(df["Close"].iloc[-1])
                        prev_cap = capital
                        capital = close_virtual_trade(pos, last_price, now_ist, "EOD_SquareOff", capital, strategy_name, params)
                        session_closed_trades.append({
                            "Stock": ticker.replace(".NS", ""), "Dir": pos["Direction"],
                            "Entry": pos["Entry_Price"], "Exit": round(last_price, 2),
                            "Reason": "EOD_SquareOff", "Net_PnL": round(capital - prev_cap, 2)
                        })
                    del open_positions[ticker]

                if not traded_tickers_today:
                    append_forward_log({
                        "Date": today_date, "Strategy": strategy_name, "Stock": "NO_TRADE",
                        "Direction": "-", "Entry_Time": "-", "Entry_Price": 0.0,
                        "Exit_Time": "-", "Exit_Price": 0.0, "Exit_Reason": "No Signal",
                        "Qty": 0, "Gross_PnL": 0.0, "Charges": 0.0, "Net_PnL": 0.0,
                        "Capital": round(capital, 2), "Params_Used": str(params)
                    })
                break

            for ticker, pos in list(open_positions.items()):
                df = yf.download(ticker, period="2d", interval="15m", progress=False)
                if df.empty:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                hi = float(df["High"].iloc[-1])
                lo = float(df["Low"].iloc[-1])

                hit_price, hit_reason = None, None
                if pos["Direction"] == "LONG":
                    if lo <= pos["SL"]:
                        hit_price, hit_reason = pos["SL"], "StopLoss"
                    elif hi >= pos["TP"]:
                        hit_price, hit_reason = pos["TP"], "TakeProfit"
                else:
                    if hi >= pos["SL"]:
                        hit_price, hit_reason = pos["SL"], "StopLoss"
                    elif lo <= pos["TP"]:
                        hit_price, hit_reason = pos["TP"], "TakeProfit"

                if hit_reason is not None:
                    prev_cap = capital
                    capital = close_virtual_trade(pos, hit_price, now_ist, hit_reason, capital, strategy_name, params)
                    session_closed_trades.append({
                        "Stock": ticker.replace(".NS", ""), "Dir": pos["Direction"],
                        "Entry": pos["Entry_Price"], "Exit": round(hit_price, 2),
                        "Reason": hit_reason, "Net_PnL": round(capital - prev_cap, 2)
                    })
                    del open_positions[ticker]

            if current_t <= dtime(14, 30):
                for ticker in NIFTY50_TICKERS:
                    if ticker in traded_tickers_today:
                        continue
                    df = yf.download(ticker, period="5d", interval="15m", progress=False)
                    if df.empty:
                        continue
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    df.index = df.index.tz_convert(IST)
                    df = compute_indicators(df)

                    signal = evaluate_live_closed_bar(df, today_date, strategy_name, params["filter_thresh"])
                    if signal is not None:
                        direction, raw_price, atr, _ = signal
                        entry_price = raw_price * (1 + SLIPPAGE_PCT) if direction == "LONG" else raw_price * (1 - SLIPPAGE_PCT)
                        sl_dist = atr * params["atr_sl"]
                        tp_dist = atr * params["atr_tp"]

                        sl_price = entry_price - sl_dist if direction == "LONG" else entry_price + sl_dist
                        tp_price = entry_price + tp_dist if direction == "LONG" else entry_price - tp_dist

                        risk_amt = capital * RISK_PER_TRADE_PCT
                        qty = min(int(risk_amt // sl_dist), int((MAX_ALLOCATION_PER_TRADE * LEVERAGE) // entry_price))
                        if qty > 0:
                            open_positions[ticker] = {
                                "Date": today_date, "Ticker": ticker, "Direction": direction,
                                "Entry_Time": now_ist.strftime("%H:%M:%S"),
                                "Entry_Price": round(entry_price, 2),
                                "SL": round(sl_price, 2), "TP": round(tp_price, 2), "Qty": qty
                            }
                            traded_tickers_today.add(ticker)
                            print(f">>> ENTRY #{len(traded_tickers_today)}: {direction} {ticker} | Qty: {qty} @ ₹{entry_price:.2f} | SL: ₹{sl_price:.2f} | TP: ₹{tp_price:.2f}")

            print(f"[{now_ist.strftime('%H:%M:%S')}] Open: {len(open_positions)} | Triggered today: {len(traded_tickers_today)} | Closed: {len(session_closed_trades)}")
            time.sleep(60)

    except KeyboardInterrupt:
        print("\n[Stopped by User] Printing session report...")

    if session_closed_trades:
        session_df = pd.DataFrame(session_closed_trades)
        win_rate, pf, expectancy = compute_trade_stats(session_df)
        print("\n--- TODAY'S TRIGGERED TRADES BREAKDOWN ---")
        print(session_df.to_string(index=False))
        print(f"Today -> Trades: {len(session_df)} | Win Rate: {win_rate}% | Profit Factor: {pf} | Expectancy: ₹{expectancy:,.2f}/trade")

    print_forward_session_summary(capital)
    sys.exit(0)

def main():
    parser = argparse.ArgumentParser(description="NIFTY 50 All-Signal Walk-Forward Backtester & Live Forward Tester")
    parser.add_argument("--mode", choices=["backtest", "forward"])
    args = parser.parse_args()

    mode = args.mode
    if not mode:
        print("\n1. Backtest & Optimize (--mode backtest)")
        print("2. Live Forward Test (--mode forward)")
        choice = input("Select [1/2]: ").strip()
        if choice == "1":
            mode = "backtest"
        elif choice == "2":
            mode = "forward"
        else:
            sys.exit(0)

    if mode == "backtest":
        run_backtest_mode()
    elif mode == "forward":
        run_forward_mode()

if __name__ == "__main__":
    main()
