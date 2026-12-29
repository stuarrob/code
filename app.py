"""ETFTrader — portfolio applet (ADR-0001).

Local Streamlit operating surface for the strategy: fixed target weights in
Irish UCITS ETFs (configs/etf_smart_beta.toml), rebalanced on drift.

Run:
    streamlit run app.py

Architecture (per ADR-0001 and CLAUDE.md):
    - Deterministic core decides. The applet calls into `src/` for all
      numbers — target weights, drift, order payloads.
    - LLM narrates. Steps 5 (Explain) uses an LLM to describe *why*,
      but never sets a size or places an order.
    - Guarded apply. Step 6 (BIG switch) requires an explicit confirm
      and can only run when the IB Gateway Read-Only API flag is off.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.portfolio.ib_state import (
    DEFAULT_IB_CLIENT_ID,
    DEFAULT_IB_HOST,
    DEFAULT_IB_PORT,
    append_nav_snapshot,
    back_project_equity_curve,
    connect_read_only,
    fetch_snapshot,
)
from src.portfolio.pipeline import (
    MissingFundError,
    RawPriceBasisError,
    StalePriceDataError,
    collect_prices,
)
from src.portfolio.policy import DEFAULT_POLICY_PATH, load_policy
from src.portfolio.strategy import check_drift, strategy_snapshot, target_weights
from src.portfolio.proposal import (
    ACTION_BUY, ACTION_COVER, ACTION_EXTEND, ACTION_SELL,
    propose_trades,
)
from src.portfolio.explain import (
    DEFAULT_ANTHROPIC_MODEL,
    anthropic_available,
    describe_strategy,
    narrate_proposal,
    narrate_with_claude,
)
from src.portfolio.execution import (
    DEFAULT_AUDIT_DIR,
    ClientConnector,
    execute_proposal,
    proposal_fingerprint,
    retry_unfilled_orders,
)
from src.utils.market_hours import VENUE_LSE, VENUE_US, market_state
from src.data_collection import fmp_prices

DEFAULT_PROCESSED_DIR = Path.home() / "trade_data" / "ETFTrader" / "processed"
LIVE_PORT = 4001  # IB Gateway live port; 4002 is paper


def _ib_target() -> tuple[str, int]:
    """Host and port of the gateway the Step 1 snapshot came from.

    Every later connection (preview, send, monitor, retry) uses this, never a
    default, so the orders go where the reviewed snapshot came from.
    """
    target = st.session_state.get("ib_target")
    if target is None:
        st.error("No IB target: pull the Step 1 snapshot first.")
        st.stop()
    return target


# ────────────────────────────────────────────────────────────────
# Page config
# ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ETFTrader",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ────────────────────────────────────────────────────────────────
# Professional styling — tightens Streamlit's default look
# ────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* Tighter overall spacing */
    .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1400px; }

    /* Section headers */
    h1 { font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.3rem; }
    h2 { font-weight: 650; letter-spacing: -0.01em; margin-top: 0.4rem; }
    h3 { font-weight: 600; color: #1f2933; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: #fafbfc; }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 { color: #1f2933; }

    /* Tabs — pill-style */
    .stTabs [data-baseweb="tab-list"] { gap: 0.35rem; border-bottom: 1px solid #e4e7eb; }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 1.1rem;
        border-radius: 6px 6px 0 0;
        font-weight: 500;
        color: #52606d;
    }
    .stTabs [aria-selected="true"] {
        background-color: #f0f4f8;
        color: #102a43;
        font-weight: 600;
    }

    /* Metrics — bigger, cleaner numbers */
    [data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 700;
        color: #102a43;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        letter-spacing: 0.02em;
        text-transform: uppercase;
        color: #7b8794;
        font-weight: 600;
    }
    [data-testid="stMetricDelta"] { font-size: 0.85rem; }

    /* Buttons */
    button[kind="primary"] {
        background-color: #0967d2;
        border: none;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    button[kind="primary"]:hover { background-color: #0552b5; }

    /* Info/warning/error boxes — softer */
    div[data-baseweb="notification"] { border-radius: 6px; }

    /* Dataframes — tighter rows */
    [data-testid="stDataFrame"] { font-size: 0.88rem; }

    /* Dividers */
    hr { margin: 1.2rem 0; border-color: #e4e7eb; }

    /* Caption cleanup */
    [data-testid="stCaptionContainer"] { color: #7b8794; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ────────────────────────────────────────────────────────────────
# Policy — loaded once per session
# ────────────────────────────────────────────────────────────────

@st.cache_resource
def _load_policy():
    return load_policy()


try:
    policy = _load_policy()
except Exception as exc:
    st.error(f"Failed to load policy from {DEFAULT_POLICY_PATH}: {exc}")
    st.stop()


# ────────────────────────────────────────────────────────────────
# Session state defaults
# ────────────────────────────────────────────────────────────────

_DEFAULTS = {
    "cash_budget": 0.0,
    "target_cash_reserve": None,  # None => fall back to policy.cash_reserve
    "planned_withdrawal": 0.0,
    "ib_snapshot": None,
    "price_load": None,
    "target_weights": None,
    "proposed_trades": None,
    "explanation": None,
    "execution_receipt": None,
}
for key, default in _DEFAULTS.items():
    st.session_state.setdefault(key, default)


# ────────────────────────────────────────────────────────────────
# Sidebar — policy summary + step navigator status
# ────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Policy")
    st.caption(f"`{DEFAULT_POLICY_PATH.name}` — edit + restart to change")
    st.markdown(f"**{policy.name}** (v{policy.version})")
    for _h in policy.holdings:
        st.markdown(f"- {_h.fund.ticker}: `{_h.weight:.0%}`  \n  {_h.fund.name}")
    st.markdown(
        f"Benchmark: `{policy.benchmark.ticker}`  \n"
        f"Rebalance: beyond {policy.drift_threshold:.0%} drift  \n"
        f"Trailing stop: "
        f"{'none' if policy.trailing_stop_pct == 0 else f'{policy.trailing_stop_pct:.0%}'}  \n"
        f"Cash reserve: `${policy.cash_reserve:,.0f}`"
        + (f"  \nCash sleeve: `{policy.cash_sleeve.ticker}` (never traded)"
           if policy.cash_sleeve is not None else "")
    )

    st.divider()
    st.caption("Progress")
    _step_status = [
        ("1 · Cash budget", st.session_state["cash_budget"] > 0 or st.session_state["ib_snapshot"] is not None),
        ("2 · Data collected", st.session_state["price_load"] is not None),
        ("3 · Target checked", st.session_state["target_weights"] is not None),
        ("4 · Trades proposed", st.session_state["proposed_trades"] is not None),
        ("5 · Explained", st.session_state["explanation"] is not None),
        ("6 · Sent to IBKR", st.session_state["execution_receipt"] is not None),
        ("7 · Summary", st.session_state["execution_receipt"] is not None),
    ]
    for label, done in _step_status:
        st.markdown(f"{'✅' if done else '⬜️'} {label}")


# ────────────────────────────────────────────────────────────────
# Main — seven tabs, one per step
# ────────────────────────────────────────────────────────────────

st.title("ETFTrader")
st.caption(
    "Deterministic pipeline (see `src/`) + LLM narration. "
    "Nothing goes to IBKR until you flip the BIG switch on tab 6."
)

tab_setup, tab_collect, tab_target, tab_propose, tab_explain, tab_send, tab_summary = st.tabs(
    [
        "1 · Cash",
        "2 · Collect",
        "3 · Target",
        "4 · Propose",
        "5 · Explain",
        "6 · Send",
        "7 · Summary",
    ]
)


with tab_setup:
    st.header("Step 1 — cash + live IBKR snapshot")
    st.markdown(
        "**Target cash reserve** = how much cash you want left in the "
        "account after the rebalance. That is your buffer. The proposal "
        "will size the portfolio to leave exactly that amount unallocated "
        "(subject to drift bands). Set it to 0 for full deployment.\n\n"
        "**Planned withdrawal** = cash you will transfer out. It is kept on top "
        "of the reserve, so the rebalance does not invest it.\n\n"
        "**Additional cash** is only for **wire deposits in transit** — money "
        "you have moved to IB but that the read-only snapshot cannot see "
        "yet. Leave at 0 in almost all cases."
    )

    cash_col, ib_col = st.columns([1, 2])
    with cash_col:
        st.number_input(
            "Target cash reserve after rebalance (USD)",
            min_value=0.0,
            step=1000.0,
            format="%.0f",
            key="target_cash_reserve_input",
            value=float(
                st.session_state.get("target_cash_reserve")
                if st.session_state.get("target_cash_reserve") is not None
                else policy.cash_reserve
            ),
            help=(
                f"Cash you want to keep unallocated after the rebalance. "
                f"Default is the policy's cash_reserve "
                f"(${policy.cash_reserve:,.0f} from the current TOML)."
            ),
        )
        # Persist the input into the actual state key
        st.session_state["target_cash_reserve"] = (
            st.session_state["target_cash_reserve_input"]
        )

        st.number_input(
            "Planned withdrawal — cash to keep for a transfer out (USD)",
            min_value=0.0,
            step=1000.0,
            format="%.0f",
            key="planned_withdrawal",
            help=(
                "Added to the cash reserve for this proposal only. Set it back "
                "to 0 once the transfer has left the account and the snapshot "
                "shows the lower cash balance."
            ),
        )

        st.number_input(
            "Additional cash — wire deposits in transit only (USD)",
            min_value=0.0,
            step=1000.0,
            format="%.0f",
            key="cash_budget",
            help=(
                "Only for cash you have wired to IB that the snapshot "
                "does not see yet. Almost always 0. Money already in the "
                "account is captured by the IB snapshot NAV."
            ),
        )

    with ib_col:
        st.markdown("**IB Gateway (read-only)**")
        c1, c2, c3 = st.columns(3)
        with c1:
            ib_host = st.text_input("Host", value=DEFAULT_IB_HOST)
        with c2:
            ib_port = st.number_input(
                "Port", value=DEFAULT_IB_PORT, step=1, format="%d",
                help="4001 live, 4002 paper",
            )
        with c3:
            ib_client_id = st.number_input(
                "Client ID", value=DEFAULT_IB_CLIENT_ID, step=1, format="%d",
                help="Applet reserves 30; script defaults use 1/2/5/15/22.",
            )

        if st.button("Pull snapshot", type="primary"):
            with st.spinner("Connecting to IB Gateway..."):
                # Rotate client ID within a small band around the user's
                # default. IB refuses re-connection under an ID whose
                # previous session hasn't been cleaned up (error 326).
                # Streamlit's rerun model + a hanging connection makes this
                # common. Retry across a small range instead of failing.
                ib = None
                snap = None
                candidate_ids = [int(ib_client_id)] + [
                    int(ib_client_id) + i for i in range(1, 10)
                ]
                last_exc: Exception | None = None
                for cid in candidate_ids:
                    try:
                        ib = connect_read_only(
                            host=ib_host,
                            port=int(ib_port),
                            client_id=cid,
                        )
                        snap = fetch_snapshot(ib)
                        try:
                            ib.disconnect()
                        except Exception:  # noqa: BLE001
                            pass
                        if cid != int(ib_client_id):
                            st.info(
                                f"Client ID {ib_client_id} was busy — "
                                f"connected under {cid} instead. Next "
                                f"snapshot will try {ib_client_id} again."
                            )
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        # Best-effort cleanup before trying the next ID.
                        if ib is not None:
                            try:
                                ib.disconnect()
                            except Exception:
                                pass
                            ib = None
                        # If it's clearly not a client-id collision, don't
                        # keep trying other IDs — surface the real error.
                        if "326" not in str(exc) and "already in use" not in str(exc):
                            break

                if snap is not None:
                    st.session_state["ib_snapshot"] = snap
                    st.session_state["ib_target"] = (ib_host, int(ib_port))
                    hist = append_nav_snapshot(snap)
                    st.session_state["nav_history"] = hist
                    st.success(
                        f"Connected to {snap.account} — "
                        f"{len(snap.positions)} positions, "
                        f"{len(snap.open_orders)} open orders."
                    )
                else:
                    st.session_state["ib_snapshot"] = None
                    st.error(
                        f"IB connection failed after trying client IDs "
                        f"{candidate_ids[0]}–{candidate_ids[-1]}. "
                        f"Last error: {last_exc}. Fix: kill any lingering "
                        f"Python process holding a socket, or restart IB "
                        f"Gateway."
                    )

    snap = st.session_state.get("ib_snapshot")
    if snap is not None:
        st.divider()

        # Row 1 — top-line financial state (mirrors Client Portal top strip)
        r1c1, r1c2, r1c3, r1c4, r1c5 = st.columns(5)
        r1c1.metric("NAV", f"${snap.nav:,.0f}")
        r1c2.metric("Cash", f"${snap.cash:,.0f}")
        r1c3.metric("Buying Power", f"${snap.buying_power:,.0f}")
        r1c4.metric(
            "Daily P&L",
            "—" if snap.daily_pnl != snap.daily_pnl else f"${snap.daily_pnl:,.0f}",
        )
        r1c5.metric("Unrealized P&L", f"${snap.unrealized_pnl_reported:,.0f}")

        # Row 2 — margin / liquidity health
        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns(5)
        r2c1.metric("Realized P&L", f"${snap.realized_pnl_reported:,.0f}")
        r2c2.metric("Excess Liquidity", f"${snap.excess_liquidity:,.0f}")
        r2c3.metric("Available Funds", f"${snap.available_funds:,.0f}")
        r2c4.metric("Maintenance", f"${snap.maint_margin:,.0f}")
        r2c5.metric("Initial Margin", f"${snap.init_margin:,.0f}")

        st.caption(
            f"Account **{snap.account}** · "
            f"Snapshot at {snap.timestamp:%Y-%m-%d %H:%M:%S %Z} · "
            f"P&L values are as reported by IB (`Daily` from `reqPnL`, "
            f"`Realized`/`Unrealized` from `accountSummary`)."
        )

        st.subheader("Equity curve — current book, back-projected")

        ec1, ec2 = st.columns([1, 4])
        with ec1:
            window_label = st.selectbox(
                "Window",
                options=["3 months", "6 months", "1 year", "2 years"],
                index=2,
            )
            window_days = {
                "3 months": 90, "6 months": 180,
                "1 year": 365, "2 years": 730,
            }[window_label]
        with ec2:
            st.caption(
                "Value of the **currently-held** positions, back-projected "
                "using historical prices for those tickers × today's share "
                "counts, plus today's cash held flat. Ignores past trades "
                "and cash flow changes — so this is *not* actual P&L, it "
                "is the trajectory the book you hold **now** would have "
                "shown if held unchanged. Useful for judging whether the "
                "current basket has grown or drifted sideways."
            )

        try:
            curve = back_project_equity_curve(snap, days=window_days)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Back-projection failed: {exc}")
            curve = None

        if curve is None or curve.empty:
            st.info(
                "Could not build the curve — no historical prices in the "
                "cache for the held tickers. Refresh the price cache in "
                "tab 2 and try again."
            )
        else:
            # Show the total line as the primary chart, plus a compact
            # summary of start/end/delta.
            start_val = float(curve["total"].iloc[0])
            end_val = float(curve["total"].iloc[-1])
            delta_pct = (end_val / start_val - 1.0) if start_val > 0 else float("nan")
            days_covered = (curve.index[-1] - curve.index[0]).days

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Start", f"${start_val:,.0f}")
            m2.metric("End", f"${end_val:,.0f}")
            m3.metric("Change", f"${end_val - start_val:,.0f}",
                      f"{delta_pct:+.1%}" if delta_pct == delta_pct else "—")
            m4.metric("Days covered", f"{days_covered}")

            st.line_chart(curve[["total", "book_value", "cash"]])
            st.caption(
                f"Chart shows total, book value (positions × price), and "
                f"cash (flat at today's ${snap.cash:,.0f}). {days_covered} "
                f"trading days plotted."
            )

        pos_col, ord_col = st.columns(2)
        with pos_col:
            st.subheader(f"Positions ({len(snap.positions)})")
            st.dataframe(
                snap.positions_df(),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "avg_cost": st.column_config.NumberColumn(format="$%.2f"),
                    "market_price": st.column_config.NumberColumn(format="$%.2f"),
                    "market_value": st.column_config.NumberColumn(format="$%.0f"),
                    "daily_pnl": st.column_config.NumberColumn(format="$%.0f"),
                    "unrealized_pnl": st.column_config.NumberColumn(format="$%.0f"),
                    "unrealized_pct": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )
        with ord_col:
            st.subheader(f"Open orders ({len(snap.open_orders)})")
            n_trails = len(snap.open_trails)
            if n_trails:
                st.caption(
                    f"🛡️ {n_trails} protective TRAIL(s) already in place — "
                    f"the Propose panel will layer new TRAILs only on **new** shares."
                )
            st.dataframe(
                snap.orders_df(),
                hide_index=True,
                use_container_width=True,
            )
    else:
        st.info(
            "Snapshot not yet loaded. Make sure IB Gateway is running and "
            "**Read-Only API is on** (Global Config → API → Settings), then "
            "click *Pull snapshot*."
        )


with tab_collect:
    st.header("Step 2 — refresh and load prices")
    st.markdown(
        "Prices come from **FMP, dividend-adjusted** (total return) for the "
        "strategy's funds and its benchmark; Interactive Brokers supplies the "
        "account and places orders. Loading stays locked until prices reach the "
        "last completed session. On load, a missing fund, a stale fund or an "
        "impossible one-day move halts the run."
    )
    fund_symbols = [f.fmp_symbol for f in policy.funds]
    price_status = fmp_prices.price_data_status(fund_symbols, processed_dir=DEFAULT_PROCESSED_DIR)

    m1, m2, m3 = st.columns(3)
    m1.metric("Last price bar",
              f"{price_status.panel_end:%Y-%m-%d}" if price_status.panel_end is not None else "—")
    m2.metric("Last completed session", f"{price_status.expected_session:%Y-%m-%d}")
    m3.metric("Funds in panel", f"{price_status.n_tickers}" if price_status.n_tickers else "—")

    if price_status.is_current:
        st.success(f"Prices current: {price_status.reason}.")
    else:
        st.warning(f"Prices not loadable: {price_status.reason}. Refresh before loading.")
    for note in st.session_state.get("refresh_notes") or []:
        st.info(note)

    if st.button("Refresh prices from FMP",
                 type="secondary" if price_status.is_current else "primary"):
        with st.status(f"Refreshing {len(fund_symbols)} funds from FMP…",
                       expanded=True) as refresh_box:
            price_bar = st.progress(0, text="Starting…")

            def _price_progress(done: int, total: int, ticker: str) -> None:
                price_bar.progress(min(done / max(total, 1), 1.0),
                                   text=f"{done} / {total} funds · {ticker}")

            try:
                summary = fmp_prices.refresh_prices(
                    fund_symbols, policy.benchmark.fmp_symbol,
                    processed_dir=DEFAULT_PROCESSED_DIR, progress_callback=_price_progress,
                )
            except fmp_prices.FmpPriceError as exc:
                refresh_box.update(label=f"Price refresh failed: {exc}", state="error")
                st.stop()
            counts = ", ".join(f"{k} {v}" for k, v in sorted(summary.counts.items()))
            refresh_box.update(
                label=(f"Prices refreshed in {summary.elapsed_sec:.0f}s — "
                       f"{summary.n_panel_tickers} funds through "
                       f"{summary.panel_end:%Y-%m-%d} ({counts})."),
                state="complete", expanded=False,
            )
        notes = [f"Last price refresh: {summary.n_requested} funds ({counts})."]
        if summary.failed:
            notes.append(f"FMP returned no data for: {', '.join(summary.failed)}. Loading "
                         f"will halt if any of them is a strategy fund.")
        for key in ("price_load", "target_weights", "proposed_trades", "explanation"):
            st.session_state[key] = None
        st.session_state["refresh_notes"] = notes
        st.rerun()

    if st.button("Load prices", type="primary" if price_status.is_current else "secondary",
                 disabled=not price_status.is_current,
                 help="Locked until prices are current — refresh first."):
        try:
            load = collect_prices(policy, processed_dir=DEFAULT_PROCESSED_DIR)
            st.session_state["price_load"] = load
            for k in ("proposed_trades", "explanation"):
                st.session_state[k] = None
            st.success(f"Loaded `{load.source}` — {load.n_tickers} funds, "
                       f"{load.start_date:%Y-%m-%d} → {load.end_date:%Y-%m-%d}.")
        except (FileNotFoundError, MissingFundError, StalePriceDataError,
                RawPriceBasisError) as exc:
            st.session_state["price_load"] = None
            st.error(f"Load failed: {exc}")

    load = st.session_state.get("price_load")
    if load is not None:
        last = load.prices.iloc[-1]
        perf = pd.DataFrame({
            "Fund": [f.name for f in policy.funds],
            "Last close (USD)": [last[f.ticker] for f in policy.funds],
            **{label: [load.prices[f.ticker].iloc[-1]
                       / load.prices[f.ticker].asof(load.end_date - offset) - 1
                       for f in policy.funds]
               for label, offset in (("1 month", pd.DateOffset(months=1)),
                                     ("1 year", pd.DateOffset(years=1)),
                                     ("3 years", pd.DateOffset(years=3)))},
        }, index=[f.ticker for f in policy.funds])
        st.dataframe(perf, use_container_width=True, column_config={
            "Last close (USD)": st.column_config.NumberColumn(format="$%.2f"),
            **{c: st.column_config.NumberColumn(format="percent")
               for c in ("1 month", "1 year", "3 years")},
        })
        st.caption("Total return to the last close, dividend-adjusted, USD. "
                   f"{policy.benchmark.ticker} is the benchmark.")


with tab_target:
    st.header("Step 3 — target and drift")
    targets = target_weights(policy)
    st.session_state["target_weights"] = targets
    st.markdown(
        "The strategy holds fixed weights; there is no scoring or optimiser. A "
        f"rebalance is due when a fund is more than **{policy.drift_threshold:.0%}** "
        "from target, when no target fund is held, or when the account holds funds "
        "outside the strategy."
    )
    snap = st.session_state.get("ib_snapshot")
    check = check_drift(snap, policy) if snap is not None else None
    st.dataframe(pd.DataFrame({
        "Fund": [h.fund.name for h in policy.holdings],
        "ISIN": [h.fund.isin for h in policy.holdings],
        "Target": targets.values,
        "Current": check.current.values if check is not None else [None] * len(targets),
        "Drift": check.drift.values if check is not None else [None] * len(targets),
    }, index=targets.index), use_container_width=True, column_config={
        c: st.column_config.NumberColumn(format="percent") for c in ("Target", "Current", "Drift")
    })
    if check is None:
        st.info("Pull the live snapshot in tab 1 to see current weights and drift.")
    elif check.needs_rebalance:
        st.warning("Rebalance due: " + "; ".join(check.reasons) + ".")
    else:
        st.success(f"No rebalance due: largest drift {check.max_abs_drift:.1%}, inside the "
                   f"{policy.drift_threshold:.0%} band.")


with tab_propose:
    st.header("Step 4 — proposed trades")
    st.markdown(
        "Blotter with **Buy** (fresh position), **Sell** (reduce / exit), and "
        "**Extend** (add to existing). "
        + ("No trailing stops: none is attached to buys, and every existing stop is "
           "cancelled before the sale it would otherwise exceed."
           if policy.trailing_stop_pct == 0 else
           f"Every BUY / EXTEND gets a `{policy.trailing_stop_pct:.0%}` trailing stop.")
    )

    snap = st.session_state.get("ib_snapshot")
    weights = st.session_state.get("target_weights")
    cash_budget = float(st.session_state.get("cash_budget") or 0.0)
    # Target cash reserve overrides the policy default if the operator
    # set it in Step 1. This is what the operator actually controls when
    # sizing a rebalance — "how much cash do I want left when done."
    target_reserve = st.session_state.get("target_cash_reserve")
    base_reserve = float(target_reserve) if target_reserve is not None else policy.cash_reserve
    withdrawal = float(st.session_state.get("planned_withdrawal") or 0.0)
    # The operator's reserve plus any planned withdrawal, substituted into the
    # frozen policy for this proposal only.
    import dataclasses as _dc
    effective_policy = _dc.replace(policy, cash_reserve=base_reserve + withdrawal)

    if snap is None:
        st.info("Pull the live snapshot in tab 1 first.")
    elif weights is None:
        st.info("Open tab 3 to set the target first.")
    else:
        deploy_surplus = st.checkbox(
            "Deploy surplus cash down to the reserve",
            value=True,
            help=(
                "After the main rebalance, any cash left above the target "
                "reserve is deployed into under-weight retained positions "
                "(largest gap first, capped at each position's target). "
                "Untick for a pure drift rebalance — surplus cash then "
                "stays in the account."
            ),
        )
        c1, c2 = st.columns([1, 3])
        with c1:
            if st.button("Generate proposal", type="primary"):
                with st.spinner("Comparing target to live positions…"):
                    try:
                        load = st.session_state.get("price_load")
                        proposal = propose_trades(
                            snapshot=strategy_snapshot(snap, policy),
                            target_weights=weights,
                            cash_budget=cash_budget,
                            policy=effective_policy,
                            prices=load.prices if load is not None else None,
                            deploy_surplus=deploy_surplus,
                        )
                        st.session_state["proposed_trades"] = proposal
                        st.session_state["explanation"] = None
                        # A new proposal invalidates the preview and the gates.
                        st.session_state["dry_receipt"] = None
                        for _k in ("apply_gate_readonly_off", "apply_gate_confirmed",
                                   "apply_gate_queue_open"):
                            st.session_state.pop(_k, None)
                        st.success(
                            f"Proposal built — {len(proposal.trades)} trades, "
                            f"turnover \\${proposal.turnover_notional:,.0f} "
                            f"({proposal.turnover_pct_of_nav:.1%} NAV). "
                            f"Target cash reserve: "
                            f"\\${effective_policy.cash_reserve:,.0f}."
                        )
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Proposal generation failed: {exc}")
        with c2:
            st.caption(
                f"Comparing snapshot from {snap.timestamp:%Y-%m-%d %H:%M} "
                f"against {len(weights)} target positions. "
                f"Wire deposit: **\\${cash_budget:,.0f}**. "
                f"Planned withdrawal: **\\${withdrawal:,.0f}** (kept in cash). "
                + (f"Cash sleeve {policy.cash_sleeve.ticker} is left untouched and "
                   f"outside the strategy book. " if policy.cash_sleeve is not None else "")
                + f"Cash kept after the rebalance: "
                f"**\\${effective_policy.cash_reserve:,.0f}** "
                f"(reserve \\${base_reserve:,.0f} + withdrawal \\${withdrawal:,.0f}; "
                f"policy default reserve \\${policy.cash_reserve:,.0f})."
            )

    proposal = st.session_state.get("proposed_trades")
    if proposal is not None and snap is None:
        # Stale session state: proposal was cached but the snapshot it
        # was built against is gone (browser refresh, app restart, etc.).
        # Rendering the metrics section would crash on `snap.nav`.
        st.warning(
            "A proposal is cached from an earlier session, but the live "
            "snapshot has been cleared. Re-pull the snapshot in tab 1, "
            "then re-run the proposal here."
        )
        st.session_state["proposed_trades"] = None
        proposal = None

    if proposal is not None:
        st.divider()

        # ────────────────────────────────────────────────────────
        # Headline metrics
        # ────────────────────────────────────────────────────────
        st.subheader("Proposal summary")

        n_buys = sum(1 for t in proposal.trades if t.action == ACTION_BUY)
        n_sells = sum(1 for t in proposal.trades if t.action == ACTION_SELL)
        n_extends = sum(1 for t in proposal.trades if t.action == ACTION_EXTEND)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Trades", f"{len(proposal.trades)}")
        m2.metric("Buy · Sell · Extend", f"{n_buys} · {n_sells} · {n_extends}")
        m3.metric("Turnover", f"${proposal.turnover_notional:,.0f}",
                  f"{proposal.turnover_pct_of_nav:.1%} of NAV")
        m4.metric("Est. cost", f"${proposal.total_est_cost:,.0f}")
        m5.metric("Positions after", f"{proposal.n_positions_after}",
                  f"target {len(policy.holdings)}")
        m6.metric("Cash after", f"${proposal.cash_after:,.0f}",
                  f"kept ${effective_policy.cash_reserve:,.0f}")

        # ────────────────────────────────────────────────────────
        # Warnings
        # ────────────────────────────────────────────────────────
        if proposal.warnings:
            with st.expander(f"⚠️ {len(proposal.warnings)} warning(s)",
                             expanded=True):
                for w in proposal.warnings:
                    st.markdown(f"- {w}")

        # ────────────────────────────────────────────────────────
        # Blotter
        # ────────────────────────────────────────────────────────
        st.subheader("Blotter")

        if not proposal.trades:
            st.info(
                "No trades proposed. Portfolio is inside drift thresholds "
                "and the target basket matches current holdings. Nothing to do."
            )
        else:
            blotter = pd.DataFrame([
                {
                    "Ticker": t.ticker,
                    "Action": t.action,
                    "Δ shares": t.delta_shares,
                    "Current shares": t.current_shares,
                    "Target shares": t.target_shares,
                    "Price": t.market_price,
                    "Notional": t.delta_notional,
                    "Est. cost": t.est_cost,
                    "Current %": t.current_weight_pct,
                    "Target %": t.target_weight_pct,
                    "Gap": t.weight_gap_pct,
                }
                for t in proposal.trades
            ])
            # Sort: SELL first, then EXTEND, then BUY; within each by notional desc.
            action_order = {ACTION_SELL: 0, ACTION_EXTEND: 1, ACTION_BUY: 2}
            blotter["_ord"] = blotter["Action"].map(action_order)
            blotter = blotter.sort_values(
                ["_ord", "Notional"], ascending=[True, False],
            ).drop(columns="_ord").reset_index(drop=True)

            st.dataframe(
                blotter,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Ticker": st.column_config.TextColumn(width="small"),
                    "Action": st.column_config.TextColumn(width="small"),
                    "Δ shares": st.column_config.NumberColumn(format="%+d"),
                    "Current shares": st.column_config.NumberColumn(format="%d"),
                    "Target shares": st.column_config.NumberColumn(format="%d"),
                    "Price": st.column_config.NumberColumn(format="$%.2f"),
                    "Notional": st.column_config.NumberColumn(format="$%,.0f"),
                    "Est. cost": st.column_config.NumberColumn(format="$%.2f"),
                    "Current %": st.column_config.NumberColumn(format="%.2f%%"),
                    "Target %": st.column_config.NumberColumn(format="%.2f%%"),
                    "Gap": st.column_config.NumberColumn(format="%+.2f%%"),
                },
            )

        # ────────────────────────────────────────────────────────
        # What is being bought
        # ────────────────────────────────────────────────────────
        if any(t.action in (ACTION_BUY, ACTION_EXTEND) for t in proposal.trades):
            st.subheader("Buying into")
            names = {f.ticker: f.name for f in policy.funds}
            st.dataframe(pd.DataFrame([
                {"Ticker": tr.ticker, "Fund": names.get(tr.ticker, "—"),
                 "Action": tr.action, "Notional": tr.delta_notional}
                for tr in proposal.trades if tr.action in (ACTION_BUY, ACTION_EXTEND)
            ]).sort_values("Notional", ascending=False), hide_index=True,
                use_container_width=True,
                column_config={"Notional": st.column_config.NumberColumn(format="$%,.0f")})

        # ────────────────────────────────────────────────────────
        # Cash + investable summary
        # ────────────────────────────────────────────────────────
        st.divider()
        # Display only: the sleeve's value straight from the positions, so a
        # guard in strategy_snapshot (working order, non-USD position) cannot
        # stop tabs 5-7 rendering — the order monitor is needed most then.
        _sleeve_value = sum(
            float(p.market_value) for p in snap.positions
            if policy.cash_sleeve is not None and p.ticker == policy.cash_sleeve.ticker
        )
        st.caption(
            f"NAV before: **${snap.nav:,.0f}** · "
            + (f"Cash sleeve (untouched): **${_sleeve_value:,.0f}** · "
               if policy.cash_sleeve is not None else "")
            + f"Cash budget: **${cash_budget:,.0f}** · "
            f"Cash kept: **${effective_policy.cash_reserve:,.0f}** · "
            f"Investable NAV (target basket total): **${proposal.investable_nav:,.0f}**"
        )


with tab_explain:
    st.header("Step 5 — why these trades?")
    st.markdown(
        "**Deterministic first, LLM narrates.** The plain-English summary "
        "below is generated directly from the proposal — the same numbers, "
        "no LLM in the loop. When an Anthropic API key is configured you "
        "can also get a richer Claude narration and ask questions about "
        "specific trades. Claude sees the proposal as ground truth and "
        "cannot invent or override any number."
    )

    proposal = st.session_state.get("proposed_trades")
    if proposal is None:
        st.info("Generate the proposal in tab 4 first.")
    else:
        # ────────────────────────────────────────────────────
        # Deterministic narration — always available
        # ────────────────────────────────────────────────────
        deterministic = narrate_proposal(
            proposal, policy_name=policy.name,
        )
        st.subheader("Deterministic summary")
        st.markdown(deterministic)

        # Persist for the record.
        st.session_state["explanation"] = deterministic

        st.divider()

        # ────────────────────────────────────────────────────
        # LLM narration + Q&A — optional
        # ────────────────────────────────────────────────────
        st.subheader("Claude — narration + Q&A")

        if not anthropic_available():
            st.info(
                "**Anthropic Claude is not configured.** To enable, add "
                "`ANTHROPIC_API_KEY=…` to `.env` and restart the applet. "
                "Get a key from "
                "[console.anthropic.com](https://console.anthropic.com/settings/keys). "
                "Approximate cost: $0.01–0.05 per rebalance narration."
            )
        else:
            c1, c2, c3 = st.columns([1, 1, 2])
            with c1:
                model = st.text_input(
                    "Model",
                    value=DEFAULT_ANTHROPIC_MODEL,
                    key="anthropic_model_input",  # scoped so DEFAULT bumps reflect on reload
                    help="Anthropic model ID. Default is the latest Opus "
                         "verified against your API key.",
                )
            with c2:
                thinking_effort = st.selectbox(
                    "Thinking",
                    options=["off", "low", "medium", "high"],
                    index=2,  # medium
                    help=(
                        "Extended thinking: Claude reasons before answering. "
                        "off = fastest / cheapest; medium = default, ~2-3x "
                        "cost, meaningfully better on nuanced trade analysis; "
                        "high = 5-8x cost, for hard questions."
                    ),
                )
            with c3:
                st.caption(
                    "Claude is instructed to explain WHY the trades make sense "
                    "given the strategy — not to invent numbers or propose "
                    "alternatives. If the model contradicts the deterministic "
                    "summary on a factual claim, trust the deterministic one."
                )

            _effort_kwarg = None if thinking_effort == "off" else thinking_effort
            if st.button("Generate LLM narration", type="primary"):
                with st.spinner(
                    "Claude is thinking about the proposal…" if _effort_kwarg
                    else "Claude is reading the proposal…"
                ):
                    try:
                        llm_text = narrate_with_claude(
                            proposal=proposal,
                            deterministic_narration=deterministic,
                            user_question=None,
                            model=model,
                            thinking_effort=_effort_kwarg,
                            strategy_context=describe_strategy(policy),
                        )
                        st.session_state["llm_narration"] = llm_text
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"LLM narration failed: {exc}")

            llm_narration = st.session_state.get("llm_narration")
            if llm_narration:
                st.markdown("**Claude's narration:**")
                st.markdown(llm_narration)

            st.divider()

            # Q&A
            st.markdown("**Ask a question about the proposal.**")
            question = st.text_area(
                "Question",
                placeholder="e.g. Why sell XLK? Which trades change the "
                            "portfolio's momentum tilt most?",
                height=80,
                label_visibility="collapsed",
            )
            if st.button("Ask Claude", disabled=not question):
                with st.spinner(
                    "Claude is thinking about your question…" if _effort_kwarg
                    else "Claude is answering…"
                ):
                    try:
                        answer = narrate_with_claude(
                            proposal=proposal,
                            deterministic_narration=deterministic,
                            user_question=question,
                            model=model,
                            thinking_effort=_effort_kwarg,
                            strategy_context=describe_strategy(policy),
                        )
                        # Keep a small Q&A log for the session.
                        qa_log = st.session_state.setdefault("qa_log", [])
                        qa_log.append({"q": question, "a": answer})
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Claude Q&A failed: {exc}")

            qa_log = st.session_state.get("qa_log") or []
            if qa_log:
                st.markdown("---")
                st.markdown("**Q&A log this session:**")
                for i, entry in enumerate(reversed(qa_log[-5:]), 1):
                    with st.expander(f"Q{len(qa_log) - i + 1}: {entry['q'][:80]}…"
                                     if len(entry['q']) > 80
                                     else f"Q{len(qa_log) - i + 1}: {entry['q']}"):
                        st.markdown(entry["a"])


with tab_send:
    st.header("Step 6 — send to IBKR")

    proposal = st.session_state.get("proposed_trades")
    snap = st.session_state.get("ib_snapshot")

    if proposal is None or snap is None:
        st.info("Generate a proposal in tab 4 first.")
    else:
        # ────────────────────────────────────────────────────
        # Pre-flight: existing TRAILs on tickers being SOLD
        # ────────────────────────────────────────────────────
        # Long-only (2026-09-15): the proposal's stop plan cancels every stop
        # that would exceed the shares held after the trades, before any sell,
        # and covers any short. Execution refuses a proposal that breaks this.
        _n_cancel = sum(len(s.cancel_orders) for s in proposal.stop_plan)
        _n_recover = sum(s.recover_stop_shares for s in proposal.stop_plan)
        _n_cover = sum(1 for t in proposal.trades if t.action == ACTION_COVER)
        if _n_cancel or _n_cover:
            st.info(
                f"🛡️ **Long-only stop plan:** cancel **{_n_cancel}** trailing stop(s) "
                f"that would exceed shares held after the trades (cancelled first, "
                f"by the client that placed them), re-cover **{_n_recover:,}** shares "
                f"with fresh stops, and cover **{_n_cover}** short position(s)."
            )

        # ────────────────────────────────────────────────────
        # Dry-run preview
        # ────────────────────────────────────────────────────
        st.subheader("Dry-run preview")
        st.caption(
            "Shows the exact payloads that would go to IB. **No orders are "
            "placed at this step.** Review carefully before enabling the "
            "Apply gate below."
        )
        check_contracts = st.checkbox(
            "Check every contract with IB (read-only connection)", value=True,
            help="Looks up each fund on IB and checks its ISIN, currency and "
                 "contract id, and uses the real price tick for the limits. "
                 "Untick to preview without the gateway (contracts unchecked).",
        )
        if st.button("Refresh dry-run preview"):
            with st.spinner("Simulating…"):
                ib_dry = None
                try:
                    if check_contracts:
                        _host, _port = _ib_target()
                        ib_dry = connect_read_only(host=_host, port=_port, client_id=39)
                    dry_receipt = execute_proposal(
                        proposal=proposal, policy=policy, snapshot=snap,
                        ib=ib_dry, dry_run=True, audit_dir=DEFAULT_AUDIT_DIR,
                    )
                    st.session_state["dry_receipt"] = dry_receipt
                except Exception as exc:  # noqa: BLE001 — shown to the operator
                    st.session_state["dry_receipt"] = None
                    st.error(f"Dry-run failed: {exc}")
                finally:
                    if ib_dry is not None:
                        ib_dry.disconnect()

        dry_receipt = st.session_state.get("dry_receipt")
        if (dry_receipt is not None
                and dry_receipt.fingerprint != proposal_fingerprint(proposal)):
            # The preview belongs to an earlier proposal: never show it as
            # this one's, and never let Apply rest on it.
            st.session_state["dry_receipt"] = dry_receipt = None
            st.warning("The dry-run preview was for an earlier proposal. Refresh it.")
        if dry_receipt is not None:
            all_orders = (list(dry_receipt.cancel_results) + list(dry_receipt.results)
                          + list(dry_receipt.trail_results))
            preview_df = pd.DataFrame([
                {
                    "Ticker": r.ticker, "Action": r.action,
                    "Order": r.order_kind, "Shares": r.shares,
                    "Limit": r.limit_price,
                    "Trail %": (
                        f"{r.limit_or_trail_pct:.0%}"
                        if r.limit_or_trail_pct is not None else "—"
                    ),
                    "Payload": r.message,
                }
                for r in all_orders
            ])
            st.dataframe(preview_df, hide_index=True, use_container_width=True)
            st.caption(
                f"{len(dry_receipt.cancel_results)} stop cancellations (sent first) + "
                f"{len(dry_receipt.results)} limit orders + "
                f"{len(dry_receipt.trail_results)} trailing stops. "
                f"Audit log written to `{dry_receipt.audit_log_path}`."
            )

            # ────────────────────────────────────────────────
            # Market-hours pre-flight. Sales of US-listed funds fill in US
            # hours, buys of the UCITS funds in LSE hours; one run needs both.
            # ────────────────────────────────────────────────
            st.divider()
            _us, _lse = market_state(VENUE_US), market_state(VENUE_LSE)
            both_open = _us.is_open and _lse.is_open
            for _m, _tz in ((_us, "New York"), (_lse, "London")):
                (st.success if _m.is_open else st.warning)(
                    f"**{_m.venue}** {'OPEN' if _m.is_open else 'CLOSED'} — "
                    + (f"closes {_m.next_close:%H:%M} {_tz}" if _m.is_open
                       else f"opens {_m.next_open:%a %H:%M} {_tz}")
                )
            st.caption(
                "Sales wait for fills, then buys go only if the cash is there. "
                "Both venues are open together 09:30-11:30 New York (14:30-16:30 "
                "London). Exchange holidays are not modelled."
            )

            # ────────────────────────────────────────────────
            # Two-key gate + Apply
            # ────────────────────────────────────────────────
            st.error(
                "⚠️ **The next section places real orders in your live "
                "IBKR account.** Once the boxes are ticked and the "
                "button is pressed, the trades above will go through."
            )

            gate1 = st.checkbox(
                "IB Gateway **Read-Only API is OFF** (Global Config → API "
                "→ Settings → uncheck 'Read-Only API')",
                key="apply_gate_readonly_off",
            )
            gate2 = st.checkbox(
                "I understand this will place real orders in the live "
                "account and I have reviewed the dry-run preview above.",
                key="apply_gate_confirmed",
            )
            gate3 = True
            if not both_open:
                gate3 = st.checkbox(
                    "**Send outside the overlap** — I understand a venue is "
                    "closed: limit orders there wait for its next session, "
                    "and buys are skipped unless the sales fill within the wait.",
                    key="apply_gate_queue_open",
                )

            _host, _port = _ib_target()
            fingerprint = proposal_fingerprint(proposal)
            already_sent = st.session_state.get("sent_fingerprint") == fingerprint
            # Safety rule 1 (record 0021): the target is always shown in red.
            st.error(f"Target: {'**LIVE** ' if _port == LIVE_PORT else ''}gateway "
                     f"{_host}:{_port}, account **{snap.account}** (from the Step 1 "
                     f"snapshot; {LIVE_PORT} is live).")
            if already_sent:
                st.info("This proposal has been sent. Watch the monitor below; to "
                        "trade again, pull a fresh snapshot and rebuild the proposal.")

            apply_enabled = bool(gate1 and gate2 and gate3) and not already_sent
            if not apply_enabled and not already_sent:
                st.info("Tick the boxes above to enable the Apply button.")

            if st.button(
                "APPLY TO IBKR",
                type="primary",
                disabled=not apply_enabled,
            ):
                # Lock first: a rerun or second click can never send this again.
                st.session_state["sent_fingerprint"] = fingerprint
                from ib_insync import IB as _IB
                ib = None
                cid = None
                last_exc: Exception | None = None
                for cid in range(40, 50):
                    ib = _IB()
                    try:
                        ib.connect(_host, _port, clientId=cid, readonly=False, timeout=10)
                        break
                    except Exception as exc:  # noqa: BLE001 — retried, then shown
                        last_exc = exc
                        ib.disconnect()
                        ib = None
                        if "326" not in str(exc) and "already in use" not in str(exc):
                            break

                if ib is None:
                    st.session_state["sent_fingerprint"] = None  # nothing was sent
                    st.error(
                        f"Could not open a WRITE connection to {_host}:{_port}. "
                        f"Last error: {last_exc}. Confirm Gateway is running and "
                        f"Read-Only API is OFF. Nothing was sent."
                    )
                else:
                    with st.status("Sending orders to IBKR…", expanded=True) as sbox:
                        progress = st.progress(0.0)
                        label = st.empty()

                        def _cb(step: int, total: int, msg: str):
                            progress.progress(min(step / max(total, 1), 1.0))
                            label.markdown(f"`{step}/{total}` — {msg}")

                        connector = ClientConnector(_host, _port, primary=ib,
                                                    primary_client_id=cid)
                        try:
                            # The account as it is now, on the sending
                            # connection; execution refuses to send if it
                            # differs from what the proposal was built on.
                            fresh = fetch_snapshot(ib)
                            receipt = execute_proposal(
                                proposal=proposal, policy=policy, snapshot=fresh,
                                ib=ib, dry_run=False,
                                audit_dir=DEFAULT_AUDIT_DIR,
                                progress_callback=_cb,
                                client_connector=connector,
                                expected_account=snap.account,
                            )
                            st.session_state["execution_receipt"] = receipt
                            st.session_state["pre_execution_snapshot"] = fresh
                            sbox.update(
                                label=(
                                    f"Execution complete — {receipt.n_ok} OK / "
                                    f"{receipt.n_failed} failed. "
                                    f"See tab 7 for post-trade summary."
                                ),
                                state="complete", expanded=False,
                            )
                        except Exception as exc:  # noqa: BLE001 — shown; nothing hidden
                            sbox.update(label=f"Execution refused or failed: {exc}",
                                        state="error")
                            st.error(f"{type(exc).__name__}: {exc}")
                        finally:
                            connector.close()
                            ib.disconnect()

                    receipt = st.session_state.get("execution_receipt")
                    if receipt is not None:
                        st.success(
                            f"Wrote receipt to `{receipt.audit_log_path}`. "
                            f"Watch the live order monitor below, then open "
                            f"tab 7 for the post-trade view."
                        )

    # ────────────────────────────────────────────────────────
    # Live order monitor — the working blotter. Polls IB from a
    # fresh read-only connection (client-ID band 60-69) so it
    # keeps working across app reruns / reconnects, long after
    # the placing connection is gone. Operator watches fills
    # land here, then finishes cleanup in Step 7.
    # ────────────────────────────────────────────────────────
    _mon_receipt = st.session_state.get("execution_receipt")
    if _mon_receipt is None:
        # Browser refresh / app restart wiped session state, but every
        # send is journalled to disk. Offer to restore the blotter from
        # the audit log — monitoring only, NOTHING is re-sent.
        _audit_files = sorted(
            Path(DEFAULT_AUDIT_DIR).glob("execution_*.jsonl"), reverse=True,
        )[:10]
        if _audit_files:
            st.divider()
            st.subheader("📡 Live order monitor")
            st.info(
                "No execution in this browser session (a refresh clears "
                "the app's memory), but previous sends are journalled on "
                "disk. Restore one below to monitor its orders — this "
                "only *watches*; **nothing is re-sent to IB**."
            )
            _sel = st.selectbox(
                "Execution log (newest first — pick the real send, not "
                "the dry-run preview)",
                _audit_files,
                format_func=lambda p: p.name,
                key="mon_restore_sel",
            )
            if st.button("Restore for monitoring", type="primary"):
                from src.portfolio.execution import load_receipt_from_audit
                _restored = load_receipt_from_audit(_sel)
                if _restored.dry_run:
                    st.warning(
                        "That file is a dry-run preview (no real orders). "
                        "Pick the later-timestamped log from the actual send."
                    )
                elif not (_restored.results or _restored.trail_results):
                    st.warning("That file contains no orders.")
                else:
                    st.session_state["execution_receipt"] = _restored
                    st.rerun()

    if _mon_receipt is not None and not _mon_receipt.dry_run:
        st.divider()
        st.subheader("📡 Live order monitor")
        mon_c1, mon_c2, mon_c3 = st.columns([1, 1, 2])
        with mon_c1:
            mon_auto = st.toggle("Auto-refresh", value=True, key="mon_auto")
        with mon_c2:
            mon_secs = st.selectbox(
                "Every", [10, 30, 60], index=1,
                format_func=lambda s: f"{s} s", key="mon_interval",
            )
        with mon_c3:
            st.caption(
                "Statuses: **⏳ Pending market open** — waiting for the US "
                "session · **🔵 Working** — live in the market · "
                "**✅ Filled** · **❌ Cancelled** — use Step 7's retry of "
                "the unfilled remainder · **⚠️ Inactive** — needs manual attention."
            )

        @st.fragment(run_every=(f"{mon_secs}s" if mon_auto else None))
        def _order_monitor() -> None:
            from src.portfolio.execution import poll_order_statuses

            rec = st.session_state.get("execution_receipt")
            if rec is None:
                return
            mkt_now = market_state(VENUE_US)
            _mhost, _mport = _ib_target()

            ib_mon = None
            mon_exc: Exception | None = None
            for cid in range(60, 70):
                try:
                    ib_mon = connect_read_only(
                        host=_mhost, port=_mport,
                        client_id=cid,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    mon_exc = exc
                    ib_mon = None
            if ib_mon is None:
                st.error(f"Monitor: no read-only IB connection ({mon_exc})")
                return
            try:
                mon_rows = poll_order_statuses(rec, ib_mon)
            finally:
                try:
                    ib_mon.disconnect()
                except Exception:  # noqa: BLE001
                    pass

            def _label(s: str) -> str:
                if s in ("PreSubmitted", "Submitted"):
                    return ("⏳ Pending market open" if not mkt_now.is_open
                            else "🔵 Working")
                if s == "Filled":
                    return "✅ Filled"
                if s == "Filled (partial)":
                    return "🟡 Partial fill"
                if s in ("Cancelled", "ApiCancelled",
                         "Gone (cancelled/rejected)"):
                    return "❌ Cancelled"
                if s == "Inactive":
                    return "⚠️ Inactive"
                return s

            mon_df = pd.DataFrame(mon_rows)
            mon_df["State"] = mon_df["live_status"].map(_label)

            n_total = len(mon_df)
            n_filled = int((mon_df["live_status"] == "Filled").sum())
            n_working = int(mon_df["State"].isin(
                ["🔵 Working", "⏳ Pending market open"]).sum())
            n_attention = int(mon_df["State"].isin(
                ["❌ Cancelled", "⚠️ Inactive"]).sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Orders", n_total)
            k2.metric("Filled", n_filled)
            k3.metric("Working / pending", n_working)
            k4.metric("Needs attention", n_attention)
            st.progress(
                n_filled / max(n_total, 1),
                text=f"{n_filled}/{n_total} filled",
            )

            st.dataframe(
                mon_df[["ticker", "action", "order_kind", "shares",
                        "filled_qty", "avg_fill_price", "commission",
                        "State", "order_id"]].rename(columns={
                    "ticker": "Ticker", "action": "Action",
                    "order_kind": "Order", "shares": "Shares",
                    "filled_qty": "Filled",
                    "avg_fill_price": "Avg fill",
                    "commission": "Commission",
                    "order_id": "Order ID",
                }),
                hide_index=True, use_container_width=True,
                column_config={
                    "Avg fill": st.column_config.NumberColumn(format="%.2f"),
                    "Commission": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            mkt_note = ("US market OPEN"
                        if mkt_now.is_open
                        else f"US market opens {mkt_now.next_open:%a %H:%M} ET")
            st.caption(
                f"Last polled {pd.Timestamp.now():%H:%M:%S} local · "
                f"{mkt_note} · polling via read-only client IDs 60-69."
            )

        _order_monitor()


with tab_summary:
    st.header("Step 7 — post-trade summary")

    receipt = st.session_state.get("execution_receipt")
    pre = st.session_state.get("pre_execution_snapshot")

    if receipt is None:
        st.info("Send trades in tab 6 first — this tab populates automatically.")
    else:
        # ────────────────────────────────────────────────────
        # Execution result headline
        # ────────────────────────────────────────────────────
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Limit orders", f"{len(receipt.results)}")
        m2.metric("Trailing stops", f"{len(receipt.trail_results)}")
        m3.metric("Succeeded", f"{receipt.n_ok}")
        m4.metric("Failed", f"{receipt.n_failed}",
                  delta="0" if receipt.n_failed == 0 else f"{receipt.n_failed}",
                  delta_color=("normal" if receipt.n_failed == 0 else "inverse"))
        m5.metric("Dry run", "yes" if receipt.dry_run else "no")
        st.caption(
            f"Started {receipt.started_at} · Finished {receipt.finished_at}. "
            f"Audit log: `{receipt.audit_log_path}`."
        )

        # ────────────────────────────────────────────────────
        # Enrich receipt with fills / commissions
        # ────────────────────────────────────────────────────
        st.subheader("Cost summary")
        ec1, ec2 = st.columns([1, 3])
        with ec1:
            if st.button("Fetch fills + commissions from IB"):
                with st.spinner(
                    "Querying IB for actual fill prices and commissions…"
                ):
                    _rhost, _rport = _ib_target()
                    for cid in range(60, 70):
                        try:
                            ib_read = connect_read_only(
                                host=_rhost, port=_rport,
                                client_id=cid,
                            )
                            from src.portfolio.execution import (
                                load_receipt_from_audit,
                                refresh_receipt_from_ib,
                            )
                            enriched = refresh_receipt_from_ib(
                                receipt, ib_read,
                            )
                            # Also refresh the newest REAL retry batch so
                            # the reconciliation below shows the net
                            # per-ticker outcome, not just the original
                            # (permanently dead) order statuses.
                            try:
                                for _rl in sorted(
                                    Path(DEFAULT_AUDIT_DIR).glob(
                                        "retry_*.jsonl"), reverse=True,
                                ):
                                    _rr = load_receipt_from_audit(_rl)
                                    if not _rr.dry_run and _rr.results:
                                        st.session_state["retry_receipt"] = (
                                            refresh_receipt_from_ib(
                                                _rr, ib_read,
                                            )
                                        )
                                        break
                            except Exception:  # noqa: BLE001
                                pass
                            try:
                                ib_read.disconnect()
                            except Exception:
                                pass
                            st.session_state["execution_receipt"] = enriched
                            receipt = enriched
                            break
                        except Exception as exc:  # noqa: BLE001
                            if ("326" in str(exc) or "already in use" in str(exc)):
                                continue
                            st.error(f"Fetch failed: {exc}")
                            break
        with ec2:
            st.caption(
                "Queries IB account-wide (open orders + today's "
                "executions) for live status, weighted-average fill "
                "price, and commission per order ID. Works from any "
                "connection — including after an app restart. Also "
                "refreshes the headline Succeeded / Failed counts."
            )

        # If enriched, compute cost totals.
        all_orders = list(receipt.results) + list(receipt.trail_results)
        total_commission = sum(
            r.commission for r in all_orders if r.commission
        )
        # Slippage = (fill - reference) * signed shares.
        total_notional = 0.0
        total_slippage = 0.0
        signed_slippage = 0.0
        # Look up reference prices from the original proposal — or,
        # after a session wipe, from the audit log's source_trade rows.
        proposal = st.session_state.get("proposed_trades")
        if proposal is not None:
            ref_prices = {t.ticker: t.market_price for t in proposal.trades}
        else:
            ref_prices = {}
            if receipt.audit_log_path:
                try:
                    from src.portfolio.execution import (
                        load_reference_prices_from_audit,
                    )
                    ref_prices = {
                        k: v.market_price
                        for k, v in load_reference_prices_from_audit(
                            receipt.audit_log_path,
                        ).items()
                    }
                except Exception:  # noqa: BLE001
                    ref_prices = {}
        for r in receipt.results:  # only the main orders count for slippage
            if r.fill_price is None or r.filled_qty is None:
                continue
            ref = ref_prices.get(r.ticker)
            if ref is None:
                continue
            notional = abs(r.filled_qty) * r.fill_price
            total_notional += notional
            # For BUY / EXTEND: slippage cost = (fill - ref) * qty (positive is bad).
            # For SELL: slippage cost = (ref - fill) * qty (positive is bad).
            if r.action == "SELL":
                slip = (ref - r.fill_price) * r.filled_qty
            else:
                slip = (r.fill_price - ref) * r.filled_qty
            total_slippage += abs(slip)
            signed_slippage += slip

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total commission", f"${total_commission:,.2f}")
        c2.metric("Absolute slippage vs proposal price", f"${total_slippage:,.2f}")
        c3.metric("Net slippage cost", f"${signed_slippage:,.2f}",
                  help="Positive = worse than proposal reference price")
        c4.metric(
            "All-in cost",
            f"${total_commission + signed_slippage:,.2f}",
            f"{(total_commission + signed_slippage) / max(total_notional, 1) * 10_000:.1f} bps"
            if total_notional > 0 else "—",
        )
        if not any(r.fill_price for r in all_orders):
            st.caption(
                "Fill prices not yet populated. Click the button above to "
                "query IB, or wait a few seconds and try again if you just "
                "sent the orders."
            )

        # ────────────────────────────────────────────────────
        # Full scrollable order log
        # ────────────────────────────────────────────────────
        st.subheader(f"Order log ({len(all_orders)} orders)")
        st.caption(
            "Every attempt written to `~/trade_data/ETFTrader/execution_log/`. "
            "Scroll for the full detail."
        )
        result_df = pd.DataFrame([
            {
                "Ticker": r.ticker,
                "Action": r.action,
                "Order": r.order_kind,
                "Shares": r.shares,
                "Filled": r.filled_qty if r.filled_qty is not None else "—",
                "Fill price": (f"${r.fill_price:.4f}"
                                if r.fill_price is not None else "—"),
                "Commission": (f"${r.commission:.2f}"
                                if r.commission is not None else "—"),
                "Trail %": (f"{r.limit_or_trail_pct:.0%}"
                            if r.limit_or_trail_pct is not None else "—"),
                "Order ID": r.order_id if r.order_id is not None else "—",
                "Status": r.status,
                "Reason / message": (
                    r.cancel_reason if r.cancel_reason else r.message
                ),
                "Time": r.timestamp,
            }
            for r in all_orders
        ])
        # Sort so failures rise to the top.
        failure_status = {"Cancelled", "ApiCancelled", "Rejected", "Inactive", "ERROR",
                          "Filled (partial)", "Gone (cancelled/rejected)"}
        result_df["_ord"] = result_df["Status"].map(
            lambda s: 0 if s in failure_status else 1
        )
        result_df = result_df.sort_values(["_ord", "Ticker"]).drop(columns="_ord")
        # Height ~600 makes it a proper scrollable log; still respects grid.
        st.dataframe(
            result_df, hide_index=True, use_container_width=True, height=600,
        )

        # ────────────────────────────────────────────────────
        # Failures + retry
        # ────────────────────────────────────────────────────
        failed = [
            r for r in receipt.results
            if r.status in failure_status and r.order_kind == "LMT"
        ]
        if failed:
            st.subheader(f"⚠ {len(failed)} orders not fully filled")
            st.markdown(
                "A DAY limit that has not filled by the close is cancelled by IB. "
                "The retry below resubmits **only the unfilled remainder** of "
                "each, as a new limit 50 bps past the send-time reference. It "
                "needs **Fetch fills** first (so the filled quantity is known) "
                "and works only on the day of the send."
            )
            fail_df = pd.DataFrame([
                {
                    "Ticker": r.ticker, "Action": r.action,
                    "Shares": r.shares, "Status": r.status,
                    "Reason": r.cancel_reason or r.message,
                }
                for r in failed
            ])
            st.dataframe(fail_df, hide_index=True, use_container_width=True)

            # ── Net outcome after retries ────────────────────
            # The original failed orders stay dead forever; recovery
            # happens via NEW orders in the retry batch. Reconcile per
            # ticker so the operator sees what is actually still
            # outstanding (populated by "Fetch fills" above).
            retry_rec = st.session_state.get("retry_receipt")
            if retry_rec is not None:
                _retry_by_ticker = {r.ticker: r for r in retry_rec.results}
                _recon_rows = []
                _outstanding: list[str] = []
                for r in failed:
                    rr = _retry_by_ticker.get(r.ticker)
                    if rr is None:
                        net = "❌ no retry placed"
                        _outstanding.append(r.ticker)
                    elif rr.status == "Filled":
                        net = (f"✅ recovered — retry LMT filled"
                               + (f" @ {rr.fill_price:.2f}"
                                  if rr.fill_price else ""))
                    elif rr.status in ("Submitted", "PreSubmitted"):
                        net = "🔵 retry LMT still working"
                        _outstanding.append(r.ticker)
                    else:
                        net = f"❌ retry also failed ({rr.status})"
                        _outstanding.append(r.ticker)
                    _recon_rows.append({
                        "Ticker": r.ticker, "Original": r.status,
                        "Net outcome": net,
                    })
                st.markdown("**Net outcome after retries** (per ticker)")
                st.dataframe(
                    pd.DataFrame(_recon_rows), hide_index=True,
                    use_container_width=True,
                )
                if _outstanding:
                    st.warning(
                        f"Still outstanding: "
                        f"{', '.join(sorted(set(_outstanding)))}. "
                        f"(Trailing stops for retried BUYs are also not "
                        f"reattached — check the Send-tab monitor.)"
                    )
                else:
                    st.success(
                        "All unfilled orders recovered via retries. "
                        "Remaining check: trailing stops on retried BUYs."
                    )
            else:
                st.caption(
                    "Run **Fetch fills + commissions** above to reconcile "
                    "these failures against any retry batches."
                )

            # Reference prices for the LMT retries. Prefer the live
            # proposal; after a session wipe fall back to the prices
            # journalled in the audit log at send time.
            _retry_trades: dict | None = None
            if proposal is not None:
                _retry_trades = {t.ticker: t for t in proposal.trades}
            elif receipt.audit_log_path:
                try:
                    from src.portfolio.execution import (
                        load_reference_prices_from_audit,
                    )
                    _retry_trades = load_reference_prices_from_audit(
                        receipt.audit_log_path,
                    ) or None
                except Exception as _exc:  # noqa: BLE001
                    st.warning(f"Could not load reference prices from "
                               f"audit log: {_exc}")

            retry_inactive = st.checkbox(
                "Also retry **Inactive** orders (soft-rejected at IB). "
                "Restricted tickers will simply "
                "fail again, visibly. **Note:** a retried BUY does NOT "
                "get a trailing stop reattached automatically if its "
                "original TRAIL also went Inactive — check Step 6's "
                "monitor and add protection manually if needed.",
                value=True,
                key="retry_include_inactive",
            )

            rc1, rc2 = st.columns([1, 3])
            with rc1:
                _retried = st.session_state.get("retry_sent_for") == receipt.fingerprint
                do_retry = st.button(
                    "Retry the unfilled remainder (LMT, 50 bps)",
                    type="primary",
                    disabled=_retry_trades is None or _retried,
                )
                if _retried:
                    st.caption("A retry of this send has gone. One retry per send.")
            with rc2:
                st.caption(
                    "Places one LMT per unfilled order, for the unfilled shares "
                    "only, at reference price × (1 ± 0.5%). Reference is the send-time price "
                    "(from the proposal, or the audit log after a session "
                    "wipe) — safe for limits: a stale SELL either fills "
                    "at market or rests unfilled. Written to a separate "
                    "audit log. One retry per send; it re-checks "
                    "the account first and refuses sales above the shares held.")
            if _retry_trades is None:
                st.info(
                    "Retry disabled: no reference prices available "
                    "(no proposal in session and no audit log path)."
                )

            if do_retry:
                # Lock first: a rerun or second click can never retry again.
                st.session_state["retry_sent_for"] = receipt.fingerprint
                _reviewed = st.session_state.get("ib_snapshot")
                with st.status("Retrying via LMT…", expanded=True) as sbox:
                    _whost, _wport = _ib_target()
                    from ib_insync import IB as _IB
                    ib_write = None
                    _wexc: Exception | None = None
                    for cid in range(70, 80):
                        ib_write = _IB()
                        try:
                            ib_write.connect(_whost, _wport, clientId=cid,
                                             readonly=False, timeout=10)
                            break
                        except Exception as exc:  # noqa: BLE001 — retried, then shown
                            _wexc = exc
                            ib_write.disconnect()
                            ib_write = None
                            if "326" not in str(exc) and "already in use" not in str(exc):
                                break
                    if ib_write is None or _reviewed is None:
                        st.session_state["retry_sent_for"] = None  # nothing was sent
                        sbox.update(label=(f"Retry not sent: no write connection ({_wexc})"
                                           if ib_write is None else
                                           "Retry not sent: pull the Step 1 snapshot first"),
                                    state="error")
                    else:
                        try:
                            retry_receipt = retry_unfilled_orders(
                                receipt=receipt,
                                original_trades=_retry_trades,
                                ib=ib_write, snapshot=fetch_snapshot(ib_write),
                                dry_run=False, audit_dir=DEFAULT_AUDIT_DIR,
                                limit_offset_bps=50.0,
                                include_inactive=bool(retry_inactive),
                                expected_account=_reviewed.account,
                            )
                            st.session_state["retry_receipt"] = retry_receipt
                            if not any(r.order_id is not None for r in retry_receipt.results):
                                # Every row was refused: nothing went, keep the retry open.
                                st.session_state["retry_sent_for"] = None
                            sbox.update(
                                label=(
                                    f"Retry complete — "
                                    f"{retry_receipt.n_ok} OK / "
                                    f"{retry_receipt.n_failed} failed. "
                                    f"Audit: {retry_receipt.audit_log_path}"
                                ),
                                state="complete", expanded=False,
                            )
                        except Exception as exc:  # noqa: BLE001 — shown; nothing hidden
                            sbox.update(label=f"Retry refused or failed: {exc}",
                                        state="error")
                            st.error(f"{type(exc).__name__}: {exc}")
                        finally:
                            ib_write.disconnect()

            retry_receipt = st.session_state.get("retry_receipt")
            if retry_receipt is not None:
                st.markdown("**Retry results**")
                retry_df = pd.DataFrame([
                    {
                        "Ticker": r.ticker, "Action": r.action,
                        "Order": r.order_kind, "Shares": r.shares,
                        "Status": r.status, "Message": r.message,
                    }
                    for r in retry_receipt.results
                ])
                st.dataframe(retry_df, hide_index=True,
                             use_container_width=True)

        if receipt.errors:
            st.subheader("Setup errors")
            for e in receipt.errors:
                st.error(e)

        # ────────────────────────────────────────────────────
        # Refresh live snapshot + diff vs pre
        # ────────────────────────────────────────────────────
        st.divider()
        st.subheader("Live account — post-trade")
        rc1, rc2 = st.columns([1, 3])
        with rc1:
            if st.button("Refresh snapshot from IB", type="primary"):
                with st.spinner("Reconnecting to IB Gateway (read-only)…"):
                    ib = None
                    last_exc: Exception | None = None
                    _phost, _pport = _ib_target()
                    for cid in range(50, 60):
                        try:
                            ib = connect_read_only(
                                host=_phost, port=_pport,
                                client_id=cid,
                            )
                            fresh = fetch_snapshot(ib)
                            try:
                                ib.disconnect()
                            except Exception:  # noqa: BLE001
                                pass
                            st.session_state["post_execution_snapshot"] = fresh
                            break
                        except Exception as exc:  # noqa: BLE001
                            last_exc = exc
                            if ib is not None:
                                try:
                                    ib.disconnect()
                                except Exception:
                                    pass
                            if ("326" not in str(exc)
                                    and "already in use" not in str(exc)):
                                break
                    else:
                        st.error(f"Snapshot refresh failed: {last_exc}")
        with rc2:
            st.caption(
                "Pulls a fresh IB snapshot and diffs positions + TRAILs "
                "against the pre-trade snapshot. Filled orders should show "
                "as position deltas; not-yet-filled orders may still be in "
                "the open-orders list."
            )

        post = st.session_state.get("post_execution_snapshot")
        if post is not None and pre is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("NAV", f"${post.nav:,.0f}",
                      f"${post.nav - pre.nav:+,.0f}")
            m2.metric("Cash", f"${post.cash:,.0f}",
                      f"${post.cash - pre.cash:+,.0f}")
            m3.metric("Positions", f"{len(post.positions)}",
                      f"{len(post.positions) - len(pre.positions):+d}")
            m4.metric("Open orders", f"{len(post.open_orders)}",
                      f"{len(post.open_orders) - len(pre.open_orders):+d}")

            # Position-by-position diff.
            pre_map = {p.ticker: p.shares for p in pre.long_positions}
            post_map = {p.ticker: p.shares for p in post.long_positions}
            all_tickers = sorted(set(pre_map) | set(post_map))
            diff_rows = []
            for t in all_tickers:
                before = pre_map.get(t, 0.0)
                after = post_map.get(t, 0.0)
                delta = after - before
                if abs(delta) < 0.5 and before == after:
                    continue
                diff_rows.append({
                    "Ticker": t,
                    "Before": before, "After": after, "Δ shares": delta,
                    "Verdict": (
                        "New position" if before == 0 and after > 0
                        else "Closed out" if before > 0 and after == 0
                        else "Extended" if delta > 0
                        else "Reduced" if delta < 0
                        else "Unchanged"
                    ),
                })
            if diff_rows:
                st.subheader("Position diff")
                st.dataframe(
                    pd.DataFrame(diff_rows), hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Before": st.column_config.NumberColumn(format="%.0f"),
                        "After": st.column_config.NumberColumn(format="%.0f"),
                        "Δ shares": st.column_config.NumberColumn(format="%+.0f"),
                    },
                )
            else:
                st.info(
                    "No position changes visible yet — orders may still be "
                    "in flight. Wait ~30 seconds and refresh again."
                )

            # New TRAILs.
            pre_trails = {t.ticker for t in pre.open_trails}
            post_trails = {t.ticker for t in post.open_trails}
            new_trails = post_trails - pre_trails
            if new_trails:
                st.subheader("New trailing stops in place")
                st.write(", ".join(sorted(new_trails)))
        elif post is not None:
            st.info(
                "Fresh snapshot loaded but no pre-execution snapshot to "
                "diff against. Metrics only."
            )
        else:
            st.info("Click *Refresh snapshot from IB* above.")


st.divider()
st.caption(
    f"Policy loaded from `{DEFAULT_POLICY_PATH.name}` · "
    f"Deterministic core: `src/` · "
    f"See `docs/ADR-0001-portfolio-applet.md` for the design."
)
