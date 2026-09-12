"""ETFTrader — portfolio applet (ADR-0001).

Local Streamlit operating surface for the ETF smart-beta strategy.
Replaces the s1-s7 notebook ritual.

Run:
    streamlit run app.py

Architecture (per ADR-0001 and CLAUDE.md):
    - Deterministic core decides. The applet calls into `src/` for all
      numbers — factor scoring, optimizer weights, order payloads.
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
    DEFAULT_NAV_HISTORY_PATH,
    append_nav_snapshot,
    back_project_equity_curve,
    connect_read_only,
    fetch_snapshot,
    load_nav_history,
)
from src.portfolio.pipeline import (
    DEFAULT_IB_CACHE_DIR,
    cache_status,
    collect_prices,
    optimize_portfolio,
    portfolio_hhi,
    portfolio_volatility,
    score_factors,
)
import sys  # noqa: E402 — needed for the FMP-refresh subprocess in Step 2
from src.portfolio.policy import DEFAULT_POLICY_PATH, load_policy
from src.portfolio.proposal import (
    ACTION_BUY, ACTION_EXTEND, ACTION_SELL,
    propose_trades,
)
from src.portfolio.explain import (
    DEFAULT_ANTHROPIC_MODEL,
    anthropic_available,
    narrate_proposal,
    narrate_with_claude,
)
from src.portfolio.execution import (
    DEFAULT_AUDIT_DIR,
    enrich_receipt_with_fills,
    execute_proposal,
    retry_cancelled_market_orders,
)
from src.data_collection.issuer_fundamentals import load_fundamentals_series
from src.data_collection.ticker_metadata import enrich_tickers

DEFAULT_PROCESSED_DIR = Path.home() / "trade_data" / "ETFTrader" / "processed"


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
    "ib_snapshot": None,
    "price_load": None,
    "scoring": None,
    "target_weights": None,
    "opt_diagnostics": None,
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
    st.markdown(
        f"**{policy.name}** (v{policy.version})  \n"
        f"Positions: `{policy.num_positions}` "
        f"({policy.min_weight:.0%}–{policy.max_weight:.0%} each)  \n"
        f"Rebalance: `{policy.rebalance_frequency}` "
        f"@ {policy.drift_threshold:.0%} drift  \n"
        f"Stops: `{policy.entry_stop_loss_pct:.0%}` entry, "
        f"`{policy.trailing_stop_pct:.0%}` trail  \n"
        f"Cash reserve: `${policy.cash_reserve:,.0f}`"
    )

    st.markdown("**Factor blend**")
    fw = policy.factor_weights.as_dict()
    for name, weight in sorted(fw.items(), key=lambda kv: -kv[1]):
        st.markdown(f"- {name.title()}: `{weight:.0%}`")

    st.divider()
    st.caption("Progress")
    _step_status = [
        ("1 · Cash budget", st.session_state["cash_budget"] > 0 or st.session_state["ib_snapshot"] is not None),
        ("2 · Data collected", st.session_state["price_load"] is not None),
        ("3 · Optimised", st.session_state["target_weights"] is not None),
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

st.title("ETFTrader — smart-beta operator")
st.caption(
    "Deterministic pipeline (see `src/`) + LLM narration. "
    "Nothing goes to IBKR until you flip the BIG switch on tab 6."
)

tab_setup, tab_collect, tab_optimize, tab_propose, tab_explain, tab_send, tab_summary = st.tabs(
    [
        "1 · Cash",
        "2 · Collect",
        "3 · Optimise",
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
        "account after the rebalance. That is your buffer. The optimiser "
        "will size the portfolio to leave exactly that amount unallocated "
        "(subject to drift bands). Set it to 0 for full deployment.\n\n"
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
    st.header("Step 2 — load ETF price matrix")
    st.markdown(
        f"Loads the ETF price matrix from `{DEFAULT_PROCESSED_DIR}` and "
        f"applies the quality filter (min {policy.factor_lookbacks.momentum} "
        f"days of history, less than 10% missing bars). The cache is kept "
        f"current by the weekly FMP refresh cron (see "
        f"`docs/WINDOWS_AUTOMATION.md`) — no live IB fetch needed here."
    )

    # ── Cache status (cached across reruns for 5 min) ─────────
    @st.cache_data(ttl=300, show_spinner=False)
    def _cached_cache_status(_cache_dir_str: str) -> dict:
        """Wrap cache_status so consecutive reruns don't re-scan 5000
        parquets — that scan takes ~7s and dominates the perceived load
        time on this tab. 5-minute TTL is fine: file freshness only
        matters relative to the daily/weekly refresh cadence."""
        return cache_status(cache_dir=Path(_cache_dir_str))

    st_col_a, st_col_b = st.columns([4, 1])
    with st_col_a:
        st.caption("Cache status (refreshed every 5 minutes)")
    with st_col_b:
        if st.button("↻ Rescan", help="Force re-scan the cache now"):
            _cached_cache_status.clear()
            st.rerun()

    with st.spinner("Scanning per-ticker cache… (first run ~7s, cached after)"):
        try:
            status = _cached_cache_status(str(DEFAULT_IB_CACHE_DIR))
        except Exception as exc:  # noqa: BLE001
            status = None
            st.warning(f"Cache scan failed: {exc}")
    if status is not None:
        cs1, cs2, cs3, cs4 = st.columns(4)
        cs1.metric("Universe", status["n_universe"])
        cs2.metric("Current", status["n_current"])
        cs3.metric("Stale", status["n_stale"])
        cs4.metric("Missing", status["n_missing"])
        if status["latest_bar"] is not None:
            st.caption(
                f"Latest cached bar across all tickers: "
                f"**{status['latest_bar']:%Y-%m-%d}** · "
                f"per-ticker files under `{DEFAULT_IB_CACHE_DIR}`"
            )

    # ── Config + optional manual refresh ─────────────────────
    ac1, ac2 = st.columns([2, 1])
    with ac1:
        processed_dir = st.text_input(
            "Processed data directory", value=str(DEFAULT_PROCESSED_DIR),
            help="Directory containing etf_prices_{db,ib,filtered}.parquet",
        )
    with ac2:
        refresh_from_fmp = st.checkbox(
            "Refresh from FMP before load",
            value=False,
            help=(
                "Runs the FMP price top-up before loading (calls "
                "scripts/backfill_prices_fmp.py). For tickers already "
                "backfilled, only fetches new bars since the last cached "
                "date — a few minutes at most. Useful if you want the "
                "latest close before running the model."
            ),
        )

    if st.button("Load price matrix", type="primary"):
        # Optional FMP refresh first.
        if refresh_from_fmp:
            import subprocess as _sp
            # Refresh the FULL universe (not just the loaded price matrix
            # columns). The universe contains ~5000 tickers; the matrix
            # only ~4100. Refreshing only the matrix would leave the other
            # ~900 stale forever, and cache_status would keep showing
            # them as "stale". Since no-op refreshes are near-instant
            # (skip-already-current avoids all HTTP), the cost of doing
            # the full universe is ~40s in the steady state.
            refresh_tickers: list[str] = []
            try:
                from src.data_collection.comprehensive_etf_list import (
                    load_full_universe as _load_full_universe,
                )
                refresh_tickers, _ = _load_full_universe()
                refresh_tickers = list(refresh_tickers)
            except Exception:
                refresh_tickers = []  # fall back to script-default (all parquets in cache)

            n = len(refresh_tickers)
            label_start = (
                f"Refreshing {n} tickers from FMP (full universe, "
                f"increment-only — ~30-60 seconds if cache is close "
                f"to current)…"
                if n else
                "Refreshing price cache from FMP…"
            )
            with st.status(label_start, expanded=True) as status_box:
                script_path = str(
                    Path(__file__).resolve().parent
                    / "scripts" / "backfill_prices_fmp.py"
                )
                # 10 workers, 0.1s delay; per-ticker script skips
                # instantly (no HTTP call, no delay) when cache is
                # current, so this is fast in the steady state.
                cmd = [sys.executable, "-u", script_path,  # -u = unbuffered stdout
                       "--workers", "10", "--delay", "0.1"]
                if refresh_tickers:
                    cmd += ["--tickers"] + refresh_tickers

                # Live progress: stream the subprocess stdout and parse
                # the backfill script's periodic "NNNN/MMMM elapsed Xs"
                # lines to update a Streamlit progress bar. Without this
                # the operator sees a spinning label and no idea if
                # anything is happening.
                import re as _re
                _progress_re = _re.compile(
                    r"^\s*(\d+)\s*/\s*(\d+)\s+elapsed\s+([\d\.]+)s\s+ETA\s+([\d\.]+)s"
                )
                progress_bar = st.progress(0, text="Starting FMP refresh…")
                tail_placeholder = st.empty()
                tail_lines: list[str] = []
                last_pct = 0
                try:
                    proc = _sp.Popen(
                        cmd, stdout=_sp.PIPE, stderr=_sp.STDOUT,
                        text=True, bufsize=1,
                    )
                    for raw_line in iter(proc.stdout.readline, ""):
                        line = raw_line.rstrip()
                        if not line:
                            continue
                        tail_lines.append(line)
                        if len(tail_lines) > 8:
                            tail_lines = tail_lines[-8:]
                        m = _progress_re.match(line)
                        if m:
                            done = int(m.group(1))
                            total = int(m.group(2))
                            elapsed = float(m.group(3))
                            eta = float(m.group(4))
                            pct = int(min(99, done * 100 // max(total, 1)))
                            if pct != last_pct:
                                last_pct = pct
                                progress_bar.progress(
                                    pct,
                                    text=(
                                        f"{done:,} / {total:,} tickers "
                                        f"· elapsed {elapsed:.0f}s "
                                        f"· ETA {eta:.0f}s"
                                    ),
                                )
                        # Show the rolling tail so the operator can see
                        # per-ticker actions coming through.
                        tail_placeholder.code(
                            "\n".join(tail_lines), language="text",
                        )
                    proc.wait()

                    if proc.returncode == 0:
                        progress_bar.progress(100, text="Complete")
                        status_box.update(
                            label="FMP refresh complete.",
                            state="complete", expanded=False,
                        )
                        # CRITICAL follow-through (2026-08-28 fix): the
                        # refresh only updates the per-ticker cache; the
                        # pipeline reads the processed wide matrix. If we
                        # don't rebuild it here, the model scores and
                        # prices on whatever the last nightly cron left
                        # behind (was 6 weeks stale on 2026-08-28).
                        from src.portfolio.pipeline import (
                            rebuild_price_matrix,
                        )
                        with st.status(
                            "Rebuilding price matrix from per-ticker "
                            "cache (~30 s)…", expanded=True,
                        ) as rb_box:
                            rb_prog = st.progress(0, text="Reading cache…")

                            def _rb_cb(done: int, total: int) -> None:
                                rb_prog.progress(
                                    min(done / max(total, 1), 1.0),
                                    text=f"{done:,} / {total:,} tickers",
                                )

                            try:
                                rb = rebuild_price_matrix(
                                    progress_callback=_rb_cb,
                                )
                                rb_box.update(
                                    label=(
                                        f"Matrix rebuilt — "
                                        f"{rb['n_tickers']:,} tickers "
                                        f"through {rb['end']:%Y-%m-%d}."
                                    ),
                                    state="complete", expanded=False,
                                )
                            except Exception as rb_exc:  # noqa: BLE001
                                rb_box.update(
                                    label=f"Matrix rebuild failed: {rb_exc}",
                                    state="error",
                                )
                                st.stop()
                    else:
                        progress_bar.progress(100, text="Errored")
                        status_box.update(
                            label=f"FMP refresh returned {proc.returncode}",
                            state="error",
                        )
                        st.stop()
                except Exception as exc:  # noqa: BLE001
                    status_box.update(
                        label=f"FMP refresh failed: {exc}",
                        state="error",
                    )
                    st.stop()

        # Step-by-step progress with a visible status box + progress bar.
        # The underlying work is fast (<1s) but we surface each phase so
        # the operator can see something is happening — no silent spinner.
        import time as _time
        with st.status("Loading price matrix…", expanded=True) as load_status:
            _prog = st.progress(0, text="Preparing…")
            try:
                _prog.progress(15, text="Locating processed parquet…")
                _t0 = _time.perf_counter()
                _prog.progress(35, text="Reading parquet from disk…")
                # Do the actual work
                load = collect_prices(policy, processed_dir=Path(processed_dir))
                _elapsed = _time.perf_counter() - _t0
                _prog.progress(70, text=f"Applied quality filter · {load.n_tickers} tickers survived")
                st.session_state["price_load"] = load
                # Invalidate downstream artefacts.
                for k in ("scoring", "target_weights", "opt_diagnostics",
                          "proposed_trades", "explanation"):
                    st.session_state[k] = None
                _prog.progress(100, text=f"Loaded in {_elapsed:.2f}s")
                load_status.update(
                    label=(
                        f"Loaded `{load.source}` — {load.n_tickers} tickers, "
                        f"{load.start_date:%Y-%m-%d} → {load.end_date:%Y-%m-%d} "
                        f"({_elapsed:.2f}s)"
                    ),
                    state="complete", expanded=False,
                )
            except (FileNotFoundError, ValueError) as exc:
                st.session_state["price_load"] = None
                _prog.progress(100, text="Failed")
                load_status.update(
                    label=f"Load failed: {exc}",
                    state="error", expanded=True,
                )

    load = st.session_state.get("price_load")
    if load is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tickers", load.n_tickers)
        c2.metric("Trading days", len(load.prices))
        c3.metric("Start", f"{load.start_date:%Y-%m-%d}")
        c4.metric("End", f"{load.end_date:%Y-%m-%d}")
        # Both tz-naive; end_date comes from the parquet index (also tz-naive).
        age_days = (pd.Timestamp.now().normalize() - load.end_date.normalize()).days
        if age_days > 3:
            st.warning(
                f"Latest bar in loaded matrix is {age_days} days old — tick "
                f"*Refresh from FMP before load* and re-run if you need current data."
            )

        # ────────────────────────────────────────────────────────
        # "Why do I have N tickers?" — funnel explanation.
        # Operator asks this every time the number looks smaller
        # than the universe. Show the drop-off explicitly.
        # ────────────────────────────────────────────────────────
        with st.expander(
                f"Why {load.n_tickers} tickers, not more? · click to see the funnel",
                expanded=False):
            # Compute the funnel dynamically from cache + loaded matrix
            n_universe = status["n_universe"] if status else None
            n_cached = None
            n_matrix = None
            n_after_5y = len(load.prices)  # trading days, not tickers
            try:
                _matrix = pd.read_parquet(
                    Path(processed_dir) / "etf_prices_ib.parquet",
                    columns=None,
                )
                n_matrix = _matrix.shape[1]
                n_cached = (n_universe - status["n_missing"]
                            if status else None)
            except Exception:
                pass

            n_final = load.n_tickers
            st.markdown("**Tick-by-tick funnel from universe to loaded matrix:**")

            funnel_rows = []
            if n_universe:
                funnel_rows.append(
                    ("1. Full universe (curated ETF list)",
                     n_universe, "—",
                     "Baseline: every ticker we track"))
                if n_cached is not None:
                    lost = n_universe - n_cached
                    funnel_rows.append(
                        ("2. Have a cache file",
                         n_cached, f"-{lost}",
                         f"{lost} tickers missing a parquet — new listings "
                         "not yet fetched, or FMP returned nothing"))
            if n_matrix is not None:
                if n_cached is not None:
                    lost = n_cached - n_matrix
                    funnel_rows.append(
                        ("3. In the loaded wide matrix",
                         n_matrix, f"-{lost}",
                         f"{lost} tickers cached but not in etf_prices_ib.parquet "
                         "(matrix is compiled periodically; new cache entries "
                         "may not be in the current matrix)"))
            n_stale = len(getattr(load, "excluded_stale", {}) or {})
            n_after_quality = n_final + n_stale
            if n_matrix is not None and n_after_quality < n_matrix:
                lost = n_matrix - n_after_quality
                funnel_rows.append(
                    (f"4. Passed quality filter",
                     n_after_quality, f"-{lost}",
                     f"{lost} tickers dropped: <{policy.factor_lookbacks.momentum} days "
                     f"of history OR >10% missing bars in 5-year window "
                     f"(e.g. thin-trading, launched recently, holiday gaps)"))
            if n_stale:
                funnel_rows.append(
                    ("4b. Passed staleness screen",
                     n_final, f"-{n_stale}",
                     f"{n_stale} funds have enough history but stopped printing "
                     f"(no bar in the last 7 days) — forward-filling them would "
                     f"read as near-zero volatility and promote them on the "
                     f"low-vol factor. Dropped: "
                     f"{', '.join(sorted(load.excluded_stale)[:10])}"
                     f"{' …' if n_stale > 10 else ''}"))
            funnel_rows.append(
                (f"5. **Ready for scoring** (this tab's output)",
                 n_final, "",
                 "This is the number used by the optimiser in Step 3"))
            funnel_rows.append(
                ("6. After leveraged/inverse filter (in Step 3)",
                 "≈ N-100", "",
                 "The optimiser removes leveraged / inverse ETFs before "
                 "scoring — a 3× Direxion fund would otherwise dominate "
                 "the momentum quintile. Handled in Step 3, not here."))

            funnel_df = pd.DataFrame(
                funnel_rows,
                columns=["Stage", "Tickers", "Δ", "Reason"],
            )
            st.dataframe(
                funnel_df, hide_index=True, use_container_width=True,
                column_config={
                    "Stage": st.column_config.TextColumn(width="medium"),
                    "Tickers": st.column_config.TextColumn(width="small"),
                    "Δ": st.column_config.TextColumn(width="small"),
                    "Reason": st.column_config.TextColumn(width="large"),
                },
            )
            st.markdown(
                f"**Bottom line:** you have **{n_final:,} tickers** with clean "
                f"history for the optimiser. That is correct — the ~50 % drop "
                f"from the universe is dominated by ETFs with insufficient "
                f"5-year history (many launched post-2022) and by data-quality "
                f"gaps FMP can't repair. Widening the filter to `max_missing "
                f"= 20 %` would recover ~150 more tickers (mostly low-quality); "
                f"the current threshold prioritises signal quality over "
                f"universe breadth."
            )

            if status and status.get("n_stale", 0) > 0:
                st.markdown("---")
                st.markdown(
                    f"**Cache status pane shows {status['n_stale']:,} "
                    f"stale files.** Most of these are ETFs FMP no longer "
                    f"tracks (delisted, symbol-changed, or below their "
                    f"coverage tier). A refresh cannot fix them and they "
                    f"do not affect the loaded matrix — they are already "
                    f"excluded by the missing-data filter."
                )
        with st.expander("Latest prices (last 5 rows, first 10 tickers)"):
            st.dataframe(load.prices.iloc[-5:, :10])


with tab_optimize:
    st.header("Step 3 — score factors + optimise")
    st.markdown(
        f"Applies factor blend "
        f"({', '.join(f'{n}={w:.0%}' for n, w in policy.factor_weights.as_dict().items())}) "
        f"and runs the selected optimiser. Weight bounds "
        f"`{policy.min_weight:.0%}`–`{policy.max_weight:.0%}` per position; "
        f"target `{policy.num_positions}` positions."
    )

    load = st.session_state.get("price_load")
    if load is None:
        st.info("Load the price matrix in tab 2 first.")
    else:
        c1, c2 = st.columns([1, 2])
        with c1:
            optimizer_type = st.selectbox(
                "Optimiser",
                ["rankbased", "mvo", "minvar", "simple"],
                help=(
                    "rankbased = exponential rank weights. This is the live "
                    "strategy and what the tech document tests. "
                    "mvo = Robust Mean-Variance. minvar = Min-variance. "
                    "simple = equal-weight top N. The last three are "
                    "available but unvalidated."
                ),
            )
        with c2:
            st.caption(
                "`rankbased` is the canonical strategy — exponential rank "
                "weights, documented and walk-forward tested in "
                "`docs/TECHNICAL_INVESTMENT_DOCUMENT.pdf`. The other three "
                "are exploratory: no backtest in this repo supports them. "
                "Changing this changes the strategy."
            )

        if st.button("Score + optimise", type="primary"):
            with st.spinner("Scoring factors + running optimiser…"):
                try:
                    # Load fundamentals cache so ValueFactor gets real data
                    # (yield + expense ratio blend). If the cache is missing
                    # or empty the value factor silently drops with its
                    # weight redistributed — but that's the whole point of
                    # T1.1, so surface it as a warning below.
                    expense_ratios, dividend_yields = load_fundamentals_series()
                    scoring = score_factors(
                        load.prices, policy,
                        expense_ratios=expense_ratios,
                        dividend_yields=dividend_yields,
                    )
                    weights = optimize_portfolio(
                        scoring, load.prices, policy, optimizer_type=optimizer_type,
                    )
                    diagnostics = {
                        "vol": portfolio_volatility(weights, load.prices),
                        "hhi": portfolio_hhi(weights),
                        "max_weight": float(weights.max()),
                        "min_weight": float(weights[weights > 0].min()),
                        "optimizer_type": optimizer_type,
                        "active_weights": scoring.active_weights,
                    }
                    st.session_state["scoring"] = scoring
                    st.session_state["target_weights"] = weights
                    st.session_state["opt_diagnostics"] = diagnostics
                    for k in ("proposed_trades", "explanation"):
                        st.session_state[k] = None
                    st.success(
                        f"Target portfolio built — {len(weights)} positions, "
                        f"HHI {diagnostics['hhi']:.4f}."
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Optimisation failed: {exc}")

    weights = st.session_state.get("target_weights")
    diag = st.session_state.get("opt_diagnostics")
    scoring = st.session_state.get("scoring")
    if weights is not None and diag is not None:
        st.divider()
        st.subheader("Target portfolio")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Positions", len(weights))
        m2.metric("Max weight", f"{diag['max_weight']:.2%}")
        m3.metric("Min weight", f"{diag['min_weight']:.2%}")
        m4.metric("HHI", f"{diag['hhi']:.4f}")
        vol_display = "—" if diag["vol"] != diag["vol"] else f"{diag['vol']:.1%}"
        m5.metric("Ex-ante vol", vol_display)

        aw = diag["active_weights"]
        if set(aw.keys()) != set(policy.factor_weights.as_dict().keys()):
            st.caption(
                "⚠️ Value factor skipped (no expense-ratio data). Weights used: "
                + ", ".join(f"{n}={w:.0%}" for n, w in aw.items())
            )

        holdings = pd.DataFrame({
            "ticker": weights.index,
            "target_weight": weights.values,
        }).sort_values("target_weight", ascending=False).reset_index(drop=True)

        if scoring is not None:
            factor_cols = list(scoring.factor_scores.columns)
            for col in factor_cols:
                holdings[f"score_{col}"] = holdings["ticker"].map(
                    scoring.factor_scores[col]
                )

        st.dataframe(
            holdings,
            hide_index=True,
            use_container_width=True,
            column_config={
                "target_weight": st.column_config.NumberColumn(format="%.2f%%"),
                **{
                    f"score_{c}": st.column_config.NumberColumn(format="%.2f")
                    for c in (scoring.factor_scores.columns if scoring else [])
                },
            },
        )


with tab_propose:
    st.header("Step 4 — proposed trades")
    st.markdown(
        "Blotter with **Buy** (fresh position), **Sell** (reduce / exit), and "
        "**Extend** (add to existing). Every BUY / EXTEND gets a "
        f"`{policy.trailing_stop_pct:.0%}` trailing stop; existing TRAILs on "
        "held positions are never cancelled or rebased — Extends layer a new "
        "TRAIL covering only the new shares."
    )

    snap = st.session_state.get("ib_snapshot")
    weights = st.session_state.get("target_weights")
    scoring = st.session_state.get("scoring")
    cash_budget = float(st.session_state.get("cash_budget") or 0.0)
    # Target cash reserve overrides the policy default if the operator
    # set it in Step 1. This is what the operator actually controls when
    # sizing a rebalance — "how much cash do I want left when done."
    target_reserve = st.session_state.get("target_cash_reserve")
    if target_reserve is not None:
        # Substitute the operator's target into the frozen policy for
        # this proposal only. dataclasses.replace() returns a fresh copy.
        import dataclasses as _dc
        effective_policy = _dc.replace(policy, cash_reserve=float(target_reserve))
    else:
        effective_policy = policy

    if snap is None:
        st.info("Pull the live snapshot in tab 1 first.")
    elif weights is None:
        st.info("Run the optimiser in tab 3 first.")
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
                        factor_scores = scoring.factor_scores if scoring is not None else None
                        load = st.session_state.get("price_load")
                        proposal = propose_trades(
                            snapshot=snap,
                            target_weights=weights,
                            cash_budget=cash_budget,
                            policy=effective_policy,
                            factor_scores=factor_scores,
                            prices=load.prices if load is not None else None,
                            deploy_surplus=deploy_surplus,
                        )
                        st.session_state["proposed_trades"] = proposal
                        st.session_state["explanation"] = None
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
                f"Target cash reserve: "
                f"**\\${effective_policy.cash_reserve:,.0f}** "
                f"(from Step 1 · default from policy: "
                f"\\${policy.cash_reserve:,.0f})."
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
                  f"target {policy.num_positions}")
        m6.metric("Cash after", f"${proposal.cash_after:,.0f}",
                  f"reserve ${policy.cash_reserve:,.0f}")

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
        # Composition — what am I buying, where, why
        # ────────────────────────────────────────────────────────
        incoming_tickers = [
            t.ticker for t in proposal.trades
            if t.action in (ACTION_BUY, ACTION_EXTEND)
        ]
        outgoing_tickers = [
            t.ticker for t in proposal.trades
            if t.action == ACTION_SELL
        ]
        metadata_map = {}
        if incoming_tickers or outgoing_tickers:
            factor_scores_df = scoring.factor_scores if scoring is not None else None
            metadata_map = enrich_tickers(
                list(set(incoming_tickers + outgoing_tickers)),
                factor_scores=factor_scores_df,
            )
            # Persist for Step 5 narrator.
            st.session_state["metadata_map"] = metadata_map

        if incoming_tickers:
            st.subheader("Buying into")

            comp_rows = []
            for tr in proposal.trades:
                if tr.action not in (ACTION_BUY, ACTION_EXTEND):
                    continue
                m = metadata_map.get(tr.ticker)
                comp_rows.append({
                    "Ticker": tr.ticker,
                    "Name": (m.name if m and m.name else "—"),
                    "Geography": (m.geography if m else "—"),
                    "Asset class": (m.asset_class if m else "—"),
                    "Category": (m.category if m else "—"),
                    "Dominant factor": (
                        f"{m.dominant_factor} ({m.dominant_factor_score:+.2f})"
                        if m and m.dominant_factor and m.dominant_factor_score is not None
                        else "—"
                    ),
                    "Action": tr.action,
                    "Notional": tr.delta_notional,
                })
            comp_df = pd.DataFrame(comp_rows).sort_values("Notional", ascending=False)
            st.dataframe(
                comp_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Notional": st.column_config.NumberColumn(format="$%,.0f"),
                },
            )

            # Rollup by geography
            r1, r2 = st.columns(2)
            geo_group = comp_df.groupby("Geography")["Notional"].sum().sort_values(
                ascending=False,
            )
            with r1:
                st.markdown("**Notional by geography**")
                st.dataframe(
                    geo_group.reset_index().rename(columns={"Notional": "Buy notional"}),
                    hide_index=True,
                    column_config={
                        "Buy notional": st.column_config.NumberColumn(format="$%,.0f"),
                    },
                )

            factor_group = comp_df.groupby("Dominant factor")["Notional"].sum().sort_values(
                ascending=False,
            )
            with r2:
                st.markdown("**Notional by dominant factor**")
                st.dataframe(
                    factor_group.reset_index().rename(
                        columns={"Notional": "Buy notional"}
                    ),
                    hide_index=True,
                    column_config={
                        "Buy notional": st.column_config.NumberColumn(format="$%,.0f"),
                    },
                )

        # ────────────────────────────────────────────────────────
        # Factor exposure delta
        # ────────────────────────────────────────────────────────
        if proposal.factor_exposures:
            st.subheader("Factor exposure — before → after")
            exp_df = pd.DataFrame([
                {"Factor": f.factor.title(), "Before": f.before,
                 "After": f.after, "Δ": f.delta}
                for f in proposal.factor_exposures
            ])
            st.dataframe(
                exp_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Factor": st.column_config.TextColumn(width="medium"),
                    "Before": st.column_config.NumberColumn(format="%+.2f"),
                    "After": st.column_config.NumberColumn(format="%+.2f"),
                    "Δ": st.column_config.NumberColumn(format="%+.2f"),
                },
            )
            st.caption(
                "Dollar-weighted mean of the per-ticker factor scores across the "
                "portfolio, before vs after this rebalance. Positive delta = "
                "portfolio tilts further toward the factor."
            )

        # ────────────────────────────────────────────────────────
        # Cash + investable summary
        # ────────────────────────────────────────────────────────
        st.divider()
        st.caption(
            f"NAV before: **${snap.nav:,.0f}** · "
            f"Cash budget: **${cash_budget:,.0f}** · "
            f"Cash reserve: **${policy.cash_reserve:,.0f}** · "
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
        metadata_map = st.session_state.get("metadata_map") or {}
        deterministic = narrate_proposal(
            proposal, policy_name=policy.name, metadata=metadata_map,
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
                    "given the factor tilts — not to invent numbers or propose "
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
        held_trail_tickers = snap.tickers_with_open_trail
        selling_tickers = {
            t.ticker for t in proposal.trades
            if t.action in ("SELL",)
        }
        conflicting = held_trail_tickers & selling_tickers
        if conflicting:
            st.warning(
                f"⚠️ **{len(conflicting)} tickers being SOLD still have "
                f"existing TRAIL orders visible in your snapshot:** "
                f"{', '.join(sorted(conflicting))}. IB will process the "
                f"MARKET SELL immediately; when the leftover TRAIL later "
                f"triggers there may be no position to sell (safe) OR a "
                f"short may open if IB does not check. **Recommendation:** "
                f"cancel these TRAILs manually in IB Gateway before Apply, "
                f"or verify each ticker's exposure after execution."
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
        if st.button("Refresh dry-run preview"):
            with st.spinner("Simulating…"):
                try:
                    dry_receipt = execute_proposal(
                        proposal=proposal, policy=policy,
                        ib=None, dry_run=True, audit_dir=DEFAULT_AUDIT_DIR,
                    )
                    st.session_state["dry_receipt"] = dry_receipt
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Dry-run failed: {exc}")

        dry_receipt = st.session_state.get("dry_receipt")
        if dry_receipt is not None:
            all_orders = list(dry_receipt.results) + list(dry_receipt.trail_results)
            preview_df = pd.DataFrame([
                {
                    "Ticker": r.ticker, "Action": r.action,
                    "Order": r.order_kind, "Shares": r.shares,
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
                f"{len(dry_receipt.results)} market orders + "
                f"{len(dry_receipt.trail_results)} trailing stops. "
                f"Audit log written to `{dry_receipt.audit_log_path}`."
            )

            # ────────────────────────────────────────────────
            # Market-hours pre-flight (2026-08-28: operator sent MKT
            # orders 2h before the open and got a mixed bag of
            # Cancelled / Inactive / queued without warning)
            # ────────────────────────────────────────────────
            st.divider()
            from src.utils.market_hours import us_market_state
            mkt = us_market_state()
            if mkt.is_open:
                st.success(
                    f"🟢 **US market is OPEN** — regular session until "
                    f"{mkt.next_close:%H:%M} ET. Market orders will "
                    f"execute promptly."
                )
            else:
                _h, _m = divmod(mkt.minutes_to_open, 60)
                st.warning(
                    f"🌙 **US market is CLOSED.** Next open: "
                    f"**{mkt.next_open:%a %Y-%m-%d %H:%M} ET** "
                    f"(in {_h}h {_m:02d}m). If you send now, liquid "
                    f"names queue as *pending market open* and fill in "
                    f"the opening auction; **thin names may be cancelled "
                    f"by IB's market-order price protection** and will "
                    f"need the retry-as-LMT button in Step 7 after the "
                    f"open. (Exchange holidays are not modelled — on a "
                    f"holiday this banner may wrongly show open.)"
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
            if not mkt.is_open:
                gate3 = st.checkbox(
                    f"**Queue for the open** — I understand the market is "
                    f"closed and these orders will wait for the "
                    f"{mkt.next_open:%H:%M} ET opening auction (thin "
                    f"names may be cancelled and need a Step-7 retry).",
                    key="apply_gate_queue_open",
                )

            apply_enabled = bool(gate1 and gate2 and gate3)
            if not apply_enabled:
                st.info("Tick both boxes above to enable the Apply button.")

            if st.button(
                "APPLY TO IBKR",
                type="primary",
                disabled=not apply_enabled,
            ):
                # Connect (client-id rotation as in Step 1).
                candidate_ids = [
                    int(st.session_state.get("cash_budget", 0) or 0) + 40 + i
                    for i in range(10)
                ]
                # Fallback to sensible default range if no budget scoping.
                if candidate_ids[0] < 40:
                    candidate_ids = list(range(40, 50))

                ib = None
                last_exc: Exception | None = None
                for cid in candidate_ids:
                    try:
                        ib = connect_read_only(
                            host=DEFAULT_IB_HOST, port=DEFAULT_IB_PORT,
                            client_id=cid,
                        )
                        # Read-only connection cannot place orders. Reconnect
                        # in write mode.
                        try:
                            ib.disconnect()
                        except Exception:  # noqa: BLE001
                            pass
                        from ib_insync import IB as _IB
                        ib = _IB()
                        ib.connect(
                            DEFAULT_IB_HOST, DEFAULT_IB_PORT,
                            clientId=cid, readonly=False, timeout=10,
                        )
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc
                        if ib is not None:
                            try:
                                ib.disconnect()
                            except Exception:
                                pass
                            ib = None
                        if ("326" not in str(exc)
                                and "already in use" not in str(exc)):
                            break

                if ib is None:
                    st.error(
                        f"Could not open a WRITE connection to IB Gateway "
                        f"(tried client IDs {candidate_ids}). Last error: "
                        f"{last_exc}. Confirm Gateway is running and "
                        f"Read-Only API is OFF."
                    )
                else:
                    with st.status(
                        "Sending orders to IBKR…", expanded=True,
                    ) as sbox:
                        progress = st.progress(0.0)
                        label = st.empty()

                        def _cb(step: int, total: int, msg: str):
                            progress.progress(min(step / max(total, 1), 1.0))
                            label.markdown(f"`{step}/{total}` — {msg}")

                        try:
                            receipt = execute_proposal(
                                proposal=proposal, policy=policy,
                                ib=ib, dry_run=False,
                                audit_dir=DEFAULT_AUDIT_DIR,
                                progress_callback=_cb,
                            )
                            st.session_state["execution_receipt"] = receipt
                            st.session_state["pre_execution_snapshot"] = snap
                            sbox.update(
                                label=(
                                    f"Execution complete — "
                                    f"{receipt.n_ok} OK / "
                                    f"{receipt.n_failed} failed. "
                                    f"See tab 7 for post-trade summary."
                                ),
                                state="complete",
                                expanded=False,
                            )
                        except Exception as exc:  # noqa: BLE001
                            sbox.update(
                                label=f"Execution failed: {exc}",
                                state="error",
                            )
                        finally:
                            try:
                                ib.disconnect()
                            except Exception:
                                pass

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
                "Statuses: **⏳ Pending market open** — queued for the "
                "opening auction · **🔵 Working** — live in the market · "
                "**✅ Filled** · **❌ Cancelled** — use Step 7's "
                "retry-as-LMT · **⚠️ Inactive** — needs manual attention."
            )

        @st.fragment(run_every=(f"{mon_secs}s" if mon_auto else None))
        def _order_monitor() -> None:
            from src.portfolio.execution import poll_order_statuses
            from src.utils.market_hours import us_market_state

            rec = st.session_state.get("execution_receipt")
            if rec is None:
                return
            mkt_now = us_market_state()

            ib_mon = None
            mon_exc: Exception | None = None
            for cid in range(60, 70):
                try:
                    ib_mon = connect_read_only(
                        host=DEFAULT_IB_HOST, port=DEFAULT_IB_PORT,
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
            mkt_note = ("market OPEN"
                        if mkt_now.is_open
                        else f"market opens {mkt_now.next_open:%a %H:%M} ET")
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
        m1.metric("Market orders", f"{len(receipt.results)}")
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
                    for cid in range(60, 70):
                        try:
                            ib_read = connect_read_only(
                                host=DEFAULT_IB_HOST, port=DEFAULT_IB_PORT,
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
        for r in receipt.results:  # only market orders count for slippage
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
        failure_status = {"Cancelled", "Rejected", "Inactive", "ERROR"}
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
            if r.status in failure_status and r.order_kind == "MKT"
        ]
        if failed:
            st.subheader(f"⚠ {len(failed)} failed market orders")
            st.markdown(
                "Common cause for **Cancelled** SELLs on thinly-traded ETFs at "
                "end-of-day: IB's marketable-limit protection rejects MKT "
                "orders that would cross too far from the last print. The "
                "retry below resubmits these as **LMT** orders at a 50 bps "
                "aggressive-cross offset (SELL below bid, BUY above ask), "
                "which typically fills promptly during regular hours."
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
                        "All failed market orders recovered via retries. "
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
                "Also retry **Inactive** orders (soft-rejected at IB — "
                "e.g. out-of-hours MKT). Restricted tickers will simply "
                "fail again, visibly. **Note:** a retried BUY does NOT "
                "get a trailing stop reattached automatically if its "
                "original TRAIL also went Inactive — check Step 6's "
                "monitor and add protection manually if needed.",
                value=True,
                key="retry_include_inactive",
            )

            rc1, rc2 = st.columns([1, 3])
            with rc1:
                do_retry = st.button(
                    "Retry failed as LMT (50 bps aggressive)",
                    type="primary",
                    disabled=_retry_trades is None,
                )
            with rc2:
                st.caption(
                    "Places one LMT per failed MKT order at reference "
                    "price × (1 ± 0.5%). Reference is the send-time price "
                    "(from the proposal, or the audit log after a session "
                    "wipe) — safe for limits: a stale SELL either fills "
                    "at market or rests unfilled. Written to a separate "
                    "audit log. Click ONCE — a second click places a "
                    "second set of limit orders.")
            if _retry_trades is None:
                st.info(
                    "Retry disabled: no reference prices available "
                    "(no proposal in session and no audit log path)."
                )

            if do_retry:
                with st.status("Retrying via LMT…", expanded=True) as sbox:
                    for cid in range(70, 80):
                        try:
                            from ib_insync import IB as _IB
                            ib_write = _IB()
                            ib_write.connect(
                                DEFAULT_IB_HOST, DEFAULT_IB_PORT,
                                clientId=cid, readonly=False, timeout=10,
                            )
                            retry_receipt = retry_cancelled_market_orders(
                                receipt=receipt,
                                original_trades=_retry_trades,
                                ib=ib_write, dry_run=False,
                                audit_dir=DEFAULT_AUDIT_DIR,
                                limit_offset_bps=50.0,
                                include_inactive=bool(retry_inactive),
                            )
                            try:
                                ib_write.disconnect()
                            except Exception:
                                pass
                            st.session_state["retry_receipt"] = retry_receipt
                            sbox.update(
                                label=(
                                    f"Retry complete — "
                                    f"{retry_receipt.n_ok} OK / "
                                    f"{retry_receipt.n_failed} failed. "
                                    f"Audit: {retry_receipt.audit_log_path}"
                                ),
                                state="complete", expanded=False,
                            )
                            break
                        except Exception as exc:  # noqa: BLE001
                            if "326" in str(exc) or "already in use" in str(exc):
                                continue
                            sbox.update(label=f"Retry failed: {exc}",
                                         state="error")
                            break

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
                    for cid in range(50, 60):
                        try:
                            ib = connect_read_only(
                                host=DEFAULT_IB_HOST, port=DEFAULT_IB_PORT,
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
