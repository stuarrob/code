# 0021 — Default live port target in red

| Field | Value |
|---|---|
| Type | Standing rule |
| Area | execution |
| Date | 2026-12-27 |
| Status | Active |
| Note | Replaces CLAUDE.md safety rule 1, "default to the paper-trading port" |

## What

The app defaults to the live IB Gateway port (4001). Before any order-sending step it
shows the host, port and account in red. Every connection after Step 1 uses the target
the reviewed snapshot came from, and a change of port or account is a deliberate,
user-confirmed action.

## Why

There is no paper account, so a paper default protected nothing and contradicted what
the app actually did. The protection that remains is visibility: the operator always
sees, in red, exactly where orders will go.

## Evidence

CLAUDE.md safety rule 1; `app.py` Step 6 target banner (`_ib_target`, `LIVE_PORT`);
`tests/test_app_send.py::test_target_banner_uses_the_step1_port_and_account`.
