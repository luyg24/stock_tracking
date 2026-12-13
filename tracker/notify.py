"""Notifications: Feishu webhook (primary) + email fallback (PRD §3.6).

State-change signals only — no change, no message. Feishu custom-bot
webhook has no practical rate limit for our volume (tens/day vs the
platform's per-minute quota). Webhook URL comes from env FEISHU_WEBHOOK
(or config.yaml email.feishu_webhook); it is a credential, never committed.
Email creds: EMAIL_USER / EMAIL_PASS (授权码) / EMAIL_TO.
When nothing is configured, prints to console so the pipeline still runs
(M1 shadow mode) — but never silently drops a signal.
"""
from __future__ import annotations

import json
import os
import smtplib
import ssl
import urllib.request
from email.header import Header
from email.mime.text import MIMEText

from .config import CFG
from .strategy import CANDIDATE, WEAK


def _cfg() -> dict:
    return CFG.get("email") or {}


def send_feishu(subject: str, body: str) -> bool:
    """Push one message to Feishu group bot. Returns True on success."""
    url = os.environ.get("FEISHU_WEBHOOK") or _cfg().get("feishu_webhook")
    if not url:
        return False
    # Feishu text message: title + content
    payload = {
        "msg_type": "text",
        "content": {"text": f"{subject}\n\n{body}"},
    }
    try:
        import requests  # akshare dependency; uses certifi CA bundle
        resp = requests.post(url, json=payload, timeout=15)
        data = resp.json()
        # {"code":0} means OK; anything else is a silent-drop risk -> surface it
        if data.get("code", -1) != 0:
            print(f"[notify] feishu rejected: {data}")
            return False
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[notify] feishu failed: {e}")
        return False


def send(subject: str, body: str) -> bool:
    """Send one email. Returns True on success; False => caller logs fallback."""
    c = _cfg()
    user, passwd = os.environ.get("EMAIL_USER"), os.environ.get("EMAIL_PASS")
    to = os.environ.get("EMAIL_TO") or c.get("default_to")
    if not c.get("enabled", True):
        return False
    if not user or not passwd:
        return False
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = Header(subject, "utf-8")
    msg["From"] = user
    msg["To"] = to
    try:
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL(c["smtp_host"], c["smtp_port"], context=ctx,
                              timeout=20) as s:
            s.login(user, passwd)
            s.sendmail(user, [to], msg.as_string())
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[notify] email failed: {e}")
        return False


def notify_signal(sig: dict) -> None:
    """One message per state transition (状态变化才提醒, PRD §3.6).

    Tries Feishu first (primary channel), then email; if both fail the
    signal is still in the ledger — printed so it is never lost.
    """
    title = {
        CANDIDATE: "建议买入",
        WEAK: "建议卖出",
    }.get(sig["state_to"], sig["state_to"])
    subject = f"【{title}】{sig['ts_code']} {sig['signal_time'][11:16]}"
    body = "\n".join([
        f"标的: {sig['ts_code']}",
        f"时间: {sig['signal_time']}",
        f"状态: {sig['state_from']} → {sig['state_to']}",
        f"价格: {sig['price']}",
        f"策略: {sig['strategy_version']}",
        "",
        f"依据: {sig['reason']}",
        "",
        "— 本消息为影子运行信号，非投资建议。",
    ])
    if send_feishu(subject, body):
        return
    if send(subject, body):
        return
    print(f"[notify] (飞书/邮件未配置) 信号仍已落账本: {subject}")
