from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import re
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


DEFAULT_NEWS_KEYWORDS = [
    "hack",
    "exploit",
    "breach",
    "liquidation",
    "bankrupt",
    "bankruptcy",
    "lawsuit",
    "sec",
    "etf",
    "fed",
    "fomc",
    "cpi",
    "rate decision",
    "ban",
    "regulation",
    "outage",
]


RISKY_HEADLINE_SAMPLES = [
    "Major exchange hack drains user funds",
    "Bitcoin flash crash triggers cascading liquidations",
    "Regulator sues crypto company over securities violations",
    "Large insolvency fears spread across crypto lenders",
    "Critical exploit discovered in leading DeFi protocol",
    "Fed surprise rate hike pressures risk assets",
    "Whale sell-off sparks panic across bitcoin market",
    "Network outage halts exchange withdrawals and deposits",
    "Court orders strict ban on crypto services",
    "ETF rejection triggers sharp bitcoin downside",
    "Exchange bankruptcy rumors intensify in social media",
    "Massive long liquidation wipes out leveraged traders",
]

BENIGN_HEADLINE_SAMPLES = [
    "Bitcoin trades sideways as volatility cools",
    "Major bank explores blockchain settlement pilot",
    "Exchange launches new staking product for users",
    "Crypto conference highlights developer ecosystem growth",
    "Analysts discuss long-term adoption trends in bitcoin",
    "Institution reports steady demand for spot bitcoin",
    "Company announces partnership for custody infrastructure",
    "Protocol upgrade improves network efficiency",
    "Market opens flat with moderate trading volume",
    "Macro calendar quiet and risk assets stabilize",
    "Bitcoin range-bound near key technical level",
    "Weekly report shows neutral funding conditions",
]


def _split_csv(raw: Optional[str]) -> List[str]:
    if raw is None:
        return []
    out = []
    for token in str(raw).split(","):
        t = token.strip()
        if t:
            out.append(t)
    return out


@lru_cache(maxsize=1)
def _news_nlp_model():
    texts = RISKY_HEADLINE_SAMPLES + BENIGN_HEADLINE_SAMPLES
    y = np.asarray([1] * len(RISKY_HEADLINE_SAMPLES) + [0] * len(BENIGN_HEADLINE_SAMPLES), dtype=int)
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=2000,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1200,
                    class_weight="balanced",
                    C=1.5,
                ),
            ),
        ]
    )
    model.fit(texts, y)
    return model


def _parse_ts(value) -> Optional[pd.Timestamp]:
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(ts):
        return None
    return ts


def fetch_tradingeconomics_calendar(
    *,
    countries: Sequence[str],
    api_key: str,
    timeout_sec: int = 8,
    max_items: int = 500,
) -> List[Dict]:
    if not countries:
        return []

    events: List[Dict] = []
    seen_ids = set()
    key = str(api_key or "guest:guest").strip()

    for country in countries:
        country_path = quote(str(country).strip())
        url = f"https://api.tradingeconomics.com/calendar/country/{country_path}"
        params = {"c": key, "f": "json"}
        try:
            resp = requests.get(url, params=params, timeout=timeout_sec)
            resp.raise_for_status()
            payload = resp.json()
        except Exception:
            continue

        if not isinstance(payload, list):
            continue

        for row in payload:
            if not isinstance(row, dict):
                continue
            eid = row.get("CalendarId")
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            events.append(row)
            if len(events) >= max_items:
                break
        if len(events) >= max_items:
            break

    return events


def compute_macro_event_risk(
    *,
    events: Sequence[Dict],
    now_utc: pd.Timestamp,
    importance_threshold: int,
    block_before_minutes: int,
    block_after_minutes: int,
    block_threshold: float,
) -> Dict[str, object]:
    best_score = 0.0
    best_event_name = ""
    best_minutes = np.nan
    best_importance = 0
    considered = 0
    blocked = False

    for ev in events:
        date_ts = _parse_ts(ev.get("Date"))
        if date_ts is None:
            continue

        imp = ev.get("Importance", 0)
        try:
            imp = int(float(imp))
        except Exception:
            imp = 0
        if imp < max(1, int(importance_threshold)):
            continue

        minutes_to_event = float((date_ts - now_utc).total_seconds() / 60.0)
        if minutes_to_event < -float(block_after_minutes * 3) or minutes_to_event > float(block_before_minutes * 3):
            continue

        considered += 1
        in_block_window = (-float(block_after_minutes) <= minutes_to_event <= float(block_before_minutes))

        # Base by impact + proximity.
        base = 0.35 + 0.18 * min(3, imp)
        proximity = 0.0
        dist = abs(minutes_to_event)
        max_dist = max(1.0, float(block_before_minutes + block_after_minutes))
        proximity = float(max(0.0, 1.0 - (dist / max_dist))) * 0.25
        score = float(np.clip(base + proximity, 0.0, 1.0))

        if score > best_score:
            best_score = score
            best_event_name = str(ev.get("Event") or ev.get("Category") or "macro_event")
            best_minutes = minutes_to_event
            best_importance = imp

        if in_block_window and score >= block_threshold:
            blocked = True

    return {
        "macro_available": bool(len(events) > 0),
        "macro_event_count": int(considered),
        "macro_risk_score": float(best_score),
        "macro_blocked": bool(blocked),
        "next_event_name": best_event_name,
        "minutes_to_next_event": float(best_minutes) if np.isfinite(best_minutes) else np.nan,
        "next_event_importance": int(best_importance),
    }


def fetch_cryptocompare_news(
    *,
    lang: str = "EN",
    timeout_sec: int = 8,
) -> List[Dict]:
    url = "https://min-api.cryptocompare.com/data/v2/news/"
    params = {"lang": str(lang).upper()}
    try:
        resp = requests.get(url, params=params, timeout=timeout_sec)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return []

    if not isinstance(payload, dict):
        return []
    data = payload.get("Data")
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict)]


def compute_news_risk(
    *,
    news_items: Sequence[Dict],
    now_utc: pd.Timestamp,
    lookback_minutes: int,
    block_threshold: float,
    keywords: Sequence[str],
) -> Dict[str, object]:
    best_score = 0.0
    best_title = ""
    considered = 0

    kw = [k.strip().lower() for k in keywords if str(k).strip()]
    if not kw:
        kw = list(DEFAULT_NEWS_KEYWORDS)
    try:
        nlp_model = _news_nlp_model()
    except Exception:
        nlp_model = None

    def _match_count(text: str) -> int:
        count = 0
        for token in kw:
            if " " in token:
                if token in text:
                    count += 1
                continue
            pattern = r"\b" + re.escape(token) + r"\b"
            if re.search(pattern, text):
                count += 1
        return count

    for item in news_items:
        ts_raw = item.get("published_on")
        try:
            ts = pd.to_datetime(int(ts_raw), unit="s", utc=True)
        except Exception:
            ts = None
        if ts is None or pd.isna(ts):
            continue

        age_min = float((now_utc - ts).total_seconds() / 60.0)
        if age_min < 0 or age_min > float(max(1, lookback_minutes)):
            continue

        considered += 1
        text = " ".join(
            [
                str(item.get("title") or ""),
                str(item.get("body") or ""),
                str(item.get("tags") or ""),
                str(item.get("categories") or ""),
            ]
        ).lower()
        title_text = str(item.get("title") or "").strip()
        match_count = _match_count(text)

        if nlp_model is not None:
            try:
                nlp_score = float(nlp_model.predict_proba([text])[0, 1])
            except Exception:
                nlp_score = 0.0
        else:
            nlp_score = 0.0

        # Combine NLP risk + keyword density + recency.
        recency = max(0.0, 1.0 - age_min / max(1.0, float(lookback_minutes)))
        keyword_component = min(1.0, 0.25 * min(4, match_count))
        score = 0.55 * nlp_score + 0.25 * keyword_component + 0.20 * recency
        score = float(np.clip(score, 0.0, 1.0))
        if score > best_score:
            best_score = score
            best_title = title_text

    blocked = bool(best_score >= float(block_threshold))
    return {
        "news_available": bool(len(news_items) > 0),
        "news_count_recent": int(considered),
        "news_risk_score": float(best_score),
        "news_blocked": blocked,
        "top_news_title": best_title,
    }


def build_event_risk_snapshot(
    *,
    event_provider: str,
    event_api_key: str,
    event_countries_raw: str,
    event_importance_threshold: int,
    event_block_before_minutes: int,
    event_block_after_minutes: int,
    event_block_threshold: float,
    news_provider: str,
    news_lookback_minutes: int,
    news_block_threshold: float,
    news_keywords_raw: str,
    timeout_sec: int = 8,
) -> Dict[str, object]:
    now_utc = pd.Timestamp(datetime.now(timezone.utc))

    macro = {
        "macro_available": False,
        "macro_event_count": 0,
        "macro_risk_score": 0.0,
        "macro_blocked": False,
        "next_event_name": "",
        "minutes_to_next_event": np.nan,
        "next_event_importance": 0,
    }
    if event_provider == "tradingeconomics":
        countries = _split_csv(event_countries_raw)
        events = fetch_tradingeconomics_calendar(
            countries=countries,
            api_key=event_api_key,
            timeout_sec=timeout_sec,
        )
        macro = compute_macro_event_risk(
            events=events,
            now_utc=now_utc,
            importance_threshold=event_importance_threshold,
            block_before_minutes=event_block_before_minutes,
            block_after_minutes=event_block_after_minutes,
            block_threshold=event_block_threshold,
        )

    news = {
        "news_available": False,
        "news_count_recent": 0,
        "news_risk_score": 0.0,
        "news_blocked": False,
        "top_news_title": "",
    }
    if news_provider == "cryptocompare":
        items = fetch_cryptocompare_news(timeout_sec=timeout_sec)
        news = compute_news_risk(
            news_items=items,
            now_utc=now_utc,
            lookback_minutes=news_lookback_minutes,
            block_threshold=news_block_threshold,
            keywords=_split_csv(news_keywords_raw) if news_keywords_raw else DEFAULT_NEWS_KEYWORDS,
        )

    event_risk_score = float(max(macro["macro_risk_score"], news["news_risk_score"]))
    event_blocked = bool(macro["macro_blocked"] or news["news_blocked"])

    return {
        "event_feed_available": bool(macro["macro_available"] or news["news_available"]),
        "event_risk_score": event_risk_score,
        "event_blocked": event_blocked,
        "event_source": str(event_provider),
        "news_source": str(news_provider),
        "next_event_name": str(macro["next_event_name"]),
        "minutes_to_next_event": (
            float(macro["minutes_to_next_event"])
            if np.isfinite(macro["minutes_to_next_event"])
            else np.nan
        ),
        "next_event_importance": int(macro["next_event_importance"]),
        "macro_risk_score": float(macro["macro_risk_score"]),
        "news_risk_score": float(news["news_risk_score"]),
        "top_news_title": str(news["top_news_title"]),
        "news_count_recent": int(news["news_count_recent"]),
    }
