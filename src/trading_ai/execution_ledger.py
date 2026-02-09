from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


def append_execution_rows(path: Path, rows: Iterable[Dict[str, object]]) -> int:
    payloads = [dict(r) for r in rows if isinstance(r, dict)]
    if not payloads:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in payloads:
            f.write(json.dumps(row) + "\n")
    return len(payloads)


def read_execution_rows(path: Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict):
                rows.append(row)

    if max_rows is not None and max_rows > 0 and len(rows) > int(max_rows):
        rows = rows[-int(max_rows) :]
    return pd.DataFrame(rows)


def ledger_to_meta_dataset(
    *,
    ledger_df: pd.DataFrame,
    min_target_return: float,
) -> pd.DataFrame:
    if ledger_df is None or len(ledger_df) == 0:
        return pd.DataFrame()

    rows = []
    for row in ledger_df.itertuples(index=False):
        action = str(getattr(row, "action", "")).lower()
        if action not in {"long", "short"}:
            continue

        p_short = float(getattr(row, "short_probability", getattr(row, "p_short", np.nan)))
        p_long = float(getattr(row, "long_probability", getattr(row, "p_long", np.nan)))
        short_thr = float(getattr(row, "short_threshold", 0.6))
        long_thr = float(getattr(row, "long_threshold", 0.6))
        short_dis = float(
            getattr(
                row,
                "short_model_disagreement",
                getattr(row, "short_disagreement", np.nan),
            )
        )
        long_dis = float(
            getattr(
                row,
                "long_model_disagreement",
                getattr(row, "long_disagreement", np.nan),
            )
        )
        realized_net = float(getattr(row, "realized_net_return", getattr(row, "net_return", np.nan)))

        if not np.all(np.isfinite([p_short, p_long, short_thr, long_thr, short_dis, long_dis, realized_net])):
            continue

        short_edge = float(p_short - short_thr)
        long_edge = float(p_long - long_thr)
        rows.append(
            {
                "row_index": int(len(rows)),
                "candidate_action": action,
                "realized_net_return": float(realized_net),
                "meta_target": int(realized_net >= min_target_return),
                "p_short": float(p_short),
                "p_long": float(p_long),
                "short_edge": short_edge,
                "long_edge": long_edge,
                "edge_selected": float(short_edge if action == "short" else long_edge),
                "prob_gap": float(abs(p_long - p_short)),
                "short_disagreement": float(short_dis),
                "long_disagreement": float(long_dis),
                "directional_conflict": float(max(0.0, p_short + p_long - 1.0)),
                "action_is_short": 1.0 if action == "short" else 0.0,
            }
        )

    return pd.DataFrame(rows)
