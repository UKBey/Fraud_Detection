"""Fixed, label-free policy with semantic evidence and capped evidence groups."""
import numpy as np
import pandas as pd

VERSION = 3
THRESHOLD = .60
FIELDS = ("amount", "sender_balance_before", "sender_balance_after", "receiver_balance_before",
          "receiver_balance_after", "is_debit", "is_cash_movement", "receiver_balance_known", "previous_amount",
          "seconds_since_previous", "events_last_hour", "events_last_day",
          "match_flags_known", "match_flags_failed", "email_mismatch", "incoming_links", "outgoing_links",
          "chain_peer_fraction", "chain_depth")


def _ramp(value, start, full):
    return ((value-start)/(full-start)).clip(0, 1)


# Group maxima prevent overlapping balance, velocity or degree rules adding up.
# Limits and weights are manual policy, never fitted to labels or distributions.
RULES = (
    ("full_balance_exit", "balance", 85,
     ("amount", "sender_balance_before", "sender_balance_after", "is_cash_movement"),
     "cash movement, positive amount equals prior balance within max(0.01, 1 ppm), final balance <= 0.01",
     lambda x: ((x.is_cash_movement == 1) & (x.amount > 0) & (x.sender_balance_before > 0) &
                ((x.amount-x.sender_balance_before).abs() <= np.maximum(.01, x.amount*1e-6)) & (x.sender_balance_after <= .01)).astype(float)),
    ("sender_overspend", "balance", 10, ("amount", "sender_balance_before", "is_debit"),
     "weak: debit exceeds positive prior balance by over 1%",
     lambda x: ((x.is_debit == 1) & (x.sender_balance_before > 0) & (x.amount > 1.01*x.sender_balance_before)).astype(float)),
    ("sender_balance_mismatch", "balance", 20,
     ("amount", "sender_balance_before", "sender_balance_after", "is_debit"),
     "weak: debit balance-change error > 1% of max(amount, prior balance)",
     lambda x: ((x.is_debit == 1) & (x.sender_balance_before > 0) &
                ((x.sender_balance_before-x.sender_balance_after-x.amount).abs() > .01*np.maximum(x.amount, x.sender_balance_before))).astype(float)),
    ("receiver_balance_mismatch", "balance", 15,
     ("amount", "receiver_balance_before", "receiver_balance_after", "receiver_balance_known"),
     "weak: observable receiver credit balance-change error > 1%",
     lambda x: ((x.receiver_balance_known == 1) & (x.amount > 0) &
                ((x.receiver_balance_after-x.receiver_balance_before-x.amount).abs() > .01*np.maximum(x.amount, x.receiver_balance_before))).astype(float)),
    ("amount_jump", "amount", 30, ("amount", "previous_amount"),
     "severity grows from 0 at 3x to 1 at 10x the strictly previous positive amount",
     lambda x: (x.previous_amount > 0)*_ramp(x.amount/x.previous_amount.clip(lower=.01), 3, 10)),
    ("rapid_repeat", "velocity", 15, ("seconds_since_previous",),
     "severity falls from 1 at 0 seconds to 0 at 60 seconds",
     lambda x: 1-_ramp(x.seconds_since_previous, 0, 60)),
    ("hourly_burst", "velocity", 45, ("events_last_hour",),
     "strict-prior event count; severity rises from 0 at 3 to 1 at 12 in an hour",
     lambda x: _ramp(x.events_last_hour, 3, 12)),
    ("daily_burst", "velocity", 35, ("events_last_day",),
     "strict-prior event count; severity rises from 0 at 10 to 1 at 50 in a day",
     lambda x: _ramp(x.events_last_day, 10, 50)),
    ("multiple_match_failures", "identity", 55, ("match_flags_known", "match_flags_failed"),
     "at least 3 known T/F flags; failed share times a ramp from 1 to 4 failures",
     lambda x: (x.match_flags_known >= 3)*(x.match_flags_failed/x.match_flags_known.clip(lower=1))*_ramp(x.match_flags_failed, 1, 4)),
    ("email_mismatch", "identity", 5, ("email_mismatch",),
     "weak: different known purchaser and recipient email domains",
     lambda x: x.email_mismatch),
    ("graph_hub", "graph", 10, ("incoming_links", "outgoing_links"),
     "weak: maximum distinct degree ramps from 10 to 50; hubs can be legitimate services",
     lambda x: _ramp(np.maximum(x.incoming_links, x.outgoing_links), 10, 50)),
    ("narrow_chain", "graph", 35, ("incoming_links", "outgoing_links", "chain_peer_fraction", "chain_depth"),
     "review evidence only: one incoming, 1-2 outgoing links; narrow-peer share times depth capped at 3 rounds",
     lambda x: ((x.incoming_links == 1) & x.outgoing_links.between(1, 2))*x.chain_peer_fraction*(x.chain_depth/3).clip(0, 1)),
)


def policy():
    return {"version": VERSION, "training_performed": False, "threshold": THRESHOLD,
            "threshold_source": "fixed_policy", "score_kind": "manual_risk_not_probability",
            "aggregation": "sum_of_group_maxima; clip total points to 100; no missing-input renormalization",
            "design_used_previous_test_feedback": True,
            "rules": [{"id": name, "group": group, "points": points, "fields": list(fields), "condition": condition}
                      for name, group, points, fields, condition, _ in RULES]}


def predict(features):
    if not isinstance(features, pd.DataFrame) or not features.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique semantic input columns.")
    if extra := set(features.columns) - set(FIELDS):
        raise ValueError(f"Unsupported inputs (labels and anonymous features are not accepted): {sorted(extra)}")
    x = features.reindex(columns=FIELDS).apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(x.to_numpy()).any() or (x < 0).any().any():
        raise ValueError("Inputs must be non-negative finite numbers or missing (NaN).")
    for name in ("is_debit", "is_cash_movement", "receiver_balance_known", "email_mismatch"):
        if not x[name].dropna().isin([0, 1]).all():
            raise ValueError(f"{name} must be 0, 1 or missing.")
    if (x.chain_peer_fraction.dropna() > 1).any() or (x.match_flags_failed > x.match_flags_known).any():
        raise ValueError("Invalid fraction or match flag counts.")
    checked = np.zeros(len(x), dtype=int)
    reasons = pd.Series("", index=x.index, dtype="string")
    groups = {group: np.zeros(len(x)) for _, group, *_ in RULES}
    for name, group, weight, fields, _, severity in RULES:
        available = x[list(fields)].notna().all(axis=1)
        strength = severity(x).where(available, 0).fillna(0).to_numpy(dtype=float)
        checked += available.to_numpy(dtype=int)
        groups[group] = np.maximum(groups[group], weight*strength)
        reasons.loc[strength > 0] += name + ";"
    score = np.minimum(sum(groups.values())/100, 1.)
    graph_fields = ["incoming_links", "outgoing_links", "chain_peer_fraction", "chain_depth"]
    graph_only = x[graph_fields].notna().any(axis=1) & ~x.drop(columns=graph_fields).notna().any(axis=1)
    return pd.DataFrame({"risk_score": score, "predicted_fraud": (score >= THRESHOLD).astype(np.uint8),
                         "rules_fired": reasons.str.rstrip(";"), "rules_checked": checked,
                         "assessment": np.select([checked == 0, graph_only], ["insufficient_evidence", "limited_graph_evidence"], default="scored"),
                         "policy_version": VERSION, **{f"{k}_score": v/100 for k, v in groups.items()}}, index=x.index)
