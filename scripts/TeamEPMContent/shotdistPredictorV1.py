#!/usr/bin/env python3
"""
Shot distribution predictor (RimAR / MidAR) from a Hardwood team statistics HTML page.

Input: Hardwood "Team Statistics" page (same format as 533-2055-A.htm).
Uses only stats + position-minute shares + 3PAr from the page.
No skills, no external DB queries at prediction time.

Model bundle: models/shotdist_models_v1.pkl

D:/Omp Proj/Hardwood GameLog Reader

python predict_team_shotdist_v1.py "C:/Users/branh/OneDrive/Documents/Hardwood/Team Stats/533-2055-A.htm"

"""

import sys
import os
import re
import pickle
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "shotdist_models_v1.pkl")
SHOTDIST_DATA_DIR = os.path.join(PROJECT_ROOT, "DataCSVS", "ShotDistV1")
DEFAULT_HTML_PATH = ""
SHOTDIST_TEAM_MIN_GP = 30
SHOTDIST_PLAYER_MIN_GP = 30
SHOTDIST_PLAYER_MIN_MIN = 8

POS = ["PG", "SG", "SF", "PF", "C"]
POS_TOOLTIP_KEYS = [f"{p}_min" for p in POS]
POS_SHARE_COLS = [f"{p}_Min_share" for p in POS]

PLAYER_BOX_COLS = [
    "GP", "GS", "Min", "PTS", "FG_M", "FG_A", "eFG_P",
    "_3P_M", "_3P_P", "_2P_M", "_2P_A", "_2P_P",
    "FT_M", "FT_A", "FT_P",
    "AST", "STL", "BLK", "TO", "PF", "Rebs",
    "USG_P", "AST_P", "TO_P", "ORB_P", "DRB_P", "TRB_P", "TS", "FTr",
    "adjustPITP",
]
PLAYER_EXTRA_COLS = [
    "DIST", "PITP", "FBP", "FD", "PLUS",
    "O_eFG_P", "O_2P_P", "O_3P_P", "O_3PAr", "PITP_per_FGA",
]
PLAYER_FEATURES = POS_SHARE_COLS + ["_3PAr"] + PLAYER_BOX_COLS + PLAYER_EXTRA_COLS

TEAM_BOX_COLS = [
    "GP", "PTS", "FG_A", "eFG_P", "_2P_P", "_3P_P",
    "FT_A", "FT_P", "FTr", "TO_P", "ORB_P", "DRB_P",
    "AST", "STL", "BLK", "PF", "Poss", "TS",
    "adjustPITP",
]
TEAM_EXTRA_COLS = ["DIST", "PITP", "FBP", "FD", "PITP_per_FGA", "FP_pct", "FD_per_FGA"]
TEAM_FEATURES = ["_3PAr"] + TEAM_BOX_COLS + TEAM_EXTRA_COLS


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------
def _to_float(v, default=np.nan):
    if v is None:
        return default
    if isinstance(v, (int, float, np.number)):
        try:
            return float(v)
        except Exception:
            return default
    s = str(v).strip().replace(",", "")
    if s in ("", "-", "--", "N/A", "nan"):
        return default
    try:
        return float(s)
    except Exception:
        return default


def parse_tooltip_floats(text: str) -> dict:
    res = {}
    if not text:
        return res
    # Shooting splits + season counts: "FG 49.4%  (535-1083)", "FG -%  (0-0)"
    for label, prefix in [("FG", "FG"), ("2P", "2P"), ("3P", "3P"), ("FT", "FT")]:
        m = re.search(rf"\b{label}\s+(-|[\d\.]+)%?\s*\(\s*(\d+)\s*-\s*(\d+)\s*\)", text)
        if m:
            if m.group(1) != "-":
                res[f"{prefix}_pct"] = float(m.group(1))
            res[f"{prefix}_M_season"] = float(m.group(2))
            res[f"{prefix}_A_season"] = float(m.group(3))
    # Percent/rate fields in tooltips
    for pat, key in [
        (r"\beFGP\s+(-|[\d\.]+)%", "eFGP_pct"),
        (r"\bTS%\s+(-|[\d\.]+)%", "TS_pct"),
        (r"\bPPP\s+(-|[\d\.]+)", "PPP"),
        (r"(?<!O)\bDIST\s+(-|[\d\.]+)", "DIST"),
        (r"\bOFG\s+(-|[\d\.]+)%", "OFG_pct"),
        (r"\bO2P\s+(-|[\d\.]+)%", "O2P_pct"),
        (r"\bO3P\s+(-|[\d\.]+)%", "O3P_pct"),
        (r"\bOeFGP\s+(-|[\d\.]+)%", "OeFGP_pct"),
        (r"\bODIST\s+(-|[\d\.]+)", "ODIST"),
    ]:
        m = re.search(pat, text)
        if m and m.group(1) != "-":
            try:
                res[key] = float(m.group(1))
            except Exception:
                pass
    # Position minutes: "PG 36.0  SG 0.2  SF 0.0  PF 0.0  C 0.0"
    for pos in POS:
        m = re.search(rf"(?:^|\s){pos}\s+([\d\.]+)", text)
        if m:
            try:
                res[f"{pos}_min"] = float(m.group(1))
            except Exception:
                pass
    # Opponent shooting counts: "OFG 42.3% (278-657)" etc.
    for label, prefix in [("OFG", "OFG"), ("O2P", "O2P"), ("O3P", "O3P")]:
        m = re.search(rf"\b{label}\s+(-|[\d\.]+)%?\s*\(\s*(\d+)\s*-\s*(\d+)\s*\)", text)
        if m:
            if m.group(1) != "-":
                res[f"{prefix}_pct"] = float(m.group(1))
            res[f"{prefix}_M_season"] = float(m.group(2))
            res[f"{prefix}_A_season"] = float(m.group(3))
    return res


def _parse_cell_value(cell):
    v = cell.get_text().strip().replace(",", "")
    if v == "":
        return np.nan
    try:
        return float(v)
    except ValueError:
        return v


def parse_hardwood_team_html(html_input):
    if isinstance(html_input, BeautifulSoup):
        soup = html_input
    elif isinstance(html_input, str) and (
        os.path.exists(html_input)
        or ("\n" not in html_input and html_input.lower().endswith((".htm", ".html")))
    ):
        if not os.path.exists(html_input):
            raise FileNotFoundError(f"HTML file not found: {html_input}")
        with open(html_input, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
    elif isinstance(html_input, str):
        soup = BeautifulSoup(html_input, "html.parser")
    else:
        raise ValueError("html_input must be a file path, HTML string, or BeautifulSoup")

    title = soup.title.get_text(strip=True) if soup.title else "Unknown Team"

    table = None
    for tbl in soup.find_all("table"):
        txt = tbl.get_text()
        if "Min" in txt and ("Pts" in txt or "Pts" in txt) and ("Stl" in txt or "Stl" in txt):
            table = tbl
            break
    if table is None:
        raise ValueError("No Hardwood statistics table found in HTML")

    header = None
    data_rows = []
    total_row = None
    opp_row = None
    for tr in table.find_all("tr"):
        ths = tr.find_all("th")
        if header is None and ths and not tr.find_all("td"):
            header = [c.get_text().strip() for c in ths]
            continue
        cells = tr.find_all(["td", "th"])
        if not cells:
            continue
        first = cells[0].get_text().strip().lower()
        if first.startswith("total"):
            total_row = cells
            continue
        if first.startswith("opponent"):
            if opp_row is None:
                opp_row = cells
            continue
        if tr.find_all("td"):
            data_rows.append(cells)
    if header is None:
        raise ValueError("Could not locate table header row")

    def parse_row(cells, is_player=False):
        rec = {}
        for i, col in enumerate(header):
            if i >= len(cells):
                continue
            cell = cells[i]
            val = _parse_cell_value(cell)
            if i == 0:
                rec["player_name"] = cell.get_text().strip()
                if is_player:
                    a = cell.find("a")
                    m = re.search(r"/player/(\d+)", a.get("href", "")) if a else None
                    rec["player_id"] = int(m.group(1)) if m else None
                else:
                    rec["row_label"] = cell.get_text().strip()
            else:
                rec[col] = val
                if col == "USG%":
                    rec["USG_P_cell"] = val
            tip = cell.get("title", "")
            if tip:
                rec.update(parse_tooltip_floats(tip))
        return rec

    players = [parse_row(r, is_player=True) for r in data_rows]
    team_total = parse_row(total_row, is_player=False) if total_row is not None else {}
    opp_total = parse_row(opp_row, is_player=False) if opp_row is not None else {}
    return players, team_total, opp_total, title


# ----------------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------------
def _first(rec, key, default=np.nan):
    v = _to_float(rec.get(key), default)
    return v


def _team_counts(rec, label, g, cell_m_key, cell_a_key):
    """Season totals from tooltip; fallback to per-game cell * G."""
    m = _to_float(rec.get(f"{label}_M_season"), np.nan)
    a = _to_float(rec.get(f"{label}_A_season"), np.nan)
    if not np.isfinite(m):
        m = _to_float(rec.get(cell_m_key), np.nan) * g
    if not np.isfinite(a):
        a = _to_float(rec.get(cell_a_key), np.nan) * g
    return m, a


def _safe_div(a, b, default=np.nan):
    try:
        a = float(a)
        b = float(b)
        if not np.isfinite(a) or not np.isfinite(b) or b == 0:
            return default
        return a / b
    except Exception:
        return default


def compute_team_features(team_total, opp_total, player_records):
    g = _first(team_total, "G", np.nan)
    if not np.isfinite(g) or g <= 0:
        gs = [_first(p, "G", np.nan) for p in player_records]
        gs = [x for x in gs if np.isfinite(x) and x > 0]
        g = max(gs) if gs else 1.0
    g = max(float(g), 1.0)

    fgm_t, fga_t = _team_counts(team_total, "FG", g, "FGM", "FGA")
    # 2P counts are not direct table cells; use tooltip counts or derive from FG/3P totals.
    p3m_t, p3a_t = _team_counts(team_total, "3P", g, "3PM", "3PA")
    ftm_t, fta_t = _team_counts(team_total, "FT", g, "FTM", "FTA")
    # 2P counts from tooltip if available; else derive.
    p2m_t = _to_float(team_total.get("2P_M_season"), np.nan)
    p2a_t = _to_float(team_total.get("2P_A_season"), np.nan)
    if not np.isfinite(p2m_t):
        p2m_t = fgm_t - p3m_t if np.isfinite(fgm_t) and np.isfinite(p3m_t) else np.nan
    if not np.isfinite(p2a_t):
        p2a_t = fga_t - p3a_t if np.isfinite(fga_t) and np.isfinite(p3a_t) else np.nan
    if not np.isfinite(fgm_t):
        fgm_t = p2m_t + p3m_t
    if not np.isfinite(fga_t):
        fga_t = p2a_t + p3a_t

    # per-game scoring values (prefer exact counts)
    pts = _safe_div(2.0 * fgm_t + p3m_t + ftm_t, g, np.nan)
    if not np.isfinite(pts):
        pts = _first(team_total, "Pts", np.nan)
    ftm_pg = _safe_div(ftm_t, g, np.nan)

    fga = _safe_div(fga_t, g, np.nan)
    if not np.isfinite(fga):
        fga = _first(team_total, "FGA", np.nan)
    fta = _safe_div(fta_t, g, np.nan)
    if not np.isfinite(fta):
        fta = _first(team_total, "FTA", np.nan)

    efg = _safe_div(fgm_t + 0.5 * p3m_t, fga_t, np.nan)
    p2p = _safe_div(p2m_t, p2a_t, np.nan)
    p3p = _safe_div(p3m_t, p3a_t, np.nan)
    ftp = _safe_div(ftm_t, fta_t, np.nan)
    tpar = _safe_div(p3a_t, fga_t, np.nan)
    ftr = _safe_div(fta, fga, np.nan)

    to_pg = _first(team_total, "TO", np.nan)
    to_pct = 100.0 * _safe_div(to_pg, fga + 0.475 * fta + to_pg, np.nan)
    off_pg = _first(team_total, "Off", np.nan)
    def_pg = _first(team_total, "Def", np.nan)
    reb_pg = _first(team_total, "Reb", np.nan)
    opp_off = _first(opp_total, "Off", np.nan)
    opp_def = _first(opp_total, "Def", np.nan)
    opp_reb = _first(opp_total, "Reb", np.nan)
    orb_p = 100.0 * _safe_div(off_pg, off_pg + opp_def, np.nan)
    drb_p = 100.0 * _safe_div(def_pg, def_pg + opp_off, np.nan)
    poss = fga + 0.48 * fta - off_pg + to_pg
    ts = _safe_div(pts, 2.0 * (fga + 0.475 * fta), np.nan)
    pitp = _first(team_total, "PITP", np.nan)
    adjust_pitp = _safe_div(pitp, pts - ftm_pg, np.nan)
    dist = _first(team_total, "DIST", np.nan)
    fbp = _first(team_total, "FBP", np.nan)
    fd = _first(team_total, "FD", np.nan)
    plus = _first(team_total, "+/-", np.nan)
    pitp_per_fga = _safe_div(pitp, fga, np.nan)
    fp_pct = _safe_div(fbp, pts, np.nan)
    fd_per_fga = _safe_div(fd, fga, np.nan)

    # Team position shares (weighted by player G, matching training construction)
    pos_totals = {p: 0.0 for p in POS}
    total_pos_weight = 0.0
    for p in player_records:
        pg = _first(p, "G", np.nan)
        if not np.isfinite(pg) or pg <= 0:
            continue
        vals = {pos: _first(p, f"{pos}_min", np.nan) for pos in POS}
        if not all(np.isfinite(v) for v in vals.values()):
            continue
        sm = sum(vals.values())
        if sm <= 0:
            continue
        for pos in POS:
            pos_totals[pos] += vals[pos] * pg
        total_pos_weight += sm * pg
    if total_pos_weight > 0:
        pos_shares = {f"{pos}_Min_share": pos_totals[pos] / total_pos_weight for pos in POS}
    else:
        pos_shares = {f"{pos}_Min_share": 0.2 for pos in POS}

    feats = {
        **pos_shares,
        "_3PAr": tpar,
        "GP": g,
        "PTS": pts,
        "FG_A": fga,
        "eFG_P": efg,
        "_2P_P": p2p,
        "_3P_P": p3p,
        "FT_A": fta,
        "FT_P": ftp,
        "FTr": ftr,
        "TO_P": to_pct,
        "ORB_P": orb_p,
        "DRB_P": drb_p,
        "AST": _first(team_total, "Ast", np.nan),
        "STL": _first(team_total, "Stl", np.nan),
        "BLK": _first(team_total, "Blk", np.nan),
        "PF": _first(team_total, "PF", np.nan),
        "Poss": poss,
        "TS": ts,
        "adjustPITP": adjust_pitp,
        "DIST": dist,
        "PITP": pitp,
        "FBP": fbp,
        "FD": fd,
        "PLUS": plus,
        "PITP_per_FGA": pitp_per_fga,
        "FP_pct": fp_pct,
        "FD_per_FGA": fd_per_fga,
    }
    return feats


def compute_player_features(players, team_total, opp_total):
    # Team totals per game for advanced-rate formulas
    g_team = _first(team_total, "G", np.nan)
    if not np.isfinite(g_team) or g_team <= 0:
        g_team = 1.0
    fgm_t, fga_t = _team_counts(team_total, "FG", g_team, "FGM", "FGA")
    team_fgm = _safe_div(fgm_t, g_team, np.nan)
    if not np.isfinite(team_fgm):
        team_fgm = _first(team_total, "FGM", np.nan)
    team_off = _first(team_total, "Off", np.nan)
    team_def = _first(team_total, "Def", np.nan)
    team_reb = _first(team_total, "Reb", np.nan)
    opp_off = _first(opp_total, "Off", np.nan)
    opp_def = _first(opp_total, "Def", np.nan)
    opp_reb = _first(opp_total, "Reb", np.nan)

    rows = []
    for p in players:
        g = _first(p, "G", np.nan)
        g_use = g if (np.isfinite(g) and g > 0) else 1.0
        fgm_t, fga_t = _team_counts(p, "FG", g_use, "FGM", "FGA")
        p3m_t, p3a_t = _team_counts(p, "3P", g_use, "3PM", "3PA")
        p2m_t, p2a_t = _team_counts(p, "2P", g_use, None, None)
        # fallbacks for 2P
        if not np.isfinite(p2m_t):
            p2m_t = fgm_t - p3m_t if np.isfinite(fgm_t) and np.isfinite(p3m_t) else np.nan
        if not np.isfinite(p2a_t):
            p2a_t = fga_t - p3a_t if np.isfinite(fga_t) and np.isfinite(p3a_t) else np.nan
        ftm_t, fta_t = _team_counts(p, "FT", g_use, "FTM", "FTA")
        if not np.isfinite(fgm_t):
            fgm_t = p2m_t + p3m_t
        if not np.isfinite(fga_t):
            fga_t = p2a_t + p3a_t

        fgm = _safe_div(fgm_t, g_use, np.nan)
        fga = _safe_div(fga_t, g_use, np.nan)
        p2m = _safe_div(p2m_t, g_use, np.nan)
        p2a = _safe_div(p2a_t, g_use, np.nan)
        p3m = _safe_div(p3m_t, g_use, np.nan)
        p3a = _safe_div(p3a_t, g_use, np.nan)
        ftm = _safe_div(ftm_t, g_use, np.nan)
        fta = _safe_div(fta_t, g_use, np.nan)
        pts = _safe_div(2.0 * fgm_t + p3m_t + ftm_t, g_use, np.nan)
        if not np.isfinite(pts) and np.isfinite(fgm) and np.isfinite(p3m) and np.isfinite(ftm):
            pts = 2.0 * fgm + p3m + ftm

        efg = _safe_div(fgm_t + 0.5 * p3m_t, fga_t, np.nan)
        p2p = _safe_div(p2m_t, p2a_t, np.nan)
        p3p = _safe_div(p3m_t, p3a_t, np.nan)
        ftp = _safe_div(ftm_t, fta_t, np.nan)
        tpar = _safe_div(p3a_t, fga_t, np.nan)
        ftr = _safe_div(fta, fga, np.nan)
        ts = _safe_div(pts, 2.0 * (fga + 0.475 * fta), np.nan)

        # Position minutes / shares from the Min cell tooltip
        pos_mins = {pos: _first(p, f"{pos}_min", np.nan) for pos in POS}
        if all(np.isfinite(v) for v in pos_mins.values()) and sum(pos_mins.values()) > 0:
            s = sum(pos_mins.values())
            pos_shares = {f"{pos}_Min_share": pos_mins[pos] / s for pos in POS}
            primary_pos = max(pos_mins, key=pos_mins.get)
        else:
            pos_shares = {f"{pos}_Min_share": 0.2 for pos in POS}
            primary_pos = None

        mn = _first(p, "Min", np.nan)
        if not np.isfinite(mn) and all(np.isfinite(v) for v in pos_mins.values()):
            mn = sum(pos_mins.values())
        min_frac = mn / 40.0 if np.isfinite(mn) and mn > 0 else np.nan

        ast = _first(p, "Ast", np.nan)
        to = _first(p, "TO", np.nan)
        off = _first(p, "Off", np.nan)
        dfn = _first(p, "Def", np.nan)
        reb = _first(p, "Reb", np.nan)
        usg = _first(p, "USG%", np.nan)
        pitp = _first(p, "PITP", np.nan)
        adjust_pitp = _safe_div(pitp, pts - ftm, np.nan)
        dist = _first(p, "DIST", np.nan)
        fbp = _first(p, "FBP", np.nan)
        fd = _first(p, "FD", np.nan)
        plus = _first(p, "+/-", np.nan)
        oefg = _to_float(p.get("OeFGP_pct"), np.nan)
        o2p = _to_float(p.get("O2P_pct"), np.nan)
        o3p = _to_float(p.get("O3P_pct"), np.nan)
        oefg = oefg / 100.0 if np.isfinite(oefg) else np.nan
        o2p = o2p / 100.0 if np.isfinite(o2p) else np.nan
        o3p = o3p / 100.0 if np.isfinite(o3p) else np.nan
        o2a = _to_float(p.get("O2P_A_season"), np.nan)
        o3a = _to_float(p.get("O3P_A_season"), np.nan)
        o3par = _safe_div(o3a, o2a + o3a, np.nan)
        pitp_per_fga = _safe_div(pitp, fga, np.nan)

        ast_p = _safe_div(100.0 * ast, min_frac * team_fgm - fgm, np.nan)
        to_p = _safe_div(100.0 * to, fga + 0.475 * fta + to, np.nan)
        orb_p = _safe_div(100.0 * off, min_frac * (team_off + opp_def), np.nan)
        drb_p = _safe_div(100.0 * dfn, min_frac * (team_def + opp_off), np.nan)
        trb_p = _safe_div(100.0 * reb, min_frac * (team_reb + opp_reb), np.nan)

        feats = {
            **pos_shares,
            "_3PAr": tpar,
            "GP": g,
            "GS": _first(p, "GS", np.nan),
            "Min": mn,
            "PTS": pts,
            "FG_M": fgm,
            "FG_A": fga,
            "eFG_P": efg,
            "_3P_M": p3m,
            "_3P_P": p3p,
            "_2P_M": p2m,
            "_2P_A": p2a,
            "_2P_P": p2p,
            "FT_M": ftm,
            "FT_A": fta,
            "FT_P": ftp,
            "AST": ast,
            "STL": _first(p, "Stl", np.nan),
            "BLK": _first(p, "Blk", np.nan),
            "TO": to,
            "PF": _first(p, "PF", np.nan),
            "Rebs": reb,
            "USG_P": usg,
            "AST_P": ast_p,
            "TO_P": to_p,
            "ORB_P": orb_p,
            "DRB_P": drb_p,
            "TRB_P": trb_p,
            "TS": ts,
            "FTr": ftr,
            "adjustPITP": adjust_pitp,
            "DIST": dist,
            "PITP": pitp,
            "FBP": fbp,
            "FD": fd,
            "PLUS": plus,
            "O_eFG_P": oefg,
            "O_2P_P": o2p,
            "O_3P_P": o3p,
            "O_3PAr": o3par,
            "PITP_per_FGA": pitp_per_fga,
        }
        meta = {
            "player_id": p.get("player_id"),
            "player_name": p.get("player_name", ""),
            "Pos": primary_pos,
            "G": g,
            "Min": mn,
            "FGA": fga,
            "FGA_season": fga_t,
            "3PAr": tpar,
            "qualifying": (
                np.isfinite(g) and np.isfinite(mn) and np.isfinite(fga)
                and g >= 20 and mn >= 15 and fga >= 5
            ),
        }
        rows.append((feats, meta))
    return rows


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
_MODEL_BUNDLES = {}


def load_model_bundle(model_path=None):
    path = os.path.abspath(model_path or DEFAULT_MODEL_PATH)
    if path not in _MODEL_BUNDLES:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Shot distribution model bundle not found: {path}")
        with open(path, "rb") as f:
            _MODEL_BUNDLES[path] = pickle.load(f)
    return _MODEL_BUNDLES[path]


def _reconcile_shares(rim_raw, mid_raw, tpar):
    """Use known 3PAr and average raw rim/mid predictions onto the 2P share."""
    rim_raw = np.asarray(rim_raw, dtype=float)
    mid_raw = np.asarray(mid_raw, dtype=float)
    tpar = np.asarray(tpar, dtype=float)
    valid = np.isfinite(tpar) & (tpar >= 0.0) & (tpar <= 1.0)
    two = np.where(valid, 1.0 - tpar, np.nan)
    rim = 0.5 * (rim_raw + (two - mid_raw))
    rim = np.clip(rim, 0.0, np.where(valid, np.maximum(two, 0.0), 0.0))
    mid = two - rim
    rim = np.where(valid, rim, np.nan)
    mid = np.where(valid, mid, np.nan)
    return rim, mid


def _predict_team_distribution(team_total, opp_total, players, bundle):
    team_feats = compute_team_features(team_total, opp_total, players)
    team_X = pd.DataFrame([team_feats], columns=bundle["team_features"]).astype(float).values
    rim_raw = float(bundle["team_models"]["RimAR"].predict(team_X)[0])
    mid_raw = float(bundle["team_models"]["MidAR"].predict(team_X)[0])
    tpar = float(team_feats["_3PAr"]) if np.isfinite(team_feats["_3PAr"]) else np.nan
    rim, mid = _reconcile_shares([rim_raw], [mid_raw], [tpar])
    return {
        "RimAR": float(rim[0]),
        "MidAR": float(mid[0]),
        "3PAr": tpar,
        "raw_RimAR": rim_raw,
        "raw_MidAR": mid_raw,
        "features": team_feats,
    }


def predict_team_shotdist_v1(html_path=None, html_input=None, model_path=None, output_csv=None, verbose=True):
    target = html_path if html_path is not None else (html_input if html_input is not None else DEFAULT_HTML_PATH)
    bundle = load_model_bundle(model_path)
    players, team_total, opp_total, title = parse_hardwood_team_html(target)

    team_pred = {
        "team_name": title,
        **_predict_team_distribution(team_total, opp_total, players, bundle),
    }
    team_feats = team_pred["features"]
    team_tpar = team_pred["3PAr"]

    player_feat_meta = compute_player_features(players, team_total, opp_total)
    p_feats = [fm[0] for fm in player_feat_meta]
    p_meta = [fm[1] for fm in player_feat_meta]
    p_X_df = pd.DataFrame(p_feats, columns=bundle["player_features"]).astype(float)
    p_X = p_X_df.values
    p_tpar = p_X_df["_3PAr"].values if len(p_X_df) else np.array([])
    if len(p_X) > 0:
        p_rim_raw = bundle["player_models"]["RimAR"].predict(p_X)
        p_mid_raw = bundle["player_models"]["MidAR"].predict(p_X)
        p_rim, p_mid = _reconcile_shares(p_rim_raw, p_mid_raw, p_tpar)
    else:
        p_rim_raw = p_mid_raw = p_rim = p_mid = np.array([])

    df_out = pd.DataFrame(p_meta)
    df_out["pred_RimAR"] = p_rim
    df_out["pred_MidAR"] = p_mid
    df_out["pred_3PAr"] = p_tpar if len(p_tpar) else []
    df_out["raw_RimAR"] = p_rim_raw
    df_out["raw_MidAR"] = p_mid_raw
    df_out["qualifying"] = df_out["qualifying"].fillna(False).astype(bool)
    df_out = df_out.sort_values(["Min", "FGA"], ascending=[False, False], na_position="last").reset_index(drop=True)

    if verbose:
        print("=" * 110)
        print(f"PREDICTED SHOT DISTRIBUTION (2055 model v1): {title.upper()}")
        print("=" * 110)
        print(f"TEAM  RimAR {team_pred['RimAR']*100:5.1f}% | MidAR {team_pred['MidAR']*100:5.1f}% | 3PAr {team_tpar*100:5.1f}%")
        print("-" * 110)
        show = df_out.copy()
        for c in ["3PAr", "pred_RimAR", "pred_MidAR"]:
            show[c] = (pd.to_numeric(show[c], errors="coerce") * 100).round(1)
        show["Min"] = pd.to_numeric(show["Min"], errors="coerce").round(1)
        show["FGA"] = pd.to_numeric(show["FGA"], errors="coerce").round(1)
        show = show.rename(columns={
            "player_name": "Name", "Pos": "Pos", "G": "G", "Min": "Min", "FGA": "FGA",
            "pred_RimAR": "RimAR%", "pred_MidAR": "MidAR%", "3PAr": "3PAr%",
            "qualifying": "Qual",
        })
        cols = ["player_id", "Name", "Pos", "G", "Min", "FGA", "RimAR%", "MidAR%", "3PAr%", "Qual"]
        print(show[cols].to_string(index=False))
        print("=" * 110)
        print("Qual = meets training filter (G>=20, Min>=15, FGA>=5); low-sample rows are extrapolations.\n")

    if output_csv:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        team_row = pd.DataFrame([{
            "level": "TEAM", "id": "", "name": title, "Pos": "",
            "G": team_total.get("G", np.nan),
            "Min": team_total.get("Min", np.nan),
            "FGA": team_feats.get("FG_A", np.nan),
            "RimAR": team_pred["RimAR"],
            "MidAR": team_pred["MidAR"],
            "3PAr": team_tpar,
            "qualifying": True,
        }])
        p_rows = pd.DataFrame({
            "level": "PLAYER",
            "id": df_out["player_id"],
            "name": df_out["player_name"],
            "Pos": df_out["Pos"],
            "G": df_out["G"],
            "Min": df_out["Min"],
            "FGA": df_out["FGA"],
            "RimAR": df_out["pred_RimAR"],
            "MidAR": df_out["pred_MidAR"],
            "3PAr": df_out["pred_3PAr"],
            "qualifying": df_out["qualifying"],
        })
        pd.concat([team_row, p_rows], ignore_index=True).to_csv(out_path, index=False)
        if verbose:
            print(f"Saved predictions to: {out_path}\n")

    return {"team": team_pred, "players": df_out}


SHOTDIST_TARGET_COLUMNS = {"RimAR": "actualRimAr", "MidAR": "actualMidAr"}


def predict_shotdist_for_page(html_input, model_path=None):
    """Return compact RimAR/MidAR predictions for the page team and players."""
    res = predict_team_shotdist_v1(html_input=html_input, model_path=model_path, verbose=False)

    def _compact_team(pred):
        return {
            key: round(float(pred[key]), 4) if np.isfinite(pred[key]) else None
            for key in ("RimAR", "MidAR", "3PAr")
        }

    players = {}
    for _, row in res["players"].iterrows():
        entry = {
            "RimAR": round(float(row["pred_RimAR"]), 4) if pd.notna(row["pred_RimAR"]) else None,
            "MidAR": round(float(row["pred_MidAR"]), 4) if pd.notna(row["pred_MidAR"]) else None,
            "3PAr": round(float(row["pred_3PAr"]), 4) if pd.notna(row["pred_3PAr"]) else None,
            "Pos": row["Pos"],
            "FGA_season": round(float(row["FGA_season"]), 1) if pd.notna(row.get("FGA_season")) else None,
            "qualifying": bool(row["qualifying"]),
        }
        if pd.notna(row["player_id"]):
            pid = int(row["player_id"])
            players[pid] = entry
            players[str(pid)] = entry
        if row["player_name"]:
            players[row["player_name"]] = entry

    return {
        "team": _compact_team(res["team"]),
        "players": players,
    }


def build_shotdist_distributions(csv_dir=None, era_start_season=2055):
    """Build team and (position, stat) distributions from historical ShotDist prediction CSVs."""
    csv_dir = csv_dir or SHOTDIST_DATA_DIR
    team = {"RimAR": [], "MidAR": []}
    era_team = {"RimAR": [], "MidAR": []}
    player = {}
    era_player = {}

    def add_team(store, frame):
        for stat, col in SHOTDIST_TARGET_COLUMNS.items():
            values = pd.to_numeric(frame[col], errors="coerce").dropna().tolist()
            store[stat].extend(values)

    def add_players(store, frame):
        for pos in POS:
            pos_frame = frame[frame["Pos"] == pos]
            for stat, col in SHOTDIST_TARGET_COLUMNS.items():
                values = pd.to_numeric(pos_frame[col], errors="coerce").dropna().tolist()
                store.setdefault((pos, stat), []).extend(values)

    if os.path.isdir(csv_dir):
        for fname in sorted(os.listdir(csv_dir)):
            match = re.match(r"shotdist_predictions_(\d{4})\.csv$", fname)
            if not match:
                continue
            season = int(match.group(1))
            df = pd.read_csv(os.path.join(csv_dir, fname))
            team_df = df[df["level"] == "TEAM"]
            if "GP" in team_df.columns:
                team_df = team_df[team_df["GP"] >= SHOTDIST_TEAM_MIN_GP]
            player_df = df[df["level"] == "PLAYER"]
            if "GP" in player_df.columns:
                player_df = player_df[player_df["GP"] >= SHOTDIST_PLAYER_MIN_GP]
            if "Min" in player_df.columns:
                player_df = player_df[player_df["Min"] >= SHOTDIST_PLAYER_MIN_MIN]
            if season >= era_start_season:
                add_team(era_team, team_df)
                add_players(era_player, player_df)
            else:
                add_team(team, team_df)
                add_players(player, player_df)

    for store in (team, era_team, player, era_player):
        for values in store.values():
            values.sort()

    return {
        "team": team,
        "era_team": era_team,
        "player": player,
        "era_player": era_player,
    }


def predict_team_shotdist_dict(html_input, model_path=None):
    res = predict_team_shotdist_v1(html_input=html_input, model_path=model_path, verbose=False)
    team = res["team"]
    out = {"team": {
        "RimAR": round(team["RimAR"], 4),
        "MidAR": round(team["MidAR"], 4),
        "3PAr": round(team["3PAr"], 4) if np.isfinite(team["3PAr"]) else None,
    }}
    players = {}
    for _, r in res["players"].iterrows():
        d = {
            "RimAR": round(float(r["pred_RimAR"]), 4) if pd.notna(r["pred_RimAR"]) else None,
            "MidAR": round(float(r["pred_MidAR"]), 4) if pd.notna(r["pred_MidAR"]) else None,
            "3PAr": round(float(r["pred_3PAr"]), 4) if pd.notna(r["pred_3PAr"]) else None,
            "Pos": r["Pos"],
            "qualifying": bool(r["qualifying"]),
        }
        if pd.notna(r["player_id"]):
            out[int(r["player_id"])] = d
            out[str(int(r["player_id"]))] = d
        if r["player_name"]:
            out[r["player_name"]] = d
        players[int(r["player_id"]) if pd.notna(r["player_id"]) else r["player_name"]] = d
    out["players"] = players
    return out


def main():
    ap = argparse.ArgumentParser(description="Predict Hardwood shot distribution (RimAR/MidAR) from team stats HTML.")
    ap.add_argument("html_path", nargs="?", default=DEFAULT_HTML_PATH)
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    predict_team_shotdist_v1(html_path=args.html_path, model_path=args.model, output_csv=args.out)


if __name__ == "__main__":
    main()
