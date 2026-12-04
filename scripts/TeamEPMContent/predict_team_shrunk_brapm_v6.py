#!/usr/bin/env python3
"""
BRAPM V6 Predictor (Portable / Team-Independent Player Impact).
Uses player_<stat> + delta_<stat>_vs_rest + diff_vs_team_avg_per_100
(omitting raw rest_<stat> and team_pm_per_100) so teammates do not drag down
or artificially inflate a player's individual rating.
Standalone: zero external database queries or sibling predictor imports required.
"""

import sys
import os
import re
import pickle
import argparse
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path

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

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "bRAPM_Model" / "brapm_models_v6.pkl")
DEFAULT_HTML_PATH = str(SCRIPT_DIR / "533-2053.htm")
DEFAULT_K_SHRINK = 150.0

POS_3P_PRIORS = {
    'PG': 34.5,
    'SG': 35.5,
    'SF': 34.0,
    'PF': 31.0,
    'C':  25.0
}


class HybridEnsembleModel:
    def __init__(self, gbr_params=None, ridge_alpha=20.0, gbr_weight=0.75):
        self.gbr_weight = gbr_weight
        self.ridge_weight = 1.0 - gbr_weight

    def predict(self, X):
        p_gbr = self.gbr.predict(X)
        p_ridge = self.ridge.predict(X)
        return self.gbr_weight * p_gbr + self.ridge_weight * p_ridge


class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'HybridEnsembleModel':
            return HybridEnsembleModel
        return super().find_class(module, name)


_CACHED_BUNDLE = None


def load_model_bundle(model_path: str = None):
    global _CACHED_BUNDLE
    path = model_path or DEFAULT_MODEL_PATH
    if _CACHED_BUNDLE is not None and getattr(_CACHED_BUNDLE, '_loaded_path', None) == path:
        return _CACHED_BUNDLE

    if not os.path.exists(path):
        candidates = [
            path,
            DEFAULT_MODEL_PATH,
            str(PROJECT_ROOT / "bRAPM_Model" / "brapm_models_v6.pkl"),
            str(PROJECT_ROOT / "models" / "brapm_models_v6.pkl"),
            str(SCRIPT_DIR / "models" / "brapm_models_v6.pkl"),
        ]
        for c in candidates:
            if c and os.path.exists(c):
                path = c
                break

    if not os.path.exists(path):
        raise FileNotFoundError(f"BRAPM V6 model file not found at: {path}")

    with open(path, 'rb') as f:
        bundle = ModelUnpickler(f).load()

    if isinstance(bundle, dict):
        bundle['_loaded_path'] = path
    _CACHED_BUNDLE = bundle
    return bundle


def parse_tooltip_floats(text: str) -> dict:
    res = {}
    if not text:
        return res
    patterns = [
        (r'\bFG\s*([\d\.]+)%', 'FG_pct_tip'),
        (r'\b2P\s*([\d\.]+)%', '2P_pct_tip'),
        (r'\b3P\s*([\d\.]+)%', '3P_pct_tip'),
        (r'\bFT\s*([\d\.]+)%', 'FT_pct_tip'),
        (r'\beFGP\s*([\d\.]+)%', 'eFGP_tip'),
        (r'\bPPP\s*([\d\.]+)', 'PPP_tip'),
        (r'\bDIST\s*([\d\.]+)', 'DIST_tip'),
        (r'\bOFG\s*([\d\.]+)%', 'OFG_pct_tip'),
        (r'\bO2P\s*([\d\.]+)%', 'O2P_pct_tip'),
        (r'\bO3P\s*([\d\.]+)%', 'O3P_pct_tip'),
        (r'\bOeFGP\s*([\d\.]+)%', 'OeFGP_pct_tip'),
        (r'\bODIST\s*([\d\.]+)', 'ODIST_tip'),
        (r'\bPG\s*([\d\.]+)', 'PG_min'),
        (r'\bSG\s*([\d\.]+)', 'SG_min'),
        (r'\bSF\s*([\d\.]+)', 'SF_min'),
        (r'\bPF\s*([\d\.]+)', 'PF_min'),
        (r'\bC\s*([\d\.]+)', 'C_min'),
    ]
    for pat, key in patterns:
        m = re.search(pat, text)
        if m:
            try:
                res[key] = float(m.group(1))
            except ValueError:
                pass

    counts_patterns = [
        (r'FG[^\(]*\(\s*(\d+)\s*-\s*(\d+)\s*\)', 'FGM_season', 'FGA_season'),
        (r'2P[^\(]*\(\s*(\d+)\s*-\s*(\d+)\s*\)', '2P_M_season', '2P_A_season'),
        (r'3P[^\(]*\(\s*(\d+)\s*-\s*(\d+)\s*\)', '3P_M_season', '3P_A_season'),
        (r'FT[^\(]*\(\s*(\d+)\s*-\s*(\d+)\s*\)', 'FTM_season', 'FTA_season'),
        (r'OFG[^\(]*\(\s*(\d+)\s*-\s*(\d+)\s*\)', 'OFG_M_season', 'OFG_A_season'),
        (r'O2P[^\(]*\(\s*(\d+)\s*-\s*(\d+)\s*\)', 'O2P_M_season', 'O2P_A_season'),
        (r'O3P[^\(]*\(\s*(\d+)\s*-\s*(\d+)\s*\)', 'O3P_M_season', 'O3P_A_season'),
    ]
    for pat, m_key, a_key in counts_patterns:
        m = re.search(pat, text)
        if m:
            try:
                res[m_key] = float(m.group(1))
                res[a_key] = float(m.group(2))
            except ValueError:
                pass

    return res


def parse_hardwood_team_html(html_path_or_content):
    if isinstance(html_path_or_content, BeautifulSoup):
        soup = html_path_or_content
    elif isinstance(html_path_or_content, str) and (os.path.exists(html_path_or_content) or ('\n' not in html_path_or_content and html_path_or_content.endswith(('.htm', '.html')))):
        if not os.path.exists(html_path_or_content):
            raise FileNotFoundError(f"HTML file not found: {html_path_or_content}")
        with open(html_path_or_content, 'r', encoding='utf-8', errors='ignore') as f:
            soup = BeautifulSoup(f, 'html.parser')
    elif isinstance(html_path_or_content, str):
        soup = BeautifulSoup(html_path_or_content, 'html.parser')
    else:
        raise ValueError("html_path_or_content must be a file path, html string, or BeautifulSoup object")

    page_title = soup.title.string.strip() if soup.title else "Unknown Team"

    tables = soup.find_all('table')
    target_table = None
    for tbl in tables:
        txt = tbl.get_text()
        if 'Min' in txt and 'Pts' in txt and ('+/-' in txt or 'Stl' in txt):
            target_table = tbl
            break

    if target_table is None:
        raise ValueError("No valid statistics table found in HTML input")

    rows = target_table.find_all('tr')
    header_row = None
    data_rows = []
    total_row = None
    opp_row = None

    for r in rows:
        th_cells = r.find_all('th')
        if th_cells and not header_row:
            header_row = [c.get_text().strip() for c in th_cells]
            continue

        row_cells = r.find_all(['td', 'th'])
        if not row_cells:
            continue

        first_txt = row_cells[0].get_text().strip()
        first_low = first_txt.lower()
        if first_low in ('total', 'totals', 'team total', 'team totals'):
            total_row = row_cells
        elif first_low in ('opponent', 'opponents'):
            if opp_row is None:
                opp_row = row_cells
        elif first_txt and not first_txt.startswith('Team Leader') and r.find_all('td'):
            data_rows.append(row_cells)

    if not header_row:
        first_row_cells = rows[0].find_all(['td', 'th'])
        header_row = [c.get_text().strip() for c in first_row_cells]

    players = []
    for r in data_rows:
        p_dict = {}
        for idx, col in enumerate(header_row):
            if idx >= len(r):
                continue
            cell = r[idx]
            val_str = cell.get_text().strip().replace(',', '')
            tip = cell.get('title', '').strip()

            if idx == 0:
                p_dict['player_name'] = val_str
                a_tag = cell.find('a')
                if a_tag and 'href' in a_tag.attrs:
                    m = re.search(r'/player/(\d+)', a_tag['href'])
                    p_dict['player_id'] = int(m.group(1)) if m else None
                else:
                    p_dict['player_id'] = None
            else:
                try:
                    p_dict[col] = float(val_str)
                except ValueError:
                    p_dict[col] = val_str

            if tip:
                p_dict.update(parse_tooltip_floats(tip))

        players.append(p_dict)

    df_players = pd.DataFrame(players)

    def parse_summary_row(tds):
        s_dict = {}
        if not tds:
            return s_dict
        for idx, col in enumerate(header_row):
            if idx >= len(tds):
                continue
            cell = tds[idx]
            val_str = cell.get_text().strip().replace(',', '')
            tip = cell.get('title', '').strip()
            try:
                s_dict[col] = float(val_str)
            except ValueError:
                s_dict[col] = val_str
            if tip:
                s_dict.update(parse_tooltip_floats(tip))
        return s_dict

    team_total = parse_summary_row(total_row)
    opp_total = parse_summary_row(opp_row)

    return df_players, team_total, opp_total, page_title


def engineer_features(df_raw: pd.DataFrame, team_total: dict, opp_total: dict) -> pd.DataFrame:
    df = df_raw.copy()

    team_fga = float(team_total.get('FGA', df['FGA'].sum() if 'FGA' in df.columns else 65.0))
    team_fgm = float(team_total.get('FGM', df['FGM'].sum() if 'FGM' in df.columns else 30.0))
    team_3pa = float(team_total.get('3PA', df['3PA'].sum() if '3PA' in df.columns else 22.0))
    team_3pm = float(team_total.get('3PM', df['3PM'].sum() if '3PM' in df.columns else 8.0))
    team_fta = float(team_total.get('FTA', df['FTA'].sum() if 'FTA' in df.columns else 18.0))
    team_to  = float(team_total.get('TO', df['TO'].sum() if 'TO' in df.columns else 12.0))
    team_off = float(team_total.get('Off', df['Off'].sum() if 'Off' in df.columns else 9.0))
    team_def = float(team_total.get('Def', df['Def'].sum() if 'Def' in df.columns else 25.0))
    team_reb = float(team_total.get('Reb', team_off + team_def))
    team_plus = float(team_total.get('+/-', 0.0))

    opp_fga = float(opp_total.get('FGA', team_fga))
    opp_fgm = float(opp_total.get('FGM', team_fgm))
    opp_3pa = float(opp_total.get('3PA', team_3pa))
    opp_3pm = float(opp_total.get('3PM', team_3pm))
    opp_off = float(opp_total.get('Off', team_off))
    opp_def = float(opp_total.get('Def', team_def))
    opp_reb = float(opp_total.get('Reb', team_reb))

    team_poss_est = team_fga + 0.475 * team_fta - team_off + team_to
    if team_poss_est <= 0:
        team_poss_est = 70.0

    player_min = df['Min'].fillna(1.0)
    min_frac = (player_min / 40.0).replace(0, 0.05)
    player_poss_est = (team_poss_est * min_frac).replace(0, 1.0)
    df['Poss_est'] = player_poss_est
    df['total_poss_season'] = df['Poss_est'] * df['G'].fillna(1.0)

    # 1. Advanced Percentage Rates
    df['AST_P'] = (100.0 * df['Ast'] / (min_frac * team_fgm - df['FGM']).replace(0, 1.0)).clip(0, 80.0)
    df['TO_P'] = (100.0 * df['TO'] / (df['FGA'] + 0.475 * df['FTA'] + df['TO']).replace(0, 1.0)).clip(0, 100.0)
    df['ORB_P'] = (100.0 * df['Off'] / (min_frac * (team_off + opp_def)).replace(0, 1.0)).clip(0, 50.0)
    df['DRB_P'] = (100.0 * df['Def'] / (min_frac * (team_def + opp_off)).replace(0, 1.0)).clip(0, 50.0)
    df['TRB_P'] = (100.0 * df['Reb'] / (min_frac * (team_reb + opp_reb)).replace(0, 1.0)).clip(0, 50.0)
    df['STL_P'] = (100.0 * df['Stl'] / (min_frac * team_poss_est).replace(0, 1.0)).clip(0, 20.0)
    df['BLK_P'] = (100.0 * df['Blk'] / (min_frac * (opp_fga - opp_3pa)).replace(0, 1.0)).clip(0, 30.0)
    df['USG_P'] = df.get('USG%', 20.0)

    # 2. Per 100 Rates
    df['PTS_per_100'] = (df['Pts'] / player_poss_est) * 100.0
    df['PF_per_100'] = (df['PF'] / player_poss_est) * 100.0
    df['FGA_per_100'] = (df['FGA'] / player_poss_est) * 100.0
    df['FTA_per_100'] = (df['FTA'] / player_poss_est) * 100.0
    df['AST_per_100'] = (df['Ast'] / player_poss_est) * 100.0
    df['STL_per_100'] = (df['Stl'] / player_poss_est) * 100.0
    df['BLK_per_100'] = (df['Blk'] / player_poss_est) * 100.0
    df['TO_per_100'] = (df['TO'] / player_poss_est) * 100.0
    df['ORB_per_100'] = (df['Off'] / player_poss_est) * 100.0
    df['DRB_per_100'] = (df['Def'] / player_poss_est) * 100.0
    df['FD_per_100'] = (df.get('FD', 0.0) / player_poss_est) * 100.0
    df['PITP_per_100'] = (df.get('PITP', 0.0) / player_poss_est) * 100.0
    df['FBP_per_100'] = (df.get('FBP', 0.0) / player_poss_est) * 100.0

    # 3. Efficiency
    true_shots = (df['FGA'] + 0.475 * df['FTA']).replace(0, 1.0)
    df['TS_pct'] = (df['Pts'] / (2.0 * true_shots)) * 100.0
    two_pa = (df['FGA'] - df['3PA']).replace(0, 1.0)
    two_pm = df['FGM'] - df['3PM']
    df['2P_pct'] = df.get('2P_pct_tip', (two_pm / two_pa) * 100.0)
    df['3P_pct'] = df['3P%']
    df['3PAr'] = df['3PA'] / df['FGA'].replace(0, 1.0)
    df['FTr'] = df['FTA'] / df['FGA'].replace(0, 1.0)
    df['FT_pct'] = df['FT%']
    df['eFG_pct'] = ((df['FGM'] + 0.5 * df['3PM']) / df['FGA'].replace(0, 1.0)) * 100.0

    # 4. Opponent Contest Rates
    games = df['G'].replace(0, 1)
    df['O2P_A_per_100'] = (df.get('O2P_A_season', 0.0) / games / player_poss_est) * 100.0
    df['O3P_A_per_100'] = (df.get('O3P_A_season', 0.0) / games / player_poss_est) * 100.0
    total_OA = (df.get('O2P_A_season', 0.0) + df.get('O3P_A_season', 0.0)).replace(0, np.nan)
    df['O3PAr_opp'] = (df.get('O3P_A_season', 0.0) / total_OA).fillna(0.3)
    df['O2P_pct'] = df.get('O2P_pct_tip', 50.0)
    df['O3P_pct'] = df.get('O3P_pct_tip', 35.0)
    df['OeFGP_pct'] = df.get('OeFGP_pct_tip', 50.0)

    # 5. Position fractions
    pos_estimates = []
    pg_fracs, sg_fracs, sf_fracs, pf_fracs, c_fracs = [], [], [], [], []
    for _, row in df.iterrows():
        p_pg = row.get('PG_min', 0.0)
        p_sg = row.get('SG_min', 0.0)
        p_sf = row.get('SF_min', 0.0)
        p_pf = row.get('PF_min', 0.0)
        p_c  = row.get('C_min', 0.0)
        tot_pos_min = p_pg + p_sg + p_sf + p_pf + p_c

        if tot_pos_min > 0:
            pg_f, sg_f, sf_f, pf_f, c_f = p_pg/tot_pos_min, p_sg/tot_pos_min, p_sf/tot_pos_min, p_pf/tot_pos_min, p_c/tot_pos_min
        else:
            pg_f, sg_f, sf_f, pf_f, c_f = 0.2, 0.2, 0.2, 0.2, 0.2

        pg_fracs.append(pg_f)
        sg_fracs.append(sg_f)
        sf_fracs.append(sf_f)
        pf_fracs.append(pf_f)
        c_fracs.append(c_f)

        pos_dict = {'PG': pg_f, 'SG': sg_f, 'SF': sf_f, 'PF': pf_f, 'C': c_f}
        pos_estimates.append(max(pos_dict.items(), key=lambda x: x[1])[0])

    df['primary_pos_est'] = pos_estimates
    df['PG_frac'] = pg_fracs
    df['SG_frac'] = sg_fracs
    df['SF_frac'] = sf_fracs
    df['PF_frac'] = pf_fracs
    df['C_frac'] = c_fracs

    # 6. Team-Relative Context & Corrected Suppression
    team_efg = ((team_fgm + 0.5 * team_3pm) / team_fga) * 100.0
    opp_efg = opp_total.get('OeFGP_pct_tip', opp_total.get('OeFGP', ((opp_fgm + 0.5 * opp_3pm) / max(1.0, opp_fga)) * 100.0))

    df['fga_share'] = (df['FGA'] / max(1.0, team_fga)).clip(0.0, 1.0)
    df['delta_efg'] = df['eFG_pct'] - team_efg
    df['opp_suppression_efg'] = opp_efg - df['OeFGP_pct']
    df['contest_share'] = (((df.get('O2P_A_season', 0.0) + df.get('O3P_A_season', 0.0)) / games) / max(1.0, opp_fga)).fillna(0.15).clip(0.0, 1.0)

    # 7. Stabilized 3P%
    stable_3ps = []
    for _, row in df.iterrows():
        p_pos = row['primary_pos_est']
        prior = POS_3P_PRIORS.get(p_pos, 34.0)
        m_count = row.get('3P_M_season', row.get('3PM', 0) * row.get('G', 1))
        a_count = row.get('3P_A_season', row.get('3PA', 0) * row.get('G', 1))
        s_pct = (m_count + 20 * (prior / 100.0)) / (a_count + 20) * 100.0
        stable_3ps.append(s_pct)
    df['stable_3P_pct'] = stable_3ps

    # 8. Shot Diet & Composites (aligned 1:1 with training pipeline; 100% HTML-only)
    df['DIST'] = df.get('DIST_tip', df.get('DIST', 10.0))
    df['rim_pressure'] = df['PITP_per_100'] * df['FTr']
    df['playmaking_ratio'] = (df['AST_per_100'] / (df['TO_per_100'] + 0.5)) * (df['USG_P'] / 20.0)
    df['def_disruption'] = (df['STL_per_100'] * 1.5 + df['BLK_per_100'] * 1.2) * (100.0 - df['OeFGP_pct']) / 100.0
    df['rim_anchor_score'] = df['BLK_P'] * df['DRB_P'] * df['C_frac']
    df['perimeter_creator_score'] = df['AST_P'] * (df['USG_P'] / 100.0) * (df['PG_frac'] + df['SG_frac'])
    df['AST_TO_ratio'] = (df['AST_P'] / df['TO_P'].replace(0, 0.5)).clip(0, 10.0)
    df['scoring_load'] = df['PTS_per_100'] * (df['TS_pct'] / 100.0)
    df['foul_drawing_impact'] = df['FD_per_100'] * df['FTr']

    # 9. Clean Stage 2 Features (No Linear Identity)
    df['player_pm_per_100'] = (df.get('+/-', 0.0) / player_poss_est) * 100.0
    df['team_pm_per_100'] = ((team_plus / 5.0) / team_poss_est) * 100.0
    df['diff_vs_team_avg_per_100'] = df['player_pm_per_100'] - df['team_pm_per_100']

    return df


def add_rest_of_team_features_single_team(df: pd.DataFrame, rest_cols: list) -> pd.DataFrame:
    """
    Compute exclude-player possession-weighted rest-of-team averages (rest_<col>)
    and team-relative deltas (delta_<col>_vs_rest) directly from the team's HTML roster.
    Matches training by using Min >= 6.0 teammates as the reference pool when >= 5 qualify.
    """
    df = df.copy()
    w = df['total_poss_season'].fillna(0.0).clip(lower=1.0).values
    qual_mask = (df['Min'].fillna(0.0) >= 6.0).values
    if qual_mask.sum() < 5:
        qual_mask = np.ones(len(df), dtype=bool)

    w_pool = np.where(qual_mask, w, 0.0)
    pool_w_sum = w_pool.sum()

    new_data = {}
    for col in rest_cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors='coerce').fillna(0.0).values
        pool_wx_sum = (w_pool * vals).sum()

        self_w = np.where(qual_mask, w, 0.0)
        rest_w = pool_w_sum - self_w
        rest_wx = pool_wx_sum - self_w * vals
        rest_avg = np.where(rest_w > 0, rest_wx / np.maximum(rest_w, 1.0), vals)

        new_data[f'rest_{col}'] = rest_avg
        new_data[f'delta_{col}_vs_rest'] = vals - rest_avg

    if new_data:
        df = pd.concat([df, pd.DataFrame(new_data, index=df.index)], axis=1)
    return df


def apply_position_adjustment(df: pd.DataFrame, pos_means: dict, adjust_cols: list) -> pd.DataFrame:
    df_out = df.copy()
    for col in adjust_cols:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors='coerce').fillna(0.0)
    for pos, means in pos_means.items():
        if f"{pos}_frac" in df.columns:
            weight = pd.to_numeric(df[f"{pos}_frac"], errors='coerce').fillna(0.0)
        else:
            weight = 0.0
        for col in adjust_cols:
            if col in df_out.columns and col in means:
                df_out[col] = df_out[col] - weight * float(means[col])
    return df_out


def predict_team_shrunk_brapm_v6(
    html_input=None,
    model_path: str = None,
    k_shrink: float = DEFAULT_K_SHRINK,
    output_csv: str = None,
    verbose: bool = True,
    html_path: str = None
) -> pd.DataFrame:
    target_input = html_path if html_path is not None else (html_input if html_input is not None else DEFAULT_HTML_PATH)

    df_players, team_total, opp_total, title = parse_hardwood_team_html(target_input)
    df_feat_raw = engineer_features(df_players, team_total, opp_total)

    bundle = load_model_bundle(model_path)
    rest_cols = list(dict.fromkeys(bundle.get('rest_off_cols', []) + bundle.get('rest_def_cols', [])))
    df_feat_raw = add_rest_of_team_features_single_team(df_feat_raw, rest_cols)

    model_o = bundle['model_o']
    model_d = bundle['model_d']
    blend_o = bundle['blend_o']
    blend_d = bundle['blend_d']
    off_cols = bundle['off_cols']
    def_cols = bundle['def_cols']
    pm_cols = bundle['pm_cols']
    pos_means_o = bundle['pos_means_o']
    pos_means_d = bundle['pos_means_d']
    adj_o = bundle['adj_o']
    adj_d = bundle['adj_d']

    X_o = apply_position_adjustment(df_feat_raw[off_cols], pos_means_o, adj_o).fillna(0)
    X_d = apply_position_adjustment(df_feat_raw[def_cols], pos_means_d, adj_d).fillna(0)

    df_out = df_players[['player_id', 'player_name', 'G', 'GS', 'Min', 'Pts', 'Ast', 'Reb', '+/-', 'USG%']].copy()
    df_out['Pos'] = df_feat_raw['primary_pos_est']
    df_out['Poss_Tot'] = df_feat_raw['total_poss_season'].round(0).astype(int)

    box_o = model_o.predict(X_o)
    box_d = model_d.predict(X_d)
    if pm_cols and blend_o is not None and blend_d is not None:
        X_pm = df_feat_raw[pm_cols].fillna(0)
        adj_o_pm = blend_o.predict(X_pm)
        adj_d_pm = blend_d.predict(X_pm)
    else:
        adj_o_pm = 0.0
        adj_d_pm = 0.0

    df_out['bORAPM_rate'] = np.round(box_o + adj_o_pm, 2)
    df_out['bDRAPM_rate'] = np.round(box_d + adj_d_pm, 2)
    df_out['bRAPM_rate']  = np.round(df_out['bORAPM_rate'] + df_out['bDRAPM_rate'], 2)

    poss = df_feat_raw['total_poss_season'].replace(0, 1.0)
    shrink_weight = (poss / (poss + k_shrink)).clip(0.0, 1.0)
    df_out['shrink_wt'] = np.round(shrink_weight, 2)

    df_out['sORAPM'] = np.round(df_out['bORAPM_rate'] * shrink_weight, 1)
    df_out['sDRAPM'] = np.round(df_out['bDRAPM_rate'] * shrink_weight, 1)
    df_out['sRAPM']  = np.round(df_out['sORAPM'] + df_out['sDRAPM'], 1)

    team_mp = float(team_total.get('Min', 200.0) or 200.0)
    if team_mp <= 0:
        team_mp = 200.0
    team_mp_single = team_mp / 5.0
    team_gp = float(team_total.get('G', df_out['G'].max()) or df_out['G'].max() or 1.0)
    if team_gp <= 0:
        team_gp = 1.0

    player_mp = df_out['Min'].fillna(0.0)
    player_gp = df_out['G'].fillna(0.0)
    df_out['VORP'] = np.round((df_out['bRAPM_rate'] - (-2.0)) * (player_mp / team_mp_single) * (player_gp / team_gp), 1)

    if verbose:
        display_cols = [
            'player_id', 'player_name', 'Pos', 'G', 'Min', 'Poss_Tot', 'shrink_wt',
            'bORAPM_rate', 'bDRAPM_rate', 'bRAPM_rate',
            'sORAPM', 'sDRAPM', 'sRAPM', 'VORP'
        ]
        df_display = df_out[display_cols].sort_values('sRAPM', ascending=False)
        print("\n" + "=" * 155)
        print(f"PREDICTED BRAPM V6 (PORTABLE DELTA-VS-REST & SHRUNK K = {k_shrink:.0f}): {title.upper()}")
        print("=" * 155)
        print(f"Columns: [b..._rate = Pure Per-100] | [s... = Shrunk to Ridge RAPM Scale] | [shrink_wt = Poss / (Poss + {k_shrink:.0f})]")
        print("-" * 155)
        print(df_display.to_string(index=False))
        print("=" * 155 + "\n")

    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(output_csv, index=False)
        if verbose:
            print(f"Saved BRAPM V6 predictions to: {output_csv}\n")

    return df_out


def predict_team_shrunk_brapm_dict(html_input, model_path: str = None, k_shrink: float = DEFAULT_K_SHRINK) -> dict:
    df_out = predict_team_shrunk_brapm_v6(html_input=html_input, model_path=model_path, k_shrink=k_shrink, verbose=False)
    result = {}
    for _, row in df_out.iterrows():
        p_id, p_name = row['player_id'], row['player_name']
        data = {
            "sORAPM": round(float(row['sORAPM']), 1),
            "sDRAPM": round(float(row['sDRAPM']), 1),
            "sRAPM": round(float(row['sRAPM']), 1),
            "VORP": round(float(row['VORP']), 1),
            "bORAPM_rate": round(float(row['bORAPM_rate']), 2),
            "bDRAPM_rate": round(float(row['bDRAPM_rate']), 2),
            "bRAPM_rate": round(float(row['bRAPM_rate']), 2),
            "bORAPM": round(float(row['sORAPM']), 1),
            "bDRAPM": round(float(row['sDRAPM']), 1),
            "bRAPM": round(float(row['sRAPM']), 1),
            "shrink_wt": round(float(row['shrink_wt']), 2),
            "Pos": str(row['Pos']),
        }
        if pd.notna(p_id):
            result[int(p_id)] = data
            result[str(int(p_id))] = data
        if p_name:
            result[p_name] = data
    return result


predict_team_shrunk_brapm = predict_team_shrunk_brapm_v6
predict_team_shrunk_brapm_v6_dict = predict_team_shrunk_brapm_dict
predict_brapm_dict = predict_team_shrunk_brapm_dict


def main():
    parser = argparse.ArgumentParser(description="Predict BRAPM V6 (Portable Player + Delta-vs-Rest).")
    parser.add_argument("html_path", nargs="?", default=DEFAULT_HTML_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--k", type=float, default=DEFAULT_K_SHRINK)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    predict_team_shrunk_brapm_v6(html_path=args.html_path, model_path=args.model, k_shrink=args.k, output_csv=args.out)


if __name__ == "__main__":
    main()
