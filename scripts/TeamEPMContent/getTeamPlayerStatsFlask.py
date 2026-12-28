#DONT USE .44 when calculating possessions or true shooting USE .48 (similar to KenPom .475)
import os
import sys
import joblib
from bs4 import BeautifulSoup
import requests
from .predictbRAPM import predict_team_shrunk_brapm_dict, predict_brapm_dict
from tabulate import tabulate
from .StatDistributionGetter import *
from .shotdistPredictorV1 import (
    build_shotdist_distributions,
    predict_shotdist_for_page,
    SHOTDIST_DATA_DIR,
)
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
CACHE_FILE = os.path.join(PROJECT_ROOT, "models", "cached_distributions.joblib")
ERA_PLAYER_CSV = os.path.join(PROJECT_ROOT, "DataCSVS", "2055plus-player_avg.csv")
ERA_TEAM_CSV = os.path.join(PROJECT_ROOT, "DataCSVS", "2055plus-team_avg.csv")

LOCAL_PLAYER_BRAPM_CSV = os.path.join(PROJECT_ROOT, "DataCSVS", "player_features_with_brapm.csv")
if os.path.exists(LOCAL_PLAYER_BRAPM_CSV):
    player_df = LOCAL_PLAYER_BRAPM_CSV
else:
    player_df = os.path.join(PROJECT_ROOT, "DataCSVS", "50-51-52-53-player-bRAPM.csv")

player_column_stats = [
    'Primary_Position', 'PTS', 'O_eFG_P', 'O_2P_P', 'O_3P_P',
    'sORAPM', 'sDRAPM', 'sRAPM', 
    'bORAPM', 'bDRAPM', 'bRAPM', 
    'TS', '_3PAr', 'FTr', 'ORB_P', 'DRB_P', 'TRB_P', 
    'AST_P', 'STL_P', 'BLK_P', 'TO_P', 'USG_P', 
    '_2P_P', '_3P_P', 'FT_P', 'PF_per_56'
]

team_df = os.path.join(PROJECT_ROOT, "DataCSVS", "50-51-52-53-team_avg.csv")
if not os.path.exists(team_df):
    team_df = os.path.join(PROJECT_ROOT, "DataCSVS", "50-51-52-53-teamAvg.csv")

team_column_stats = [
    'eFG_P', 'FT_P', '_2P_P', '_3P_P', 'Pace', '_3PAr', 'FTr', 'TO_P', 'ORB_P', 'DRB_P', 
    'PITP%', 'fgPITP%', 'ORtg', 'NetRtg'
]

BASE_PLAYER_DISTRIBUTIONS = None
BASE_TEAM_DISTRIBUTIONS = None
ERA_PLAYER_DISTRIBUTIONS = None
ERA_TEAM_DISTRIBUTIONS = None
SHOTDIST_DISTRIBUTIONS = {}

if os.path.exists(CACHE_FILE):
    _cached_bundle = joblib.load(CACHE_FILE)
    BASE_PLAYER_DISTRIBUTIONS = _cached_bundle["player"]
    BASE_TEAM_DISTRIBUTIONS = _cached_bundle["team"]
    ERA_PLAYER_DISTRIBUTIONS = _cached_bundle.get("era_player", {})
    ERA_TEAM_DISTRIBUTIONS = _cached_bundle.get("era_team", {})
    SHOTDIST_DISTRIBUTIONS = _cached_bundle.get("shotdist", {})
else:
    BASE_PLAYER_DISTRIBUTIONS = build_stat_player_distributions(
        csv_path=player_df,
        stats=player_column_stats,
        min_gp=30,
        min_min=8
    )
    BASE_TEAM_DISTRIBUTIONS = build_stat_team_distributions(
        csv_path=team_df,
        stats=team_column_stats
    )

if not ERA_PLAYER_DISTRIBUTIONS:
    ERA_PLAYER_DISTRIBUTIONS = build_stat_player_distributions(
        csv_path=ERA_PLAYER_CSV,
        stats=list(ERA_PLAYER_STATS),
        min_gp=ERA_PLAYER_MIN_GP,
        min_min=ERA_PLAYER_MIN_MIN
    )

if not ERA_TEAM_DISTRIBUTIONS:
    ERA_TEAM_DISTRIBUTIONS = build_stat_team_distributions(
        csv_path=ERA_TEAM_CSV,
        stats=list(ERA_TEAM_STATS),
        min_gp=ERA_TEAM_MIN_GP
    )

if not SHOTDIST_DISTRIBUTIONS and os.path.isdir(SHOTDIST_DATA_DIR):
    SHOTDIST_DISTRIBUTIONS = build_shotdist_distributions()


def shotdist_distributions_for_season(season):
    if not SHOTDIST_DISTRIBUTIONS:
        return {"team": {}, "player": {}}
    if season >= SHOT_DISTRIBUTION_ERA_START_SEASON:
        return {
            "team": SHOTDIST_DISTRIBUTIONS.get("era_team", {}),
            "player": SHOTDIST_DISTRIBUTIONS.get("era_player", {}),
        }
    return {
        "team": SHOTDIST_DISTRIBUTIONS.get("team", {}),
        "player": SHOTDIST_DISTRIBUTIONS.get("player", {}),
    }


SHOTDIST_LOW_SAMPLE_FGA = 100
SHOTDIST_VERY_LOW_SAMPLE_FGA = 50


def shotdist_stat_entry(value, distribution, invert_percentile=False):
    if value is None or not np.isfinite(value) or not distribution:
        return {"value": "-", "percentile": "", "color": "inherit"}
    rounded = round(float(value), 3)
    pct = get_percentile(float(value), distribution)
    if invert_percentile:
        pct = lower_is_better(pct)
    return {"value": rounded, "percentile": pct, "color": percentile_to_rgb(pct)}


def shotdist_sample_warning(season_fga):
    """Return a low-sample warning level for RimAR/MidAR based on season FGA."""
    try:
        fga = float(season_fga)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(fga) or fga >= SHOTDIST_LOW_SAMPLE_FGA:
        return None
    display_fga = f"{int(fga * 10) / 10:g}"
    if fga < SHOTDIST_VERY_LOW_SAMPLE_FGA:
        return {
            "level": "severe",
            "marker": "!!",
            "title": f"Very low sample: {display_fga} season FGA (<{SHOTDIST_VERY_LOW_SAMPLE_FGA}). RimAR/MidAR predictions are unreliable.",
        }
    return {
        "level": "warning",
        "marker": "!",
        "title": f"Low sample: {display_fga} season FGA (<{SHOTDIST_LOW_SAMPLE_FGA}). RimAR/MidAR predictions may be unreliable.",
    }


def distributions_for_season(season):
    """Use 2055+ shot-mix distributions for 2055+ seasons; keep the historical baseline otherwise."""
    if season >= SHOT_DISTRIBUTION_ERA_START_SEASON:
        return (
            {**BASE_PLAYER_DISTRIBUTIONS, **ERA_PLAYER_DISTRIBUTIONS},
            {**BASE_TEAM_DISTRIBUTIONS, **ERA_TEAM_DISTRIBUTIONS},
        )
    return BASE_PLAYER_DISTRIBUTIONS, BASE_TEAM_DISTRIBUTIONS

def get_percentile(value, sorted_values):
    if len(sorted_values) == 0:
        return np.nan
    pct = np.searchsorted(sorted_values, value, side="right") / len(sorted_values) * 100
    return int(min(max(pct, 0), 100))

#Percentile Color
def percentile_to_rgb(percentile):
    # Clamp between 0 and 100
    p = max(0, min(100, percentile))

    if p <= 50:
        # Interpolate from bright red (255,50,50) to gray (70,70,75)
        t = p / 50
        r = int(255 + (70 - 255) * t)
        g = int(50 + (70 - 50) * t)
        b = int(50 + (75 - 50) * t)
    else:
        # Interpolate from gray (70,70,75) to bright green (0,200,100)
        t = (p - 50) / 50
        r = int(70 + (0 - 70) * t)
        g = int(70 + (200 - 70) * t)
        b = int(75 + (100 - 75) * t)

    return f'rgb({r},{g},{b})'

# VORP Color Range (Option 1: <= -1.0 Bright Red -> +1.2 Gray Neutral -> >= +6.0 Bright Green)
def vorp_to_rgb(vorp, min_val=-1.0, mid_val=1.2, max_val=6.0):
    try:
        val = float(vorp)
    except (ValueError, TypeError):
        return 'rgb(70,70,75)'

    if np.isnan(val):
        return 'rgb(70,70,75)'

    if val <= mid_val:
        # Interpolate from bright red (255, 50, 50) to gray (70, 70, 75)
        clipped = max(min_val, val)
        t = (clipped - min_val) / (mid_val - min_val) if mid_val != min_val else 1.0
        r = int(255 + (70 - 255) * t)
        g = int(50 + (70 - 50) * t)
        b = int(50 + (75 - 50) * t)
    else:
        # Interpolate from gray (70, 70, 75) to bright green (0, 200, 100)
        clipped = min(max_val, val)
        t = (clipped - mid_val) / (max_val - mid_val) if max_val != mid_val else 1.0
        r = int(70 + (0 - 70) * t)
        g = int(70 + (200 - 70) * t)
        b = int(75 + (100 - 75) * t)

    return f'rgb({r},{g},{b})'

def lower_is_better(percentile):
    return 100 - percentile

POSITION_KEYS = ("PG", "SG", "SF", "PF", "C")
MULTI_POSITION_MIN_SHARE = 0.25


def weighted_percentile(value, stat_keys, distributions, position_weights):
    """Percentile against a position-minute-weighted mixture of positional distributions."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(numeric):
        return np.nan
    if isinstance(stat_keys, str):
        stat_keys = (stat_keys,)

    total_weight = 0.0
    weighted_pct = 0.0
    for position in POSITION_KEYS:
        try:
            weight = float(position_weights.get(position, 0.0))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(weight) or weight <= 0:
            continue

        values = None
        for stat_key in stat_keys:
            candidate = distributions.get((position, stat_key))
            if candidate:
                values = candidate
                break
        if not values:
            # Global distributions (not position-split), e.g. FT_P and _3P_P.
            for stat_key in stat_keys:
                candidate = distributions.get(stat_key)
                if candidate:
                    values = candidate
                    break
        if not values:
            continue

        weighted_pct += weight * get_percentile(numeric, values)
        total_weight += weight

    if total_weight <= 0:
        return np.nan
    return int(round(min(max(weighted_pct / total_weight, 0), 100)))


def weighted_stat_entry(
    value,
    stat_keys,
    distributions,
    position_weights,
    invert_percentile=False,
    round_value=False,
):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return {"value": "-", "percentile": "", "color": "inherit"}
    if not np.isfinite(numeric):
        return {"value": "-", "percentile": "", "color": "inherit"}

    pct = weighted_percentile(numeric, stat_keys, distributions, position_weights)
    if not np.isfinite(pct):
        shown_value = round(numeric, 3) if round_value else value
        return {"value": shown_value, "percentile": "", "color": "inherit"}
    if invert_percentile:
        pct = lower_is_better(pct)
    shown_value = round(numeric, 3) if round_value else value
    return {"value": shown_value, "percentile": pct, "color": percentile_to_rgb(pct)}

#EPM COefficient to team WP (Winning Percentage) is .0484 (.05) (r2 = 0.8706  and NetRtg  coeff = 3.8604 r2= .9469
#Player Earned Wins (over replacement level player) = (VORP * .0484 * (Team Games Played))/5

#team_EPM (no plus) coefficient to WP is .0202 (r2 = .8899) and NetRtg is 1.5848 (r2= .9742)
#gameType: A (All), C(Conference), P (Playoff), T(Tournament)
def get_team_player_stats(team_stat_html):

    
    soup = BeautifulSoup(team_stat_html, "html.parser")
    
    
    header_text = soup.find("h1").text #good enough to just show

    
    
    #'''
    #Gets team_ID through scraping this page
    main_hrefs_arr = soup.find('div', id="Main").find_all("a", href=True)
    record_hrefs = [a['href'] for a in main_hrefs_arr if a.get('href', '').startswith('/records/0/0/')]
    team_id = int(record_hrefs[0].split("/")[-1])
    
    season = int(header_text.split(" ")[0])
    player_distributions, team_distributions = distributions_for_season(season)
    shotdist_distributions = shotdist_distributions_for_season(season)
    shotdist_predictions = predict_shotdist_for_page(soup)
    #'''

    
    table = soup.find("table")

    team_stats_thead = table.find_all("thead")[1]

    
    team = team_stats_thead.find_all("th")

    
    team_Min = float(team[3].text) / 5

    team_GP = float(team[1].text)

    team_shots_split = team[6].get("title").replace("\n"," ").split(" ")
    

    team_FG_M , team_FG_A = map(int,team_shots_split[3].strip("()\r\n\t ").split("-"))

    team_FG_M = float(team_FG_M / team_GP)
    team_FG_A = float(team_FG_A / team_GP)

    team_3P_M , team_3P_A = map(int,team_shots_split[11].strip("()\r\n\t ").split("-"))

    team_3P_M = float(team_3P_M / team_GP)
    team_3P_A = float(team_3P_A / team_GP)

    team_2P_M = team_FG_M - team_3P_M 
    team_2P_A = team_FG_A - team_3P_A
    
    team_FT_split = team[12].get("title").split(" ")

    team_FT_M, team_FT_A = map(int,team_FT_split[-1].strip("()\r\n\t ").split("-"))

    team_FT_M = float(team_FT_M / team_GP)
    team_FT_A = float(team_FT_A / team_GP)

    team_PTS = float(team[13].text)
    team_PITP = float(team[15].text)
    
    team_Off = float(team[17].text)
    team_Def = float(team[18].text)
    team_Rebs = team_Off + team_Def

    team_Ast = float(team[20].text)
    team_Stl = float(team[21].text)
    team_TO = float(team[24].text)
    team_PF = float(team[25].text)
    team_FD = float(team[27].text)

    

    if "+" in team[30].text:
        
        team_PLUS = float(team[30].text.replace("+",""))
        
    else:
        team_PLUS = float(team[30].text)


    #Possessions
    team_Poss = team_FG_A - team_Off + team_TO + .48*(team_FT_A) #Will make Opp_Poss same too

    team_PLUS_per_Poss = team_PLUS / team_Poss if team_Poss != 0 else 0


    

    opponent_stats_thead = table.find_all("thead")[-1]
    
    opponent = opponent_stats_thead.find_all("th")

    opp_PTS = float(opponent[13].text)
    opp_PITP = float(opponent[15].text)

    opp_shots_split = opponent[6].get("title").replace("\n"," ").split(" ")

    opp_FG_M , opp_FG_A = map(int,opp_shots_split[3].strip("()\r\n\t ").split("-"))

    opp_FG_M = float(opp_FG_M / team_GP)
    opp_FG_A = float(opp_FG_A / team_GP)
    
    
    opp_3P_M , opp_3P_A = map(int,opp_shots_split[11].strip("()\r\n\t ").split("-"))
    

    opp_3P_M = float(opp_3P_M / team_GP)
    opp_3P_A = float(opp_3P_A / team_GP)
    
    opp_2P_M = opp_FG_M - opp_3P_M 
    opp_2P_A = opp_FG_A - opp_3P_A
    
    opp_FT_split = opponent[12].get("title").split(" ")

    opp_FT_M, opp_FT_A = map(int,opp_FT_split[-1].strip("()\r\n\t ").split("-"))

    opp_FT_M = float(opp_FT_M / team_GP)
    opp_FT_A = float(opp_FT_A / team_GP)

    opp_Off = float(opponent[17].text)
    opp_Def = float(opponent[18].text)
    opp_Rebs = opp_Off + opp_Def

    opp_TO = float(opponent[24].text)

    #Possessions
    opp_Poss = opp_FG_A - opp_Off + opp_TO + .48*(opp_FT_A) #Will make Opp_Poss same too


    #off_values = [Poss,Pts,FGA,FTA,Off,AST,TO,FD]
    #def_values = [OPoss,OPTS,OFGA,OFTA,DReb,STL,PF]



    

    team_ORtg = round(float(team_PTS/team_Poss) * 100 ,1)
    team_DRtg = round(float(opp_PTS/opp_Poss) * 100,1)


    #team_stats = (team_GP, round(team_Poss,1), team_ORtg, team_DRtg, round(team_ORtg - team_DRtg,1))

    denom =  (team_Off + opp_Def)  
    team_ORB_P = round(100 * (team_Off) / denom, 1) if denom != 0 else 0

    denom = (team_Def + opp_Off)
    team_DRB_P = round(100 * (team_Def) / denom, 1) if denom != 0 else 0

    denom = (team_Rebs+ opp_Rebs)
    team_TRB_P = round(100 * (team_Rebs) / denom, 1) if denom != 0 else 0

    denom = team_FG_A + 0.44 * team_FT_A + team_TO
    team_TO_P = round(100 * team_TO / denom, 1) if denom != 0 else 0



    #Opp Advanced Stats
    denom = opp_FG_A + 0.44 * opp_FT_A + opp_TO
    opp_TO_P = round(100 * opp_TO / denom, 1) if denom != 0 else 0

    '''
    stats = ['eFG_P', 'FT_P', '_2P_P', '_3P_P','Pace', '_3PAr','FTr', 'TO_P', 'ORB_P', 'DRB_P', 
         'Pace', 'PITP%','ORtg', 'NetRtg']
    '''
    team_eFG_P = float((team_FG_M + .5 * team_3P_M) / team_FG_A) if team_FG_A != 0 else "-"
    team_PITP_P = float(round(team_PITP / team_PTS,3))
    team_fg_pts = team_PTS - team_FT_M
    team_fgPITP_P = float(round(team_PITP / team_fg_pts, 3)) if team_fg_pts != 0 else "-"
    team_2P_P = float(round(team_2P_M / team_2P_A,3))
    team_3PAr = float(round(team_3P_A / team_FG_A,3))
    team_3P_P = float(round(team_3P_M / team_3P_A,3))
    team_FTr = float(round(team_FT_A / team_FG_A, 3))
    team_FT_P = float(round(team_FT_M / team_FT_A, 3))

    team_NetRtg = round(team_ORtg - team_DRtg,1)

    opp_eFG_P = float((opp_FG_M + .5 * opp_3P_M) / opp_FG_A) if opp_FG_A != 0 else "-"
    opp_PITP_P = float(round(opp_PITP / opp_PTS,3))
    opp_fg_pts = opp_PTS - opp_FT_M
    opp_fgPITP_P = float(round(opp_PITP / opp_fg_pts, 3)) if opp_fg_pts != 0 else "-"
    opp_2P_P = float(round(opp_2P_M / opp_2P_A,3))
    opp_3PAr = float(round(opp_3P_A / opp_FG_A,3))
    opp_3P_P = float(round(opp_3P_M / opp_3P_A,3))
    opp_FTr = float(round(opp_FT_A / opp_FG_A, 3))
    opp_FT_P = float(round(opp_FT_M / opp_FT_A, 3))
    opp_ORB_P = round(100 - team_DRB_P, 1)
    opp_DRB_P = round(100 - team_ORB_P, 1)

    ####
    team_stats = {}
    
    team_stats["GP"] = team_GP
    
    team_stats["Pace"] = {"value": team_Poss ,"percentile": get_percentile(team_Poss, team_distributions["Pace"]),"color": percentile_to_rgb(get_percentile(team_Poss, team_distributions["Pace"]))}
    
    team_stats["ORtg"] = {"value": team_ORtg ,"percentile": get_percentile(team_ORtg, team_distributions["ORtg"]),"color": percentile_to_rgb(get_percentile(team_ORtg, team_distributions["ORtg"]))}
    team_stats["DRtg"] = {"value": team_DRtg ,"percentile": lower_is_better(get_percentile(team_DRtg, team_distributions["ORtg"])),"color": percentile_to_rgb(lower_is_better(get_percentile(team_DRtg, team_distributions["ORtg"])))}
    team_stats["NETRtg"] = {"value": team_NetRtg ,"percentile": get_percentile(team_NetRtg, team_distributions["NetRtg"]),"color": percentile_to_rgb(get_percentile(team_NetRtg, team_distributions["NetRtg"]))}
    
    team_stats["eFG_P"] =  {"value": team_eFG_P ,"percentile": get_percentile(team_eFG_P, team_distributions["eFG_P"]),"color": percentile_to_rgb(get_percentile(team_eFG_P, team_distributions["eFG_P"]))}
    team_stats["PITP_P"] = {"value": team_PITP_P ,"percentile": get_percentile(team_PITP_P, team_distributions["PITP%"]),"color": percentile_to_rgb(get_percentile(team_PITP_P, team_distributions["PITP%"]))}
    team_fgpitp_pct = get_percentile(team_fgPITP_P, team_distributions["fgPITP%"]) if team_fgPITP_P != "-" else 0
    team_stats["fgPITP_P"] = {"value": team_fgPITP_P, "percentile": team_fgpitp_pct, "color": percentile_to_rgb(team_fgpitp_pct)}
    team_stats["Two_P"] = {"value": team_2P_P ,"percentile": get_percentile(team_2P_P, team_distributions["_2P_P"]),"color": percentile_to_rgb(get_percentile(team_2P_P, team_distributions["_2P_P"]))}
    team_stats["RimAR"] = shotdist_stat_entry(
        shotdist_predictions["team"]["RimAR"],
        shotdist_distributions["team"].get("RimAR", []),
    )
    team_stats["MidAR"] = shotdist_stat_entry(
        shotdist_predictions["team"]["MidAR"],
        shotdist_distributions["team"].get("MidAR", []),
        invert_percentile=True,
    )
    team_stats["ThreePAr"] = {"value": team_3PAr ,"percentile": get_percentile(team_3PAr, team_distributions["_3PAr"]),"color": percentile_to_rgb(get_percentile(team_3PAr, team_distributions["_3PAr"]))}
    team_stats["Three_P"] = {"value": team_3P_P ,"percentile": get_percentile(team_3P_P, team_distributions["_3P_P"]),"color": percentile_to_rgb(get_percentile(team_3P_P, team_distributions["_3P_P"]))}
    team_stats["FTr"] = {"value": team_FTr ,"percentile": get_percentile(team_FTr, team_distributions["FTr"]),"color": percentile_to_rgb(get_percentile(team_FTr, team_distributions["FTr"]))}
    team_stats["FT_P"] = {"value": team_FT_P ,"percentile": get_percentile(team_FT_P, team_distributions["FT_P"]),"color": percentile_to_rgb(get_percentile(team_FT_P, team_distributions["FT_P"]))}
    team_stats["ORB_P"] = {"value": team_ORB_P ,"percentile": get_percentile(team_ORB_P, team_distributions["ORB_P"]),"color": percentile_to_rgb(get_percentile(team_ORB_P, team_distributions["ORB_P"]))}
    team_stats["DRB_P"] = {"value": team_DRB_P ,"percentile": get_percentile(team_DRB_P, team_distributions["DRB_P"]),"color": percentile_to_rgb(get_percentile(team_DRB_P, team_distributions["DRB_P"]))}
    #Team TO_V inverted 
    team_stats["TO_P"] = {"value": team_TO_P ,"percentile": lower_is_better(get_percentile(team_TO_P, team_distributions["TO_P"])),"color": percentile_to_rgb(lower_is_better(get_percentile(team_TO_P, team_distributions["TO_P"])))}
    

    opp_stats = {}

    opp_stats["GP"] = team_GP

    opp_stats["Pace"] = {"value": opp_Poss ,"percentile": get_percentile(opp_Poss, team_distributions["Pace"]),"color": percentile_to_rgb(get_percentile(opp_Poss, team_distributions["Pace"]))}
    
    
    opp_stats["eFG_P"] = {
        "value": opp_eFG_P,
        "percentile": lower_is_better(get_percentile(opp_eFG_P, team_distributions["eFG_P"])),
        "color": percentile_to_rgb(
            lower_is_better(get_percentile(opp_eFG_P, team_distributions["eFG_P"]))
        )
    }

    opp_stats["PITP_P"] = {
        "value": opp_PITP_P,
        "percentile": lower_is_better(get_percentile(opp_PITP_P, team_distributions["PITP%"])),
        "color": percentile_to_rgb(50)
    }

    opp_fgpitp_pct = lower_is_better(get_percentile(opp_fgPITP_P, team_distributions["fgPITP%"])) if opp_fgPITP_P != "-" else 0
    opp_stats["fgPITP_P"] = {
        "value": opp_fgPITP_P,
        "percentile": opp_fgpitp_pct,
        "color": percentile_to_rgb(opp_fgpitp_pct)
    }

    opp_stats["Two_P"] = {
        "value": opp_2P_P,
        "percentile": lower_is_better(get_percentile(opp_2P_P, team_distributions["_2P_P"])),
        "color": percentile_to_rgb(
            lower_is_better(get_percentile(opp_2P_P, team_distributions["_2P_P"]))
        )
    }

    opp_stats["ThreePAr"] = {
        "value": opp_3PAr,
        "percentile": lower_is_better(get_percentile(opp_3PAr, team_distributions["_3PAr"])),
        "color": percentile_to_rgb(
            lower_is_better(get_percentile(opp_3PAr, team_distributions["_3PAr"]))
        )
    }

    opp_stats["Three_P"] = {
        "value": opp_3P_P,
        "percentile": lower_is_better(get_percentile(opp_3P_P, team_distributions["_3P_P"])),
        "color": percentile_to_rgb(
            lower_is_better(get_percentile(opp_3P_P, team_distributions["_3P_P"]))
        )
    }

    opp_stats["FTr"] = {
        "value": opp_FTr,
        "percentile": lower_is_better(get_percentile(opp_FTr, team_distributions["FTr"])),
        "color": percentile_to_rgb(
            lower_is_better(get_percentile(opp_FTr, team_distributions["FTr"]))
        )
    }

    opp_stats["FT_P"] = {
        "value": opp_FT_P,
        "percentile": lower_is_better(get_percentile(opp_FT_P, team_distributions["FT_P"])),
        "color": percentile_to_rgb(
            lower_is_better(get_percentile(opp_FT_P, team_distributions["FT_P"]))
        )
    }

    opp_stats["ORB_P"] = {
        "value": opp_ORB_P,
        "percentile": lower_is_better(get_percentile(opp_ORB_P, team_distributions["ORB_P"])),
        "color": percentile_to_rgb(
            lower_is_better(get_percentile(opp_ORB_P, team_distributions["ORB_P"]))
        )
    }

    opp_stats["DRB_P"] = {
        "value": opp_DRB_P,
        "percentile": lower_is_better(get_percentile(opp_DRB_P, team_distributions["DRB_P"])),
        "color": percentile_to_rgb(
            lower_is_better(get_percentile(opp_DRB_P, team_distributions["DRB_P"]))
        )
    }

    # Opponent TO% is inverted: higher is better for defense
    opp_stats["TO_P"] = {
        "value": opp_TO_P,
        "percentile": get_percentile(opp_TO_P, team_distributions["TO_P"]),
        "color": percentile_to_rgb(
            get_percentile(opp_TO_P, team_distributions["TO_P"])
        )
    }



    '''
    opp_stats["eFG_P"] =  {"value": opp_eFG_P ,"percentile": get_percentile(opp_eFG_P, team_distributions["eFG_P"]),"color": percentile_to_rgb(get_percentile(opp_eFG_P, team_distributions["eFG_P"]))}
    opp_stats["PITP_P"] = {"value": opp_PITP_P ,"percentile": get_percentile(opp_PITP_P, team_distributions["PITP%"]),"color": percentile_to_rgb(get_percentile(opp_PITP_P, team_distributions["PITP%"]))}
    opp_stats["2P_P"] = {"value": opp_2P_P ,"percentile": get_percentile(opp_2P_P, team_distributions["_2P_P"]),"color": percentile_to_rgb(get_percentile(opp_2P_P, team_distributions["_2P_P"]))}
    opp_stats["3PAr"] = {"value": opp_3PAr ,"percentile": get_percentile(opp_3PAr, team_distributions["_3PAr"]),"color": percentile_to_rgb(get_percentile(opp_3PAr, team_distributions["_3PAr"]))}
    opp_stats["3P_P"] = {"value": opp_3P_P ,"percentile": get_percentile(opp_3P_P, team_distributions["_3P_P"]),"color": percentile_to_rgb(get_percentile(opp_3P_P, team_distributions["_3P_P"]))}
    opp_stats["FTr"] = {"value": opp_FTr ,"percentile": get_percentile(opp_FTr, team_distributions["FTr"]),"color": percentile_to_rgb(get_percentile(opp_FTr, team_distributions["FTr"]))}
    opp_stats["FT_P"] = {"value": opp_FT_P ,"percentile": get_percentile(opp_FT_P, team_distributions["FT_P"]),"color": percentile_to_rgb(get_percentile(opp_FT_P, team_distributions["FT_P"]))}
    opp_stats["ORB%"] = {"value": opp_ORB_P ,"percentile": get_percentile(opp_ORB_P, team_distributions["ORB_P"]),"color": percentile_to_rgb(get_percentile(opp_ORB_P, team_distributions["ORB_P"]))}
    opp_stats["DRB%"] = {"value": opp_DRB_P ,"percentile": get_percentile(opp_DRB_P, team_distributions["DRB_P"]),"color": percentile_to_rgb(get_percentile(opp_DRB_P, team_distributions["DRB_P"]))}
    opp_stats["TO_P"] = {"value": opp_TO_P ,"percentile": get_percentile(opp_TO_P, team_distributions["TO_P"]),"color": percentile_to_rgb(get_percentile(opp_TO_P, team_distributions["TO_P"]))}
    '''
    
    
    #print(opp_stats)



    player_stats = table.find_all("tr")[1:-4]

    player_stats_result = []
    #####
    
    brapm_preds = predict_team_shrunk_brapm_dict(soup)

    for player in player_stats:
   
    #
    #player = table.find_all("tr")[7] #Trent Shaffer

        player_name = player.find_all("td")[0].text
        

        player_id = player.find_all("td")[0].find("a")["href"].split("/")[-1]

        #Checker
        '''
        if int(player_id) != 180696:
            continue 
        s
        '''

        player_GP = int(player.find_all("td")[1].text)

        if player_GP == 0:
            player_GP = 1
        
        player_GS = int(player.find_all("td")[2].text)
            

        player_Min_td = player.find_all("td")[3]
        
        player_Min = float(player_Min_td.text)
        if player_Min == 0:
            player_Min = 1
        
        player_Min_td_title_split = player_Min_td.get("title").replace("\n"," ").split(" ")

        player_Min_PG = float(player_Min_td_title_split[1])
        player_Min_SG = float(player_Min_td_title_split[4])
        player_Min_SF = float(player_Min_td_title_split[7])
        player_Min_PF = float(player_Min_td_title_split[10])
        player_Min_C = float(player_Min_td_title_split[13])

        player_shots_split = player.find_all("td")[6].get("title").replace("\n"," ").split(" ")

        player_FG_M , player_FG_A = map(int,player_shots_split[3].strip("()\r\n\t ").split("-"))
        player_2P_M , player_2P_A = map(int,player_shots_split[7].strip("()\r\n\t ").split("-"))
        player_3P_M , player_3P_A = map(int,player_shots_split[11].strip("()\r\n\t ").split("-"))

        

        player_FG_M = float(player_FG_M / player_GP)
        player_FG_A = float(player_FG_A / player_GP)
        player_2P_M =  float(player_2P_M / player_GP)
        player_2P_A =  float(player_2P_A / player_GP)
        player_3P_A = float(player_3P_A / player_GP)
        player_3P_M =  float(player_3P_M / player_GP)

        
        player_2P_P = float(round(player_2P_M / player_2P_A,3)) if player_2P_A != 0 else "-"
        
        player_3P_P = float(round(player_3P_M / player_3P_A,3)) if player_3P_A != 0 else "-"

        
        player_FT_split = player.find_all("td")[12].get("title").split(" ")

        player_FT_M, player_FT_A = map(int,player_FT_split[-1].strip("()\r\n\t ").split("-"))

        player_FT_M = float(player_FT_M / player_GP)

        player_FT_A = float(player_FT_A/ player_GP)

        player_FT_P = round(player_FT_M / player_FT_A, 3) if player_FT_A != 0 else "-"

        player_PTS = float(player.find_all("td")[13].text)
        #ORB
        player_Off = float(player.find_all("td")[17].text)
        player_Def = float(player.find_all("td")[18].text)
        player_Rebs = player_Off + player_Def

        player_Ast = float(player.find_all("td")[20].text)
        player_Stl = float(player.find_all("td")[21].text)
        player_Blk = float(player.find_all("td")[22].text)
        player_TO = float(player.find_all("td")[24].text)
        player_PF = float(player.find_all("td")[25].text)
        player_FD = float(player.find_all("td")[27].text)

        

        if "+" in player.find_all("td")[30].text:
            player_PLUS = float(player.find_all("td")[30].text.replace("+",""))
        else:
            player_PLUS = float(player.find_all("td")[30].text)

        
        
        ###    

        player_opp_shots_split = player.find_all("td")[23].get("title").replace("\n"," ").split(" ")

        player_O_FG_M , player_O_FG_A = map(int,player_opp_shots_split[3].strip("()\r\n\t ").split("-"))
        player_O_2P_M , player_O_2P_A = map(int,player_opp_shots_split[7].strip("()\r\n\t ").split("-"))
        player_O_3P_M , player_O_3P_A = map(int,player_opp_shots_split[11].strip("()\r\n\t ").split("-"))

       
        player_O_FG_M = float(player_O_FG_M / player_GP)
        player_O_FG_A = float(player_O_FG_A / player_GP)
        player_O_2P_M =  float(player_O_2P_M / player_GP)
        player_O_3P_M =  float(player_O_3P_M / player_GP)
        
        player_O_eFG = float((player_O_FG_M + .5 * player_O_3P_M) / player_O_FG_A) if player_O_FG_A != 0 else "-"
        player_O_2P_P = float(player_O_2P_M * player_GP / player_O_2P_A) if player_O_2P_A != 0 else "-"
        player_O_3P_P = float(player_O_3P_M * player_GP / player_O_3P_A) if player_O_3P_A != 0 else "-"

        player_O_PTS = float(player_O_2P_M * 2 + player_O_3P_M * 3)

        

        player_Poss = float( team_Poss * player_Min/ team_Min)

        player_PLUS_per_Poss = player_PLUS / player_Poss if player_Poss != 0 else "None"

        player_poss_pct_played = (player_Poss * player_GP) / (team_Poss * team_GP) if (team_Poss * team_GP) != 0 else 0

        
        
        
        

        pg_weight, sg_weight, sf_weight, pf_weight, c_weight = player_Min_PG/player_Min, player_Min_SG/player_Min, player_Min_SF/player_Min, player_Min_PF/player_Min, player_Min_C/player_Min  

        weights = {
            "PG": pg_weight,
            "SG": sg_weight,
            "SF": sf_weight,
            "PF": pf_weight,
            "C": c_weight
        }

        max_Position = max(weights, key=weights.get)
        if sum(weights.values()) <= 0:
            weights[max_Position] = 1.0

        total_position_weight = sum(weights.values())
        position_shares = {pos: w / total_position_weight for pos, w in weights.items()}
        ranked_positions = sorted(position_shares.items(), key=lambda item: item[1], reverse=True)
        display_positions = [ranked_positions[0][0]]
        for pos, share in ranked_positions[1:]:
            if share >= MULTI_POSITION_MIN_SHARE:
                display_positions.append(pos)
                break
        # If every position is below the cutoff, still show the two most-used.
        if len(display_positions) == 1 and ranked_positions[0][1] < MULTI_POSITION_MIN_SHARE and len(ranked_positions) > 1:
            display_positions.append(ranked_positions[1][0])

        # Get shrunk bRAPM predictions for player
        pid_int = int(player_id) if player_id and str(player_id).isdigit() else None
        brapm_data = brapm_preds.get(pid_int) or brapm_preds.get(str(player_id)) or brapm_preds.get(player_name, {})
        player_sORAPM = round(float(brapm_data.get("sORAPM", brapm_data.get("bORAPM", 0.0))), 1)
        player_sDRAPM = round(float(brapm_data.get("sDRAPM", brapm_data.get("bDRAPM", 0.0))), 1)
        player_sRAPM = round(float(brapm_data.get("sRAPM", brapm_data.get("bRAPM", 0.0))), 1)
        player_VORP = round(float(brapm_data.get("VORP", 0.0)), 1)

        #Advanced Statistics
        player_TS = round((player_PTS) / (2 *(player_FG_A + .44 * player_FT_A)), 3) if (player_FG_A + .44 * player_FT_A) != 0 else " - "
        player_3PAr = round(player_3P_A / player_FG_A, 3) if player_FG_A != 0 else 0 
        player_FTr = round(player_FT_A / player_FG_A, 3) if player_FG_A != 0 else 0

        denom = player_Min * (team_Off + opp_Def)
        player_ORB_P = round(100 * (player_Off * (team_Min)) / denom, 1) if denom != 0 else 0

        denom = player_Min * (team_Def + opp_Off)
        player_DRB_P = round(100 * (player_Def * (team_Min)) / denom, 1) if denom != 0 else 0

        denom = player_Min * (team_Rebs+ opp_Rebs)
        player_TRB_P = round(100 * (player_Rebs * (team_Min)) / denom, 1) if denom != 0 else 0

        denom = ((player_Min / (team_Min)) * team_FG_M) - player_FG_M
        player_AST_P = round(100 * player_Ast / denom, 1) if denom != 0 else 0

        denom = player_Min * opp_Poss
        player_STL_P = round(100 * (player_Stl * (team_Min)) / denom, 1) if denom != 0 else 0

        denom = player_Min * (opp_FG_A - opp_3P_A)
        player_BLK_P = round(100 * (player_Blk * (team_Min)) / denom, 1) if denom != 0 else 0

        denom = player_FG_A + 0.44 * player_FT_A + player_TO
        player_TO_P = round(100 * player_TO / denom, 1) if denom != 0 else 0

        denom = player_Min * (team_FG_A + 0.44 * team_FT_A + team_TO)
        player_USG_P = round(100 * ((player_FG_A + 0.44 * player_FT_A + player_TO) * (team_Min)) / denom, 1) if denom != 0 else 0


        player_PTS_per56 = round(float(player_PTS / player_Poss) * 56,1)
        player_PF_per56 = round(float(player_PF / player_Poss) * 56, 1) if player_Poss != 0 else 0.0

        # Position-weighted percentiles for multi-position players.
        sorapm_entry = weighted_stat_entry(player_sORAPM, ("sORAPM", "bORAPM"), player_distributions, weights)
        sdrapm_entry = weighted_stat_entry(player_sDRAPM, ("sDRAPM", "bDRAPM"), player_distributions, weights)
        srapm_entry = weighted_stat_entry(player_sRAPM, ("sRAPM", "bRAPM"), player_distributions, weights)

        player_dic = {}   
        player_dic["Name"] = player_name
        player_dic["playerID"] = player_id
        player_dic["Position"] = max_Position
        player_dic["PositionDisplay"] = "/".join(display_positions)
        player_dic["GS"] = player_GS
        player_dic["GP"] = player_GP
        player_dic["Min"] = player_Min
        player_dic["Off"] = sorapm_entry
        player_dic["Def"] = sdrapm_entry
        player_dic["bRAPM"] = srapm_entry
        player_dic["VORP"] = {"value": player_VORP, "color": vorp_to_rgb(player_VORP)}
        player_dic["sORAPM"] = player_dic["Off"]
        player_dic["sDRAPM"] = player_dic["Def"]
        player_dic["sRAPM"] = player_dic["bRAPM"]
        player_dic["bORAPM"] = player_dic["Off"]
        player_dic["bDRAPM"] = player_dic["Def"]
        player_dic["OPM"] = player_dic["Off"]
        player_dic["DPM"] = player_dic["Def"]
        player_dic["EPM"] = player_dic["bRAPM"]
        player_dic["PTS_per56"] = weighted_stat_entry(player_PTS_per56, "PTS", player_distributions, weights)
        player_dic["PF_per56"] = weighted_stat_entry(player_PF_per56, "PF_per_56", player_distributions, weights, invert_percentile=True)
        player_dic["TS"] = weighted_stat_entry(player_TS, "TS", player_distributions, weights)
        player_dic["Two_P"] = weighted_stat_entry(player_2P_P, "_2P_P", player_distributions, weights)
        player_dic["ThreePAr"] = weighted_stat_entry(player_3PAr, "_3PAr", player_distributions, weights)
        player_dic["Three_P"] = weighted_stat_entry(player_3P_P, "_3P_P", player_distributions, weights)
        player_dic["FTr"] = weighted_stat_entry(player_FTr, "FTr", player_distributions, weights)
        player_dic["FT_P"] = weighted_stat_entry(player_FT_P, "FT_P", player_distributions, weights)
        player_dic["ORB_P"] = weighted_stat_entry(player_ORB_P, "ORB_P", player_distributions, weights)
        player_dic["DRB_P"] = weighted_stat_entry(player_DRB_P, "DRB_P", player_distributions, weights)
        player_dic["TRB_P"] = weighted_stat_entry(player_TRB_P, "TRB_P", player_distributions, weights)
        player_dic["AST_P"] = weighted_stat_entry(player_AST_P, "AST_P", player_distributions, weights)
        player_dic["TO_P"] = weighted_stat_entry(player_TO_P, "TO_P", player_distributions, weights, invert_percentile=True)
        player_dic["STL_P"] = weighted_stat_entry(player_STL_P, "STL_P", player_distributions, weights)
        player_dic["BLK_P"] = weighted_stat_entry(player_BLK_P, "BLK_P", player_distributions, weights)
        player_dic["O_eFG_P"] = weighted_stat_entry(player_O_eFG, "O_eFG_P", player_distributions, weights, invert_percentile=True)
        player_dic["O_2P_P"] = weighted_stat_entry(player_O_2P_P, "O_2P_P", player_distributions, weights, invert_percentile=True)
        player_dic["O_3P_P"] = weighted_stat_entry(player_O_3P_P, "O_3P_P", player_distributions, weights, invert_percentile=True)
        player_dic["USG_P"] = weighted_stat_entry(player_USG_P, "USG_P", player_distributions, weights)

        shotdist_player = None
        if str(player_id).isdigit():
            shotdist_player = shotdist_predictions["players"].get(int(player_id))
        if shotdist_player is None:
            shotdist_player = shotdist_predictions["players"].get(player_name, {})
        has_shotdist_prediction = (
            shotdist_player.get("RimAR") is not None
            or shotdist_player.get("MidAR") is not None
        )
        season_fga = shotdist_player.get("FGA_season")
        if season_fga is None:
            try:
                season_fga = float(player_FG_A) * float(player_GP)
            except (TypeError, ValueError):
                season_fga = None
        player_dic["ShotDistWarning"] = (
            shotdist_sample_warning(season_fga) if has_shotdist_prediction else None
        )
        player_dic["RimAR"] = weighted_stat_entry(
            shotdist_player.get("RimAR"),
            "RimAR",
            shotdist_distributions["player"],
            weights,
            round_value=True,
        )
        player_dic["MidAR"] = weighted_stat_entry(
            shotdist_player.get("MidAR"),
            "MidAR",
            shotdist_distributions["player"],
            weights,
            invert_percentile=True,
            round_value=True,
        )

        player_stats_result.append(player_dic)
        




    #print(player_stats_result)
    
    
    #print(header_text, team_id, season,  team_stats, player_stats_result)
    
    return header_text, team_id, season,  team_stats, opp_stats,  player_stats_result
    #print(player_stats_result)

    return 



'''
#For Testing

file_name = "scripts\\TeamEPMContent\\533-2053.htm"
file = open(file_name, "r", encoding="utf-8", errors="ignore")

with open(file_name, "rb") as file:
    team_stat_html = file.read().decode("utf-8", errors="ignore")

get_team_player_stats(team_stat_html) 
'''

#python -m scripts.TeamEPMContent.getTeamPlayerStatsFlask