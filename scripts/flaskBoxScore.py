from datetime import datetime

from scripts.pygameAnalyzerAPI import gameAnalyzerFromHTML
from scripts.predictEPM import predict_epm

# KenPom-style free throw coefficient. The user explicitly requested .475 instead of .44.
FT_COEFF = 0.475

SHOT_TYPES = ["Finishing", "Inside Shot", "Mid-Range", "3-Pointer", "Free Throw"]
DISTANCE_KEYS = ["0-6", "7-20", "21+"]

DEFENSE_SCHEMES = [
    "man-to-man",
    "man-to-man defense packed",
    "man-to-man defense extended",
    "zone",
    "zone defense packed",
    "zone defense extended",
    "pressure",
    "transition",
    "half-court",
]


def _div(num, den):
    try:
        if den is None or den == 0:
            return None
        return num / den
    except (TypeError, ZeroDivisionError):
        return None


def _fmt_rate(value):
    """Format a 0-1 ratio as .543."""
    if value is None:
        return "-"
    return f"{value:.3f}".replace("0.", ".")


def _fmt_pct1(value):
    """Format a 0-100 value as 54.3."""
    if value is None:
        return "-"
    return f"{value:.1f}"


def _fmt_pct1_ratio(value):
    """Format a 0-1 ratio as 54.3."""
    return _fmt_pct1(None if value is None else value * 100)


def _fmt_pct0_ratio(value):
    """Format a 0-1 ratio as a whole percentage number, e.g. 54."""
    if value is None:
        return "-"
    return f"{round(value * 100)}"


def _fmt_pct0_value(value):
    """Format a 0-100 value as a whole percentage number, e.g. 21."""
    if value is None:
        return "-"
    return f"{round(value)}"


def _fmt_num1(value):
    if value is None:
        return "-"
    return f"{value:.1f}"


def _fmt_signed(value):
    if value is None:
        return "-"
    return f"+{value:.1f}" if value > 0 else f"{value:.1f}"


def _fmt_ma(pair):
    if not pair:
        return "0-0"
    return f"{int(pair[0])}-{int(pair[1])}"


def _shot_cell(pair, missing_dash=False):
    if pair is None:
        return {"ma": "-" if missing_dash else "0-0", "pct": "-"}
    pair = list(pair)
    makes = pair[0] if len(pair) > 0 else 0
    attempts = pair[1] if len(pair) > 1 else 0
    return {
        "ma": _fmt_ma([makes, attempts]),
        "pct": _fmt_rate(_div(makes, attempts)),
    }


def _shot_breakdown(pairs, keys):
    total_attempts = 0
    for key in keys:
        pair = (pairs or {}).get(key) or [0, 0]
        total_attempts += pair[1] if len(pair) > 1 else 0

    rows = []
    for key in keys:
        pair = (pairs or {}).get(key) or [0, 0]
        makes = pair[0] if len(pair) > 0 else 0
        attempts = pair[1] if len(pair) > 1 else 0
        rows.append({
            "label": key,
            "ma": _fmt_ma([makes, attempts]),
            "pct": _fmt_rate(_div(makes, attempts)),
            "share": _fmt_pct1(_div(attempts * 100, total_attempts)),
            "cell": _shot_cell([makes, attempts]),
        })
    return rows


def _driver_row(pair, label):
    pair = pair or [0, 0]
    return {
        "label": label,
        "ma": _fmt_ma(pair),
        "pct": _fmt_rate(_div(pair[0], pair[1])),
        "cell": _shot_cell(pair),
    }


def _compute_epm(player, team):
    """Use the EPM box-score model (EPM_Model) to compute player OPM/DPM/EPM."""
    pos = (player.get("position") or "").strip().upper()
    if pos not in ("PG", "SG", "SF", "PF", "C"):
        return None, None, None

    s = player["stats"]
    minutes = s.get("Min") or 0
    if minutes <= 0:
        return None, None, None

    fgm, fga = s["FG"]
    tpm, tpa = s["3P"]
    ftm, fta = s["FT"]
    orb = s["Off"]
    drb = s["Reb"] - orb
    ofg_m, ofg_a = s["OFG"]
    o3p_m, o3p_a = s["O3P"]
    two_m = fgm - tpm
    o_two_m = ofg_m - o3p_m

    team_min5 = _div(team["stats"].get("Min", 0), 5) or 0
    poss = s.get("Poss") or 0
    oposs = s.get("OPoss") or 0
    if poss <= 0 and team_min5 > 0:
        poss = team["stats"].get("Poss", 0) * minutes / team_min5
    if oposs <= 0 and team_min5 > 0:
        oposs = team["stats"].get("OPoss", 0) * minutes / team_min5

    # predict_epm drops the last value for PG/SG, so always pass ORB/DRB.
    off_values = [fga, two_m, tpm, ftm, s["AST"], s["TO"], orb]
    def_values = [ofg_a, o_two_m, o3p_m, s["STL"], s["PF"], drb]

    try:
        oepm, depm, epm = predict_epm(pos, poss, oposs, off_values, def_values)
        return oepm, depm, epm
    except Exception:
        return None, None, None


def _team_advanced_row(team, opponent, side):
    s = team["stats"]
    os_ = opponent["stats"]

    fgm, fga = s["FG"]
    tpm, tpa = s["3P"]
    ftm, fta = s["FT"]
    two_m = fgm - tpm
    two_a = fga - tpa

    orb = s["Off"]
    trb = s["Reb"]
    drb = trb - orb

    opp_fga = os_["FG"][1]
    opp_tpa = os_["3P"][1]
    opp_fta = os_["FT"][1]
    opp_orb = os_["Off"]
    opp_trb = os_["Reb"]
    opp_drb = opp_trb - opp_orb
    opp_two_a = opp_fga - opp_tpa

    poss = fga + FT_COEFF * fta - orb + s["TO"]
    opp_poss = opp_fga + FT_COEFF * opp_fta - opp_orb + os_["TO"]

    ts = _div(s["PTS"], 2 * (fga + FT_COEFF * fta))
    orb_pct = _div(orb * 100, orb + opp_drb)
    drb_pct = _div(drb * 100, drb + opp_orb)
    ast_pct = _div(s["AST"] * 100, fgm)
    to_pct = _div(s["TO"] * 100, poss)
    stl_pct = _div(s["STL"] * 100, opp_poss)
    blk_pct = _div(s["BLK"] * 100, opp_two_a)

    distances = team.get("shot_distance") or {}
    rim = distances.get("0-6") or [0, 0]
    mid = distances.get("7-20") or [0, 0]
    ofg_m, ofg_a = s.get("OFG") or [0, 0]
    o3p_m, o3p_a = s.get("O3P") or [0, 0]
    o2p_m = ofg_m - o3p_m
    o2p_a = ofg_a - o3p_a

    return {
        "side": side,
        "name": team["name"],
        "position": "",
        "min": s.get("Min", 0),
        "usg": "",
        "drv": _fmt_ma(team.get("driving") or [0, 0]),
        "ts": _fmt_pct1_ratio(ts),
        "orb_pct": _fmt_pct1(orb_pct),
        "drb_pct": _fmt_pct1(drb_pct),
        "ast_pct": _fmt_pct1(ast_pct),
        "to_pct": _fmt_pct1(to_pct),
        "stl_pct": _fmt_pct1(stl_pct),
        "blk_pct": _fmt_pct1(blk_pct),
        "rim": _fmt_ma(rim),
        "mid": _fmt_ma(mid),
        "two_p": _fmt_ma([two_m, two_a]),
        "three_p": _fmt_ma([tpm, tpa]),
        "ft": _fmt_ma([ftm, fta]),
        "pts": s["PTS"],
        "off": orb,
        "reb": trb,
        "ast": s["AST"],
        "stl": s["STL"],
        "blk": s["BLK"],
        "o2p": _fmt_ma([o2p_m, o2p_a]),
        "o3p": _fmt_ma([o3p_m, o3p_a]),
        "to": s["TO"],
        "pf": s["PF"],
        "fd": s.get("FD", 0),
        "epm": "",
        "opm": "",
        "dpm": "",
        "poss": poss,
    }


def _player_advanced_row(player, team, opponent, opponent_poss):
    s = player["stats"]
    ts_ = team["stats"]
    os_ = opponent["stats"]

    team_min5 = _div(ts_["Min"], 5) or 0
    minutes = s["Min"] or 0

    fgm, fga = s["FG"]
    tpm, tpa = s["3P"]
    ftm, fta = s["FT"]
    two_m = fgm - tpm
    two_a = fga - tpa

    orb = s["Off"]
    trb = s["Reb"]
    drb = trb - orb

    team_fgm, team_fga = ts_["FG"]
    team_fta = ts_["FT"][1]
    team_orb = ts_["Off"]
    team_trb = ts_["Reb"]
    team_drb = team_trb - team_orb

    opp_orb = os_["Off"]
    opp_trb = os_["Reb"]
    opp_drb = opp_trb - opp_orb
    opp_two_a = os_["FG"][1] - os_["3P"][1]

    player_used = fga + FT_COEFF * fta + s["TO"]
    team_used = team_fga + FT_COEFF * team_fta + ts_["TO"]

    usg = _div(100 * player_used * team_min5, minutes * team_used) if minutes > 0 and team_used > 0 else None
    ast_denom = ((minutes / team_min5) * team_fgm - fgm) if team_min5 > 0 else 0
    ast_pct = _div(100 * s["AST"], ast_denom) if ast_denom and ast_denom > 0 else None
    tov_pct = _div(100 * s["TO"], player_used)
    orb_pct = _div(100 * orb * team_min5, minutes * (team_orb + opp_drb)) if minutes > 0 else None
    drb_pct = _div(100 * drb * team_min5, minutes * (team_drb + opp_orb)) if minutes > 0 else None
    stl_pct = _div(100 * s["STL"] * team_min5, minutes * opponent_poss) if minutes > 0 else None
    blk_pct = _div(100 * s["BLK"] * team_min5, minutes * opp_two_a) if minutes > 0 else None

    ts = _div(s["PTS"], 2 * (fga + FT_COEFF * fta))

    distances = player.get("shot_distance") or {}
    rim = distances.get("0-6") or [0, 0]
    mid = distances.get("7-20") or [0, 0]

    ofg_m, ofg_a = s.get("OFG") or [0, 0]
    o3p_m, o3p_a = s.get("O3P") or [0, 0]
    o2p_m = ofg_m - o3p_m
    o2p_a = ofg_a - o3p_a

    oepm, depm, epm = _compute_epm(player, team)

    return {
        "name": player["name"],
        "playerCode": player.get("playerCode", ""),
        "position": player.get("position", ""),
        "min": minutes,
        "usg": _fmt_num1(usg),
        "drv": "-" if player.get("driving") is None else _fmt_ma(player["driving"]),
        "ts": _fmt_pct0_ratio(ts),
        "orb_pct": _fmt_pct0_value(orb_pct),
        "drb_pct": _fmt_pct0_value(drb_pct),
        "ast_pct": _fmt_pct0_value(ast_pct),
        "to_pct": _fmt_pct0_value(tov_pct),
        "stl_pct": _fmt_pct0_value(stl_pct),
        "blk_pct": _fmt_pct0_value(blk_pct),
        "rim": _fmt_ma(rim),
        "mid": _fmt_ma(mid),
        "two_p": _fmt_ma([two_m, two_a]),
        "three_p": _fmt_ma([tpm, tpa]),
        "ft": _fmt_ma([ftm, fta]),
        "pts": s["PTS"],
        "off": orb,
        "reb": trb,
        "ast": s["AST"],
        "stl": s["STL"],
        "blk": s["BLK"],
        "o2p": _fmt_ma([o2p_m, o2p_a]),
        "o3p": _fmt_ma([o3p_m, o3p_a]),
        "to": s["TO"],
        "pf": s["PF"],
        "fd": s.get("FD", 0),
        "epm": _fmt_signed(epm),
        "opm": _fmt_signed(oepm),
        "dpm": _fmt_signed(depm),
    }


def _scheme_is_active(scheme):
    for key in SHOT_TYPES:
        pair = scheme.get(key) or [0, 0]
        if pair[0] or pair[1]:
            return True
    for key in DISTANCE_KEYS:
        pair = (scheme.get("shot_distance") or {}).get(key) or [0, 0]
        if pair[0] or pair[1]:
            return True
    turnovers = scheme.get("Turnovers") or [0, 0]
    driving = scheme.get("driving") or [0, 0]
    return bool(turnovers[0] or driving[0] or driving[1])


def _team_pbp_context(team):
    shots = team.get("totalShots") or {}
    distances = team.get("shot_distance") or {}
    defense = team.get("totalDefense") or {}
    defense_distances = defense.get("shot_distance") or {}

    shot_rows = _shot_breakdown(shots, SHOT_TYPES)
    distance_rows = _shot_breakdown(distances, DISTANCE_KEYS)
    defense_shot_rows = _shot_breakdown(defense, SHOT_TYPES)
    defense_distance_rows = _shot_breakdown(defense_distances, DISTANCE_KEYS)

    schemes = []
    for scheme_name in DEFENSE_SCHEMES:
        scheme = (team.get("defense") or {}).get(scheme_name)
        if not scheme or not _scheme_is_active(scheme):
            continue
        schemes.append({
            "name": scheme_name,
            "cells": {key: _shot_cell(scheme.get(key)) for key in SHOT_TYPES},
            "distance_cells": {key: _shot_cell((scheme.get("shot_distance") or {}).get(key)) for key in DISTANCE_KEYS},
            "drives": _shot_cell(scheme.get("driving")),
            "turnovers": int((scheme.get("Turnovers") or [0, 0])[0]),
        })

    player_offense = []
    player_defense = []
    for player in team.get("players", []):
        player_offense.append({
            "name": player["name"],
            "playerCode": player.get("playerCode", ""),
            "cells": {key: _shot_cell((player.get("shots") or {}).get(key)) for key in SHOT_TYPES},
            "distance_cells": {key: _shot_cell((player.get("shot_distance") or {}).get(key)) for key in DISTANCE_KEYS},
            "drives": _shot_cell(player.get("driving"), missing_dash=True),
        })
        player_defense.append({
            "name": player["name"],
            "playerCode": player.get("playerCode", ""),
            "cells": {key: _shot_cell((player.get("defense") or {}).get(key)) for key in SHOT_TYPES},
            "distance_cells": {key: _shot_cell((player.get("defense_distance") or {}).get(key)) for key in DISTANCE_KEYS},
        })

    return {
        "shot_rows": shot_rows,
        "distance_rows": distance_rows,
        "drive_row": _driver_row(team.get("driving"), "Drives (success-attempts)"),
        "defense_shot_rows": defense_shot_rows,
        "defense_distance_rows": defense_distance_rows,
        "defense_drive_row": _driver_row(defense.get("driving"), "Drives allowed (success-attempts)"),
        "turnovers_forced": int((defense.get("Turnovers") or [0, 0])[0]),
        "schemes": schemes,
        "player_offense": player_offense,
        "player_defense": player_defense,
        "team_offense_cells": {key: _shot_cell(shots.get(key)) for key in SHOT_TYPES},
        "team_offense_distance_cells": {key: _shot_cell(distances.get(key)) for key in DISTANCE_KEYS},
        "team_offense_drives": _shot_cell(team.get("driving")),
        "team_defense_cells": {key: _shot_cell(defense.get(key)) for key in SHOT_TYPES},
        "team_defense_distance_cells": {key: _shot_cell(defense_distances.get(key)) for key in DISTANCE_KEYS},
    }


def _format_game_date(date_int):
    try:
        dt = datetime.strptime(str(date_int), "%Y%m%d")
        return f"{dt.month}/{dt.day}/{str(dt.year)[-2:]}"
    except (TypeError, ValueError):
        return str(date_int)


ADVANCED_COLUMNS = [
    {"key": "position", "label": "POS", "title": "Player position", "width": "3.2%"},
    {"key": "min", "label": "MIN", "width": "3.0%"},
    {"key": "usg", "label": "USG", "title": "Usage percentage", "width": "3.4%"},
    {"key": "drv", "label": "DRV", "title": "Drives (successful-attempts)", "width": "4.4%"},
    {"key": "rim", "label": "RIM", "title": "Rim makes-attempts (0-6 feet)", "width": "4.4%"},
    {"key": "mid", "label": "MID", "title": "Mid-range makes-attempts (7-20 feet)", "width": "4.4%"},
    {"key": "two_p", "label": "2PT", "title": "Two-point field goals", "width": "4.4%"},
    {"key": "three_p", "label": "3PT", "title": "Three-point field goals", "width": "4.4%"},
    {"key": "ft", "label": "FT", "title": "Free throws", "width": "4.0%"},
    {"key": "ts", "label": "TS%", "title": "True shooting percentage: PTS / (2 * (FGA + 0.475 * FTA))", "width": "3.8%"},
    {"key": "pts", "label": "PTS", "title": "Points", "width": "3.2%"},
    {"key": "off", "label": "Off", "title": "Offensive rebounds", "width": "3.0%"},
    {"key": "reb", "label": "Reb", "title": "Total rebounds", "width": "3.0%"},
    {"key": "ast", "label": "AST", "title": "Assists", "width": "3.0%"},
    {"key": "stl", "label": "STL", "title": "Steals", "width": "3.0%"},
    {"key": "blk", "label": "BLK", "title": "Blocks", "width": "3.0%"},
    {"key": "o2p", "label": "O2P", "title": "Opponent two-point field goals (made-attempts)", "width": "4.4%"},
    {"key": "o3p", "label": "O3P", "title": "Opponent three-point field goals (made-attempts)", "width": "4.4%"},
    {"key": "to", "label": "TO", "title": "Turnovers", "width": "3.0%"},
    {"key": "pf", "label": "PF", "title": "Personal fouls", "width": "3.0%"},
    {"key": "fd", "label": "FD", "title": "Fouls drawn", "width": "3.0%"},
    {"key": "epm", "label": "EPM", "title": "Estimated Plus-Minus from the EPM box-score model (EPM_Model)", "width": "4.2%"},
    {"key": "opm", "label": "OPM", "title": "Offensive Plus-Minus from the EPM box-score model", "width": "4.2%"},
    {"key": "dpm", "label": "DPM", "title": "Defensive Plus-Minus from the EPM box-score model", "width": "4.2%"},
]


DEFENSE_DISPLAY_NAMES = {
    "man-to-man": "man-to-man",
    "man-to-man defense packed": "man-to-man packed",
    "man-to-man defense extended": "man-to-man extended",
    "zone": "zone",
    "zone defense packed": "zone packed",
    "zone defense extended": "zone extended",
    "pressure": "pressure",
    "transition": "transition",
    "half-court": "half-court",
}


def _team_defense_rows(team):
    """Build per-defense-type performance rows matching the Hardwood cloud box score."""
    schemes = team.get("defense") or {}
    play_counts = {}
    for key in DEFENSE_SCHEMES:
        scheme = schemes.get(key) or {}
        play_counts[key] = (scheme.get("Turnovers") or [0, 0])[1]
    total_plays = sum(play_counts.values())

    rows = []
    for key in DEFENSE_SCHEMES:
        scheme = schemes.get(key) or {}
        plays = play_counts[key]
        tov = (scheme.get("Turnovers") or [0, 0])[0]

        f_m, f_a = scheme.get("Finishing") or [0, 0]
        is_m, is_a = scheme.get("Inside Shot") or [0, 0]
        mr_m, mr_a = scheme.get("Mid-Range") or [0, 0]
        tp_m, tp_a = scheme.get("3-Pointer") or [0, 0]

        two_m = f_m + is_m + mr_m
        two_a = f_a + is_a + mr_a
        fg_m = two_m + tp_m
        fg_a = two_a + tp_a

        distances = scheme.get("shot_distance") or {}
        rim_m, rim_a = distances.get("0-6") or [0, 0]
        mid_m, mid_a = distances.get("7-20") or [0, 0]
        ft_m, ft_a = scheme.get("Free Throw") or [0, 0]

        pts_allowed = 2 * two_m + 3 * tp_m + ft_m
        ppp = _div(pts_allowed, plays)
        efg = _div(fg_m + 0.5 * tp_m, fg_a)

        rows.append({
            "defense_type": DEFENSE_DISPLAY_NAMES.get(key, key),
            "plays_pct": round(plays * 100 / total_plays) if total_plays else 0,
            "tov_pct": _fmt_pct1(_div(tov * 100, plays)),
            "efg": _fmt_pct1(None if efg is None else efg * 100),
            "ppp": f"{ppp:.2f}" if ppp is not None else "-",
            "two_p": _fmt_ma([two_m, two_a]),
            "rim": _fmt_ma([rim_m, rim_a]),
            "mid": _fmt_ma([mid_m, mid_a]),
            "three_p": _fmt_ma([tp_m, tp_a]),
            "ft": _fmt_ma([ft_m, ft_a]),
        })
    rows.sort(key=lambda r: r["plays_pct"], reverse=True)
    return rows


def _team_percentage_row(team):
    def pct(pair):
        makes, attempts = pair or [0, 0]
        return _fmt_pct1(_div(makes * 100, attempts)) if attempts else "-"

    s = team["stats"]
    fgm, fga = s["FG"]
    tpm, tpa = s["3P"]
    ftm, fta = s["FT"]
    distances = team.get("shot_distance") or {}

    row = {col["key"]: "" for col in ADVANCED_COLUMNS}
    row["name"] = "Percentages"
    row["rim"] = pct(distances.get("0-6"))
    row["mid"] = pct(distances.get("7-20"))
    row["two_p"] = pct([fgm - tpm, fga - tpa])
    row["three_p"] = pct([tpm, tpa])
    row["ft"] = pct([ftm, fta])
    return row


POSITION_ORDER = {"PG": 0, "SG": 1, "SF": 2, "PF": 3, "C": 4}


def _duplicate_last_name_warnings(team, team_name):
    groups = {}
    for player in team.get("players", []):
        name = player.get("name", "").strip()
        if not name:
            continue
        last = name.split()[-1].lower()
        groups.setdefault(last, []).append(name)
    warnings = []
    for names in groups.values():
        if len(names) > 1:
            last_display = names[0].split()[-1]
            warnings.append(
                f'{team_name}: multiple players share last name "{last_display}" ({", ".join(names)}). '
                "Shots and play-by-play stats for these players specifically could be attributed incorrectly."
            )
    return warnings


def _player_sort_key(player):
    """Starters first by PG/SG/SF/PF/C, then bench players by minutes descending."""
    s = player["stats"]
    pos = (player.get("position") or "").strip().upper()
    minutes = s.get("Min") or 0
    if s.get("Start") == 1:
        return (0, POSITION_ORDER.get(pos, 5), -minutes, player["name"])
    return (1, 0, -minutes, player["name"])


def build_box_score_context(html_content):
    game_data = gameAnalyzerFromHTML(html_content)
    away = game_data["awayTeam"]
    home = game_data["homeTeam"]

    away_stats = away["stats"]
    home_stats = home["stats"]

    away_poss = away_stats["FG"][1] + FT_COEFF * away_stats["FT"][1] - away_stats["Off"] + away_stats["TO"]
    home_poss = home_stats["FG"][1] + FT_COEFF * home_stats["FT"][1] - home_stats["Off"] + home_stats["TO"]

    away_totals = _team_advanced_row(away, home, "away")
    home_totals = _team_advanced_row(home, away, "home")
    away_percentages = _team_percentage_row(away)
    home_percentages = _team_percentage_row(home)
    away_defense = _team_defense_rows(away)
    home_defense = _team_defense_rows(home)

    away_order = sorted(away["players"], key=_player_sort_key)
    home_order = sorted(home["players"], key=_player_sort_key)
    away_players = [_player_advanced_row(p, away, home, home_poss) for p in away_order]
    home_players = [_player_advanced_row(p, home, away, away_poss) for p in home_order]

    warnings = (
        _duplicate_last_name_warnings(away, away["name"])
        + _duplicate_last_name_warnings(home, home["name"])
    )

    return {
        "game": {
            "away_name": away["name"],
            "home_name": home["name"],
            "away_score": away_stats["PTS"],
            "home_score": home_stats["PTS"],
            "date": _format_game_date(game_data.get("game_date")),
            "game_type": game_data.get("gameType", ""),
            "game_code": game_data.get("gameCode", ""),
            "season": game_data.get("seasonYear", ""),
            "possessions": round((away_poss + home_poss) / 2),
        },
        "advanced_columns": ADVANCED_COLUMNS,
        "away_totals": away_totals,
        "home_totals": home_totals,
        "away_percentages": away_percentages,
        "home_percentages": home_percentages,
        "away_defense": away_defense,
        "home_defense": home_defense,
        "away_players": away_players,
        "home_players": home_players,
        "warnings": warnings,
        "away_pbp": _team_pbp_context(away),
        "home_pbp": _team_pbp_context(home),
        "ft_coeff": FT_COEFF,
    }
