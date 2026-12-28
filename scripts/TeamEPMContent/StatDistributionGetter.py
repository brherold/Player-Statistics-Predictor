import pandas as pd
from collections import defaultdict

# The 2055 season changed the game's shot distributions. Percentiles for the
# shot-mix stats below use a 2055+ baseline, while all other stats keep using
# the historical 2050-2053 baseline so their sample sizes are preserved.
SHOT_DISTRIBUTION_ERA_START_SEASON = 2055
ERA_PLAYER_STATS = ("_2P_P", "_3PAr", "FTr", "O_2P_P", "O_3P_P", "O_eFG_P")
ERA_TEAM_STATS = ("PITP%", "fgPITP%", "_2P_P", "_3PAr")
ERA_PLAYER_MIN_GP = 30
ERA_PLAYER_MIN_MIN = 8
ERA_TEAM_MIN_GP = 30


#Player Stat Distributions (no pRAPM)
def build_stat_player_distributions(
    csv_path,
    stats,
    positions=("PG", "SG", "SF", "PF", "C"),
    min_gp=30,
    min_min=8,
):
    """
    Builds stat distributions by (position, stat).

    Returns:
        dict[(position, stat)] -> sorted list of values
    """

    df = pd.read_csv(csv_path)

    # Basic eligibility filtering
    if min_gp is not None and "GP" in df.columns:
        df = df[df["GP"] >= min_gp]
    if min_min is not None and "Min" in df.columns:
        df = df[df["Min"] >= min_min]

    if "primary_position" in df.columns and "Primary_Position" not in df.columns:
        df = df.rename(columns={"primary_position": "Primary_Position"})
    if "TS_pavg" in df.columns:
        df["TS"] = df["TS_pavg"]

    df = df[
        (df["Primary_Position"].isin(positions))
    ]
    
    distributions = defaultdict(list)

    for pos in positions:
        pos_df = df[df["Primary_Position"] == pos]

        for stat in stats:
            if stat not in pos_df.columns:
                continue


            if stat == "_3P_P":
                df_3P_A = df[df["_3P_A"] >= 3]
                
                _3P_values = df_3P_A[stat].dropna().tolist()

                if _3P_values:
                    _3P_values.sort()
                    distributions[stat] = _3P_values
            
            elif stat == "FT_P":
                df_FT_A = df[df["FT_A"] >= 3]
                
                FT_values = df_FT_A[stat].dropna().tolist()

                if FT_values:
                    FT_values.sort()
                    distributions[stat] = FT_values

            else:

                values = pos_df[stat].dropna().tolist()

                if values:
                    values.sort()
                    distributions[(pos, stat)] = values

    return distributions
'''
df = pd.read_csv("DataCSVS/44-45-46-per56.csv")

#print(df.columns.tolist())

stats = ['Primary_Position','PTS', 'O_eFG_P','OEPM', 'DEPM', 'EPM', 'TS', 
         '_3PAr', 'FTr', 'ORB_P', 'DRB_P', 'TRB_P', 'AST_P', 'STL_P', 
         'BLK_P', 'TO_P', 'USG_P','_2P_P', '_3P_P', 'FT_P']

player_distributions = build_stat_player_distributions(
    csv_path="DataCSVS/44-45-46-per56.csv",
    stats=stats
)

#print(player_distributions[("PG", "AST_P")])
#print(player_distributions['_3P_P'])
#print(player_distributions['FT_P'])
'''

#pRAPM Player Distribution
def build_pRAPM_distribution(
    csv_path
):
    """
    Builds stat distributions by (position, stat).

    Returns:
        dict[(position, stat)] -> sorted list of values
    """

    df = pd.read_csv(csv_path)
    
    distributions = defaultdict(list)


    values = df["pRAPM"].dropna().tolist()

    if values:
        values.sort()
        distributions["pRAPM"] = values

    return distributions

'''

df_name = "DataCSVS/50-51-52-pRAPM.csv"

df = pd.read_csv(df_name)

#print(df.columns.tolist())

stats = ['pRAPM']

player_distributions = build_pRAPM_distribution(
    csv_path=df_name,
)


print(player_distributions['pRAPM'])


'''


#Team Stat Distributions 
def build_stat_team_distributions(
    csv_path,
    stats,
    min_gp=None
):
    """
    Builds stat distributions by (position, stat).

    Returns:
        dict[(position, stat)] -> sorted list of values
    """

    df = pd.read_csv(csv_path)

    if min_gp is not None and "GP" in df.columns:
        df = df[df["GP"] >= min_gp]

    # Basic eligibility filtering
    if "Pace" not in df.columns and "FG_A" in df.columns and "Off" in df.columns and "TO" in df.columns and "FT_A" in df.columns:
        df["Pace"] = df["FG_A"] - df["Off"] + df["TO"] + 0.48 * df["FT_A"]
    if "PITP%" not in df.columns and "PITP" in df.columns and "PTS" in df.columns:
        df["PITP%"] = (df["PITP"] / df["PTS"].where(df["PTS"] != 0)).round(3)
    if "fgPITP%" not in df.columns and "PITP" in df.columns and "PTS" in df.columns and "FT_M" in df.columns:
        fg_pts = df["PTS"] - df["FT_M"]
        df["fgPITP%"] = (df["PITP"] / fg_pts.where(fg_pts != 0)).round(3)

    distributions = defaultdict(list)


    for stat in stats:
        if stat not in df.columns:
            continue

        values = df[stat].dropna().tolist()

        if values:
            values.sort()
            distributions[stat] = values

    return distributions

'''
df = pd.read_csv("DataCSVS/44-45-46-teamAvg.csv")

print(df.columns.tolist())



stats = ['eFG_P', 'FT_P', '_2P_P', '_3P_P','Pace', '_3PAr','FTr', 'TO_P', 'ORB_P', 'DRB_P', 
         'Pace', 'PITP%', 'ORtg', 'NetRtg']

team_distributions = build_stat_team_distributions(
    csv_path="DataCSVS/44-45-46-teamAvg.csv",
    stats=stats
)
print(team_distributions["PITP%"])
'''