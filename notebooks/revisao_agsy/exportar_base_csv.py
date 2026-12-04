"""Export the ML training base (resultados/base_treino_hibrido.parquet) to CSV with a variable dictionary.

Outputs (resultados/):
  base_treino_hibrido.csv            one row per municipality x harvest year (IBGE second-season maize)
  base_treino_hibrido_dicionario.csv description, unit, source and use in the final model of every column

The base is written by notebook 03_modelo_hibrido. Phenological-phase variables are means over the four
training sowing dates (15 Jan, 5 Feb, 25 Feb, 15 Mar), because IBGE does not report sowing dates.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "resultados"

base = pd.read_parquet(RES / "base_treino_hibrido.parquet")

# ---- final model inputs (notebook 03: E = monotonic HGB on VAR_MZA + static; K = SVR without EC and DEF_floracao)
VAR_MZA = ["EC", "ISNA_vegetativo", "ISNA_floracao", "ISNA_enchimento", "DEF_floracao",
           "frio_reprod", "geada_reprod", "calor_floracao"]
VAR_ESTATICO = ["altitude_m", "dta_mm_m", "latitude", "longitude"]
HGB = set(VAR_MZA + VAR_ESTATICO)
SVR = HGB - {"EC", "DEF_floracao"}

FASES = {
    "estabelecimento": ("establishment", "estabelecimento", "0-15%"),
    "vegetativo": ("vegetative", "vegetativo", "15-45%"),
    "floracao": ("flowering", "floração", "45-57%"),
    "enchimento": ("grain filling", "enchimento de grãos", "57-87%"),
    "maturacao": ("maturation", "maturação", "87-100%"),
}
FASE_NOTA = "phase = fraction of the 1,450 °C d thermal time from sowing to maturity"

MZA = "MZA (AEZ-FAO + crop water balance, z_max 0.40 m), BR-DWGD weather"
POR_FASE = {  # prefix: (en, pt, unit)
    "ISNA": ("water requirement satisfaction index, actual/crop ET (WRSI)",
             "índice de satisfação da necessidade de água, ETr/ETc (ISNA)", "0-1"),
    "DEF": ("water deficit, sum", "deficiência hídrica, soma", "mm"),
    "EXC": ("water surplus, sum", "excedente hídrico, soma", "mm"),
    "chuva": ("rainfall, sum", "chuva, soma", "mm"),
    "Tmax": ("maximum air temperature, mean", "temperatura máxima, média", "°C"),
    "Tmed": ("mean air temperature, mean of (Tmax+Tmin)/2", "temperatura média, média de (Tmax+Tmin)/2", "°C"),
    "Tmin": ("minimum air temperature, lowest daily value", "temperatura mínima, menor valor diário", "°C"),
    "Rs": ("global solar radiation, mean", "radiação solar global, média", "MJ m-2 d-1"),
    "UR": ("relative humidity, mean", "umidade relativa, média", "%"),
    "geada": ("frost days (Tmin <= 2 °C)", "dias de geada (Tmin <= 2 °C)", "days"),
    "calor": ("heat days (Tmax >= 35 °C)", "dias de calor (Tmax >= 35 °C)", "days"),
}

ALT = {  # alternative crop models, 4 dates, uncalibrated defaults
    "ap": ("APSIM Next Generation", {"flor": "flowering", "ench": "grain filling", "veg": "vegetative"}),
    "aq": ("AquaCrop", {"flor": "flowering", "ench": "grain filling", "veg": "vegetative"}),
    "ds": ("DSSAT CSM-CERES-Maize", {"flor": "flowering", "ench": "grain filling", "veg": "vegetative"}),
}

linhas = []


def add(var, en, pt, unidade, fonte, grupo):
    uso = "HGB + SVR" if var in SVR else ("HGB only" if var in HGB else "")
    linhas.append({"variavel": var, "grupo": grupo, "description_en": en, "descricao_pt": pt,
                   "unidade": unidade, "fonte": fonte, "entrada_modelo_final": uso})


add("cod_ibge", "IBGE municipality code", "código IBGE do município", "", "IBGE", "id")
add("municipio", "municipality name", "nome do município", "", "IBGE", "id")
add("ano", "harvest year", "ano da colheita", "year", "IBGE PAM", "id")
add("rendimento_kg_ha", "observed second-season maize yield (target)",
    "produtividade observada do milho 2ª safra (alvo)", "kg ha-1", "IBGE PAM table 839", "target")
add("log_y", "natural log of rendimento_kg_ha (modelled target)", "logaritmo natural de rendimento_kg_ha (alvo modelado)",
    "ln(kg ha-1)", "derived", "target")
add("area_colhida_ha", "harvested area (records < 100 ha removed)", "área colhida (registros < 100 ha removidos)",
    "ha", "IBGE PAM table 839", "auxiliary")

for col in base.columns:
    pref, _, fase = col.partition("_")
    if pref in POR_FASE and fase in FASES:
        en, pt, un = POR_FASE[pref]
        f_en, f_pt, f_frac = FASES[fase]
        add(col, f"{en}, {f_en} phase ({f_frac} of cycle)", f"{pt}, fase de {f_pt} ({f_frac} do ciclo)",
            un, MZA, "MZA by phase")

add("EC", "attainable/potential yield ratio Ya/Yp (water efficiency)",
    "razão produtividade atingível/potencial Ya/Yp (eficiência hídrica)", "0-1", MZA, "MZA cycle")
add("geada_reprod", "frost days, flowering + grain filling", "dias de geada, floração + enchimento", "days", MZA,
    "MZA reproductive")
add("calor_reprod", "heat days, flowering + grain filling", "dias de calor, floração + enchimento", "days", MZA,
    "MZA reproductive")
add("frio_reprod", "cold severity: max(0, 2 - lowest Tmin of flowering and grain filling)",
    "severidade do frio: max(0, 2 - menor Tmin da floração e do enchimento)", "°C", MZA, "MZA reproductive")

for p, (nome, _) in ALT.items():
    g = f"{nome} (alternative)"
    add(f"{p}_log_rend", f"{nome} simulated yield, ln (yield clipped at 100 kg ha-1)",
        f"produtividade simulada {nome}, ln (limitada a 100 kg ha-1)", "ln(kg ha-1)", nome, g)
    for fa, (f_en, f_pt) in {"veg": ("vegetative", "vegetativa"), "flor": ("flowering", "floração"),
                             "ench": ("grain filling", "enchimento")}.items():
        c = f"{p}_estresse_{fa}"
        if c in base:
            add(c, f"{nome} cumulative water stress, {f_en}", f"estresse hídrico acumulado {nome}, {f_pt}",
                "stress-days", nome, g)
    for fa, (f_en, f_pt) in {"flor": ("flowering", "floração"), "ench": ("grain filling", "enchimento")}.items():
        add(f"{p}_tmin_{fa}", f"lowest Tmin during {f_en} ({nome} phenology)",
            f"menor Tmin na {f_pt} (fenologia {nome})", "°C", nome, g)
add("ap_n_graos", "APSIM grain number", "número de grãos APSIM", "grains m-2", "APSIM Next Generation",
    "APSIM Next Generation (alternative)")
add("ap_ciclo_dias", "APSIM cycle length", "duração do ciclo APSIM", "days", "APSIM Next Generation",
    "APSIM Next Generation (alternative)")
add("aq_razao_pot", "AquaCrop yield / potential yield (failed cycles = 0)",
    "produtividade / potencial AquaCrop (ciclos falhos = 0)", "0-1", "AquaCrop", "AquaCrop (alternative)")
add("aq_ciclo_dias", "AquaCrop cycle length", "duração do ciclo AquaCrop", "days", "AquaCrop", "AquaCrop (alternative)")
add("ds_biomassa", "DSSAT above-ground biomass at maturity (CWAM)", "biomassa aérea na maturação DSSAT (CWAM)",
    "kg ha-1", "DSSAT CSM-CERES-Maize", "DSSAT CSM-CERES-Maize (alternative)")
add("ds_dias_antese", "DSSAT days from sowing to anthesis", "dias da semeadura à antese DSSAT", "days",
    "DSSAT CSM-CERES-Maize", "DSSAT CSM-CERES-Maize (alternative)")

add("altitude_m", "altitude of the municipal seat", "altitude da sede municipal", "m", "IBGE", "static")
add("dta_mm_m", "soil available water capacity (AWC), mean over temporary cropland",
    "água disponível total do solo (AWC), média na lavoura temporária", "mm m-1", "ANA AWC map", "static")
add("latitude", "latitude of the municipal seat", "latitude da sede municipal", "decimal degrees", "IBGE", "static")
add("longitude", "longitude of the municipal seat", "longitude da sede municipal", "decimal degrees", "IBGE", "static")
add("mesorregiao_oeste", "municipality in the Oeste mesoregion (used for stratified diagnostics)",
    "município da mesorregião Oeste (usado em diagnósticos estratificados)", "bool", "IBGE", "static")

dic = pd.DataFrame(linhas)
faltando = set(base.columns) - set(dic["variavel"])
extra = set(dic["variavel"]) - set(base.columns)
assert not faltando and not extra, (faltando, extra)
dic = dic.set_index("variavel").loc[list(base.columns)].reset_index()
dic.insert(1, "n_faltantes", base.isna().sum().to_numpy())

base.to_csv(RES / "base_treino_hibrido.csv", index=False, encoding="utf-8-sig")
dic.to_csv(RES / "base_treino_hibrido_dicionario.csv", index=False, encoding="utf-8-sig")
print(f"base: {base.shape}; dictionary: {len(dic)} variables")
print(dic["entrada_modelo_final"].value_counts().to_string())
