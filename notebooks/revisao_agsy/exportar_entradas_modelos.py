"""Export what was used to run the crop models (MZA-FAO, APSIM NG, AquaCrop, DSSAT) as CSV.

Outputs (resultados/entradas_modelos/):
  parametros_modelos.csv      model x parameter: value, unit, description, code file
  solo_perfil_municipio.csv   7-layer soil profile of each municipality (APSIM, AquaCrop and DSSAT inputs)
  entradas_municipio.csv      per-municipality inputs: coordinates, altitude, AWC, weather constants (tav, amp)
                              and which models / sowing dates / seasons were simulated

The daily weather of each municipality (BR-DWGD v3.2.4) is dados/xavier_diario_pr.parquet (.csv.gz); it is
not repeated here. MZA and APSIM constants are read from the code; AquaCrop and DSSAT constants are copied
from modelo_aquacrop.py and modelo_dssat.py (their packages are not installed on this machine).
Run with cwd = notebooks/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NB))
import modelo_apsim as A  # noqa: E402
import modelo_mza as M  # noqa: E402

RAIZ = NB.parent
DADOS, RES = RAIZ / "dados", RAIZ / "resultados"
OUT = RES / "entradas_modelos"
OUT.mkdir(exist_ok=True)

DATAS_9 = "05, 15 e 25 de jan, fev e mar (9 datas)"
DATAS_4 = "15/01, 05/02, 25/02, 15/03 (4 datas)"
P = []


def p(modelo, grupo, parametro, valor, unidade, descricao, arquivo):
    P.append({"modelo": modelo, "grupo": grupo, "parametro": parametro, "valor": valor, "unidade": unidade,
              "descricao": descricao, "arquivo_codigo": arquivo})


# ------------------------------------------------------------------ common inputs
c = "todos"
p(c, "clima", "fonte", "BR-DWGD v3.2.4 (Xavier et al., 2022), grade 0.1°, Google Earth Engine "
  "projects/ee-alexandrexavier/assets/BR-DWGD", "", "clima diário extraído na sede de cada município",
  "01_clima_xavier.ipynb; dados/xavier_diario_pr.parquet")
p(c, "clima", "periodo", "1998-12-01 a 2025-12-31", "", "período do clima diário", "01_clima_xavier.ipynb")
p(c, "clima", "variaveis", "pr, Tmax, Tmin, RH, Rs, u2, ET (ETo Penman-Monteith FAO-56)", "mm; °C; %; MJ m-2 d-1; m s-1; mm",
  "variáveis diárias usadas", "01_clima_xavier.ipynb")
p(c, "solo", "AWC (dta_mm_m)", "média do mapa de AWC da ANA na lavoura temporária (MapBiomas col. 10, 2024)",
  "mm m-1", "capacidade de água disponível do município", "01b_solo_awc.ipynb; dados/municipios_pr.csv")
p(c, "solo", "granulometria", "MapBiomas Soil coleção 3, argila e areia em 10 camadas de 10 cm (0-100 cm)", "%",
  "usada no perfil de APSIM, AquaCrop e DSSAT", "01b_solo_awc.ipynb; dados/solo_camadas_pr.csv")
p(c, "manejo", "safras simuladas", "1999-2025", "ano", "semeadura repetida todo ano na mesma data", "")

# ------------------------------------------------------------------ MZA-FAO
m, f = "MZA-FAO", "modelo_mza.py; 02_simulacao_mza.ipynb; revisao_agsy/rodar_mza.py"
p(m, "geral", "implementação", "agrometeorologiapy 0.3.0 (balanço hídrico da cultura, PPf e PA)", "",
  "modelo da Zona Agroecológica (Doorenbos & Kassam, 1979) em passo diário", f)
p(m, "manejo", "datas de semeadura", DATAS_9, "", "", f)
p(m, "manejo", "municípios", "399", "", "todos os municípios do PR", f)
p(m, "fenologia", "TB", M.TB, "°C", "temperatura base", f)
p(m, "fenologia", "CT", M.CT, "°C d", "soma térmica semeadura-maturidade fisiológica (cenários 1350 e 1550)", f)
p(m, "fenologia", "graus-dia", "regra de agrometeorologiapy.data_maturacao_fisiologica (método do triângulo quando Tmin < TB)",
  "", "", f)
p(m, "fenologia", "JANELA_MAX", M.JANELA_MAX, "dias", "sem atingir CT o ciclo é incompleto e PA = 0", f)
for nome, frac in zip(["inicial", "desenvolvimento", "médio", "final"], M.FASES_KC):
    p(m, "Kc", f"fração estádio Kc {nome}", frac, "fração de CT", "estádios FAO-56", f)
p(m, "Kc", "Kc ini / med / fin", f"{M.KC_INI} / {M.KC_MED} / {M.KC_FIN}", "", "Kc aplicado à ETo do BR-DWGD", f)
for fase, frac in M.FASES_KY.items():
    p(m, "ky", f"fase {fase}", frac, "fração de CT", f"período de Doorenbos & Kassam; ky = {M.KY[fase]}", f)
p(m, "raiz", "Z_INI", M.Z_INI, "m", "profundidade efetiva na semeadura", f)
p(m, "raiz", "Z_MAX", M.Z_MAX, "m", "atingida no fim da fase vegetativa (cenários 0.60 e 0.80)", f)
p(m, "balanço hídrico", "CAD", "z(t) x dta_mm_m", "mm", "capacidade de água disponível que cresce com a raiz", f)
p(m, "balanço hídrico", "SPINUP", M.SPINUP, "dias", "balanço antes da semeadura com Kc inicial e raiz inicial (palhada)", f)
p(m, "PPf", "rota", "C4", "", "produtividade potencial (AEZ-FAO)", f)
p(m, "PPf", "IAF", M.IAF, "m2 m-2", "índice de área foliar máximo", f)
p(m, "PPf", "Cc", M.CC, "", "índice de colheita", f)
p(m, "PPf", "umidade", M.UMIDADE, "%", "umidade dos grãos", f)
p(m, "indicadores", "geada", "Tmin <= 2", "°C", "dias de geada por fase", f)
p(m, "indicadores", "calor", "Tmax >= 35", "°C", "dias de calor por fase", f)
p(m, "indicadores", "extremos (revisão)", "seca: maior sequência chuva < 5 mm; frio: graus-dia abaixo de Tmin 8 °C; "
  "calor: graus-dia acima de Tmax 32 °C", "", "índices por fase testados (Wang et al., 2027)", f)
for fase, (d0, d1) in M.FASES_ZARC.items():
    p(m, "critérios ZARC", f"fase {fase}", f"{d0}-{d1}", "dias após semeadura",
      "ciclo de referência de 100 dias, Portaria SPA/MAPA 329/2026, Grupo I", f)

# ------------------------------------------------------------------ APSIM
m, f = "APSIM NG", "modelo_apsim.py; 02b_simulacao_apsim.ipynb"
p(m, "geral", "implementação", "APSIM Next Generation (Models.dll via dotnet), exemplo oficial Examples/Maize.apsimx, sem calibração",
  "", "simulação contínua por município e data", f)
p(m, "manejo", "datas de semeadura", DATAS_9, "", "regra de semeadura com StartDate = EndDate, MinESW = -1, MinRain = -1", f)
p(m, "manejo", "municípios", "399", "", "", f)
p(m, "manejo", "período", f"{A.INICIO} a {A.FIM}", "", "", f)
p(m, "manejo", "cultivar", A.CULTIVAR, "", "genérica, maturidade relativa 100 d, sem fotoperíodo", f)
p(m, "manejo", "população", A.POPULACAO, "plantas m-2", "", f)
p(m, "manejo", "N na semeadura", A.ADUBO_N, "kg N ha-1", "N não limitante", f)
p(m, "solo", "espessura das camadas", "; ".join(map(str, A.ESPESSURA)), "mm", "7 camadas, 0-1800 mm", f)
p(m, "solo", "camadas MapBiomas por camada", "; ".join("+".join(map(str, c)) for c in A.MB_CAMADAS), "",
  "camadas de 10 cm do MapBiomas Soil médias em cada camada (abaixo de 100 cm repete a camada 10)", f)
p(m, "solo", "KL", "; ".join(map(str, A.KL)), "d-1", "extração de água pela raiz", f)
p(m, "solo", "matéria orgânica", "; ".join(map(str, A.MATERIA_ORGANICA)), "%", "suposição: Latossolo cultivado típico", f)
p(m, "solo", "LL15, DUL, SAT, KS", "Saxton & Rawls (2006); DUL - LL15 escalado para a AWC municipal; SAT >= DUL + 0.03; "
  "BD = (1 - SAT) x 2.65; AirDry camada 1 = 0.5 x LL15", "", "ver solo_perfil_municipio.csv", f)
p(m, "solo", "água inicial", "DUL (capacidade de campo) em 1998-12-01", "", "", f)
p(m, "clima", "arquivo .met", "radn = Rs; maxt; mint; rain; vp = RH x es(Tmed); wind = u2; tav e amp do período", "",
  "ver entradas_municipio.csv", f)
p(m, "saídas", "estádios por período", "veg: 3-6; flor: 6-8; ench: 8-10", "estádio APSIM",
  "ap_estresse_* = soma de (1 - Fw); ap_tmin_* = menor Tmin", f)

# ------------------------------------------------------------------ AquaCrop
m, f = "AquaCrop", "modelo_aquacrop.py; 02c_simulacao_aquacrop.ipynb; rodar_lote.py"
p(m, "geral", "implementação", "AquaCrop-OSPy (pacote aquacrop), sem calibração", "", "", f)
p(m, "manejo", "datas de semeadura", DATAS_4, "", "", f)
p(m, "manejo", "municípios", "373", "", "municípios com registros de produtividade", f)
p(m, "manejo", "período", "1999/01/01 a 2025/12/31", "", "", f)
p(m, "cultura", "cultura", "MaizeGDD", "", "parâmetros padrão do pacote (fenologia por graus-dia)", f)
p(m, "solo", "perfil", "mesmas LL15 (thWP), DUL (thFC), SAT (thS) e KS do APSIM; penetrability = 100", "",
  "ver solo_perfil_municipio.csv", f)
p(m, "solo", "dz", "18 compartimentos de 0.1", "m", "", f)
p(m, "solo", "CN", 72, "", "número da curva", f)
p(m, "solo", "REW", 9, "mm", "água facilmente evaporável", f)
p(m, "solo", "água inicial", 70, "% da água disponível", "", f)
p(m, "clima", "ETo", "ET do BR-DWGD (Penman-Monteith), mínimo 0.1 mm", "mm", "", f)
p(m, "saídas", "períodos", "veg: GDD < HIstart; flor: HIstart a HIstart + Flowering; ench: depois", "°C d",
  "aq_estresse_* = soma de (1 - Tr/TrPot)", f)

# ------------------------------------------------------------------ DSSAT
m, f = "DSSAT", "modelo_dssat.py; 02d_simulacao_dssat.ipynb; rodar_lote.py"
p(m, "geral", "implementação", "DSSAT CSM-CERES-Maize 4.8 (dssat-csm-os compilado) via DSSATTools, modo sazonal, sem calibração",
  "", "", f)
p(m, "manejo", "datas de semeadura", DATAS_4, "", "", f)
p(m, "manejo", "municípios", "373", "", "", f)
p(m, "manejo", "safras", "27 (1999-2025)", "", "início da simulação 30 dias antes da semeadura", f)
p(m, "manejo", "cultivar", "990003", "", "SHORT SEASON genérica (MZCER048.CUL)", f)
p(m, "manejo", "população", 6.0, "plantas m-2", "PPOP = PPOE; espaçamento 50 cm; profundidade 5 cm", f)
p(m, "manejo", "N na semeadura", 200, "kg N ha-1", "FE005 (ureia) incorporado (AP002) a 5 cm", f)
p(m, "manejo", "opções", "água e N simulados; sem fixação; ETo FAO-56 (evapo = F); sem irrigação; colheita na maturidade",
  "", "", f)
p(m, "condições iniciais", "água inicial", "LL15 + 0.7 x (DUL - LL15)", "", "", f)
p(m, "condições iniciais", "palhada", "soja, 3000 kg ha-1, 0.8% N", "", "", f)
p(m, "condições iniciais", "NH4 / NO3", "0.5 / 2.0", "mg kg-1", "", f)
p(m, "solo", "perfil", "LL15, DUL, SAT, BD, KS do APSIM; SLOC = MO/1.724; SLNI = SLOC/12; pH 5.5; "
  "SRGF = 1 até 15 cm e exp(-0.02 z) abaixo", "", "ver solo_perfil_municipio.csv", f)
p(m, "solo", "superfície", "albedo 0.13; SLU1 6; drenagem 0.60; runoff (CN) 73; SLNF 1; SLPF 1", "", "", f)
p(m, "clima", "estação", "srad = Rs; tmax; tmin; rain; dewp de RH (<= Tmin + 2); wind = u2 x 86.4 km d-1; "
  "refht = wndht = 2 m", "", "", f)
p(m, "saídas", "períodos", "veg: semeadura a antese - 10 d; flor: antese ± 10 d; ench: antese + 10 d à maturidade", "",
  "ds_estresse_* = soma de WSPD", f)

# ------------------------------------------------------------------ sensitivity scenarios
from sensibilidade import CENARIOS  # noqa: E402
for nome, par in CENARIOS.items():
    p("MZA-FAO (cenários)", "sensibilidade", nome, str(par), "", "cenário de sensibilidade (SENS=<nome>)",
      "sensibilidade.py; 06_sensibilidade.ipynb")

pd.DataFrame(P).to_csv(OUT / "parametros_modelos.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ soil profile per municipality
mun = pd.read_csv(DADOS / "municipios_pr.csv")
camadas = pd.read_csv(DADOS / "solo_camadas_pr.csv")
bases = np.cumsum(A.ESPESSURA)
topos = np.r_[0, bases[:-1]]
linhas = []
for r in mun.itertuples():
    cm = camadas[camadas["cod_ibge"] == r.cod_ibge]
    if cm.empty:
        continue
    g = cm.set_index("camada")
    pf = A.perfil(cm, r.dta_mm_m)
    for i in range(len(A.ESPESSURA)):
        argila = g.loc[A.MB_CAMADAS[i], "argila_pct"].mean()
        areia = g.loc[A.MB_CAMADAS[i], "areia_pct"].mean()
        linhas.append({
            "cod_ibge": r.cod_ibge, "municipio": r.municipio, "camada": i + 1,
            "topo_mm": topos[i], "base_mm": bases[i], "argila_pct": argila, "areia_pct": areia,
            "silte_pct": max(100 - argila - areia, 0), "materia_organica_pct": A.MATERIA_ORGANICA[i],
            "LL15_m3m3": pf["LL15"][i], "DUL_m3m3": pf["DUL"][i], "SAT_m3m3": pf["SAT"][i],
            "AirDry_m3m3": pf["AirDry"][i], "BD_g_cm3": pf["BD"][i], "KS_mm_d": pf["KS"][i], "KL_d": A.KL[i],
            "dssat_SRGF": 1.0 if bases[i] <= 150 else float(np.exp(-0.02 * (topos[i] + bases[i]) / 20)),
            "dssat_SLOC_pct": A.MATERIA_ORGANICA[i] / 1.724,
        })
solo = pd.DataFrame(linhas)
solo.to_csv(OUT / "solo_perfil_municipio.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ per-municipality inputs
clima = pd.read_parquet(DADOS / "xavier_diario_pr.parquet", columns=["cod_ibge", "data", "Tmax", "Tmin"])
clima["tmed"] = (clima["Tmax"] + clima["Tmin"]) / 2
tav = clima.groupby("cod_ibge")["tmed"].mean()
mensal = clima.assign(mes=clima["data"].dt.month).groupby(["cod_ibge", "mes"])["tmed"].mean().unstack()
amp = mensal.max(axis=1) - mensal.min(axis=1)

sims = {}
for nome, arq in [("mza", "simulacao_mza_pr"), ("apsim", "simulacao_apsim_pr"), ("aquacrop", "simulacao_aquacrop_pr"),
                  ("dssat", "simulacao_dssat_pr")]:
    s = pd.read_parquet(RES / f"{arq}.parquet", columns=["cod_ibge", "ano", "semeadura"])
    sims[nome] = s.groupby("cod_ibge").size()

ent = mun[["cod_ibge", "municipio", "mesorregiao", "microrregiao", "latitude", "longitude", "altitude_m",
           "dta_mm_m", "dta_ponto_mm_m", "frac_lavoura", "argila_pct", "areia_pct"]].copy()
ent["tav_C"] = ent["cod_ibge"].map(tav).round(2)
ent["amp_C"] = ent["cod_ibge"].map(amp).round(2)
ent["cad_mza_max_mm"] = (ent["dta_mm_m"] * M.Z_MAX).round(1)
for nome, n in sims.items():
    ent[f"n_sim_{nome}"] = ent["cod_ibge"].map(n).fillna(0).astype(int)
ent.to_csv(OUT / "entradas_municipio.csv", index=False, encoding="utf-8-sig")

print("parameters:", len(P), "| soil:", solo.shape, "| municipalities:", ent.shape)
print(ent[[c for c in ent if c.startswith("n_sim")]].describe().loc[["min", "max"]].to_string())
