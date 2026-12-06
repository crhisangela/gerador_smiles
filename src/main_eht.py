"""Geração molecular UV-Vis com fitness EHT/xTB/tblite — versão CLI do notebook.

Uso (a partir da raiz do projeto):
    python src/main_eht.py
    python src/main_eht.py --geracoes 20 --sementes 150 --rotulo exp1

Saída em data/geracoes_eht/<AAAAMMDD_HHMMSS>[_rotulo]/:
    metricas.parquet, geracao_NNNN.parquet, checkpoint_NNNN.pkl

Backends de fitness (detectados automaticamente):
    GFN2-xTB (xtb-python) → GFN2-xTB (tblite) → Extended Hückel (rdEHTTools)

Para usar GFN2-xTB no Windows: conda activate xtb-env
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from zss import Node, simple_distance

from geracao.fitness_eht import (
    FALLBACK_FIT,
    calcular_fitness_lote,
    get_backend,
)
from geracao.selecao_sementes import selecionar_sementes_torneio
from geracao.combinacoes import _substituir_numeracao_anel

# ── Hiperparâmetros default ────────────────────────────────────────────────────
CONFIG = dict(
    caminho_entrada="data/banco_smiles_aromatizados.parquet",
    pasta_saida="data/geracoes_eht",
    rotulo=None,
    n_geracoes=None,            # None = roda até não produzir moléculas novas
    n_sementes=150,             # sementes por geração via torneio
    k_torneio=3,                # competidores por disputa
    max_por_semente=3,          # máx. candidatos gerados por semente
    sin_periodo=2.5,            # T (eV)
    sin_fase=1.75,              # φ (eV)
    n_sondas=0,                 # 0 = todos-contra-todos; >0 = top-K por TED
    semente=44,
    max_workers=None,           # None = min(cpu_count, 4)
    checkpoint_freq=5,          # salva checkpoint a cada N gerações
    max_geracoes_sem_melhora=6,
    min_delta_fitness=5e-4,
)


# ── Funções auxiliares de catálogo ────────────────────────────────────────────
def _valor_valido(v) -> bool:
    return pd.notna(v) and str(v).strip() not in {"", "nan", "None"}


def _extrair_catalogo_aneis(df: pd.DataFrame, sufixo: int) -> pd.DataFrame:
    colunas = {
        "base":              f"SMILES_Base_Anel{sufixo}",
        "smiles_modificado": f"SMILES_Modificado_Anel{sufixo}",
        "frag1": f"Frag_Estrutura_1_Anel{sufixo}", "pos1": f"Posicao_1_Anel{sufixo}",
        "frag2": f"Frag_Estrutura_2_Anel{sufixo}", "pos2": f"Posicao_2_Anel{sufixo}",
        "frag3": f"Frag_Estrutura_3_Anel{sufixo}", "pos3": f"Posicao_3_Anel{sufixo}",
    }
    sub = df[list(colunas.values())].copy()
    sub.columns = list(colunas.keys())
    sub["origem"] = f"Anel{sufixo}"
    return sub


def _anel_para_arvore(row) -> Node:
    raiz = Node(f"ANEL:{row['base']}")
    itens = []
    for slot in (1, 2, 3):
        frag = row[f"frag{slot}"]
        pos  = row[f"pos{slot}"]
        if _valor_valido(frag):
            itens.append((str(pos), str(frag)))
    for pos, frag in sorted(itens):
        no_pos = Node(f"POS:{pos}")
        no_pos.addkid(Node(f"FRAG:{frag}"))
        raiz.addkid(no_pos)
    return raiz


def _tamanho_arvore(no: Node) -> int:
    return 1 + sum(_tamanho_arvore(f) for f in no.children)


def _ted_normalizada(a: Node, b: Node) -> float:
    return simple_distance(a, b) / max(_tamanho_arvore(a), _tamanho_arvore(b), 1)


def _validar_e_canonizar(smiles: str) -> tuple[str | None, bool]:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, False
    return Chem.MolToSmiles(mol, canonical=True), True


def _aromatizar_aneis_6(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for anel in mol.GetRingInfo().AtomRings():
        if len(anel) != 6:
            continue
        for k in range(len(anel)):
            at1, at2 = anel[k], anel[(k + 1) % len(anel)]
            lig = mol.GetBondBetweenAtoms(at1, at2)
            if lig is None:
                return None
            lig.SetBondType(Chem.rdchem.BondType.AROMATIC)
        for idx in anel:
            mol.GetAtomWithIdx(idx).SetIsAromatic(True)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return Chem.MolToSmiles(mol)


MAPA_COLUNAS = {
    "base_Anel1": "SMILES_Base_Anel1",
    "smiles_modificado_Anel1": "SMILES_Modificado_Anel1",
    "frag1_Anel1": "Frag_Estrutura_1_Anel1", "pos1_Anel1": "Posicao_1_Anel1",
    "frag2_Anel1": "Frag_Estrutura_2_Anel1", "pos2_Anel1": "Posicao_2_Anel1",
    "frag3_Anel1": "Frag_Estrutura_3_Anel1", "pos3_Anel1": "Posicao_3_Anel1",
    "base_Anel2": "SMILES_Base_Anel2",
    "smiles_modificado_Anel2": "SMILES_Modificado_Anel2",
    "frag1_Anel2": "Frag_Estrutura_1_Anel2", "pos1_Anel2": "Posicao_1_Anel2",
    "frag2_Anel2": "Frag_Estrutura_2_Anel2", "pos2_Anel2": "Posicao_2_Anel2",
    "frag3_Anel2": "Frag_Estrutura_3_Anel2", "pos3_Anel2": "Posicao_3_Anel2",
}


# ── Loop de geração ────────────────────────────────────────────────────────────
def _rodar_uma_geracao(
    df_sementes: pd.DataFrame,
    df_historico: pd.DataFrame,
    catalogo_pontes: list[dict],
    canonicos_complexo: set,
    canonicos_aromatico: set,
    numero_geracao: int,
    n_sondas: int,
    semente: int,
    max_por_semente: int,
    max_workers: int,
    sin_periodo: float,
    sin_fase: float,
    combinacoes_invalidas: set,
) -> tuple[pd.DataFrame, dict]:
    cat_bruto = pd.concat(
        [_extrair_catalogo_aneis(df_historico, 1),
         _extrair_catalogo_aneis(df_historico, 2)],
        ignore_index=True,
    )
    cat_aneis = cat_bruto.drop_duplicates(subset="smiles_modificado").reset_index(drop=True)
    arvores   = [_anel_para_arvore(r) for _, r in cat_aneis.iterrows()]
    n_cat     = len(cat_aneis)

    base_anel1 = _extrair_catalogo_aneis(df_sementes, 1)
    rng_pontes = random.Random(semente * 7 + 1)

    vistos_internos = set()
    linhas_validas  = []
    canonicos_val   = []
    rem_inv = rem_dup = rem_jex = tentativas = 0

    for pos in range(len(base_anel1)):
        row_i = base_anel1.iloc[pos]
        arv_i = _anel_para_arvore(row_i)
        dists = [(idx, _ted_normalizada(arv_i, arvores[idx])) for idx in range(n_cat)]
        dists.sort(key=lambda p: p[1], reverse=True)
        if n_sondas > 0:
            dists = dists[:n_sondas]

        novos_esta_semente = 0
        for melhor_idx, dist in dists:
            if novos_esta_semente >= max_por_semente:
                break
            tentativas += 1
            row_j  = cat_aneis.iloc[melhor_idx]
            ponte  = rng_pontes.choice(catalogo_pontes)
            smi_i  = row_i["smiles_modificado"]
            smi_j  = _substituir_numeracao_anel(row_j["smiles_modificado"])
            assin  = (smi_i, ponte["Ponte_Estrutura"], smi_j)

            if assin in combinacoes_invalidas:
                rem_inv += 1
                continue

            smiles_c = f"{smi_i}{ponte['Ponte_Estrutura']}{smi_j}"
            can, ok  = _validar_e_canonizar(smiles_c)

            if not ok:
                combinacoes_invalidas.add(assin)
                rem_inv += 1
                continue
            if can in vistos_internos:
                rem_dup += 1
                continue
            if can in canonicos_complexo:
                rem_jex += 1
                continue

            vistos_internos.add(can)
            canonicos_val.append(can)
            linhas_validas.append({
                "base_Anel1": row_i["base"],
                "smiles_modificado_Anel1": row_i["smiles_modificado"],
                "frag1_Anel1": row_i["frag1"], "pos1_Anel1": row_i["pos1"],
                "frag2_Anel1": row_i["frag2"], "pos2_Anel1": row_i["pos2"],
                "frag3_Anel1": row_i["frag3"], "pos3_Anel1": row_i["pos3"],
                "ID_Ponte": ponte["ID_Ponte"], "Ponte_Estrutura": ponte["Ponte_Estrutura"],
                "base_Anel2": row_j["base"],
                "smiles_modificado_Anel2": row_j["smiles_modificado"],
                "frag1_Anel2": row_j["frag1"], "pos1_Anel2": row_j["pos1"],
                "frag2_Anel2": row_j["frag2"], "pos2_Anel2": row_j["pos2"],
                "frag3_Anel2": row_j["frag3"], "pos3_Anel2": row_j["pos3"],
                "distancia_ted_normalizada": dist,
                "SMILES_Complexo": smiles_c,
            })
            novos_esta_semente += 1

    df_fa = pd.DataFrame(linhas_validas)
    if not df_fa.empty:
        df_fa["SMILES_Canonico_Complexo_Candidato"] = canonicos_val
    else:
        df_fa = pd.DataFrame(columns=["SMILES_Complexo", "distancia_ted_normalizada",
                                      "SMILES_Canonico_Complexo_Candidato"])

    if not df_fa.empty:
        df_fa["SMILES_Aromatico_Candidato"] = df_fa["SMILES_Complexo"].apply(_aromatizar_aneis_6)
    else:
        df_fa["SMILES_Aromatico_Candidato"] = pd.Series(dtype=object)

    antes_aro = len(df_fa)
    df_fb     = df_fa.dropna(subset=["SMILES_Aromatico_Candidato"]).reset_index(drop=True)
    rem_aro   = antes_aro - len(df_fb)

    vistos_finais = set()
    rem_nreval = rem_dup_aro = rem_jex_aro = 0
    linhas_finais = []

    for _, row in df_fb.iterrows():
        mol = Chem.MolFromSmiles(row["SMILES_Aromatico_Candidato"])
        if mol is None:
            rem_nreval += 1
            continue
        can_f = Chem.MolToSmiles(mol, canonical=True)
        if can_f in vistos_finais:
            rem_dup_aro += 1
            continue
        if can_f in canonicos_aromatico:
            rem_jex_aro += 1
            continue
        vistos_finais.add(can_f)
        linhas_finais.append(row)

    df_ger = pd.DataFrame(linhas_finais).reset_index(drop=True)
    if not df_ger.empty:
        df_ger["smiles"] = df_ger["SMILES_Aromatico_Candidato"]
    else:
        df_ger = pd.DataFrame(columns=["smiles"])
    df_ger["Geracao"] = numero_geracao

    if not df_ger.empty:
        resultados_fit = calcular_fitness_lote(
            list(df_ger["smiles"]), max_workers=max_workers,
            periodo=sin_periodo, fase=sin_fase,
        )
        df_fit = pd.DataFrame([r if r else FALLBACK_FIT for r in resultados_fit])
        for col in df_fit.columns:
            df_ger[col] = df_fit[col].values
    else:
        df_ger["fitness"] = pd.Series(dtype=float)

    dist_media      = df_fa["distancia_ted_normalizada"].mean() if not df_fa.empty else float("nan")
    fitness_med     = (df_ger["fitness"].mean()
                       if not df_ger.empty and "fitness" in df_ger.columns else float("nan"))
    fitness_sin_med = (df_ger["fitness_sin"].mean()
                       if not df_ger.empty and "fitness_sin" in df_ger.columns else float("nan"))

    estat = {
        "geracao":                                numero_geracao,
        "sementes_entrada":                       len(df_sementes),
        "historico_no_momento":                   len(df_historico),
        "catalogo_aneis_disponivel":              n_cat,
        "candidatos_gerados":                     tentativas,
        "distancia_media_pares":                  round(dist_media, 3),
        "removidos_invalidos":                    rem_inv,
        "removidos_duplicata_interna":            rem_dup,
        "removidos_ja_existentes":                rem_jex,
        "validos_apos_fase_a":                    len(df_fa),
        "removidos_falha_aromatizacao":           rem_aro,
        "validos_apos_aromatizacao":              len(df_fb),
        "removidos_nao_revalidados":              rem_nreval,
        "removidos_duplicata_pos_aromatizacao":   rem_dup_aro,
        "removidos_ja_existentes_pos_aromatizacao": rem_jex_aro,
        "moleculas_novas":                        len(df_ger),
        "taxa_sobrevivencia":                     len(df_ger) / tentativas if tentativas else 0.0,
        "fitness_medio":                          round(fitness_med, 4),
        "fitness_sin_medio":                      round(fitness_sin_med, 4),
        "backend":                                get_backend(),
    }
    return df_ger, estat


def _detectar_estagnacao(
    historico: list[float],
    janela: int = 6,
    delta: float = 5e-4,
) -> bool:
    if len(historico) < janela:
        return False
    recentes = historico[-janela:]
    return (max(recentes) - min(recentes)) < delta


# ── Ponto de entrada ──────────────────────────────────────────────────────────
def executar_geracao_eht(
    caminho_entrada: str = CONFIG["caminho_entrada"],
    pasta_saida: str = CONFIG["pasta_saida"],
    rotulo: str | None = None,
    n_geracoes: int | None = None,
    n_sementes: int = CONFIG["n_sementes"],
    k_torneio: int = CONFIG["k_torneio"],
    max_por_semente: int = CONFIG["max_por_semente"],
    sin_periodo: float = CONFIG["sin_periodo"],
    sin_fase: float = CONFIG["sin_fase"],
    n_sondas: int = CONFIG["n_sondas"],
    semente: int = CONFIG["semente"],
    max_workers: int | None = None,
    checkpoint_freq: int = CONFIG["checkpoint_freq"],
    max_geracoes_sem_melhora: int = CONFIG["max_geracoes_sem_melhora"],
    min_delta_fitness: float = CONFIG["min_delta_fitness"],
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Executa o loop evolutivo com fitness EHT/xTB/tblite.

    Returns:
        (df_historico_acumulado, df_metricas, pasta_saida)
    """
    if max_workers is None:
        max_workers = min(os.cpu_count() or 2, 4)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    nome_pasta = ts if not rotulo else f"{ts}_{rotulo}"
    pasta = Path(pasta_saida) / nome_pasta
    pasta.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"GERAÇÃO EHT — backend={get_backend().upper()}")
    print(f"Saída: {pasta.resolve()}")
    print(f"{'='*60}\n")

    df_base = pd.read_parquet(caminho_entrada)
    print(f"Base de entrada: {len(df_base):,} moléculas.\n")

    catalogo_pontes = (
        df_base[["ID_Ponte", "Ponte_Estrutura"]]
        .dropna().drop_duplicates().reset_index(drop=True)
    )
    catalogo_pontes = catalogo_pontes[
        catalogo_pontes["Ponte_Estrutura"].str.strip() != "#ERROR!"
    ].to_dict("records")

    canonicos_complexo_acum = set(df_base["SMILES_Canonico_Complexo"].dropna())
    canonicos_aromatico_acum: set[str] = set()
    for smi in df_base["smiles"].dropna():
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            canonicos_aromatico_acum.add(Chem.MolToSmiles(mol, canonical=True))

    df_historico_acumulado = df_base.copy()
    df_sementes_atual      = df_base
    combinacoes_invalidas  = set()
    metricas_geracoes      = []
    historico_fitness_sin  = []
    geracao_atual          = 1
    motivo_parada          = None

    # retomada de checkpoint
    checkpoints = sorted(pasta.glob("checkpoint_*.pkl"))
    if checkpoints:
        with open(checkpoints[-1], "rb") as f:
            ck = pickle.load(f)
        df_historico_acumulado  = ck["df_historico_acumulado"]
        df_sementes_atual       = ck["df_sementes_atual"]
        canonicos_complexo_acum = ck["canonicos_complexo_acum"]
        canonicos_aromatico_acum= ck["canonicos_aromatico_acum"]
        combinacoes_invalidas   = ck["combinacoes_invalidas"]
        metricas_geracoes       = ck["metricas_geracoes"]
        geracao_atual           = ck["geracao_atual"]
        historico_fitness_sin   = ck["historico_fitness_sin"]
        print(f"Checkpoint retomado — geração {geracao_atual}.\n")

    teto = geracao_atual + (n_geracoes or 9999)

    try:
        for geracao_atual in range(geracao_atual, teto):
            prox = geracao_atual + 1

            df_nova, estat = _rodar_uma_geracao(
                df_sementes_atual,
                df_historico_acumulado,
                catalogo_pontes,
                canonicos_complexo_acum,
                canonicos_aromatico_acum,
                numero_geracao=prox,
                n_sondas=n_sondas,
                semente=semente + prox,
                max_por_semente=max_por_semente,
                max_workers=max_workers,
                sin_periodo=sin_periodo,
                sin_fase=sin_fase,
                combinacoes_invalidas=combinacoes_invalidas,
            )
            metricas_geracoes.append(estat)

            n_nova      = estat["moleculas_novas"]
            fit_sin_med = estat.get("fitness_sin_medio", float("nan"))

            print(
                f"Ger. {prox:3d}: {estat['candidatos_gerados']:5,} cand | "
                f"{n_nova:4,} novas ({estat['taxa_sobrevivencia']:.1%}) | "
                f"fitness_sin={fit_sin_med:.4f} | {get_backend()}"
            )

            if n_nova == 0:
                motivo_parada = "sem_moleculas_novas"
                break

            canonicos_complexo_acum  |= set(df_nova["SMILES_Canonico_Complexo_Candidato"])
            canonicos_aromatico_acum |= set(df_nova["smiles"])
            df_nova_ren = df_nova.rename(columns=MAPA_COLUNAS)
            df_historico_acumulado = pd.concat(
                [df_historico_acumulado, df_nova_ren], ignore_index=True)

            df_nova_ren.to_parquet(pasta / f"geracao_{prox:04d}.parquet", index=False)

            df_sementes_atual = selecionar_sementes_torneio(
                df_nova_ren, n_sementes=n_sementes, col="fitness_sin",
                k=k_torneio, rng=random.Random(semente + prox),
            )
            if df_sementes_atual.empty:
                df_sementes_atual = df_nova_ren.reset_index(drop=True)
            if df_sementes_atual.empty:
                motivo_parada = "sem_sementes"
                break

            if np.isfinite(fit_sin_med):
                historico_fitness_sin.append(fit_sin_med)
            if _detectar_estagnacao(
                historico_fitness_sin, janela=max_geracoes_sem_melhora,
                delta=min_delta_fitness,
            ):
                motivo_parada = "estagnacao"
                print(f"\nEstagnação detectada em Ger. {prox} — encerrando.")
                break

            if prox % checkpoint_freq == 0:
                arq_ck = pasta / f"checkpoint_{prox:04d}.pkl"
                with open(arq_ck, "wb") as f:
                    pickle.dump({
                        "df_historico_acumulado":  df_historico_acumulado,
                        "df_sementes_atual":       df_sementes_atual,
                        "canonicos_complexo_acum": canonicos_complexo_acum,
                        "canonicos_aromatico_acum":canonicos_aromatico_acum,
                        "combinacoes_invalidas":   combinacoes_invalidas,
                        "metricas_geracoes":       metricas_geracoes,
                        "geracao_atual":           prox,
                        "historico_fitness_sin":   historico_fitness_sin,
                    }, f)
                print(f"  → Checkpoint: {arq_ck.name}")
        else:
            motivo_parada = "teto_de_seguranca"

    except KeyboardInterrupt:
        motivo_parada = "interrompido"
        print("\nInterrompido pelo usuário. Gerações concluídas foram salvas.")

    df_met = pd.DataFrame(metricas_geracoes)
    df_met.to_parquet(pasta / "metricas.parquet", index=False)

    print(f"\n{'='*60}")
    print(f"Motivo da parada: {motivo_parada}")
    print(f"Moléculas novas:  {df_met['moleculas_novas'].sum():,}")
    print(f"Saída:            {pasta.resolve()}")
    print(f"{'='*60}\n")

    return df_historico_acumulado, df_met, str(pasta)


def _argumentos() -> dict:
    ap = argparse.ArgumentParser(description="Geração EHT/xTB (loop do notebook como CLI)")
    ap.add_argument("--entrada",    dest="caminho_entrada")
    ap.add_argument("--saida",      dest="pasta_saida")
    ap.add_argument("--rotulo",     dest="rotulo")
    ap.add_argument("--geracoes",   dest="n_geracoes",    type=int)
    ap.add_argument("--sementes",   dest="n_sementes",    type=int)
    ap.add_argument("--k-torneio",  dest="k_torneio",     type=int)
    ap.add_argument("--max-por-semente", dest="max_por_semente", type=int)
    ap.add_argument("--sondas",     dest="n_sondas",      type=int)
    ap.add_argument("--semente",    dest="semente",       type=int)
    ap.add_argument("--workers",    dest="max_workers",   type=int)
    ap.add_argument("--sin-periodo",dest="sin_periodo",   type=float)
    ap.add_argument("--sin-fase",   dest="sin_fase",      type=float)
    return {k: v for k, v in vars(ap.parse_args()).items() if v is not None}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    executar_geracao_eht(**{**CONFIG, **_argumentos()})
