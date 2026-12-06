"""
Geracao de moleculas UV-Vis com fitness GFN2-xTB v2.
Recombinacao Zhang-Shasha com selecao por TED normalizada.

Backend hibrido: tenta GFN2-xTB (xtb-python -> tblite), cai em EHT automaticamente.
Avaliacao de fitness em paralelo (ThreadPoolExecutor).
Loop evolutivo com checkpoint automatico e criterio de estagnacao.

Uso:
    python scripts/geracao_xtb_uvvis.py
    python scripts/geracao_xtb_uvvis.py --base data/banco_smiles_aromatizados.parquet
    python scripts/geracao_xtb_uvvis.py --geracoes 20 --workers 8 --out data/saida
"""

import argparse
import os
import pickle
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem

try:
    from zss import Node, simple_distance
except ImportError as e:
    sys.exit(f'Dependencia ausente: {e}')

try:
    from tqdm import tqdm as _tqdm
    _TQDM = True
except ImportError:
    _TQDM = False

random.seed(42)
np.random.seed(42)

# ── Backend de fitness (xTB -> tblite -> EHT) ─────────────────────────────────
_BACKEND = None
_BOHR = 1.8897259886
_HARTREE_EV = 27.21138602

try:
    from xtb.interface import Calculator as _XtbCalc, Param as _XtbParam
    from xtb.libxtb import VERBOSITY_MUTED as _XTB_MUTED
    _BACKEND = 'xtb'
except ImportError:
    pass

if _BACKEND is None:
    try:
        import tblite.interface as _tblite
        _BACKEND = 'tblite'
    except ImportError:
        pass

if _BACKEND is None:
    from rdkit.Chem import rdEHTTools as _rdEHT
    _BACKEND = 'eht'

# ── SA Score ──────────────────────────────────────────────────────────────────
_SA_DISPONIVEL = False
_sascorer = None
try:
    from rdkit.Contrib.SA_Score import sascorer as _sascorer
    _SA_DISPONIVEL = True
except ImportError:
    try:
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
        import sascorer as _sascorer
        _SA_DISPONIVEL = True
    except Exception:
        pass

# ── Hiperparametros (podem ser sobrepostos via CLI) ───────────────────────────
SIN_PERIODO = 2.5
SIN_FASE = 1.75
LIMIAR_CORTE = 0.0

MAX_GERACOES_SEGURANCA = 40
N_SONDAS_LOOP = 0
SEMENTE_BASE = 44

MAX_GERACOES_SEM_MELHORA = 6
MIN_DELTA_FITNESS = 5e-4

MAX_WORKERS = min(os.cpu_count() or 2, 4)

CHECKPOINT_DIR = Path('data/checkpoints_xtb')
CHECKPOINT_FREQ = 5

CAMINHO_BASE = 'data/banco_smiles_aromatizados.parquet'


# ── Arvore TED ────────────────────────────────────────────────────────────────

def _valor_valido(v):
    return pd.notna(v) and str(v).strip() not in {'', 'nan', 'None'}


def anel_para_arvore(row):
    raiz = Node(f"ANEL:{row['base']}")
    itens = []
    for slot in (1, 2, 3):
        frag = row[f'frag{slot}']
        pos = row[f'pos{slot}']
        if _valor_valido(frag):
            itens.append((str(pos), str(frag)))
    for pos, frag in sorted(itens, key=lambda x: x[0]):
        no_pos = Node(f'POS:{pos}')
        no_pos.addkid(Node(f'FRAG:{frag}'))
        raiz.addkid(no_pos)
    return raiz


def _tamanho_arvore(no):
    return 1 + sum(_tamanho_arvore(filho) for filho in no.children)


def ted_normalizada(a, b):
    d = simple_distance(a, b)
    return d / max(_tamanho_arvore(a), _tamanho_arvore(b), 1)


# ── Catalogo de aneis e pontes ────────────────────────────────────────────────

def extrair_catalogo_aneis(df, sufixo):
    colunas = {
        'base':              f'SMILES_Base_Anel{sufixo}',
        'smiles_modificado': f'SMILES_Modificado_Anel{sufixo}',
        'frag1': f'Frag_Estrutura_1_Anel{sufixo}', 'pos1': f'Posicao_1_Anel{sufixo}',
        'frag2': f'Frag_Estrutura_2_Anel{sufixo}', 'pos2': f'Posicao_2_Anel{sufixo}',
        'frag3': f'Frag_Estrutura_3_Anel{sufixo}', 'pos3': f'Posicao_3_Anel{sufixo}',
    }
    sub = df[list(colunas.values())].copy()
    sub.columns = list(colunas.keys())
    sub['origem'] = f'Anel{sufixo}'
    return sub


MAPA_COLUNAS = {
    'base_Anel1': 'SMILES_Base_Anel1',
    'smiles_modificado_Anel1': 'SMILES_Modificado_Anel1',
    'frag1_Anel1': 'Frag_Estrutura_1_Anel1', 'pos1_Anel1': 'Posicao_1_Anel1',
    'frag2_Anel1': 'Frag_Estrutura_2_Anel1', 'pos2_Anel1': 'Posicao_2_Anel1',
    'frag3_Anel1': 'Frag_Estrutura_3_Anel1', 'pos3_Anel1': 'Posicao_3_Anel1',
    'base_Anel2': 'SMILES_Base_Anel2',
    'smiles_modificado_Anel2': 'SMILES_Modificado_Anel2',
    'frag1_Anel2': 'Frag_Estrutura_1_Anel2', 'pos1_Anel2': 'Posicao_1_Anel2',
    'frag2_Anel2': 'Frag_Estrutura_2_Anel2', 'pos2_Anel2': 'Posicao_2_Anel2',
    'frag3_Anel2': 'Frag_Estrutura_3_Anel2', 'pos3_Anel2': 'Posicao_3_Anel2',
}


# ── Validacao e canonicalizacao ───────────────────────────────────────────────

def substituir_numeracao_anel(smiles, de='1', para='2'):
    return smiles.replace(de, para)


def validar_e_canonizar(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None, False
    return Chem.MolToSmiles(mol, canonical=True), True


def aromatizar_aneis_6_membros(smiles):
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


# ── Geometria 3D ──────────────────────────────────────────────────────────────

def _geometria_3d(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol3d = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = 42
    ps.maxIterations = 500
    if AllChem.EmbedMolecule(mol3d, ps) != 0:
        AllChem.EmbedMolecule(mol3d, AllChem.ETKDG())
    if mol3d.GetNumConformers() == 0:
        return None
    AllChem.MMFFOptimizeMolecule(mol3d)
    return mol3d


# ── HOMO/LUMO por backend ─────────────────────────────────────────────────────

def _homo_lumo_xtb(mol3d):
    try:
        numbers = np.array([a.GetAtomicNum() for a in mol3d.GetAtoms()])
        positions = mol3d.GetConformer().GetPositions() * _BOHR
        charge = Chem.GetFormalCharge(mol3d)
        calc = _XtbCalc(_XtbParam.GFN2xTB, numbers, positions, charge=charge)
        calc.set_verbosity(_XTB_MUTED)
        res = calc.singlepoint()
        eigs = np.array(res.get_orbital_eigenvalues())
        occ = np.array(res.get_orbital_occupations())
        mask = occ > 0.5
        if not mask.any():
            return None
        hi = int(np.where(mask)[0][-1])
        li = hi + 1
        if li >= len(eigs):
            return None
        homo = float(eigs[hi]) * _HARTREE_EV
        lumo = float(eigs[li]) * _HARTREE_EV
        return homo, lumo, lumo - homo
    except Exception:
        return None


def _homo_lumo_tblite(mol3d):
    try:
        numbers = np.array([a.GetAtomicNum() for a in mol3d.GetAtoms()])
        positions = mol3d.GetConformer().GetPositions() * _BOHR
        charge = Chem.GetFormalCharge(mol3d)
        calc = _tblite.Calculator('GFN2-xTB', numbers, positions, charge=charge)
        res = calc.singlepoint()
        eigs = np.array(res.get('orbital-energies'))
        occ = np.array(res.get('orbital-occupations'))
        mask = occ > 0.5
        if not mask.any():
            return None
        hi = int(np.where(mask)[0][-1])
        li = hi + 1
        if li >= len(eigs):
            return None
        homo = float(eigs[hi]) * _HARTREE_EV
        lumo = float(eigs[li]) * _HARTREE_EV
        return homo, lumo, lumo - homo
    except Exception:
        return None


def _homo_lumo_eht(mol3d):
    ok, res = _rdEHT.RunMol(mol3d)
    if not ok or res is None:
        return None
    orbs = np.array(list(res.GetOrbitalEnergies()))
    n_occ = res.numElectrons // 2
    if n_occ == 0 or n_occ >= len(orbs):
        return None
    homo = float(orbs[n_occ - 1])
    lumo = float(orbs[n_occ])
    return homo, lumo, lumo - homo


_HOMO_LUMO_FN = {'xtb': _homo_lumo_xtb, 'tblite': _homo_lumo_tblite, 'eht': _homo_lumo_eht}


# ── Fitness senoidal ──────────────────────────────────────────────────────────

def calcular_fitness_eht(smiles, periodo=None, fase=None):
    if periodo is None:
        periodo = SIN_PERIODO
    if fase is None:
        fase = SIN_FASE

    mol3d = _geometria_3d(smiles)
    if mol3d is None:
        return None

    resultado = _HOMO_LUMO_FN[_BACKEND](mol3d)
    if resultado is None:
        return None

    homo, lumo, gap = resultado
    if gap <= 0.05:
        return None

    lambda_max = 1240.0 / gap
    fitness_sin = float(np.sin(2.0 * np.pi * (gap - fase) / periodo))
    fitness = max(0.0, fitness_sin)

    return {
        'homo_ev':       round(homo, 3),
        'lumo_ev':       round(lumo, 3),
        'gap_ev':        round(gap, 3),
        'lambda_max_nm': round(lambda_max, 1),
        'fitness_sin':   round(fitness_sin, 4),
        'fitness':       round(fitness, 4),
    }


def calcular_fitness_lote(smiles_list, max_workers=None):
    if max_workers is None:
        max_workers = MAX_WORKERS
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(calcular_fitness_eht, smiles_list))


def selecionar_sementes_eht(df_geracao, col_sin='fitness_sin', limiar=None):
    if limiar is None:
        limiar = LIMIAR_CORTE
    if col_sin not in df_geracao.columns:
        return df_geracao.iloc[0:0].copy()
    return df_geracao[df_geracao[col_sin] > limiar].reset_index(drop=True)


def detectar_estagnacao(historico, janela=None, delta=None):
    if janela is None:
        janela = MAX_GERACOES_SEM_MELHORA
    if delta is None:
        delta = MIN_DELTA_FITNESS
    if len(historico) < janela:
        return False
    recentes = historico[-janela:]
    return (max(recentes) - min(recentes)) < delta


# ── Checkpoint ────────────────────────────────────────────────────────────────

def salvar_checkpoint(geracao, estado, ckpt_dir=None):
    if ckpt_dir is None:
        ckpt_dir = CHECKPOINT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arq = ckpt_dir / f'ger_{geracao:03d}.pkl'
    with open(arq, 'wb') as f:
        pickle.dump(estado, f)
    return arq


def carregar_ultimo_checkpoint(ckpt_dir=None):
    if ckpt_dir is None:
        ckpt_dir = CHECKPOINT_DIR
    arqs = sorted(ckpt_dir.glob('ger_*.pkl'))
    if not arqs:
        return None
    with open(arqs[-1], 'rb') as f:
        return pickle.load(f)


# ── Uma geracao do loop evolutivo ─────────────────────────────────────────────

def rodar_uma_geracao(
    df_sementes,
    df_historico_completo,
    catalogo_pontes_lista,
    canonicos_complexo_conhecidos,
    canonicos_aromatico_conhecidos,
    numero_geracao,
    n_sondas=None,
    semente=44,
    combinacoes_invalidas_conhecidas=None,
):
    if n_sondas is None:
        n_sondas = N_SONDAS_LOOP
    if combinacoes_invalidas_conhecidas is None:
        combinacoes_invalidas_conhecidas = set()

    cat_bruto = pd.concat(
        [extrair_catalogo_aneis(df_historico_completo, 1),
         extrair_catalogo_aneis(df_historico_completo, 2)],
        ignore_index=True,
    )
    cat_aneis = cat_bruto.drop_duplicates(subset='smiles_modificado').reset_index(drop=True)
    arvores = [anel_para_arvore(r) for _, r in cat_aneis.iterrows()]
    n_cat = len(cat_aneis)

    base_anel1 = extrair_catalogo_aneis(df_sementes, 1)
    rng_pontes = random.Random(semente * 7 + 1)

    vistos_internos = set()
    linhas_validas = []
    canonicos_val = []
    rem_inv = rem_dup = rem_jex = tentativas = 0

    for pos in range(len(base_anel1)):
        row_i = base_anel1.iloc[pos]
        arv_i = anel_para_arvore(row_i)
        dists = [(idx, ted_normalizada(arv_i, arvores[idx])) for idx in range(n_cat)]
        dists.sort(key=lambda p: p[1], reverse=True)
        if n_sondas > 0:
            dists = dists[:n_sondas]

        for melhor_idx, dist in dists:
            tentativas += 1
            row_j = cat_aneis.iloc[melhor_idx]
            ponte = rng_pontes.choice(catalogo_pontes_lista)
            smi_i = row_i['smiles_modificado']
            smi_j = substituir_numeracao_anel(row_j['smiles_modificado'])
            assin = (smi_i, ponte['Ponte_Estrutura'], smi_j)

            if assin in combinacoes_invalidas_conhecidas:
                rem_inv += 1
                continue

            smiles_c = f"{smi_i}{ponte['Ponte_Estrutura']}{smi_j}"
            can, ok = validar_e_canonizar(smiles_c)

            if not ok:
                combinacoes_invalidas_conhecidas.add(assin)
                rem_inv += 1
                continue
            if can in vistos_internos:
                rem_dup += 1
                continue
            if can in canonicos_complexo_conhecidos:
                rem_jex += 1
                continue

            vistos_internos.add(can)
            canonicos_val.append(can)
            linhas_validas.append({
                'base_Anel1': row_i['base'],
                'smiles_modificado_Anel1': row_i['smiles_modificado'],
                'frag1_Anel1': row_i['frag1'], 'pos1_Anel1': row_i['pos1'],
                'frag2_Anel1': row_i['frag2'], 'pos2_Anel1': row_i['pos2'],
                'frag3_Anel1': row_i['frag3'], 'pos3_Anel1': row_i['pos3'],
                'ID_Ponte': ponte['ID_Ponte'], 'Ponte_Estrutura': ponte['Ponte_Estrutura'],
                'base_Anel2': row_j['base'],
                'smiles_modificado_Anel2': row_j['smiles_modificado'],
                'frag1_Anel2': row_j['frag1'], 'pos1_Anel2': row_j['pos1'],
                'frag2_Anel2': row_j['frag2'], 'pos2_Anel2': row_j['pos2'],
                'frag3_Anel2': row_j['frag3'], 'pos3_Anel2': row_j['pos3'],
                'distancia_ted_normalizada': dist,
                'SMILES_Complexo': smiles_c,
            })
            break

    df_fa = pd.DataFrame(linhas_validas)
    if not df_fa.empty:
        df_fa['SMILES_Canonico_Complexo_Candidato'] = canonicos_val
    else:
        df_fa = pd.DataFrame(columns=['SMILES_Complexo', 'distancia_ted_normalizada',
                                      'SMILES_Canonico_Complexo_Candidato'])

    if not df_fa.empty:
        df_fa['SMILES_Aromatico_Candidato'] = df_fa['SMILES_Complexo'].apply(
            aromatizar_aneis_6_membros)
    else:
        df_fa['SMILES_Aromatico_Candidato'] = pd.Series(dtype=object)

    antes_aro = len(df_fa)
    df_fb = df_fa.dropna(subset=['SMILES_Aromatico_Candidato']).reset_index(drop=True)
    rem_aro = antes_aro - len(df_fb)

    vistos_finais = set()
    rem_nreval = rem_dup_aro = rem_jex_aro = 0
    linhas_finais = []

    for _, row in df_fb.iterrows():
        mol = Chem.MolFromSmiles(row['SMILES_Aromatico_Candidato'])
        if mol is None:
            rem_nreval += 1
            continue
        can_f = Chem.MolToSmiles(mol, canonical=True)
        if can_f in vistos_finais:
            rem_dup_aro += 1
            continue
        if can_f in canonicos_aromatico_conhecidos:
            rem_jex_aro += 1
            continue
        vistos_finais.add(can_f)
        linhas_finais.append(row)

    df_ger = pd.DataFrame(linhas_finais).reset_index(drop=True)
    if not df_ger.empty:
        df_ger['smiles'] = df_ger['SMILES_Aromatico_Candidato']
    else:
        df_ger = pd.DataFrame(columns=['smiles'])
    df_ger['Geracao'] = numero_geracao

    if not df_ger.empty:
        resultados_fit = calcular_fitness_lote(list(df_ger['smiles']))
        df_fit = pd.DataFrame([r if r else {'fitness': 0.0} for r in resultados_fit])
        for col in df_fit.columns:
            df_ger[col] = df_fit[col].values
    else:
        df_ger['fitness'] = pd.Series(dtype=float)

    dist_media = (df_fa['distancia_ted_normalizada'].mean()
                  if not df_fa.empty else float('nan'))
    fitness_med = (df_ger['fitness'].mean()
                   if not df_ger.empty and 'fitness' in df_ger.columns
                   else float('nan'))
    fitness_sin_med = (df_ger['fitness_sin'].mean()
                       if not df_ger.empty and 'fitness_sin' in df_ger.columns
                       else float('nan'))

    estatisticas = {
        'geracao':                                  numero_geracao,
        'sementes_entrada':                         len(df_sementes),
        'historico_completo_no_momento':            len(df_historico_completo),
        'catalogo_aneis_disponivel':                n_cat,
        'candidatos_gerados':                       tentativas,
        'distancia_media_pares':                    round(dist_media, 3),
        'removidos_invalidos':                      rem_inv,
        'removidos_duplicata_interna':              rem_dup,
        'removidos_ja_existentes':                  rem_jex,
        'validos_apos_fase_a':                      len(df_fa),
        'removidos_falha_aromatizacao':             rem_aro,
        'validos_apos_aromatizacao':                len(df_fb),
        'removidos_nao_revalidados':                rem_nreval,
        'removidos_duplicata_pos_aromatizacao':     rem_dup_aro,
        'removidos_ja_existentes_pos_aromatizacao': rem_jex_aro,
        'moleculas_novas':                          len(df_ger),
        'taxa_sobrevivencia': len(df_ger) / tentativas if tentativas else 0.0,
        'fitness_medio_geracao':                    round(fitness_med, 4),
        'fitness_sin_medio':                        round(fitness_sin_med, 4),
    }

    return df_ger, estatisticas


# ── Plots ─────────────────────────────────────────────────────────────────────

_PALETA = {
    'azul': '#2a78d6', 'laranja': '#eb6834', 'verde': '#2aad6a',
    'grade': '#e1e0d9', 'eixo': '#c3c2b7',
    'primario': '#0b0b0b', 'secund': '#52514e',
}


def _estilizar(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(_PALETA['eixo'])
    ax.spines['bottom'].set_color(_PALETA['eixo'])
    ax.tick_params(colors=_PALETA['secund'])
    ax.xaxis.label.set_color(_PALETA['secund'])
    ax.yaxis.label.set_color(_PALETA['secund'])
    ax.title.set_color(_PALETA['primario'])


def gerar_plots(df_met, historico_por_geracao, n_base, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cats = ['Ger. 1\n(base)'] + [f'Ger. {g}' for g in df_met['geracao']]
    vals = [n_base] + list(df_met['moleculas_novas'])
    cores = [_PALETA['azul']] + [_PALETA['laranja']] * len(df_met)

    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(cats)), 5))
    barras = ax.bar(cats, vals, color=cores, width=0.6)
    for bar, v in zip(barras, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.05 if bar.get_height() > 0 else 0.5,
                f'{v:,}', ha='center', fontsize=9, color=_PALETA['primario'])
    ax.set_yscale('log')
    ax.set_ylabel('Moleculas (escala log)')
    ax.set_title(f'Moleculas novas por geracao — {_BACKEND.upper()}')
    ax.grid(axis='y', color=_PALETA['grade'], linewidth=0.8, which='both')
    ax.set_axisbelow(True)
    _estilizar(ax)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(out_dir / 'moleculas_por_geracao.png', dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(df_met['geracao'], df_met['fitness_sin_medio'],
            marker='o', color=_PALETA['verde'], label='fitness_sin medio')
    ax.axhline(0, linestyle='--', color=_PALETA['laranja'], alpha=0.7, label='Limiar (0)')
    _estilizar(ax)
    ax.set_xlabel('Geracao')
    ax.set_ylabel('fitness_sin medio')
    ax.set_title('Evolucao senoidal por geracao')
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / 'fitness_evolucao.png', dpi=150)
    plt.close()

    _frames_lmx = [
        df_g[['smiles', 'lambda_max_nm', 'Geracao']].dropna()
        for num, df_g in historico_por_geracao.items()
        if num > 1 and 'lambda_max_nm' in df_g.columns
    ]
    if _frames_lmx:
        df_lmx = pd.concat(_frames_lmx, ignore_index=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].hist(df_lmx['lambda_max_nm'], bins=50,
                     color=_PALETA['azul'], alpha=0.75, edgecolor='none')
        axes[0].axvspan(380, 450, color=_PALETA['laranja'], alpha=0.15, label='Zona penalizada')
        axes[0].set_xlabel('lambda_max estimado (nm)')
        axes[0].set_ylabel('Contagem')
        axes[0].set_title('Distribuicao de lambda_max')
        axes[0].legend()
        _estilizar(axes[0])
        lmx_gen = df_lmx.groupby('Geracao')['lambda_max_nm'].mean()
        axes[1].plot(lmx_gen.index, lmx_gen.values, marker='o', color=_PALETA['verde'])
        axes[1].axhspan(380, 450, color=_PALETA['laranja'], alpha=0.15, label='Zona penalizada')
        axes[1].set_xlabel('Geracao')
        axes[1].set_ylabel('lambda_max medio (nm)')
        axes[1].set_title('lambda_max medio por geracao')
        axes[1].legend()
        _estilizar(axes[1])
        plt.tight_layout()
        plt.savefig(out_dir / 'lambda_max_distribuicao.png', dpi=150)
        plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', default=CAMINHO_BASE,
                        help='Parquet de entrada (default: %(default)s)')
    parser.add_argument('--out', default='data',
                        help='Diretorio de saida (default: %(default)s)')
    parser.add_argument('--geracoes', type=int, default=MAX_GERACOES_SEGURANCA,
                        help='Teto de geracoes (default: %(default)s)')
    parser.add_argument('--workers', type=int, default=MAX_WORKERS,
                        help='Threads para fitness paralelo (default: %(default)s)')
    parser.add_argument('--ckpt-dir', default=str(CHECKPOINT_DIR),
                        help='Diretorio de checkpoints (default: %(default)s)')
    parser.add_argument('--ckpt-freq', type=int, default=CHECKPOINT_FREQ,
                        help='Frequencia de checkpoint em geracoes (default: %(default)s)')
    parser.add_argument('--sem-checkpoint', action='store_true',
                        help='Ignora checkpoints existentes e inicia do zero')
    args = parser.parse_args()

    global MAX_WORKERS, CHECKPOINT_DIR, CHECKPOINT_FREQ
    MAX_WORKERS = args.workers
    CHECKPOINT_DIR = Path(args.ckpt_dir)
    CHECKPOINT_FREQ = args.ckpt_freq
    out_dir = Path(args.out)

    print(f'Backend de fitness : {_BACKEND.upper()}')
    print(f'SA Score           : {"disponivel" if _SA_DISPONIVEL else "indisponivel"}')
    print(f'Workers            : {MAX_WORKERS}')
    print()

    df_base = pd.read_parquet(args.base)
    print(f'Moleculas na base  : {len(df_base):,}')

    canonicosbase_complexo = set(df_base['SMILES_Canonico_Complexo'].dropna())
    canonicosbase_aromatico = set()
    for smi in df_base['smiles'].dropna():
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            canonicosbase_aromatico.add(Chem.MolToSmiles(mol, canonical=True))

    catalogo_bruto = pd.concat(
        [extrair_catalogo_aneis(df_base, 1), extrair_catalogo_aneis(df_base, 2)],
        ignore_index=True,
    )
    catalogo_aneis = (
        catalogo_bruto.drop_duplicates(subset='smiles_modificado').reset_index(drop=True)
    )
    print(f'Aneis unicos       : {len(catalogo_aneis):,}')

    catalogo_pontes = (
        df_base[['ID_Ponte', 'Ponte_Estrutura']]
        .dropna().drop_duplicates().reset_index(drop=True)
    )
    catalogo_pontes = catalogo_pontes[
        catalogo_pontes['Ponte_Estrutura'].str.strip() != '#ERROR!'
    ].reset_index(drop=True)
    catalogo_pontes_lista = catalogo_pontes.to_dict('records')
    print(f'Pontes distintas   : {len(catalogo_pontes_lista):,}')
    print()

    # Checkpoint ou inicio do zero
    _ckpt = None if args.sem_checkpoint else carregar_ultimo_checkpoint()
    if _ckpt is not None:
        historico_por_geracao = _ckpt['historico_por_geracao']
        df_historico_acumulado = _ckpt['df_historico_acumulado']
        df_sementes_atual = _ckpt['df_sementes_atual']
        canonicos_complexo_acum = _ckpt['canonicos_complexo_acum']
        canonicos_aromatico_acum = _ckpt['canonicos_aromatico_acum']
        combinacoes_invalidas_mem = _ckpt['combinacoes_invalidas_mem']
        metricas_geracoes = _ckpt['metricas_geracoes']
        geracao_atual = _ckpt['geracao_atual']
        historico_fitness_sin = _ckpt['historico_fitness_sin']
        print(f'Checkpoint carregado — retomando da geracao {geracao_atual}.')
    else:
        historico_por_geracao = {1: df_base}
        df_historico_acumulado = df_base.copy()
        df_sementes_atual = df_base
        canonicos_complexo_acum = set(canonicosbase_complexo)
        canonicos_aromatico_acum = set(canonicosbase_aromatico)
        combinacoes_invalidas_mem = set()
        metricas_geracoes = []
        geracao_atual = 1
        historico_fitness_sin = []
        print('Iniciando do zero (geracao 1).')

    motivo_parada = None
    _iter = range(geracao_atual, geracao_atual + args.geracoes)
    if _TQDM:
        _iter = _tqdm(_iter, desc='Geracoes', unit='ger')

    prox = geracao_atual
    for geracao_atual in _iter:
        prox = geracao_atual + 1

        df_nova, estat = rodar_uma_geracao(
            df_sementes_atual,
            df_historico_acumulado,
            catalogo_pontes_lista,
            canonicos_complexo_acum,
            canonicos_aromatico_acum,
            numero_geracao=prox,
            n_sondas=N_SONDAS_LOOP,
            semente=SEMENTE_BASE + prox,
            combinacoes_invalidas_conhecidas=combinacoes_invalidas_mem,
        )
        metricas_geracoes.append(estat)

        n_nova = estat['moleculas_novas']
        taxa = estat['taxa_sobrevivencia']
        fit_sin_med = estat.get('fitness_sin_medio', float('nan'))

        print(
            f'Ger. {prox:3d}: {estat["candidatos_gerados"]:5,} cand | '
            f'{n_nova:4,} novas ({taxa:.1%}) | '
            f'fitness_sin medio = {fit_sin_med:.4f} | backend={_BACKEND}'
        )

        if n_nova == 0:
            motivo_parada = 'sem_moleculas_novas'
            break

        canonicos_complexo_acum |= set(df_nova['SMILES_Canonico_Complexo_Candidato'])
        canonicos_aromatico_acum |= set(df_nova['smiles'])
        df_nova_ren = df_nova.rename(columns=MAPA_COLUNAS)
        df_historico_acumulado = pd.concat(
            [df_historico_acumulado, df_nova_ren], ignore_index=True)
        historico_por_geracao[prox] = df_nova

        df_sementes_atual = selecionar_sementes_eht(
            df_nova_ren, col_sin='fitness_sin', limiar=LIMIAR_CORTE)

        if df_sementes_atual.empty:
            motivo_parada = 'sem_sementes'
            break

        if np.isfinite(fit_sin_med):
            historico_fitness_sin.append(fit_sin_med)
        if detectar_estagnacao(historico_fitness_sin):
            motivo_parada = 'estagnacao'
            print(f'\nEstagnacao detectada em Ger. {prox} — loop encerrado.')
            break

        if prox % CHECKPOINT_FREQ == 0:
            arq_ck = salvar_checkpoint(prox, {
                'historico_por_geracao':     historico_por_geracao,
                'df_historico_acumulado':    df_historico_acumulado,
                'df_sementes_atual':         df_sementes_atual,
                'canonicos_complexo_acum':   canonicos_complexo_acum,
                'canonicos_aromatico_acum':  canonicos_aromatico_acum,
                'combinacoes_invalidas_mem': combinacoes_invalidas_mem,
                'metricas_geracoes':         metricas_geracoes,
                'geracao_atual':             prox,
                'historico_fitness_sin':     historico_fitness_sin,
            })
            print(f'  → Checkpoint salvo: {arq_ck.name}')
    else:
        motivo_parada = 'teto_de_seguranca'

    ultima_geracao = prox

    # Resumo
    df_met = pd.DataFrame(metricas_geracoes)
    tot_cand = int(df_met['candidatos_gerados'].sum()) if not df_met.empty else 0
    tot_novas = int(df_met['moleculas_novas'].sum()) if not df_met.empty else 0
    taxa_glob = tot_novas / tot_cand if tot_cand else 0.0
    n_base_len = len(df_base)
    fit_ini = df_met['fitness_medio_geracao'].iloc[0] if len(df_met) > 0 else float('nan')
    fit_fin = df_met['fitness_medio_geracao'].iloc[-1] if len(df_met) > 0 else float('nan')

    print()
    print('=' * 72)
    print(f'RESUMO FINAL — LOOP EVOLUTIVO (backend={_BACKEND.upper()})')
    print('=' * 72)
    print(f'  Base original (Ger. 1):          {n_base_len:,}')
    print(f'  Geracoes novas tentadas:          {len(df_met)}')
    print(f'  Total candidatos gerados:         {tot_cand:,}')
    print(f'  Moleculas novas validadas:        {tot_novas:,}')
    print(f'  Sobrevivencia global:             {taxa_glob:.2%}')
    print(f'  Base final:                       {n_base_len + tot_novas:,}')
    print(f'  Fitness medio (Ger. 2):           {fit_ini:.4f}')
    print(f'  Fitness medio (ultima ger.):      {fit_fin:.4f}')
    print(f'  Variacao de fitness:              {fit_fin - fit_ini:+.4f}')
    print(f'  Motivo da parada:                 {motivo_parada}')
    print('=' * 72)

    # Salvar resultados
    out_dir.mkdir(parents=True, exist_ok=True)
    arq_met = out_dir / 'metricas_geracoes_xtb.parquet'
    df_met.to_parquet(arq_met, index=False)
    print(f'\nMetricas salvas: {arq_met}')

    for num, df_g in historico_por_geracao.items():
        if num == 1:
            continue
        arq = out_dir / f'banco_smiles_geracao_xtb{num}.parquet'
        df_g.to_parquet(arq, index=False)
        print(f'  Ger. {num}: {len(df_g):,} moleculas → {arq.name}')

    if not df_met.empty:
        gerar_plots(df_met, historico_por_geracao, n_base_len, out_dir / 'plots_xtb')
        print(f'  Plots salvos em: {out_dir / "plots_xtb"}')


if __name__ == '__main__':
    main()
