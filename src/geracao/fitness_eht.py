"""Backend de fitness EHT/xTB/tblite para geração molecular UV-Vis.

Detecta automaticamente o melhor backend disponível:
    GFN2-xTB (xtb-python 22.1) → GFN2-xTB (tblite) → Extended Hückel (rdEHTTools)

Funções públicas:
    get_backend() → str
    calcular_fitness_eht(smiles, periodo, fase) → dict | None
    calcular_fitness_lote(smiles_list, max_workers, periodo, fase) → list[dict | None]

Constante:
    FALLBACK_FIT — dict com fitness_sin=0.0 e fitness=0.0 para usar quando
                   calcular_fitness_eht retorna None mas o SMILES era válido.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

_BOHR = 1.8897259886
_HARTREE_EV = 27.21138602

# ── Detecção de backend ───────────────────────────────────────────────────────
_BACKEND: str = "eht"

try:
    from xtb.interface import Calculator as _XtbCalc, Param as _XtbParam
    from xtb.libxtb import VERBOSITY_MUTED as _XTB_MUTED
    _BACKEND = "xtb"
except ImportError:
    pass

if _BACKEND == "eht":
    try:
        import tblite.interface as _tblite
        _BACKEND = "tblite"
    except ImportError:
        pass

if _BACKEND == "eht":
    from rdkit.Chem import rdEHTTools as _rdEHT


def get_backend() -> str:
    """Retorna o nome do backend ativo: 'xtb', 'tblite' ou 'eht'."""
    return _BACKEND


# ── Fallback para fitness inválido ────────────────────────────────────────────
FALLBACK_FIT: dict = {
    "homo_ev": None, "lumo_ev": None, "gap_ev": None,
    "lambda_max_nm": None, "fitness_sin": 0.0, "fitness": 0.0,
}


# ── Geometria 3D ──────────────────────────────────────────────────────────────
def _geometria_3d(smiles: str):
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
def _homo_lumo_xtb(mol3d) -> tuple[float, float, float] | None:
    try:
        numbers   = np.array([a.GetAtomicNum() for a in mol3d.GetAtoms()])
        positions = mol3d.GetConformer().GetPositions() * _BOHR
        charge    = Chem.GetFormalCharge(mol3d)
        calc = _XtbCalc(_XtbParam.GFN2xTB, numbers, positions, charge=charge)
        calc.set_verbosity(_XTB_MUTED)
        res  = calc.singlepoint()
        eigs = np.array(res.get_orbital_eigenvalues())
        occ  = np.array(res.get_orbital_occupations())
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


def _homo_lumo_tblite(mol3d) -> tuple[float, float, float] | None:
    try:
        numbers   = np.array([a.GetAtomicNum() for a in mol3d.GetAtoms()])
        positions = mol3d.GetConformer().GetPositions() * _BOHR
        charge    = Chem.GetFormalCharge(mol3d)
        calc = _tblite.Calculator("GFN2-xTB", numbers, positions, charge=charge)
        res  = calc.singlepoint()
        eigs = np.array(res.get("orbital-energies"))
        occ  = np.array(res.get("orbital-occupations"))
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


def _homo_lumo_eht(mol3d) -> tuple[float, float, float] | None:
    ok, res = _rdEHT.RunMol(mol3d)
    if not ok or res is None:
        return None
    orbs  = np.array(list(res.GetOrbitalEnergies()))
    n_occ = res.numElectrons // 2
    if n_occ == 0 or n_occ >= len(orbs):
        return None
    homo = float(orbs[n_occ - 1])
    lumo = float(orbs[n_occ])
    return homo, lumo, lumo - homo


_HOMO_LUMO_FN = {
    "xtb":    _homo_lumo_xtb,
    "tblite": _homo_lumo_tblite,
    "eht":    _homo_lumo_eht,
}


# ── Fitness público ───────────────────────────────────────────────────────────
def calcular_fitness_eht(
    smiles: str,
    periodo: float = 2.5,
    fase: float = 1.75,
) -> dict | None:
    """Fitness = sin(2π(gap − fase) / periodo).

    Retorna None em falha completa (valência, geometria, convergência, gap ≤ 0).
    Use FALLBACK_FIT quando precisar de um dict mesmo em caso de falha.
    """
    mol_check = Chem.MolFromSmiles(smiles)
    if mol_check is None:
        return None
    try:
        Chem.SanitizeMol(mol_check)
    except Exception:
        return None

    mol3d = _geometria_3d(smiles)
    if mol3d is None:
        return None

    resultado = _HOMO_LUMO_FN[_BACKEND](mol3d)
    if resultado is None:
        return None

    homo, lumo, gap = resultado
    if gap <= 0.05:
        return None

    lambda_max  = 1240.0 / gap
    fitness_sin = float(np.sin(2.0 * math.pi * (gap - fase) / periodo))
    fitness     = max(0.0, fitness_sin)

    return {
        "homo_ev":       round(homo,        3),
        "lumo_ev":       round(lumo,        3),
        "gap_ev":        round(gap,         3),
        "lambda_max_nm": round(lambda_max,  1),
        "fitness_sin":   round(fitness_sin, 4),
        "fitness":       round(fitness,     4),
    }


def calcular_fitness_lote(
    smiles_list: list[str],
    max_workers: int = 4,
    periodo: float = 2.5,
    fase: float = 1.75,
) -> list[dict | None]:
    """Avalia fitness de uma lista de SMILES em paralelo (ThreadPoolExecutor)."""
    import sys
    fn = lambda s: calcular_fitness_eht(s, periodo=periodo, fase=fase)
    total = len(smiles_list)
    resultados = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, res in enumerate(ex.map(fn, smiles_list), 1):
            resultados.append(res)
            print(f"\r  {_BACKEND.upper()} {i}/{total} ({i/total:.1%})", end="", flush=True)
    print()
    return resultados
