"""토큰화·특징·모델의 공통 조각.

설계 원칙 (계획안 §06):
  - 표현은 RDKit 물성 + 분자 지문. 이 규모에서 GNN 을 밑바닥부터 학습하면
    데이터가 아니라 정규화 싸움이 된다. 먼저 강한 기준선을 세운다.
  - 모든 모델은 '확률 + 구간 + 적용범위 판정' 을 함께 낸다.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem import rdMolDescriptors
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

RDLogger.DisableLog("rdApp.*")

# Morgan 지문 — 2048 bit, radius 2
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# 우리가 쓰는 물성 (RDKit Descriptors 전량은 느리고 결측이 많다)
DESC_NAMES = [
    "MolWt", "LogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds",
    "RingCount", "NumAromaticRings", "FractionCSP3", "NumHeteroatoms",
    "HeavyAtomCount", "NHOHCount", "NOCount", "MolMR", "LabuteASA",
    "BalabanJ", "BertzCT", "Chi0v", "Chi1v", "Kappa1", "Kappa2",
    "MaxPartialCharge", "MinPartialCharge", "MaxAbsPartialCharge",
    "NumSaturatedRings", "NumAliphaticRings", "NumRadicalElectrons",
]

# 🔴 확장 서술자 — RDKit 이 계산 가능한 전량(약 210개). 기본 27개로는 ppbr·lipo·
#    solubility 에서 지고, 이걸 켜면 이긴다(실측 ppbr 8.63→7.85, lipo 0.574→0.529).
#    🔴 파이프라인 전체의 기본값을 바꾸면 21개 엔드포인트를 전부 재검증해야 하므로
#    **아티팩트별 선택**으로 둔다(`desc_set="full"`).
_FULL_FNS = [(n, fn) for n, fn in Descriptors.descList if n not in set(DESC_NAMES)]
FULL_DESC_NAMES = [n for n, _ in _FULL_FNS]

# 아티팩트가 요구하는 서술자 세트 — 서빙에서 features() 에 넘긴다
DESC_SETS = {"base": DESC_NAMES, "full": DESC_NAMES + FULL_DESC_NAMES}

# 🔴 Mordred 1,613 (3D 없이). 확장 RDKit 위에 더하면 lipo 0.5147·solubility 0.7213
#    (GIN 포함 0.4763·0.7086). Mordred 는 일부 분자에서 Error 객체를 내므로 NaN 처리.
_MORDRED_CALC = None


def _mordred():
    global _MORDRED_CALC
    if _MORDRED_CALC is None:
        from mordred import Calculator, descriptors as mdesc
        _MORDRED_CALC = Calculator(mdesc, ignore_3D=True)
    return _MORDRED_CALC


def mordred_row(m) -> list[float]:
    calc = _mordred()
    try:
        vals = calc(m)
    except Exception:  # noqa: BLE001
        return [float("nan")] * len(calc.descriptors)
    out = []
    for v in vals:
        try:
            f = float(v)
            out.append(f if np.isfinite(f) else float("nan"))
        except Exception:  # noqa: BLE001
            out.append(float("nan"))
    return out


def canon(smi: str) -> str | None:
    if not isinstance(smi, str):
        return None
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(m) if m else None


def features(smiles: list[str], desc_set: str = "base") -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(물성 행렬, 지문 행렬, 유효 마스크) 를 돌려준다.

    파싱 실패한 분자는 마스크에서 빠진다 — 조용히 0으로 채우면
    '특징이 전부 0' 이라는 가짜 신호가 학습된다.
    """
    descs, fps, valid = [], [], []
    # 🔴 "mord" = 확장 RDKit + Mordred 1,613 (지문은 따로 붙는다)
    _mord = desc_set == "mord" or desc_set == "full_mord"
    names = DESC_SETS.get("full" if _mord else desc_set, DESC_NAMES)
    for smi in smiles:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if m is None:
            valid.append(False)
            continue
        valid.append(True)
        row = []
        for name in names:
            try:
                fn = getattr(Descriptors, name, None)
                v = fn(m) if fn else float("nan")
            except Exception:  # noqa: BLE001
                v = float("nan")
            row.append(v)
        if _mord:
            row += mordred_row(m)
        descs.append(row)
        mol = _MORGAN.GetFingerprintAsNumPy(m)
        maccs = MACCSkeys.GenMACCSKeys(m)
        fps.append(np.concatenate([mol, np.array(maccs)]))
    if not descs:
        return np.zeros((0, len(names))), np.zeros((0, 2048 + 167)), valid
    return np.asarray(descs, float), np.asarray(fps, float), valid


def assemble(desc: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """물성 + 지문 결합. 물성은 중앙값 대치, 결측 표시 열을 하나 더 둔다."""
    med = np.nanmedian(desc, axis=0) if len(desc) else np.zeros(desc.shape[1])
    med = np.where(np.isfinite(med), med, 0.0)
    miss = np.isnan(desc).sum(1, keepdims=True).astype(float)
    desc = np.where(np.isnan(desc), med, desc)
    # 🔴 RDKit 물성 중 일부가 inf 를 낸다(tox21 실측). StandardScaler 가 거부하므로 막는다.
    desc = np.where(np.isfinite(desc), desc, 0.0)
    # 물성 스케일 편차가 크다 — 트리 모델은 무관하지만 최근접 이웃은 아니다
    return np.hstack([desc, miss, fp])


def scaffold_split(smiles: list[str], frac: float = 0.2, seed: int = 0) -> np.ndarray:
    """Murcko 골격 단위 분할. 같은 골격이 train/test 에 걸치지 않게 한다."""
    from rdkit.Chem.Scaffolds import MurckoScaffold

    groups: dict[str, list[int]] = {}
    for i, smi in enumerate(smiles):
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        key = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else f"__bad_{i}"
        groups.setdefault(key, []).append(i)

    keys = sorted(groups, key=lambda k: -len(groups[k]))
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)  # 같은 크기 그룹의 순서 편향 제거
    keys.sort(key=lambda k: -len(groups[k]))

    n_test = int(len(smiles) * frac)
    test_idx: list[int] = []
    for k in keys:
        if len(test_idx) >= n_test:
            break
        test_idx.extend(groups[k])
    mask = np.zeros(len(smiles), bool)
    mask[test_idx] = True
    return mask


def time_split(dates: pd.Series, frac: float = 0.2) -> np.ndarray:
    """날짜 기반 분할 — 가장 최근 frac 을 테스트로 봉인한다."""
    order = np.argsort(pd.to_datetime(dates).values, kind="stable")
    n_test = max(1, int(len(order) * frac))
    mask = np.zeros(len(dates), bool)
    mask[order[-n_test:]] = True
    return mask


@dataclass
class GateOutput:
    """한 분자에 대한 판정 카드 — 계획안 §06 '출력 형태' 그대로."""
    smiles: str
    endpoints: dict[str, dict] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({"smiles": self.smiles, "endpoints": self.endpoints},
                          indent=1, ensure_ascii=False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_binary(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    out = {"n": int(len(y_true)), "pos": int(y_true.sum())}
    if len(np.unique(y_true)) < 2:
        return {**out, "auprc": float("nan"), "auroc": float("nan")}
    out["auprc"] = float(average_precision_score(y_true, y_score))
    out["auroc"] = float(roc_auc_score(y_true, y_score))
    return out
