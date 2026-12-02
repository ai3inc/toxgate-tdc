"""dgl 없이 GIN 사전학습 임베딩 — **한 번에 배치** 로 계산 (같은 가중치, 같은 수식).

## 왜 이걸 쓰나 (실측)

torch 2.1.1 은 B300(sm_103) 을 지원하지 않아 GPU 를 못 쓴다(경고만 찍고 CPU 로 떨어짐).
게다가 dgl 경로는 **분자 하나씩** Python 루프로 5층 message passing 을 돌아서
972 분자에 1시간 넘게 걸렸다(느려서 죽은 줄 알았다 — `ps` 가 없는 이미지라 더 헷갈렸다).

여기서는 dgl GIN 의 **정확한 수식** 을 밀집 텐서로 한 번에 계산한다:

    h0 = emb_atom(atomic_number) + emb_chirality(chirality_type)
    매 층 l:
        e_uv = emb_bond(bond_type) + emb_dir(bond_direction)
        m_uv = h_l[u] + e_uv                      # fn.u_add_e
        agg[v] = Σ_{u→v} m_uv                     # fn.sum
        h_{l+1} = relu(bn(MLP(agg)))               # MLP = Linear(300→600)·ReLU·Linear(600→300)
    JK='last' → 최종층 출력.  dropout 은 eval 이라 항등.

임베딩 평균(mean pooling) 은 기존 코드와 동일하게 분자별 노드 평균을 쓴다.

## 검증

`--parity` 로 dgl `load_pretrained` 출력과 **상대오차** 를 비교한다(1e-5 이하면 동일).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

DGL_DIR = os.environ.get("DGL_DIR", "/root/.dgl")
KINDS = ["gin_supervised_masking", "gin_supervised_contextpred",
         "gin_supervised_infomax", "gin_supervised_edgepred"]

_WEIGHTS: dict[str, dict] = {}


def load_weights(kind: str) -> dict:
    if kind not in _WEIGHTS:
        ck = torch.load(os.path.join(DGL_DIR, f"{kind}.pth"),
                         map_location="cpu", weights_only=False)
        for k in ("model_state_dict", "model", "state_dict"):
            if k in ck and isinstance(ck[k], dict):
                ck = ck[k]
                break
        _WEIGHTS[kind] = {k: v.float() for k, v in ck.items()}
    return _WEIGHTS[kind]


def _bn_params(w, p):
    """BatchNorm1d(eval) 를 직접 계산하기 위한 (w,b,mean,var,eps)."""
    return (w[f"{p}.weight"], w[f"{p}.bias"],
            w[f"{p}.running_mean"], w[f"{p}.running_var"], 1e-5)


def build_batch(smiles: list[str]):
    """분자 목록 → (노드/엣지 밀집 텐서, 분자별 노드 인덱스).

    🔴 dgl 에 의존하지 않는다. dgl 은 `torchdata.datapipes`·graphbolt C++ 라이브러리
    때문에 최신 torch(B300, torch 2.15)에서 import 자체가 안 된다. 피처라이저가
    하는 일은 아래 세 줄이 전부다(dgllife featurizers 소스 확인):
      - atomic_number = 원소번호를 1..118 목록에서 찾은 인덱스
      - chirality_type = ChiralType 목록 인덱스
      - bond_type/bond_direction_type = BondType / BondDir 목록 인덱스 (양방향 2줄)
    self-loop 는 bond_type=4(=len(bond_types)), direction=0 으로 노드마다 1개.
    엣지 순서도 dgl 과 같게 맞춘다: 본드별 [정방향, 역방향] 교차, 그 뒤 self-loop.
    """
    from rdkit import Chem

    ATOM_TYPES = list(range(1, 119))
    CHIRAL = [Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
              Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
              Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
              Chem.rdchem.ChiralType.CHI_OTHER]
    BOND_TYPES = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
                  Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
    BOND_DIRS = [Chem.rdchem.BondDir.NONE, Chem.rdchem.BondDir.ENDUPRIGHT,
                 Chem.rdchem.BondDir.ENDDOWNRIGHT]
    SL_TYPE = len(BOND_TYPES)

    A, C, BT, BD, SRC, DST, OWNER = [], [], [], [], [], [], []
    noff = 0
    keep = []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        try:
            n = m.GetNumAtoms()
            if n == 0:
                continue
            an, ch = [], []
            for ai in range(n):
                at = m.GetAtomWithIdx(ai)
                an.append(ATOM_TYPES.index(at.GetAtomicNum()))
                ch.append(CHIRAL.index(at.GetChiralTag()))
            src, dst, bt, bd = [], [], [], []
            for bi in range(m.GetNumBonds()):
                b = m.GetBondWithIdx(bi)
                t = BOND_TYPES.index(b.GetBondType())
                d = BOND_DIRS.index(b.GetBondDir())
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                # dgl 은 본드마다 [u→v, v→u] 두 줄을 넣는다
                src.extend([u, v]); dst.extend([v, u])
                bt.extend([t, t]); bd.extend([d, d])
            # self-loop: 노드마다 1줄 (자기 자신)
            for ai in range(n):
                src.append(ai); dst.append(ai)
                bt.append(SL_TYPE); bd.append(0)

            A.append(torch.tensor(an, dtype=torch.long))
            C.append(torch.tensor(ch, dtype=torch.long))
            BT.append(torch.tensor(bt, dtype=torch.long))
            BD.append(torch.tensor(bd, dtype=torch.long))
            SRC.append(torch.tensor(src, dtype=torch.long) + noff)
            DST.append(torch.tensor(dst, dtype=torch.long) + noff)
            OWNER.append(torch.full((n,), i, dtype=torch.long))
            noff += n
            keep.append(i)
        except Exception:  # noqa: BLE001  — 이 분자는 0 벡터로 남긴다
            continue
    if not A:
        raise SystemExit("유효 분자 0")
    flat = lambda xs: torch.cat(xs).long()  # noqa: E731
    return {
        "atomic_number": flat(A), "chirality_type": flat(C),
        "bond_type": flat(BT), "bond_direction_type": flat(BD),
        "src": flat(SRC), "dst": flat(DST), "owner": flat(OWNER),
        "n_nodes": noff, "n_mols": len(smiles), "keep": keep,
    }


def gin_embed_batch(smiles: list[str], kind: str) -> np.ndarray:
    """분자별 GIN 임베딩(300차원). 실패 분자는 0 벡터."""
    w = load_weights(kind)
    b = build_batch(smiles)
    N, D = b["n_nodes"], 300

    with torch.no_grad():
        h = (torch.nn.functional.embedding(b["atomic_number"], w["node_embeddings.0.weight"])
             + torch.nn.functional.embedding(b["chirality_type"], w["node_embeddings.1.weight"]))
        e = (torch.nn.functional.embedding(b["bond_type"], w["gnn_layers.0.edge_embeddings.0.weight"])
             + torch.nn.functional.embedding(b["bond_direction_type"], w["gnn_layers.0.edge_embeddings.1.weight"]))
        src, dst = b["src"], b["dst"]
        n_layers = len({k.split(".")[1] for k in w if k.startswith("gnn_layers.")})

        for l in range(n_layers):
            p = f"gnn_layers.{l}"
            if l > 0:
                e = (torch.nn.functional.embedding(b["bond_type"], w[f"{p}.edge_embeddings.0.weight"])
                     + torch.nn.functional.embedding(b["bond_direction_type"], w[f"{p}.edge_embeddings.1.weight"]))
            msg = h[src] + e                                  # fn.u_add_e
            agg = torch.zeros(N, D).index_add_(0, dst, msg)     # fn.sum
            z = agg @ w[f"{p}.mlp.0.weight"].T + w[f"{p}.mlp.0.bias"]
            z = torch.relu(z)
            z = z @ w[f"{p}.mlp.2.weight"].T + w[f"{p}.mlp.2.bias"]
            # BatchNorm1d eval: (z-mean)/sqrt(var+eps)*gamma+beta
            gw, gb, rm, rv, eps = _bn_params(w, f"{p}.bn")
            z = (z - rm) / torch.sqrt(rv + eps) * gw + gb
            # 🔴 마지막 층은 activation=None 이다. 모든 층에 ReLU 를 걸면
            #    층4 출력이 틀어져 임베딩이 조용히 달라진다(실측 max_rel_err 0.88).
            h = torch.relu(z) if l < n_layers - 1 else z

        # mean pooling (분자별). 노드가 없는(=실패한) 분자는 cnt 0 → 0 벡터로 남는다.
        sums = torch.zeros(b["n_mols"], D).index_add_(0, b["owner"], h)
        cnt = torch.zeros(b["n_mols"]).index_add_(0, b["owner"],
                                                  torch.ones(N))
        out = (sums / cnt.clamp(min=1).unsqueeze(1)).numpy()

    # 🔴 out 은 이미 (분자 수, D) 전체 크기다. keep 으로 다시 색인하면 shape 이 줄어
    #    broadcast 오류가 난다(clintox 실측). 실패 분자는 위에서 0 으로 남는다.
    return out


def gin_feats_all(smiles: list[str]) -> np.ndarray:
    """4종 GIN 임베딩 연결 → (N, 1200)."""
    return np.concatenate([gin_embed_batch(smiles, k) for k in KINDS], axis=1)


if __name__ == "__main__":
    import sys
    if "--parity" in sys.argv:
        import patch_gin_all  # noqa: F401
        from dgllife.model import load_pretrained
        from dgllife.utils import (PretrainAtomFeaturizer, PretrainBondFeaturizer,
                                   mol_to_bigraph)
        from rdkit import Chem
        S = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O",
             "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]
        af, bf = PretrainAtomFeaturizer(), PretrainBondFeaturizer()
        for kind in KINDS:
            mine = gin_embed_batch(S, kind)
            m = load_pretrained(kind).eval()
            ref = []
            with torch.no_grad():
                for s in S:
                    g = mol_to_bigraph(Chem.MolFromSmiles(s), add_self_loop=True,
                                       node_featurizer=af, edge_featurizer=bf)
                    emb = m(g, [g.ndata[k] for k in g.ndata], [g.edata[k] for k in g.edata])
                    ref.append(emb.mean(0).detach().cpu().numpy())
            ref = np.stack(ref)
            err = np.abs(mine - ref).max() / (np.abs(ref).max() + 1e-12)
            print(f"{kind:32s} shape={mine.shape} max_rel_err={err:.3e} "
                  f"allclose={np.allclose(mine, ref, atol=1e-4)}")
