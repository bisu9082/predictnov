from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / ".." / "data" / "derived"
OUT = ROOT / ".." / "data" / "derived"
OUT.mkdir(exist_ok=True)

PAPER_AGENTS = {
    "DMMP", "GA", "GB", "GD", "GF", "VX",
    "AC", "CG", "CK", "HD", "HN", "L", "PS",
    "A-230", "A-232", "A-234", "A-242",
}
GLOBAL_DFT = ["homo_ev", "lumo_ev", "mu_ev", "eta_ev", "omega_ev", "softness"]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    return float(np.corrcoef(xr, yr)[0, 1])


def bootstrap_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 20000, seed: int = 7) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[i] = spearman(x[idx], y[idx])
    return spearman(x, y), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def main() -> None:
    raw = pd.read_csv(PUBLIC / "raw_results.csv")
    dft = pd.read_csv(PUBLIC / "dft_results.csv")
    dft = dft[dft["tag"].isin(PAPER_AGENTS)].copy()
    dft["paper_family"] = np.where(dft["tag"].str.startswith("A-"), "Novichok",
                           np.where(dft["family"].eq("d1"), "G-series", "blister/blood"))
    dft = dft.sort_values("tag").reset_index(drop=True)

    X = dft[GLOBAL_DFT].to_numpy(float)
    agents = dft["tag"].to_numpy()
    fam = dft["paper_family"].to_numpy()
    train_mask = fam != "Novichok"
    test_mask = fam == "Novichok"

    mu = X[train_mask].mean(axis=0)
    sd = X[train_mask].std(axis=0, ddof=1)
    Z = (X - mu) / sd
    Ztr = Z[train_mask]

    cov = np.cov(Ztr, rowvar=False)
    inv_cov = np.linalg.pinv(cov)
    md2 = np.einsum("ij,jk,ik->i", Z, inv_cov, Z)

    Xdesign = np.column_stack([np.ones(Ztr.shape[0]), Ztr])
    hmat_inv = np.linalg.pinv(Xdesign.T @ Xdesign)
    Xall = np.column_stack([np.ones(Z.shape[0]), Z])
    leverage = np.einsum("ij,jk,ik->i", Xall, hmat_inv, Xall)
    williams_cutoff = 3 * (len(GLOBAL_DFT) + 1) / Ztr.shape[0]

    U, S, Vt = np.linalg.svd(Ztr - Ztr.mean(axis=0), full_matrices=False)
    load = Vt[:2].T
    scores = (Z - Ztr.mean(axis=0)) @ load
    tr_scores = scores[train_mask]
    score_cov_inv = np.linalg.pinv(np.cov(tr_scores, rowvar=False))
    hotelling_t2 = np.einsum("ij,jk,ik->i", scores, score_cov_inv, scores)
    recon = scores @ load.T + Ztr.mean(axis=0)
    dmodx = np.sqrt(np.mean((Z - recon) ** 2, axis=1))
    hotelling_cut = float(np.percentile(hotelling_t2[train_mask], 95))
    dmodx_cut = float(np.percentile(dmodx[train_mask], 95))

    loao = raw[(raw["rep"].eq("DFT")) & (raw["regime"].eq("LOAO"))].copy()
    loao_mean = loao.groupby("agent", as_index=False)["rmse"].mean()
    dist = []
    for i, zi in enumerate(Z):
        others = np.delete(Z, i, axis=0)
        dist.append(float(np.min(np.linalg.norm(others - zi, axis=1))))
    loao_mean = loao_mean.merge(pd.DataFrame({"agent": agents, "nn_distance_dft": dist}), on="agent")
    rho, rho_low, rho_high = bootstrap_ci(
        loao_mean["nn_distance_dft"].to_numpy(),
        loao_mean["rmse"].to_numpy(),
    )

    calib = raw[(raw["rep"].eq("DFT")) & (raw["regime"].eq("LOAO")) & (~raw["agent"].str.startswith("A-"))]
    test = raw[(raw["rep"].eq("DFT")) & (raw["regime"].eq("LNFO"))]
    calib_abs = calib["rmse"].to_numpy()
    test_abs = test["rmse"].to_numpy()
    n = len(calib_abs)
    alpha = 0.10
    q_index = min(math.ceil((n + 1) * (1 - alpha)) - 1, n - 1)
    q90 = float(np.sort(calib_abs)[q_index])
    conformal_cov90 = float(np.mean(test_abs <= q90))
    gp_cov95 = float(np.mean(test_abs <= 1.96 * test["unc"].to_numpy()))
    gp_cov68 = float(np.mean(test_abs <= test["unc"].to_numpy()))

    diag_rows = []
    for tag, family, md, lev, t2, dx in zip(agents, fam, md2, leverage, hotelling_t2, dmodx):
        diag_rows.append({
            "agent": tag,
            "family": family,
            "mahalanobis_d2": round(float(md), 3),
            "williams_leverage": round(float(lev), 3),
            "outside_williams_hstar": bool(lev > williams_cutoff),
            "hotelling_t2_pc2": round(float(t2), 3),
            "outside_hotelling_train95": bool(t2 > hotelling_cut),
            "dmodx_pc2": round(float(dx), 3),
            "outside_dmodx_train95": bool(dx > dmodx_cut),
        })

    with (OUT / "applicability_domain_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        writer.writeheader()
        writer.writerows(diag_rows)

    summary = [
        ("williams_hstar", williams_cutoff),
        ("hotelling_t2_train95", hotelling_cut),
        ("dmodx_train95", dmodx_cut),
        ("nn_distance_spearman_all17", rho),
        ("nn_distance_spearman_bootstrap_low", rho_low),
        ("nn_distance_spearman_bootstrap_high", rho_high),
        ("loao_accessible_conformal_q90_rmse", q90),
        ("lnfo_novichok_conformal_coverage_at_q90", conformal_cov90),
        ("lnfo_gp_coverage_1sigma", gp_cov68),
        ("lnfo_gp_coverage_196sigma", gp_cov95),
    ]
    pd.DataFrame(summary, columns=["quantity", "value"]).to_csv(OUT / "ad_uq_summary.csv", index=False)

    nov = pd.DataFrame(diag_rows)[pd.DataFrame(diag_rows)["family"].eq("Novichok")]
    print("AD/UQ summary")
    for k, v in summary:
        print(f"{k}: {v:.4g}")
    print(nov.to_string(index=False))


if __name__ == "__main__":
    main()
