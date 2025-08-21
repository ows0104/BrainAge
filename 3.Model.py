# BrainAge 5-fold (StratifiedKFold by age bins) with AutoGluon
# - 목표: 각 폴드의 나이 분포가 전체와 유사하도록 층화(Stratified) 분할
# - "그룹라벨" = 폴드 ID (0~4)
# - 디렉터리 구조 (예, TIME_STR=20250819_031522):
#   ./AutoGluon_BrainAge_CV/20250819_031522/
#       ├─ models/
#       │    ├─ fold_0/
#       │    ├─ fold_1/
#       │    ├─ ...
#       ├─ eval/
#       └─ predictions.csv
# - 표 컬럼: id, 실제나이, 그룹라벨, 예측나이
# - 실행 전: pip install autogluon.tabular

import torch

if torch.cuda.is_available():
    # 사용 가능한 GPU의 총 개수
    gpu_count = torch.cuda.device_count()
    print(f"✅ 사용 가능한 GPU: {gpu_count}개")

    # 각 GPU의 정보 출력
    for i in range(gpu_count):
        print(f"   - GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("❌ 사용 가능한 GPU가 없습니다.")
    
# 사용 가능한 GPU 개수를 자동으로 파악
num_gpus_available = torch.cuda.device_count() if torch.cuda.is_available() else 0

import datetime
from pathlib import Path
import numpy as np
import pandas as pd

# 0) 경로 및 타임스탬프 설정
NPZ_PATH = "./tensor_nested_with_age_structured_grayonly.npz"
TIME_STR = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

BASE_DIR   = Path(f"./AutoGluon_BrainAge_CV/{TIME_STR}")  # 최상위(타임스탬프) 폴더
MODELS_DIR = BASE_DIR / "models"                           # 폴드별 모델 저장
EVAL_DIR   = BASE_DIR / "eval"                             # 평가 산출물 저장
OUT_CSV    = BASE_DIR / "predictions.csv"                  # 최종 예측 CSV

MODELS_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# 1) 데이터 적재 및 기본 전처리
data = np.load(NPZ_PATH, allow_pickle=True)

# Feature 결합: GrayVol, ThickAvg, SurfArea, FoldIndex, Subcortical
X = np.concatenate(
    [data["GrayVol"], data["ThickAvg"], data["SurfArea"], data["FoldIndex"], data["Subcortical"]],
    axis=1
)

cort = data["Cortical_ROIs"]
subc = data["Subcortical_ROIs"]
feature_names = (
    [f"GrayVol_{r}"    for r in cort] +
    [f"ThickAvg_{r}"   for r in cort] +
    [f"SurfArea_{r}"   for r in cort] +
    [f"FoldIndex_{r}"  for r in cort] +
    [f"Subcortical_{r}" for r in subc]
)

df = pd.DataFrame(X, columns=feature_names)
df["Age"] = pd.to_numeric(pd.Series(data["Age"]), errors="coerce")
df["PatientID"] = pd.Series(data["PatientIDs"]).astype(str)

# (선택) temporalpole feature 제거
tmp_cols = [c for c in df.columns if "temporalpole" in c]
if tmp_cols:
    df.drop(columns=tmp_cols, inplace=True)

# 결측치 제거
df_clean = df.dropna(axis=0).copy()

# 2) StratifiedKFold를 위한 연령 층화 라벨(결정적): q=10 분위 이산화
#    (동일 입력 → 항상 같은 라벨, 난수 미사용)
AGE_STRATA_Q = 10
age_bins = pd.qcut(df_clean["Age"], q=AGE_STRATA_Q, labels=False, duplicates="drop")

# 3) StratifiedKFold로 5-fold 라벨 생성 (shuffle=True, random_state=42 → 재현성 보장)
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_id = np.full(len(df_clean), -1, dtype=int)
for k, (_, val_idx) in enumerate(skf.split(df_clean, age_bins)):
    fold_id[val_idx] = k
df_clean["Fold"] = fold_id
assert (df_clean["Fold"] >= 0).all(), "Fold 할당 실패가 있습니다."

# 4) AutoGluon 학습/예측
from autogluon.tabular import TabularDataset, TabularPredictor

feature_cols = [c for c in df_clean.columns if c not in ["Age", "PatientID", "Fold"]]
all_fold_results = []

for k in sorted(df_clean["Fold"].unique()):
    train_df = df_clean[df_clean["Fold"] != k].copy()
    test_df  = df_clean[df_clean["Fold"] == k].copy()

    train_ag = train_df[feature_cols + ["Age"]]
    test_X   = test_df[feature_cols]

    fold_path = MODELS_DIR / f"fold_{k}"
    i = 1
    final_fold_path = fold_path
    while final_fold_path.exists():
        final_fold_path = MODELS_DIR / f"fold_{k}_{i}"
        i += 1
    final_fold_path.mkdir(parents=True, exist_ok=True)

    predictor = TabularPredictor(
        label="Age",
        problem_type="regression",
        path=str(final_fold_path),
        eval_metric="rmse",
    )
    predictor.fit(
        train_data=TabularDataset(train_ag),
        presets="best_quality",
        time_limit=3600,
        # 모델 내부 시드(재현성)
        ag_args_fit={
            # 👈 변수를 사용해 감지된 모든 GPU를 할당
            "num_gpus": num_gpus_available,
            "random_seed": 42
        },
        ag_args_ensemble={"model_random_seed": 42} # 배깅/스태킹 시드(재현성)
        # num_gpus/num_cpus는 버전별 미지원 가능 → 안전하게 생략
    )

    preds = predictor.predict(TabularDataset(test_X))

    fold_res = pd.DataFrame({
        "id":        test_df["PatientID"].values,
        "실제나이":   np.round(test_df["Age"].values, 3),
        "그룹라벨":   np.full(len(test_df), k, dtype=int),  # ← 폴드 ID를 그룹라벨로 사용
        "예측나이":   np.round(preds.values, 3),
    }, index=test_df.index)
    all_fold_results.append(fold_res)

# 5) 결과 병합 및 저장
out_df = pd.concat(all_fold_results).sort_index()
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

print(out_df.head())
print(f"Saved base dir: {BASE_DIR}")
print(f"Saved predictions: {OUT_CSV}")

# =========================
# 이하: 평가 스크립트 (EVAL_DIR 사용)
# =========================
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.linear_model import LinearRegression

PRED_PATH = OUT_CSV

# 로드 & 점검
df_eval = pd.read_csv(PRED_PATH, encoding="utf-8-sig")
required = {"id", "실제나이", "그룹라벨", "예측나이"}
missing = required - set(df_eval.columns)
assert not missing, f"필수 컬럼 누락: {missing}"

df_eval["실제나이"] = pd.to_numeric(df_eval["실제나이"], errors="coerce")
df_eval["예측나이"] = pd.to_numeric(df_eval["예측나이"], errors="coerce")
df_eval["그룹라벨"] = pd.to_numeric(df_eval["그룹라벨"], errors="coerce").astype("Int64")

df_eval = df_eval.dropna(subset=["실제나이", "예측나이", "그룹라벨"]).copy()
y_true = df_eval["실제나이"].values
y_pred = df_eval["예측나이"].values
groups = df_eval["그룹라벨"].astype(int).values

# 지표 함수
def metrics_dict(y, p):
    out = {}
    out["RMSE"]   = float(mean_squared_error(y, p, squared=False))
    out["MAE"]    = float(mean_absolute_error(y, p))
    out["MedAE"]  = float(median_absolute_error(y, p))
    out["R2"]     = float(r2_score(y, p))
    out["Bias"]   = float(np.mean(p - y))
    out["MAPE"]   = float(np.mean(np.abs((p - y) / np.clip(y, 1e-8, None))) * 100.0)
    out["Pearson_r"]  = float(np.corrcoef(y, p)[0, 1])
    out["Spearman_r"] = float(pd.Series(y).corr(pd.Series(p), method="spearman"))
    return out

def to_frame_single(d, prefix=""):
    return pd.DataFrame({f"{prefix}{k}": [v] for k, v in d.items()})

# 전역 지표(보정 전/후)
global_raw = metrics_dict(y_true, y_pred)
lr = LinearRegression()
lr.fit(y_true.reshape(-1, 1), y_pred)
a = float(lr.coef_[0]); b = float(lr.intercept_)
if abs(a) < 1e-8:
    y_pred_corr = y_pred.copy()
    a_note = "a≈0으로 보정 생략"
else:
    y_pred_corr = (y_pred - b) / a
    a_note = f"a={a:.6f}, b={b:.6f}"
global_cal = metrics_dict(y_true, y_pred_corr)

# 그룹별 지표(폴드별)
rows_group = []
for k in sorted(np.unique(groups)):
    m = groups == k
    d_raw = metrics_dict(y_true[m], y_pred[m])
    d_cal = metrics_dict(y_true[m], y_pred_corr[m])
    row = {"그룹라벨": k, **{f"raw_{x}": d_raw[x] for x in d_raw}, **{f"cal_{x}": d_cal[x] for x in d_cal}}
    rows_group.append(row)
by_group_df = pd.DataFrame(rows_group)

# 실제나이 기준 분위(진단용; 층화는 fold 생성에만 사용됨)
df_bins = df_eval.copy()
df_bins["age_bin"] = pd.qcut(df_bins["실제나이"], q=10, duplicates="drop")
rows_bin = []
for bcat, df_b in df_bins.groupby("age_bin", observed=True):
    yb = df_b["실제나이"].values
    pb = df_b["예측나이"].values
    pb_corr = (pb - b) / a if abs(a) >= 1e-8 else pb
    d_raw = metrics_dict(yb, pb); d_cal = metrics_dict(yb, pb_corr)
    rows_bin.append({
        "age_bin": str(bcat),
        **{f"raw_{k}": v for k, v in d_raw.items()},
        **{f"cal_{k}": v for k, v in d_cal.items()},
        "n": len(df_b),
        "age_min": float(np.min(yb)),
        "age_max": float(np.max(yb)),
        "age_mean": float(np.mean(yb)),
    })
by_bin_df = pd.DataFrame(rows_bin)

# 저장
global_path = EVAL_DIR / "metrics_global.csv"
group_path  = EVAL_DIR / "metrics_by_group.csv"
bin_path    = EVAL_DIR / "metrics_by_age_bin.csv"

pd.concat([to_frame_single(global_raw, "raw_"), to_frame_single(global_cal, "cal_")], axis=1)\
  .assign(calibration_note=a_note)\
  .to_csv(global_path, index=False, encoding="utf-8-sig")
by_group_df.to_csv(group_path, index=False, encoding="utf-8-sig")
by_bin_df.to_csv(bin_path, index=False, encoding="utf-8-sig")

# 플롯
import matplotlib.pyplot as plt
minv, maxv = np.min(y_true), np.max(y_true)

plt.figure(figsize=(6,6))
plt.scatter(y_true, y_pred, s=10, alpha=0.6)
plt.plot([minv, maxv], [minv, maxv])
plt.xlabel("Actual Age"); plt.ylabel("Predicted Age"); plt.title("Parity Plot (raw)")
plt.tight_layout(); plt.savefig(EVAL_DIR / "plot_parity_raw.png", dpi=160); plt.close()

plt.figure(figsize=(6,6))
plt.scatter(y_true, y_pred_corr, s=10, alpha=0.6)
plt.plot([minv, maxv], [minv, maxv])
plt.xlabel("Actual Age"); plt.ylabel("Predicted Age (Calibrated)"); plt.title("Parity Plot (calibrated)")
plt.tight_layout(); plt.savefig(EVAL_DIR / "plot_parity_calibrated.png", dpi=160); plt.close()

res_raw = y_pred - y_true
plt.figure(figsize=(7,4))
plt.scatter(y_true, res_raw, s=8, alpha=0.5); plt.axhline(0.0)
plt.xlabel("Actual Age"); plt.ylabel("Residual (raw)"); plt.title("Residual vs Age (raw)")
plt.tight_layout(); plt.savefig(EVAL_DIR / "plot_residual_vs_age_raw.png", dpi=160); plt.close()

res_cal = y_pred_corr - y_true
plt.figure(figsize=(7,4))
plt.scatter(y_true, res_cal, s=8, alpha=0.5); plt.axhline(0.0)
plt.xlabel("Actual Age"); plt.ylabel("Residual (calibrated)"); plt.title("Residual vs Age (calibrated)")
plt.tight_layout(); plt.savefig(EVAL_DIR / "plot_residual_vs_age_calibrated.png", dpi=160); plt.close()

plt.figure(figsize=(6,4))
plt.hist(res_raw, bins=40, alpha=0.9)
plt.xlabel("Residual (raw)"); plt.ylabel("Count"); plt.title("Error Histogram (raw)")
plt.tight_layout(); plt.savefig(EVAL_DIR / "plot_error_hist_raw.png", dpi=160); plt.close()

plt.figure(figsize=(6,4))
plt.hist(res_cal, bins=40, alpha=0.9)
plt.xlabel("Residual (calibrated)"); plt.ylabel("Count"); plt.title("Error Histogram (calibrated)")
plt.tight_layout(); plt.savefig(EVAL_DIR / "plot_error_hist_calibrated.png", dpi=160); plt.close()

print(f"[저장 완료] predictions: {OUT_CSV}")
print(f"[저장 완료] eval dir: {EVAL_DIR}")