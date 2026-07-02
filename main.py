import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
import os

warnings.filterwarnings("ignore")
plt.switch_backend('Agg')

from sklearn.model_selection import (
    train_test_split, GridSearchCV, KFold, cross_val_score
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

# ====================== 1. 全局基础配置 ======================
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
RANDOM_SEED = 42
CV_FOLD_NUM = 5
print("========== 程序启动：乘用车销量预测建模流程 ==========\n")

# ====================== 2. 加载全部四份数据集并基础探查EDA ======================
print("步骤1：读取原始全部数据集，查看基础信息")
df_sales = pd.read_csv("D:/ML_Sales_CourseDesign/train_sales_data.csv")
df_search = pd.read_csv("D:/ML_Sales_CourseDesign/train_search_data.csv")
df_comment = pd.read_csv("D:/ML_Sales_CourseDesign/train_user_reply_data.csv")
df_test_raw = pd.read_csv("D:/ML_Sales_CourseDesign/evaluation_public.csv")

print(f"销量训练集尺寸：{df_sales.shape[0]}行 {df_sales.shape[1]}列")
print(f"搜索热度数据集尺寸：{df_search.shape[0]}行 {df_search.shape[1]}列")
print(f"用户评论数据集尺寸：{df_comment.shape[0]}行 {df_comment.shape[1]}列")
print(f"待预测测试集尺寸：{df_test_raw.shape[0]}行 {df_test_raw.shape[1]}列")
print("\n销量训练集前5行样例：")
print(df_sales.head())
print("\n销量字段数据类型：")
print(df_sales.dtypes)
print("\n训练集缺失值统计：")
missing_count = pd.concat([
    df_sales.isnull().sum(),
    df_search.isnull().sum(),
    df_comment.isnull().sum()
], axis=1)
missing_count.columns = ["销量表缺失", "搜索表缺失", "评论表缺失"]
print(missing_count[missing_count.sum(axis=1) > 0])
print("\n销量数值描述统计：")
print(df_sales["salesVolume"].describe())

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df_sales["salesVolume"], bins=50, color="#2E86AB")
plt.title("月度销量整体分布直方图")
plt.xlabel("单月销量")
plt.ylabel("样本数量")

plt.subplot(1, 2, 2)
sns.boxplot(y=df_sales["salesVolume"], color="#A23B72")
plt.title("销量箱线图（识别极端异常样本）")
plt.savefig("01_销量分布与异常图.png", dpi=300, bbox_inches="tight")
plt.close()
plt.show()

# ====================== 3. 多表关联融合、缺失值填充、异常值过滤 ======================
print("\n步骤2：多表合并、缺失值填充、过滤极端销量异常样本")
merge_key_list = ["province", "adcode", "model", "regYear", "regMonth"]
df_train_merge = pd.merge(df_sales, df_search, on=merge_key_list, how="left")
df_train_merge = pd.merge(df_train_merge, df_comment, on=["model", "regYear", "regMonth"], how="left")

df_train_merge.fillna(0, inplace=True)
df_test_raw.fillna(0, inplace=True)

Q1 = df_train_merge["salesVolume"].quantile(0.25)
Q3 = df_train_merge["salesVolume"].quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 3 * IQR
upper_limit = Q3 + 3 * IQR
df_train_clean = df_train_merge[(df_train_merge["salesVolume"] >= lower_limit) & (df_train_merge["salesVolume"] <= upper_limit)]
print(f"原始训练样本：{df_train_merge.shape[0]}条，剔除异常后：{df_train_clean.shape[0]}条，剔除异常量：{df_train_merge.shape[0] - df_train_clean.shape[0]}")

# ====================== 4. 类别特征编码、划分特征与标签 ======================
print("\n步骤3：文本类别特征LabelEncoder编码，拆分特征与预测标签")
category_columns_train = ["province", "model", "bodyType"]
# 测试集不做编码，不存在对应字段
train_cat_temp = df_train_clean[category_columns_train].copy()

le_prov = LabelEncoder()
df_train_clean["province"] = le_prov.fit_transform(train_cat_temp["province"])

le_model = LabelEncoder()
df_train_clean["model"] = le_model.fit_transform(train_cat_temp["model"])

le_body = LabelEncoder()
df_train_clean["bodyType"] = le_body.fit_transform(train_cat_temp["bodyType"])

drop_feature_cols = merge_key_list
X_all = df_train_clean.drop(columns=drop_feature_cols + ["salesVolume"])
y_all = df_train_clean["salesVolume"]

# 修复：删除测试集列增加errors="ignore"，不存在字段不报错
drop_list = ["id"] + drop_feature_cols
X_test_raw_temp = df_test_raw.drop(columns=drop_list, errors="ignore")
train_all_cols = list(X_all.columns)
# 自动补齐所有训练集特征，缺失填充0
for col in train_all_cols:
    if col not in X_test_raw_temp.columns:
        X_test_raw_temp[col] = 0
X_test_all = X_test_raw_temp[train_all_cols].copy()

X_train, X_val, y_train, y_val = train_test_split(X_all, y_all, test_size=0.2, random_state=RANDOM_SEED, shuffle=True)
print(f"本地训练子集：{X_train.shape[0]}行，验证子集：{X_val.shape[0]}行")
print(f"训练集特征列：{list(X_all.columns)}")
print(f"测试集特征列：{list(X_test_all.columns)}")

plt.figure(figsize=(13, 10))
corr_matrix = X_all.iloc[:, :12].corr()
sns.heatmap(corr_matrix, annot=False, cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("训练集特征相关性热力图（前12维特征）")
plt.savefig("02_特征相关性热力图.png", dpi=300, bbox_inches="tight")
plt.close()
plt.show()

# ====================== 5. 随机森林 ======================
print("\n步骤4：随机森林回归模型训练、网格寻优、交叉验证评估")
cv_mean_mse_rf = "未计算(加载缓存)"
if os.path.exists("rf_best_model.pkl") and os.path.exists("rf_temp_data.pkl"):
    print("===== 检测到已训练完成的随机森林模型，直接加载，跳过网格搜索 =====")
    rf_best_model = joblib.load("rf_best_model.pkl")
    y_pred_rf_val, X_train, X_val, y_train, y_val = joblib.load("rf_temp_data.pkl")
    mse_rf = mean_squared_error(y_val, y_pred_rf_val)
    mae_rf = mean_absolute_error(y_val, y_pred_rf_val)
    r2_rf = r2_score(y_val, y_pred_rf_val)
    print(f"随机森林验证集MSE：{mse_rf:.2f}")
    print(f"随机森林验证集MAE：{mae_rf:.2f}")
    print(f"随机森林验证集R²决定系数：{r2_rf:.4f}")
else:
    rf_param_grid = {"n_estimators": [60, 100, 140], "max_depth": [10, 15, 20], "min_samples_split": [2, 4]}
    rf_base_model = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=1)
    grid_search_rf = GridSearchCV(estimator=rf_base_model, param_grid=rf_param_grid, cv=KFold(n_splits=CV_FOLD_NUM, shuffle=True, random_state=RANDOM_SEED), scoring="neg_mean_squared_error", n_jobs=1)
    grid_search_rf.fit(X_train, y_train)
    rf_best_model = grid_search_rf.best_estimator_
    print(f"随机森林最优超参数组合：{grid_search_rf.best_params_}")

    y_pred_rf_val = rf_best_model.predict(X_val)
    mse_rf = mean_squared_error(y_val, y_pred_rf_val)
    mae_rf = mean_absolute_error(y_val, y_pred_rf_val)
    r2_rf = r2_score(y_val, y_pred_rf_val)
    print(f"随机森林验证集MSE：{mse_rf:.2f}")
    print(f"随机森林验证集MAE：{mae_rf:.2f}")
    print(f"随机森林验证集R²决定系数：{r2_rf:.4f}")

    cv_score_rf = cross_val_score(rf_best_model, X_train, y_train, cv=CV_FOLD_NUM, scoring="neg_mean_squared_error", n_jobs=1)
    cv_mean_mse_rf = np.mean(-cv_score_rf)
    print(f"随机森林5折交叉验证平均MSE：{cv_mean_mse_rf:.2f}")

    joblib.dump(rf_best_model, "rf_best_model.pkl")
    joblib.dump([y_pred_rf_val, X_train, X_val, y_train, y_val], "rf_temp_data.pkl")
    print("随机森林模型已缓存保存，下次运行自动加载，无需重跑网格搜索")

rf_import_df = pd.DataFrame({"feature_name": X_all.columns, "importance_value": rf_best_model.feature_importances_}).sort_values("importance_value", ascending=False).head(10)
plt.figure(figsize=(10, 6))
sns.barplot(x="importance_value", y="feature_name", data=rf_import_df)
plt.title("随机森林Top10核心特征重要性")
plt.savefig("03_RF特征重要性图.png", dpi=300, bbox_inches="tight")
plt.close()
plt.show()

# ====================== 6. XGBoost ======================
print("\n步骤5：XGBoost回归模型训练、网格寻优、交叉验证评估")
cv_mean_mse_xgb = "未计算(加载缓存)"
if os.path.exists("xgb_best_model.pkl") and os.path.exists("xgb_temp_data.pkl"):
    print("===== 检测到已训练完成的XGBoost模型，直接加载，跳过网格搜索 =====")
    xgb_best_model = joblib.load("xgb_best_model.pkl")
    y_pred_xgb_val, X_train, X_val, y_train, y_val = joblib.load("xgb_temp_data.pkl")
    mse_xgb = mean_squared_error(y_val, y_pred_xgb_val)
    mae_xgb = mean_absolute_error(y_val, y_pred_xgb_val)
    r2_xgb = r2_score(y_val, y_pred_xgb_val)
    print(f"XGBoost验证集MSE：{mse_xgb:.2f}")
    print(f"XGBoost验证集MAE：{mae_xgb:.2f}")
    print(f"XGBoost验证集R²决定系数：{r2_xgb:.4f}")
else:
    xgb_param_grid = {"n_estimators": [60, 100, 140], "max_depth": [3, 5, 7], "learning_rate": [0.05, 0.1]}
    xgb_base_model = xgb.XGBRegressor(random_state=RANDOM_SEED, n_jobs=1)
    grid_search_xgb = GridSearchCV(estimator=xgb_base_model, param_grid=xgb_param_grid, cv=KFold(n_splits=CV_FOLD_NUM, shuffle=True, random_state=RANDOM_SEED), scoring="neg_mean_squared_error", n_jobs=1)
    grid_search_xgb.fit(X_train, y_train)
    xgb_best_model = grid_search_xgb.best_estimator_
    print(f"XGBoost最优超参数组合：{grid_search_xgb.best_params_}")

    y_pred_xgb_val = xgb_best_model.predict(X_val)
    mse_xgb = mean_squared_error(y_val, y_pred_xgb_val)
    mae_xgb = mean_absolute_error(y_val, y_pred_xgb_val)
    r2_xgb = r2_score(y_val, y_pred_xgb_val)
    print(f"XGBoost验证集MSE：{mse_xgb:.2f}")
    print(f"XGBoost验证集MAE：{mae_xgb:.2f}")
    print(f"XGBoost验证集R²决定系数：{r2_xgb:.4f}")

    cv_score_xgb = cross_val_score(xgb_best_model, X_train, y_train, cv=CV_FOLD_NUM, scoring="neg_mean_squared_error", n_jobs=1)
    cv_mean_mse_xgb = np.mean(-cv_score_xgb)
    print(f"XGBoost5折交叉验证平均MSE：{cv_mean_mse_xgb:.2f}")

    joblib.dump(xgb_best_model, "xgb_best_model.pkl")
    joblib.dump([y_pred_xgb_val, X_train, X_val, y_train, y_val], "xgb_temp_data.pkl")
    print("XGBoost模型已缓存保存，下次运行自动加载，无需重跑网格搜索")

xgb_import_df = pd.DataFrame({"feature_name": X_all.columns, "importance_value": xgb_best_model.feature_importances_}).sort_values("importance_value", ascending=False).head(10)
plt.figure(figsize=(10, 6))
sns.barplot(x="importance_value", y="feature_name", data=xgb_import_df)
plt.title("XGBoost Top10核心特征重要性")
plt.savefig("04_XGB特征重要性图.png", dpi=300, bbox_inches="tight")
plt.close()
plt.show()

# ====================== 7. 双模型对比散点图 ======================
print("\n步骤6：绘制真实销量 vs 预测销量对比图，直观对比两个模型拟合效果")
plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
plt.scatter(y_val, y_pred_rf_val, alpha=0.35, color="#F39C12", s=6)
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], "r--", lw=2)
plt.title("随机森林：真实销量 vs 预测销量")
plt.xlabel("真实月度销量")
plt.ylabel("模型预测销量")

plt.subplot(1, 2, 2)
plt.scatter(y_val, y_pred_xgb_val, alpha=0.35, color="#27AE60", s=6)
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], "r--", lw=2)
plt.title("XGBoost：真实销量 vs 预测销量")
plt.xlabel("真实月度销量")
plt.ylabel("模型预测销量")
plt.savefig("05_双模型预测对比散点图.png", dpi=300, bbox_inches="tight")
plt.close()
plt.show()

# ====================== 8. NRMSE与Score计算 ======================
print("\n步骤7：按照竞赛官方公式计算本地验证集NRMSE与综合Score")
def calculate_nrmse_score(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    y_mean = np.mean(y_true)
    nrmse = rmse / y_mean
    score = 1 - nrmse
    score = max(score, 0.0001)
    return round(nrmse, 4), round(score, 4)

rf_nrmse, rf_score = calculate_nrmse_score(y_val, y_pred_rf_val)
xgb_nrmse, xgb_score = calculate_nrmse_score(y_val, y_pred_xgb_val)
print(f"随机森林本地验证集 NRMSE：{rf_nrmse}，综合Score：{rf_score}")
print(f"XGBoost本地验证集 NRMSE：{xgb_nrmse}，综合Score：{xgb_score}")

# ====================== 9. 全量XGB预测测试集 ======================
print("\n步骤8：使用全量清洗训练集训练最优XGB模型，预测测试样本")
if os.path.exists("final_xgb_full_model.pkl"):
    print("检测到全量训练完成的XGB模型，直接加载，跳过全量拟合！")
    final_xgb_model = joblib.load("final_xgb_full_model.pkl")
else:
    best_params = xgb_best_model.get_params()
    final_xgb_model = xgb.XGBRegressor(
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"],
        learning_rate=best_params["learning_rate"],
        random_state=RANDOM_SEED,
        n_jobs=1
    )
    final_xgb_model.fit(X_all, y_all)
    joblib.dump(final_xgb_model, "final_xgb_full_model.pkl")
    print("全量XGB模型已缓存保存，下次运行直接加载，无需重新拟合全量数据")

train_feature_names = final_xgb_model.feature_names_in_
test_feature_names = list(X_test_all.columns)
print(f"模型训练使用特征列表：{train_feature_names}")
print(f"测试集输入特征列表：{test_feature_names}")

missing_cols = [c for c in train_feature_names if c not in test_feature_names]
if missing_cols:
    raise ValueError(f"测试数据缺少必需特征：{missing_cols}，请修正读取X_test_all的代码！")
X_test_all = X_test_all[train_feature_names]

test_raw_pred = final_xgb_model.predict(X_test_all)
test_raw_pred = np.clip(test_raw_pred, a_min=0, a_max=None)
test_raw_pred = np.round(test_raw_pred).astype(np.int32)

submit_result_df = pd.DataFrame()
submit_result_df["id"] = df_test_raw["id"]
submit_result_df["forecastVolum"] = test_raw_pred
submit_result_df.to_csv("evaluation_public.csv", index=False, encoding="utf-8-sig")
print("✅ 竞赛标准提交文件 evaluation_public.csv 生成完成，可直接上传DataFountain平台评测！")

# ====================== 10. 指标汇总（修复变量未定义） ======================
print("\n步骤9：汇总全部模型评估指标，导出csv表格")
metric_summary_table = pd.DataFrame({
    "模型名称": ["随机森林回归", "XGBoost梯度提升树"],
    "验证集MSE": [round(mse_rf, 2), round(mse_xgb, 2)],
    "验证集MAE": [round(mae_rf, 2), round(mae_xgb, 2)],
    "验证集R²": [round(r2_rf, 4), round(r2_xgb, 4)],
    "5折交叉验证平均MSE": [cv_mean_mse_rf, cv_mean_mse_xgb],
    "本地NRMSE": [rf_nrmse, xgb_nrmse],
    "本地综合Score": [rf_score, xgb_score]
})
print("===== 全部模型性能指标汇总 =====")
print(metric_summary_table)
metric_summary_table.to_csv("model_metric_summary.csv", index=False, encoding="utf-8-sig")
print("指标汇总表格已保存 model_metric_summary.csv，可直接粘贴进课程设计报告")
print("\n========== 程序全部执行完毕 ==========")