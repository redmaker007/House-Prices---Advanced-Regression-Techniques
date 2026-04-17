import pandas as pd

from src.data_preprocessing import (
    load_data,
    split_features_target,
    split_column_types,
    fill_missing_values,
    encode_categorical,
    align_test_columns
)
from src.model import train_random_forest, predict_with_model, best_random_forest
from src.cross_validation import k_fold_train, grid_search_parameters
from src.feature_optimization import (
    transform_target,
    inverse_transform_target,
    drop_id_column
)
import numpy as np

train, test = load_data()

# 先保留 test 的 Id，后面 submission 要用
test_id = test["Id"]

# 删除 Id 列
train = drop_id_column(train)
test = drop_id_column(test)

X, y = split_features_target(train)

# 对目标值做 log 变换
y_log = transform_target(y)

# 训练集处理
numeric_cols, categorical_cols = split_column_types(X)
X_filled = fill_missing_values(X, numeric_cols, categorical_cols)
X_encoded = encode_categorical(X_filled)

# 测试集处理
test_numeric_cols, test_categorical_cols = split_column_types(test)
test_filled = fill_missing_values(test, test_numeric_cols, test_categorical_cols)
test_encoded = encode_categorical(test_filled)

# 对齐 test 到 train
test_aligned = align_test_columns(X_encoded, test_encoded)


param_grid = {
    "n_estimators": np.unique(np.round(np.linspace(265, 265, 5))).astype(int).tolist(),
    "max_depth": np.unique(np.round(np.linspace(19, 19, 5))).astype(int).tolist(),
    "min_samples_split": np.unique(np.round(np.linspace(2, 2, 5))).astype(int).tolist(),
    "min_samples_leaf": np.unique(np.round(np.linspace(1, 1, 5))).astype(int).tolist()
}


best_params, best_score, all_results = grid_search_parameters(
    X_encoded,
    y_log,
    param_grid,
    k=5
)

print("-" * 50)
print("最优参数:", best_params)
print("最优RMSE:", best_score)

with open("best_result.txt", "w", encoding="utf-8") as f:
    f.write(f"Best Params: {best_params}\n")
    f.write(f"Best Score: {best_score}\n")

print(param_grid)