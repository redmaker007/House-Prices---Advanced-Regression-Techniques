import pandas as pd

from src.data_preprocessing import (
    load_data,
    split_features_target,
    split_column_types,
    fill_missing_values,
    encode_categorical,
    align_test_columns
)
from src.model import train_random_forest, predict_with_model
from src.cross_validation import k_fold_train
from src.feature_optimization import (
    transform_target,
    inverse_transform_target,
    drop_id_column
)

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

# 先做 K 折验证
cv_score = k_fold_train(X_encoded, y_log, k=5)
print("K-Fold CV RMSE:", cv_score)