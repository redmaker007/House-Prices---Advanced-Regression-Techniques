import os
import pandas as pd

def load_data():
    # 获取绝对路径
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    project_base_dir = os.path.join(current_file_dir, os.pardir) 
    data_path = os.path.join(project_base_dir, "data") 

    # 拼接路径获得完整路径读取内容
    train_file_path = os.path.join(data_path, "train.csv")
    test_file_path = os.path.join(data_path, "test.csv")

    train = pd.read_csv(train_file_path)
    test = pd.read_csv(test_file_path)

    return train, test

# 将答案剔除放入y，剩余数据放入x
def split_features_target(train):
    y = train["SalePrice"]
    x = train.drop("SalePrice", axis = 1)
    return x, y

# 将结果分类型
def split_column_types(X):
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_cols = X.select_dtypes(include=["object", "string"]).columns
    return numeric_cols, categorical_cols

# 查找缺失值
def check_missing_values(X):
    missing_counts = X.isnull().sum().sort_values(ascending=False)
    return missing_counts

# 补上缺失, 数值使用中位数，字符串用None
def fill_missing_values(X, numeric_cols, categorical_cols):
    X_filled = X.copy()

    X_filled[numeric_cols] = X_filled[numeric_cols].fillna(
        X_filled[numeric_cols].median()
    )

    X_filled[categorical_cols] = X_filled[categorical_cols].fillna("None")

    return X_filled

# 转换字符串成数字
def encode_categorical(X):
    X_encoded = pd.get_dummies(X)
    return X_encoded

# 同步test和train的列，缺失的补上0
def align_test_columns(X_train_encoded, X_test_encoded):
    X_test_aligned = X_test_encoded.reindex(
        columns=X_train_encoded.columns,
        fill_value=0
    )
    return X_test_aligned
