from sklearn.model_selection import KFold
import numpy as np
from src.model import train_random_forest, predict_with_model

# 单次 K 折测试并返回结果
def k_fold_train(X, y, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    scores = []

    for train_index, val_index in kf.split(X):
        # 训练特征+训练答案
        X_train = X.iloc[train_index]
        y_train = y.iloc[train_index]
        
        # 测试特征
        X_val = X.iloc[val_index]
        # 测试答案
        y_val = y.iloc[val_index]

        model = train_random_forest(X_train, y_train)

        # 预测值
        y_pred = predict_with_model(model, X_val)

        # 误差值
        rmse = np.sqrt(np.mean((y_val - y_pred) ** 2))
        print(f"Fold RMSE: {rmse}")
        scores.append(rmse)
        
    return np.mean(scores)