from itertools import product
from sklearn.model_selection import KFold
import numpy as np
from src.model import train_random_forest, predict_with_model
from joblib import Parallel, delayed

# 单次 K 折测试并返回结果
def k_fold_train(X, y, k=5, params=None):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    scores = []

    if params is None:
        params = {}

    for train_index, val_index in kf.split(X):
        # 训练特征+训练答案
        X_train = X.iloc[train_index]
        y_train = y.iloc[train_index]
        
        # 测试特征
        X_val = X.iloc[val_index]
        # 测试答案
        y_val = y.iloc[val_index]

        model = train_random_forest(X_train, y_train, **params)

        # 预测值
        y_pred = predict_with_model(model, X_val)

        # 误差值
        rmse = np.sqrt(np.mean((y_val - y_pred) ** 2))
        scores.append(rmse)
    return np.mean(scores)


# 单次测试
def evaluate_params(params, X, y, k):
    score = k_fold_train(X, y, k=k, params=params)
    print("正在测试:", params, "平均RMSE:", score)
    return params, score

# 枚举所有参数组合，并找出最优组合
def grid_search_parameters(X, y, param_grid, k=5):
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())

    combinations = list(product(*param_values))

    results = Parallel(n_jobs=-1, verbose=10)(
        delayed(evaluate_params)(
            dict(zip(param_names, combo)),
            X,
            y,
            k
        )
        for combo in combinations
    )

    best_score = float("inf")
    best_params = None
    all_results = []

    for params, score in results:
        all_results.append((params, score))

        if score < best_score:
            best_score = score
            best_params = params

    return best_params, best_score, all_results