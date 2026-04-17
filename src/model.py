from sklearn.ensemble import RandomForestRegressor

# 根据参数训练随机森林模型
def train_random_forest(
    X,
    y,
    n_estimators = 100,
    max_depth = None,
    min_samples_split = 2,
    min_samples_leaf = 1,
    random_state = 42
):
    model = RandomForestRegressor(
        # 树的数量
        n_estimators = n_estimators,

        # 树的最大深度
        max_depth = max_depth,

        # 每个节点最小样本数
        min_samples_split = min_samples_split,

        # 每个叶节点最小样本数
        min_samples_leaf = min_samples_leaf,

        # 随机种子 不变
        random_state = random_state,

        # 并行计算线程数 不变
        n_jobs = 1
    )
    model.fit(X, y)
    return model

# 用模型预测结果
def predict_with_model(model, X_test):
    y_pred = model.predict(X_test)
    return y_pred


def best_random_forest(
    X,
    y,
):
    model = RandomForestRegressor(
        # 树的数量
        n_estimators = 265,

        # 树的最大深度
        max_depth = 19,

        # 每个节点最小样本数
        min_samples_split = min_samples_split,

        # 每个叶节点最小样本数
        min_samples_leaf = 2,

        # 随机种子 不变
        random_state = 1,

        # 并行计算线程数 不变
        n_jobs = 1
    )
    model.fit(X, y)
    return model