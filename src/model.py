from sklearn.ensemble import RandomForestRegressor

# 根据参数调试模型
def train_random_forest(X, y):
    model = RandomForestRegressor()
    model.fit(X, y)
    return model

# 用模型预测结果
def predict_with_model(model, X_test):
    y_pred = model.predict(X_test)
    return y_pred