import numpy as np

def transform_target(y):
    y_log = np.log(y)
    return y_log

def inverse_transform_target(y_pred):
    y_original = np.exp(y_pred)
    return y_original

def drop_id_column(df):
    df_no_id = df.drop("Id", axis=1)
    return df_no_id