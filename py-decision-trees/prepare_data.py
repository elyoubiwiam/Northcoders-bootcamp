def load_features_and_target(df):
    X = df.drop(columns=["personality"])
    y = df["personality"]
    return X, y