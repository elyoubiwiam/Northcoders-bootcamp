import pandas as pd
from sklearn.preprocessing import LabelEncoder


def encode_data(df):
    encoded_df = df.copy()
    encoders = {}
    for column in encoded_df.select_dtypes(include="object").columns:
        encoder = LabelEncoder()
        encoded_df[column] = encoder.fit_transform(encoded_df[column])
        encoders[column] = encoder
    return encoded_df, encoders


def decode_row(row, encoders, columns):
    decoded = []
    for value, column in zip(row, columns):
        if column in encoders:
            decoded.append(str(encoders[column].inverse_transform([value])[0]))
        else:
            decoded.append(str(value))
    return decoded


def clean_data(df, output_path):
    encoded_df, encoders = encode_data(df)
    encoded_df.to_csv(output_path, index=False)
    return encoders