import pandas as pd
from preprocess_data import clean_data, decode_row
from prepare_data import load_features_and_target

personality = pd.read_csv("personality_dataset.csv")
#print(personality.head())
#personality.info()

encoders = clean_data(personality, "cleaned_dataset.csv")

cleaned = pd.read_csv("cleaned_dataset.csv")
first_row = cleaned.iloc[0].tolist()
#print(first_row)
#print(decode_row(first_row, encoders, list(cleaned.columns)))

X, y = load_features_and_target(cleaned)
print(X.head())
print(y.head())