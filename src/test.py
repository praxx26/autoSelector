import pandas as pd
from src.detect_model_type import detect_model_type
df = pd.read_csv("data/Titanic-Dataset.csv")
problem = detect_model_type(df, "Survived")
print(df.head())
print(df.isna().sum())
print("Problem:", problem)
