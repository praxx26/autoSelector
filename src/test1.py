import pandas as pd
from src.preprocessing import pre
from src.modelfitting import train_best_model

df = pd.read_csv("data/Titanic-Dataset.csv")

df_clean, xtrain, xtest, ytrain, ytest = pre(df, "Survived",None)
print(df_clean.head())
print("Original shape:", df.shape)
print("Cleaned shape:", df_clean.shape)

print("Train shape:", xtrain.shape)
print("Test shape:", xtest.shape)

print("Missing values left:", df_clean.isnull().sum().sum())

print(train_best_model(xtrain,xtest,ytrain,ytest))