import pandas as pd

df = pd.read_csv("participants.tsv", sep="\t")

print(df.head())

print("Number of subjects:", df.shape[0])
print(df["gender"].value_counts())
print(df["diagnosis"].value_counts())
print(pd.crosstab(df["diagnosis"], df["gender"]))