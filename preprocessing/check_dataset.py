import pandas as pd

uci = pd.read_csv("data/uci_ckd.csv")
new = pd.read_csv("data/ckd-dataset-v2.csv")

print(uci.equals(new))
