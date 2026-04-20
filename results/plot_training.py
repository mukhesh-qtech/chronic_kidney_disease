import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("training_log.csv")

# Convert Loss columns to numeric (fix CSV string issue)
df["Loss+"] = pd.to_numeric(df["Loss+"], errors='coerce')
df["Loss-"] = pd.to_numeric(df["Loss-"], errors='coerce')

loss = (df["Loss+"] + df["Loss-"]) / 2

plt.figure()
plt.plot(df["Iteration"], loss)
plt.xlabel("Iteration")
plt.ylabel("Training Loss")
plt.title("SPSA Training Convergence (6-Qubit PQC)")
plt.grid(True)

plt.savefig("convergence_plot.png")
plt.show()
