from datasets import load_dataset
import pandas as pd


# Load dataset
dataset = load_dataset("mediabiasgroup/BABE")

print("\nDataset structure:")
print(dataset)

# Use train split
data = dataset["train"]

# Convert to pandas for easy viewing
df = pd.DataFrame(data)

print("\nColumns:")
print(df.columns)

# Show first 5 rows
print("\nSample rows:")
print(df.head())

# -----------------------------
# Label distribution
# -----------------------------
print("\nLabel distribution:")
print(df["label"].value_counts())


# -----------------------------
# Plot label distribution 
# -----------------------------
import matplotlib.pyplot as plt

label_counts = df["label"].value_counts().sort_index()

label_names = ["Neutral (0)", "Biased (1)"]
counts = [label_counts.get(0, 0), label_counts.get(1, 0)]

plt.figure(figsize=(8, 5))
bars = plt.bar(label_names, counts)

plt.title("BABE Dataset Label Distribution", fontsize=16, pad=15)
plt.xlabel("Class Label", fontsize=12)
plt.ylabel("Number of Sentences", fontsize=12)
plt.ylim(0, max(counts) + 250)

for bar, count in zip(bars, counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 20,
        str(count),
        ha="center",
        va="bottom",
        fontsize=11
    )

plt.tight_layout()
plt.savefig("label_distribution_clean.png", dpi=300, bbox_inches="tight")
plt.show()

# -----------------------------
# Sentence length distribution
# -----------------------------
df["length"] = df["text"].apply(lambda x: len(str(x).split()))

plt.figure(figsize=(8, 5))
plt.hist(df["length"], bins=20)

plt.title("BABE Sentence Length Distribution", fontsize=16, pad=15)
plt.xlabel("Sentence Length (words)", fontsize=12)
plt.ylabel("Number of Sentences", fontsize=12)

mean_len = df["length"].mean()
plt.axvline(mean_len, linestyle="--", linewidth=1.5, label=f"Mean = {mean_len:.1f}")
plt.legend()

plt.tight_layout()
plt.savefig("sentence_length_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
# -----------------------------
# Example sentences
# -----------------------------
print("\nExample sentences:")

biased_examples = df[df["label"] == 1].head(3)
neutral_examples = df[df["label"] == 0].head(3)

print("\nBiased examples:")
for s in biased_examples["text"]:
    print("-", s)

print("\nNeutral examples:")
for s in neutral_examples["text"]:
    print("-", s)

# -----------------------------
# Sentence length analysis
# -----------------------------
df["length"] = df["text"].apply(lambda x: len(str(x).split()))

print("\nSentence length stats:")
print(df["length"].describe())