from practice.text_classification.tf import build_vocab, build_data
import pandas
from knn import KNN
import matplotlib.pyplot as plt

df = pandas.read_parquet("data/textual/imdb/train.parquet")
test_df = pandas.read_parquet("data/textual/imdb/test.parquet")

vocab = build_vocab(df, 100)
data = build_data(df, vocab)
test_data = build_data(test_df, vocab)
test_labels = test_df["label"].to_numpy()

model = KNN(0, data, df["label"].to_numpy())

x = range(1, 10)
y = []
for i in x:
    model.k = i

    predictions = model.predict(test_data)

    num_correct = (predictions == test_labels).sum()
    print(f"k={i}: {num_correct / len(test_labels)}")

    y.append(num_correct)

fig, ax = plt.subplots()
ax.plot(x, y)
plt.show()