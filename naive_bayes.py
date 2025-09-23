import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# 1. Baca dataset
df = pd.read_csv("../dataset.csv", sep=",")

print("Dataset Asli:\n", df)

# 2. Transformasi data kategorikal menjadi angka
encoder = LabelEncoder()
for col in df.columns:
    df[col] = encoder.fit_transform(df[col])

print("\nDataset Setelah Transformasi:\n", df)

# 3. Pisahkan fitur (X) dan label (y)
X = df.drop("Label", axis=1)
y = df["Label"]

# Bagi menjadi data latih & data uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42
)

# 4. Buat model Naïve Bayes
model = CategoricalNB()
model.fit(X_train, y_train)

# 5. Prediksi
y_pred = model.predict(X_test)

# 6. Evaluasi
print("\nHasil Prediksi:", y_pred)
print("Label Asli    :", y_test.values)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Akurasi :", round(accuracy_score(y_test, y_pred)*100,2), "%")
print("Presisi :", round(precision_score(y_test, y_pred, average='macro')*100,2), "%")
print("Recall  :", round(recall_score(y_test, y_pred, average='macro')*100,2), "%")




# import pandas as pd
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.naive_bayes import CategoricalNB
# from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# # 1) Seleksi Data
# data = {
#     "Penghasilan": ["Rendah", "Tinggi", "Rendah", "Rendah", "Tinggi"],
#     "Tanggungan": ["Banyak", "Sedikit", "Sedikit", "Banyak", "Banyak"],
#     "Pekerjaan":  ["TidakTetap", "Tetap", "Tetap", "Tetap", "Tetap"],
#     "Label":      ["Layak", "Tidak", "Tidak", "Layak", "Tidak"]
# }

# df = pd.DataFrame(data)
# print("Dataset awal:\n", df)

# # 2) Preprocessing + Transformasi (ubah kategori jadi angka)
# encoder = LabelEncoder()
# for col in ["Penghasilan", "Tanggungan", "Pekerjaan", "Label"]:
#     df[col] = encoder.fit_transform(df[col])

# print("\nDataset setelah transformasi (numerik):\n", df)

# # 3) Split data: train & test
# X = df[["Penghasilan", "Tanggungan", "Pekerjaan"]]
# y = df["Label"]

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.4, random_state=42
# )

# # 4) Data Mining: Naïve Bayes
# model = CategoricalNB()
# model.fit(X_train, y_train)

# # 5) Evaluasi
# y_pred = model.predict(X_test)

# print("\nHasil Prediksi:", y_pred.tolist())
# print("Label Asli:", y_test.tolist())

# # Confusion Matrix & Metrik Evaluasi
# cm = confusion_matrix(y_test, y_pred)
# akurasi = accuracy_score(y_test, y_pred)
# presisi = precision_score(y_test, y_pred, average="macro")
# recall = recall_score(y_test, y_pred, average="macro")

# print("\nConfusion Matrix:\n", cm)
# print("Akurasi  :", round(akurasi*100,2), "%")
# print("Presisi  :", round(presisi*100,2), "%")
# print("Recall   :", round(recall*100,2), "%")




