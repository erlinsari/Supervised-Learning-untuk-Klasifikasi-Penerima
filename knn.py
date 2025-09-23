import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier

# Dataset
data = {
    "Nilai": [80, 40, 65, 30],
    "JamBelajar": [10, 2, 7, 1],
    "Status": ["Lulus", "Tidak", "Lulus", "Tidak"]
}

df = pd.DataFrame(data)

# Preprocessing (ubah label jadi angka)
encoder = LabelEncoder()
df["Status"] = encoder.fit_transform(df["Status"])  # Lulus=1, Tidak=0

# Fitur & Label
X = df[["Nilai", "JamBelajar"]]
y = df["Status"]

# Model KNN
model = KNeighborsClassifier(n_neighbors=1)
model.fit(X, y)

# Prediksi data baru
prediksi = model.predict([[70, 8]])
print("Prediksi:", encoder.inverse_transform(prediksi)[0])