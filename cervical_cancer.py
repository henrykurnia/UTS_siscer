# ==========================================================
# PROGRAM: Deteksi Kanker Serviks dengan ANN + Visualisasi
# ==========================================================

# 1. IMPOR PUSTAKA
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import sys

# Mengabaikan peringatan
warnings.filterwarnings('ignore')

# 2. MEMUAT DATASET
try:
    df = pd.read_csv('cervical_cancer_dataset.csv')
    print("Dataset berhasil dimuat.")
    print("Jumlah baris dan kolom:", df.shape)
    print("-" * 30)
except FileNotFoundError:
    print("Error: File 'cervical_cancer_dataset.csv' tidak ditemukan.")
    sys.exit()

# 3. PREPROCESSING DATA
df.replace('?', np.nan, inplace=True)

# Konversi semua kolom ke numerik
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Imputasi nilai hilang dengan median
imputer = SimpleImputer(strategy='median')
df_imputed = imputer.fit_transform(df)
df = pd.DataFrame(df_imputed, columns=df.columns)

print("Preprocessing Data Selesai")
print(f"Jumlah nilai null setelah imputasi: {df.isnull().sum().sum()}")
print("-" * 30)

# Pisahkan fitur (X) dan target (y)
X = df.drop('Biopsy', axis=1)
y = df['Biopsy']

# Hitung bobot kelas untuk data tidak seimbang
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y),
    y=y
)
class_weight_dict = dict(enumerate(class_weights))
print("Bobot Kelas:")
print(class_weight_dict)
print("-" * 30)

# Bagi data menjadi train dan test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalisasi fitur
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. MEMBANGUN MODEL ANN
model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(units=32, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(units=16, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(units=1, activation='sigmoid')
])

print("Arsitektur Model ANN:")
model.summary()
print("-" * 30)

# 5. KOMPILASI MODEL
adam_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
model.compile(optimizer=adam_optimizer, loss='binary_crossentropy', metrics=['accuracy'])

# 6. MELATIH MODEL
print("Memulai Pelatihan Model...")
history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_data=(X_test, y_test),
    class_weight=class_weight_dict,
    verbose=1
)
print("Pelatihan Model Selesai.")
print("-" * 30)

# 7. EVALUASI MODEL
y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

print("Hasil Evaluasi Model pada Data Uji:")
print(f"Akurasi: {accuracy * 100:.2f}%")
print("\nConfusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(class_report)
print("-" * 30)

# =============================================================
# 8. VISUALISASI CONFUSION MATRIX DENGAN SEABORN
# =============================================================
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Prediksi Negatif (0)', 'Prediksi Positif (1)'],
            yticklabels=['Aktual Negatif (0)', 'Aktual Positif (1)'])
plt.title('Confusion Matrix (Raw)')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.tight_layout()
plt.show()

# Normalized Confusion Matrix
conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix_norm, annot=True, fmt='.2f', cmap='Greens',
            xticklabels=['Prediksi Negatif (0)', 'Prediksi Positif (1)'],
            yticklabels=['Aktual Negatif (0)', 'Aktual Positif (1)'])
plt.title('Confusion Matrix (Normalized)')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.tight_layout()
plt.show()

# =============================================================
# 9. VISUALISASI PERFORMA TRAINING
# =============================================================
plt.figure(figsize=(10, 4))

# Plot akurasi
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Akurasi Training')
plt.plot(history.history['val_accuracy'], label='Akurasi Validasi')
plt.title('Perbandingan Akurasi')
plt.xlabel('Epoch')
plt.ylabel('Akurasi')
plt.legend()

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Loss Training')
plt.plot(history.history['val_loss'], label='Loss Validasi')
plt.title('Perbandingan Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
# =============================================================

print("Semua proses selesai: Model, Evaluasi, dan Visualisasi Berhasil.")
