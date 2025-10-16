from ucimlrepo import fetch_ucirepo
import pandas as pd

# 1️⃣ Ambil dataset Cervical Cancer (Risk Factors)
cervical_cancer_risk_factors = fetch_ucirepo(id=383)

# 2️⃣ Ambil fitur (X) dan target (y)
X = cervical_cancer_risk_factors.data.features
y = cervical_cancer_risk_factors.data.targets

# 3️⃣ Gabungkan X dan y menjadi satu DataFrame
df = pd.concat([X, y], axis=1)

# 4️⃣ Simpan ke file CSV
df.to_csv("cervical_cancer_dataset.csv", index=False)

print("✅ Dataset berhasil diekspor ke 'cervical_cancer_dataset.csv'")
