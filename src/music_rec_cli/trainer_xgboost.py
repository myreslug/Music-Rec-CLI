import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# 1. Загрузка ранее сохраненных признаков
print("Загрузка признаков...")
X = np.load("X_features.npy")
y = np.load("y_labels.npy")

# XGBoost требует, чтобы метки классов были числами (0, 1, 2...), а не строками
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("Классы:", le.classes_)

# 2. Разделение на train/test (те же параметры, что и раньше, для честного сравнения)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# 3. Обучение XGBoost
print("Обучение XGBoost...")
# Параметры выбраны базовые, но уже неплохие
xgb_model = XGBClassifier(
    n_estimators=300,  # количество деревьев
    max_depth=6,  # глубина деревьев
    learning_rate=0.1,  # шаг обучения
    objective="multi:softprob",  # для мультикласса
    random_state=42,
    n_jobs=-1,  # использовать все ядра процессора
)

xgb_model.fit(X_train, y_train)

# 4. Оценка
y_pred = xgb_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nТочность XGBoost (Accuracy): {accuracy:.4f}")

# Возвращаем текстовые названия классов для отчета
y_test_labels = le.inverse_transform(y_test)
y_pred_labels = le.inverse_transform(y_pred)

print("\nДетальный отчет:")
print(classification_report(y_test_labels, y_pred_labels))

# ==========================================
# 5. ВАЖНЫЙ БОНУС: Важность признаков (Feature Importance)
# ==========================================
# В отличие от нейросетей, XGBoost может показать, какие именно признаки
# (MFCC, хрома или спектральный центроид) оказались самыми полезными!

# Создадим названия для наших 52 признаков, чтобы график был понятным
feature_names = (
    [f"MFCC_mean_{i}" for i in range(13)]
    + [f"MFCC_std_{i}" for i in range(13)]
    + ["SpecCent_mean", "SpecCent_std"]
    + [f"Chroma_mean_{i}" for i in range(12)]
    + [f"Chroma_std_{i}" for i in range(12)]
)

importances = xgb_model.feature_importances_
indices = np.argsort(importances)[::-1]

# Берем топ-20 самых важных признаков для наглядности
top_n = 20
plt.figure(figsize=(10, 6))
plt.title(f"Топ-{top_n} самых важных признаков (XGBoost)")
plt.barh(range(top_n), importances[indices[:top_n]], align="center")
plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n]])
plt.gca().invert_yaxis()
plt.xlabel("Относительная важность")
plt.tight_layout()
plt.show()
