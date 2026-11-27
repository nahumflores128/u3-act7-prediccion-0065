# =====================================================
# Autor: Nahum Flores 0065
# EJEMPLO 20: Predicción de CONSUMO ELÉCTRICO a partir de TEMPERATURA
# Aprendizaje Supervisado - Regresión Lineal (Estilo Ejemplo 2)
# =====================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

print("=====================================================")
print("Autor: Nahum Flores 0065")
print("=====================================================\n")

# 2️ CREAR LOS DATOS (30 días de medición consecutiva)
np.random.seed(20)
# Temperaturas registradas durante 30 días (subiendo gradualmente de 18°C hacia ~33°C)
temperaturas = np.linspace(18, 33, 30).reshape(-1, 1)

# Consumo base en kWh: empieza en 140 kWh y sube ~9.5 kWh por cada °C + ruido realista
consumos = 140 + 9.5 * (temperaturas.flatten() - 18) + np.random.normal(0, 6, 30)

datos = pd.DataFrame({
    'Temperatura_C': temperaturas.flatten(),
    'Consumo_kWh': consumos
})

print("📊 Primeros 5 registros de temperatura y consumo:")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Temperatura_C']]
y = datos['Consumo_kWh']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=20
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")
print(f"📐 Fórmula: Consumo = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Temperatura")

# 7️⃣ PREDECIR TEMPERATURAS FUTURAS (días 31 al 40: ola de calor de 33.5°C a 38°C)
temps_futuras = np.linspace(33.5, 38.0, 10).reshape(-1, 1)
consumos_futuros = modelo.predict(temps_futuras)

print("\n🔮 Predicción de consumo eléctrico para los próximos 10 días (31 al 40):")
for i, (t, c) in enumerate(zip(temps_futuras.flatten(), consumos_futuros), start=31):
    print(f"   Día {i:2d} ({t:.1f} °C) → {c:.2f} kWh")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos
sns.scatterplot(x=X_train['Temperatura_C'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Temperatura_C'], y=y_test,
                color='crimson', s=100, marker='X', label='Prueba')

# Línea de tendencia histórica
x_linea = np.linspace(18, 33, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Modelo (histórico)')

# Predicción futura (zona punteada)
plt.plot(temps_futuras, consumos_futuros, color='purple',
         linewidth=2, linestyle='--', marker='o', label='Predicción futura (días 31-40)')

plt.title('⚡ Predicción de Consumo Eléctrico a partir de la Temperatura - Nahum Flores 0065',
          fontsize=13, fontweight='bold')
plt.xlabel('Temperatura Ambiental (°C)')
plt.ylabel('Consumo Eléctrico (kWh)')
plt.legend()
plt.tight_layout()
plt.show()

print("\n=====================================================")
print("Fin del programa - Nahum Flores 0065")
print("=====================================================")
# =====================================================
# Autor: Nahum Flores 0065
# =====================================================