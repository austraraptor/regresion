# =========================================
# 1. LIBRERÍAS
# =========================================
import pandas as pd
import numpy as np

# =========================================
# 2. CARGA Y LIMPIEZA
# =========================================
df = pd.read_csv("D:/SEMESTRE 7 2026/APRENDIZAJE SUPERVISADO/regresion/DATASET_REGISTRO_CONSUMO_COMBUSTIBLE_FLOTA_VEH_MPPAITA.csv")

cols = [
    "KM_RECORRIDO_MENSUAL",
    "NUM_DIAS_RECORRIDO",
    "COSTO_UNI_COMBUSTIBLE",
    "COSTO_MENSUAL_CONSUMO"
]

for col in cols:
    df[col] = df[col].astype(str).str.replace(",", "").str.strip()
    df[col] = pd.to_numeric(df[col], errors="coerce")

df_model = df[cols].dropna()

X = df_model["KM_RECORRIDO_MENSUAL"].values
Y = df_model["COSTO_MENSUAL_CONSUMO"].values

n = len(X)

# =========================================
# 3. REGRESIÓN SIMPLE
# =========================================
print("\n====== REGRESIÓN SIMPLE ======")

b1 = (n*np.sum(X*Y) - np.sum(X)*np.sum(Y)) / (n*np.sum(X**2) - np.sum(X)**2)
b0 = (np.sum(Y) - b1*np.sum(X)) / n

Y_hat = b0 + b1*X

SS_tot = np.sum((Y - np.mean(Y))**2)
SS_reg = np.sum((Y_hat - np.mean(Y))**2)
R2 = SS_reg / SS_tot

print("b0 =", b0)
print("b1 =", b1)
print("R2 =", R2)

# =========================================
# 4. GRADIENTE DESCENDENTE SIMPLE
# =========================================
print("\n====== GRADIENTE DESCENDENTE SIMPLE ======")

b0_g, b1_g = 0, 0
lr = 1e-9

for i in range(2000):
    Y_hat = b0_g + b1_g * X
    error = Y - Y_hat

    jb0 = -(2/n) * np.sum(error)
    jb1 = -(2/n) * np.sum(X * error)

    AB0 = b0_g - lr * jb0
    AB1 = b1_g - lr * jb1

    b0_g, b1_g = AB0, AB1

    if i % 500 == 0:
        print(f"Iter {i} - MSE: {np.mean(error**2)}")

print("b0_g =", b0_g)
print("b1_g =", b1_g)

# =========================================
# 5. REGRESIÓN NO LINEAL
# =========================================
print("\n====== REGRESIÓN NO LINEAL ======")

X2 = X**2
X_mat = np.column_stack((np.ones(n), X, X2))
Y_mat = Y.reshape(-1,1)

beta = np.linalg.inv(X_mat.T @ X_mat) @ (X_mat.T @ Y_mat)

b0, b1, b2 = beta.flatten()
Y_hat = b0 + b1*X + b2*X2

R2 = np.sum((Y_hat - np.mean(Y))**2) / SS_tot

print("b0 =", b0)
print("b1 =", b1)
print("b2 =", b2)
print("R2 =", R2)

# =========================================
# 6. GRADIENTE DESCENDENTE CUADRÁTICO
# =========================================
print("\n====== GRADIENTE DESCENDENTE CUADRÁTICO ======")

b0_g, b1_g, b2_g = 0, 0, 0
lr = 1e-15

for i in range(3000):
    Y_hat = b0_g + b1_g*X + b2_g*(X**2)
    error = Y - Y_hat

    jb0 = -(2/n) * np.sum(error)
    jb1 = -(2/n) * np.sum(X * error)
    jb2 = -(2/n) * np.sum((X**2) * error)

    AB0 = b0_g - lr * jb0
    AB1 = b1_g - lr * jb1
    AB2 = b2_g - lr * jb2

    b0_g, b1_g, b2_g = AB0, AB1, AB2

    if i % 500 == 0:
        print(f"Iter {i} - MSE: {np.mean(error**2)}")

print("b0_g =", b0_g)
print("b1_g =", b1_g)
print("b2_g =", b2_g)

# =========================================
# 7. REGRESIÓN MÚLTIPLE
# =========================================
print("\n====== REGRESIÓN MÚLTIPLE ======")

X_multi = df_model[[
    "KM_RECORRIDO_MENSUAL",
    "NUM_DIAS_RECORRIDO",
    "COSTO_UNI_COMBUSTIBLE"
]].values

X_mat = np.column_stack((np.ones(len(X_multi)), X_multi))
beta = np.linalg.inv(X_mat.T @ X_mat) @ (X_mat.T @ Y_mat)

Y_hat = X_mat @ beta
R2 = np.sum((Y_hat - np.mean(Y))**2) / SS_tot

print("b0,b1,b2,b3 =", beta.flatten())
print("R2 =", R2)

# =========================================
# 8. GRADIENTE DESCENDENTE MÚLTIPLE
# =========================================
print("\n====== GRADIENTE DESCENDENTE MÚLTIPLE ======")

b0_g, b1_g, b2_g, b3_g = 0, 0, 0, 0
lr = 1e-10

X1 = X_multi[:,0]
X2m = X_multi[:,1]
X3 = X_multi[:,2]

for i in range(3000):
    Y_hat = b0_g + b1_g*X1 + b2_g*X2m + b3_g*X3
    error = Y - Y_hat

    jb0 = -(2/n) * np.sum(error)
    jb1 = -(2/n) * np.sum(X1 * error)
    jb2 = -(2/n) * np.sum(X2m * error)
    jb3 = -(2/n) * np.sum(X3 * error)

    AB0 = b0_g - lr * jb0
    AB1 = b1_g - lr * jb1
    AB2 = b2_g - lr * jb2
    AB3 = b3_g - lr * jb3

    b0_g, b1_g, b2_g, b3_g = AB0, AB1, AB2, AB3

    if i % 500 == 0:
        print(f"Iter {i} - MSE: {np.mean(error**2)}")

print("b0_g,b1_g,b2_g,b3_g =", b0_g, b1_g, b2_g, b3_g)

# =========================================
# 9. BOOTSTRAP (FINAL)
# =========================================
print("\n====== BOOTSTRAP ======")

data = df_model[["KM_RECORRIDO_MENSUAL", "COSTO_MENSUAL_CONSUMO"]].values

b0_list = []
b1_list = []

for _ in range(500):
    sample = data[np.random.choice(len(data), len(data), replace=True)]

    X_b = sample[:,0]
    Y_b = sample[:,1]
    n_b = len(X_b)

    b1_b = (n_b*np.sum(X_b*Y_b) - np.sum(X_b)*np.sum(Y_b)) / (n_b*np.sum(X_b**2) - np.sum(X_b)**2)
    b0_b = (np.sum(Y_b) - b1_b*np.sum(X_b)) / n_b

    b0_list.append(b0_b)
    b1_list.append(b1_b)

print("b0 promedio:", np.mean(b0_list))
print("b1 promedio:", np.mean(b1_list))
print("IC 95% b1:", np.percentile(b1_list, [2.5, 97.5]))
