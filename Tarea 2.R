# =========================================
# 1. CARGA Y LIMPIEZA
# =========================================
df <- read.csv("D:/SEMESTRE 7 2026/APRENDIZAJE SUPERVISADO/regresion/DATASET_REGISTRO_CONSUMO_COMBUSTIBLE_FLOTA_VEH_MPPAITA.csv")

cols <- c(
  "KM_RECORRIDO_MENSUAL",
  "NUM_DIAS_RECORRIDO",
  "COSTO_UNI_COMBUSTIBLE",
  "COSTO_MENSUAL_CONSUMO"
)

for (col in cols) {
  df[[col]] <- as.numeric(gsub(",", "", trimws(df[[col]])))
}

df_model <- na.omit(df[cols])

X <- df_model$KM_RECORRIDO_MENSUAL
Y <- df_model$COSTO_MENSUAL_CONSUMO
n <- length(X)

# =========================================
# 2. REGRESIÓN SIMPLE
# =========================================
cat("\n====== REGRESIÓN SIMPLE ======\n")

b1 <- (n*sum(X*Y) - sum(X)*sum(Y)) / (n*sum(X^2) - sum(X)^2)
b0 <- (sum(Y) - b1*sum(X)) / n

Y_hat <- b0 + b1*X

SS_tot <- sum((Y - mean(Y))^2)
SS_reg <- sum((Y_hat - mean(Y))^2)
R2 <- SS_reg / SS_tot

cat("b0 =", b0, "\n")
cat("b1 =", b1, "\n")
cat("R2 =", R2, "\n")

# =========================================
# 3. GRADIENTE DESCENDENTE SIMPLE
# =========================================
cat("\n====== GRADIENTE DESCENDENTE SIMPLE ======\n")

b0_g <- 0
b1_g <- 0
lr <- 1e-9

for (i in 1:2000) {
  Y_hat <- b0_g + b1_g * X
  error <- Y - Y_hat
  
  jb0 <- -(2/n) * sum(error)
  jb1 <- -(2/n) * sum(X * error)
  
  AB0 <- b0_g - lr * jb0
  AB1 <- b1_g - lr * jb1
  
  b0_g <- AB0
  b1_g <- AB1
  
  if (i %% 500 == 0) {
    cat("Iter", i, "- MSE:", mean(error^2), "\n")
  }
}

cat("b0_g =", b0_g, "\n")
cat("b1_g =", b1_g, "\n")

# =========================================
# 4. REGRESIÓN CUADRÁTICA
# =========================================
cat("\n====== REGRESIÓN CUADRÁTICA ======\n")

X2 <- X^2
X_mat <- cbind(1, X, X2)

beta <- solve(t(X_mat) %*% X_mat) %*% (t(X_mat) %*% Y)

b0 <- beta[1]
b1 <- beta[2]
b2 <- beta[3]

Y_hat <- b0 + b1*X + b2*X2
R2 <- sum((Y_hat - mean(Y))^2) / SS_tot

cat("b0 =", b0, "\n")
cat("b1 =", b1, "\n")
cat("b2 =", b2, "\n")
cat("R2 =", R2, "\n")

# =========================================
# 5. GRADIENTE DESCENDENTE CUADRÁTICO
# =========================================
cat("\n====== GRADIENTE DESCENDENTE CUADRÁTICO ======\n")

b0_g <- 0
b1_g <- 0
b2_g <- 0
lr <- 1e-15

for (i in 1:3000) {
  Y_hat <- b0_g + b1_g*X + b2_g*(X^2)
  error <- Y - Y_hat
  
  jb0 <- -(2/n) * sum(error)
  jb1 <- -(2/n) * sum(X * error)
  jb2 <- -(2/n) * sum((X^2) * error)
  
  AB0 <- b0_g - lr * jb0
  AB1 <- b1_g - lr * jb1
  AB2 <- b2_g - lr * jb2
  
  b0_g <- AB0
  b1_g <- AB1
  b2_g <- AB2
  
  if (i %% 500 == 0) {
    cat("Iter", i, "- MSE:", mean(error^2), "\n")
  }
}

cat("b0_g =", b0_g, "\n")
cat("b1_g =", b1_g, "\n")
cat("b2_g =", b2_g, "\n")

# =========================================
# 6. REGRESIÓN MÚLTIPLE
# =========================================
cat("\n====== REGRESIÓN MÚLTIPLE ======\n")

X_multi <- as.matrix(df_model[, c(
  "KM_RECORRIDO_MENSUAL",
  "NUM_DIAS_RECORRIDO",
  "COSTO_UNI_COMBUSTIBLE"
)])

X_mat <- cbind(1, X_multi)

beta <- solve(t(X_mat) %*% X_mat) %*% (t(X_mat) %*% Y)

Y_hat <- X_mat %*% beta
R2 <- sum((Y_hat - mean(Y))^2) / SS_tot

cat("b0,b1,b2,b3 =", beta, "\n")
cat("R2 =", R2, "\n")

# =========================================
# 7. GRADIENTE DESCENDENTE MÚLTIPLE
# =========================================
cat("\n====== GRADIENTE DESCENDENTE MÚLTIPLE ======\n")

b0_g <- 0
b1_g <- 0
b2_g <- 0
b3_g <- 0
lr <- 1e-10

X1 <- X_multi[,1]
X2m <- X_multi[,2]
X3 <- X_multi[,3]

for (i in 1:3000) {
  Y_hat <- b0_g + b1_g*X1 + b2_g*X2m + b3_g*X3
  error <- Y - Y_hat
  
  jb0 <- -(2/n) * sum(error)
  jb1 <- -(2/n) * sum(X1 * error)
  jb2 <- -(2/n) * sum(X2m * error)
  jb3 <- -(2/n) * sum(X3 * error)
  
  AB0 <- b0_g - lr * jb0
  AB1 <- b1_g - lr * jb1
  AB2 <- b2_g - lr * jb2
  AB3 <- b3_g - lr * jb3
  
  b0_g <- AB0
  b1_g <- AB1
  b2_g <- AB2
  b3_g <- AB3
  
  if (i %% 500 == 0) {
    cat("Iter", i, "- MSE:", mean(error^2), "\n")
  }
}

cat("b0_g,b1_g,b2_g,b3_g =", b0_g, b1_g, b2_g, b3_g, "\n")

# =========================================
# 8. BOOTSTRAP
# =========================================
cat("\n====== BOOTSTRAP ======\n")

data <- df_model[, c("KM_RECORRIDO_MENSUAL", "COSTO_MENSUAL_CONSUMO")]

b0_list <- c()
b1_list <- c()

set.seed(123)

for (i in 1:500) {
  sample_idx <- sample(1:nrow(data), replace = TRUE)
  sample_data <- data[sample_idx,]
  
  X_b <- sample_data$KM_RECORRIDO_MENSUAL
  Y_b <- sample_data$COSTO_MENSUAL_CONSUMO
  n_b <- length(X_b)
  
  b1_b <- (n_b*sum(X_b*Y_b) - sum(X_b)*sum(Y_b)) / (n_b*sum(X_b^2) - sum(X_b)^2)
  b0_b <- (sum(Y_b) - b1_b*sum(X_b)) / n_b
  
  b0_list <- c(b0_list, b0_b)
  b1_list <- c(b1_list, b1_b)
}

cat("b0 promedio:", mean(b0_list), "\n")
cat("b1 promedio:", mean(b1_list), "\n")
cat("IC 95% b1:", quantile(b1_list, c(0.025, 0.975)), "\n")

