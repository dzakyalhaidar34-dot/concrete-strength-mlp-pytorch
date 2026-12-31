# ==============================================================================
# RISET KOMPARATIF STATISTIKA KOMPUTASI: PEMODELAN REGRESI JST DENGAN R
# Pustaka: neuralnet
# Studi Kasus: Concrete Compressive Strength (Yeh, 1998)
# ==============================================================================
# Catatan Keterbatasan Teknis:
# Pustaka 'neuralnet' di R secara baku hanya mendukung fungsi kerugian diferensiabel
# berbasis kuadratik (Squared Error / MSE) dan cross-entropy. Fungsi kerugian
# Absolute Error (MAE) dan Huber Error tidak didukung secara natif dalam optimasi
# perambatan balik neuralnet karena diskontinuitas turunan. Oleh karena itu,
# eksperimen di R difokuskan pada perbandingan fungsi aktivasi (Sigmoid, Tanh,
# dan custom ReLU) di bawah fungsi kerugian Squared Error.
# ==============================================================================

library(readxl)
library(neuralnet)

# 1. Prapemrosesan Data
cat("1. Membaca dataset Concrete_Data.xls...\n")
file_path <- "Concrete_Data.xls"
concrete <- read_excel(file_path)

colnames(concrete) <- c("cement", "slag", "fly_ash", "water", "superplasticizer",
                        "coarse_agg", "fine_agg", "age", "strength")

# Eliminasi 25 baris duplikasi identik
concrete_clean <- unique(concrete)
cat("Jumlah observasi setelah pembersihan duplikat:", nrow(concrete_clean), "\n")

# 2. Partisi Data (Outer Split 80:20)
set.seed(42)
train_indices <- sample(1:nrow(concrete_clean), size = 0.80 * nrow(concrete_clean))
train_set <- concrete_clean[train_indices, ]
test_set  <- concrete_clean[-train_indices, ]

# 3. Normalisasi Min-Max (Parameter diestimasi hanya dari data latih)
mins <- apply(train_set, 2, min)
maxs <- apply(train_set, 2, max)

normalize_df <- function(df, min_vals, max_vals) {
  as.data.frame(scale(df, center = min_vals, scale = max_vals - min_vals))
}

train_norm <- normalize_df(train_set, mins, maxs)
test_norm  <- normalize_df(test_set, mins, maxs)

# Fungsi Invers Denormalisasi untuk target kekuatan tekan
denormalize <- function(norm_vals, min_val, max_val) {
  norm_vals * (max_val - min_val) + min_val
}

# 4. Formulasi Model
f <- as.formula("strength ~ cement + slag + fly_ash + water + superplasticizer + coarse_agg + fine_agg + age")

# Definisi Custom Activation Function ReLU untuk pustaka neuralnet
relu <- function(x) { ifelse(x > 0, x, 0) }

# 5. Pelatihan Model dengan Berbagai Fungsi Aktivasi (Arsitektur 8-64-1)
# Kriteria henti: threshold gradien toleransi galat = 0.05, stepmax = 1e5
cat("\n2. Melatih Model Sigmoid Logistik (act.fct = 'logistic')...\n")
set.seed(42)
time_sig_start <- Sys.time()
nn_sigmoid <- neuralnet(f, data = train_norm, hidden = 64, linear.output = TRUE,
                        act.fct = "logistic", threshold = 0.05, stepmax = 1e5)
time_sig_end <- Sys.time()

cat("3. Melatih Model Tangen Hiperbolik (act.fct = 'tanh')...\n")
set.seed(42)
time_tanh_start <- Sys.time()
nn_tanh <- neuralnet(f, data = train_norm, hidden = 64, linear.output = TRUE,
                     act.fct = "tanh", threshold = 0.05, stepmax = 1e5)
time_tanh_end <- Sys.time()

cat("4. Melatih Model ReLU (act.fct = custom relu)...\n")
set.seed(42)
time_relu_start <- Sys.time()
nn_relu <- neuralnet(f, data = train_norm, hidden = 64, linear.output = TRUE,
                     act.fct = relu, threshold = 0.05, stepmax = 1e5)
time_relu_end <- Sys.time()

# 6. Evaluasi pada Data Uji Independen
evaluate_model <- function(model, test_norm_data, y_actual_orig, min_y, max_y) {
  pred_norm <- compute(model, test_norm_data[, 1:8])$net.result
  pred_orig <- denormalize(pred_norm, min_y, max_y)
  
  rmse <- sqrt(mean((y_actual_orig - pred_orig)^2))
  mae  <- mean(abs(y_actual_orig - pred_orig))
  mape <- mean(abs((y_actual_orig - pred_orig) / y_actual_orig)) * 100
  ss_res <- sum((y_actual_orig - pred_orig)^2)
  ss_tot <- sum((y_actual_orig - mean(y_actual_orig))^2)
  r2 <- 1 - (ss_res / ss_tot)
  
  return(list(rmse = rmse, mae = mae, mape = mape, r2 = r2, pred = pred_orig))
}

res_sig  <- evaluate_model(nn_sigmoid, test_norm, test_set$strength, mins["strength"], maxs["strength"])
res_tanh <- evaluate_model(nn_tanh, test_norm, test_set$strength, mins["strength"], maxs["strength"])
res_relu <- evaluate_model(nn_relu, test_norm, test_set$strength, mins["strength"], maxs["strength"])

cat("\n================ HASIL EVALUASI IMPLEMENTASI R ================\n")
cat(sprintf("Model Sigmoid-MSE: RMSE = %.4f MPa, MAE = %.4f MPa, R2 = %.4f (Durasi: %.2f dtk)\n",
            res_sig$rmse, res_sig$mae, res_sig$r2, as.numeric(time_sig_end - time_sig_start, units="secs")))
cat(sprintf("Model Tanh-MSE   : RMSE = %.4f MPa, MAE = %.4f MPa, R2 = %.4f (Durasi: %.2f dtk)\n",
            res_tanh$rmse, res_tanh$mae, res_tanh$r2, as.numeric(time_tanh_end - time_tanh_start, units="secs")))
cat(sprintf("Model ReLU-MSE   : RMSE = %.4f MPa, MAE = %.4f MPa, R2 = %.4f (Durasi: %.2f dtk)\n",
            res_relu$rmse, res_relu$mae, res_relu$r2, as.numeric(time_relu_end - time_relu_start, units="secs")))
cat("=================================================================\n")
