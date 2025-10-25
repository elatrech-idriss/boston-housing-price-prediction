# --- Boston : régression + sélection + régularisation (version corrigée) ---

# Préliminaires
rm(list = ls()); graphics.off()
set.seed(123)
library(MASS)       # Boston
library(corrplot)   # corrplot.mixed
library(lmtest)     # bptest, dwtest
library(car)        # vif
library(glmnet)     # ridge/lasso
library(ggplot2)    # courbes critères lasso

data(Boston)
n_all <- nrow(Boston)

# Split train/test
train <- sample(1:n_all, 3 * round(n_all / 4))
Boston.train <- Boston[train, ]
Boston.test  <- Boston[-train, ]

# ===== Fenêtre 1 : histogramme + ECDF =====
if (.Platform$OS.type == "windows") windows(width = 10, height = 6)
par(mfrow = c(1,2), mar = c(4,4,2,1), oma = c(0,0,2,0))

hist(Boston.train$medv, freq = FALSE, col = "cyan",
     main = "histogram", xlab = "")
lines(density(Boston.train$medv), col = "darkred")
plot(ecdf(Boston.train$medv), main = "distribution function", xlab = "")
title(outer = TRUE, main = "\n Median value distribution")  # <- corrigé

# ===== Fenêtre 2 : heatmap corrélation (train sans medv) =====
if (.Platform$OS.type == "windows") windows(width = 8, height = 8)
par(mfrow = c(1,1))
heatmap(abs(cor(Boston.train[, -14])), symm = TRUE)

# ===== Corrplot (sur tout Boston, hors 'chas') =====
# (on garde chas numérique ici; on l'exclut pour la corrélation)
st <- subset(Boston, select = -chas)
corMatrix <- cor(as.matrix(st))
col <- colorRampPalette(c("red", "yellow", "blue"))

if (.Platform$OS.type == "windows") windows(record = TRUE, width = 9, height = 7)
corrplot.mixed(
  corMatrix, order = "AOE",
  lower = "number", lower.col = "black", number.cex = .8,
  upper = "ellipse", upper.col = col(10),
  diag = "u", tl.pos = "lt", tl.col = "black"
)

# ===== Régression (log-médiane) =====
null <- lm(log(medv) ~ 1, Boston.train)
full <- lm(log(medv) ~ ., Boston.train)
summary(full)
anova(null, full)

# ===== Diagnostics du modèle =====
if (.Platform$OS.type == "windows") windows(width = 10, height = 8)
par(mfrow = c(2,2), mar = c(4,4,2,1))
plot(full, which = c(1,2,4,5), ask = FALSE)

# ===== Résidus : histogramme + QQ-plot =====
e <- residuals(full); f <- fitted(full)
if (.Platform$OS.type == "windows") windows(width = 10, height = 5)
par(mfrow = c(1,2), mar = c(4,4,2,1))
hist(e, main = "Histogram of residuals", xlab = "Residuals", col = "lightgray")
qqnorm(e, main = "Q-Q plot of residuals"); qqline(e, col = "red")

# Tests résidus
shapiro.test(e)                 # normalité
if (.Platform$OS.type == "windows") windows(width = 10, height = 5)
lmtest::bptest(full)            # homoscédasticité  (corrigé: 'full')
plot(e, type = "l", main = "Residuals over Observation Order", ylab = "Residuals")
abline(h = 0, col = "red")
lmtest::dwtest(full)            # autocorrélation   (corrigé: 'full')
car::vif(full)                  # multicolinéarité  (corrigé: 'full')

# ===== Stepwise (AIC + BIC) =====
scope <- list(
  lower = terms(log(medv) ~ 1, data = Boston.train),
  upper = terms(log(medv) ~ ., data = Boston.train)
)
step.AIC <- step(null, scope, direction = 'both', trace = FALSE)
step.BIC <- step(null, scope, direction = 'both',
                 k = log(nrow(Boston.train)), trace = FALSE)

step.AIC
step.BIC
par(mfrow = c(2,2))
plot(step.BIC, which = c(1,2,4,5))
summary(step.BIC)

# ===== Régularisation : Ridge & Lasso =====
x <- as.matrix(Boston.train[, -14])
y <- log(Boston.train$medv)

# Ridge
ridge <- glmnet(x, y, alpha = 0)
par(mfrow = c(1,3)); plot(ridge, xvar = "lambda"); plot(ridge, xvar = "norm"); plot(ridge, xvar = "dev")
ridge.10cv <- cv.glmnet(x, y, nfolds = 10, alpha = 0, grouped = FALSE)
ridge.loo  <- cv.glmnet(x, y, nfolds = nrow(Boston.train), alpha = 0, grouped = FALSE)
par(mfrow = c(1,2)); plot(ridge.10cv); plot(ridge.loo)

# Lasso
lasso <- glmnet(x, y, alpha = 1)
par(mfrow = c(1,3)); plot(lasso, xvar = "lambda"); plot(lasso, xvar = "norm"); plot(lasso, xvar = "dev")
lasso.10cv <- cv.glmnet(x, y, nfolds = 10, grouped = FALSE)
lasso.loo  <- cv.glmnet(x, y, nfolds = nrow(Boston.train), grouped = FALSE)
par(mfrow = c(1,2)); plot(lasso.10cv); plot(lasso.loo)

# Critères pour lasso (AIC/BIC/eBIC/mBIC)
n <- nrow(Boston.train)
p <- ncol(Boston.train) - 1  # 13 prédicteurs (corrigé)
AIC  <- n * log(colMeans((y - predict(lasso, x))^2)) + 2 * lasso$df
BIC  <- n * log(colMeans((y - predict(lasso, x))^2)) + log(n) * lasso$df
eBIC <- n * log(colMeans((y - predict(lasso, x))^2)) + log(p) * lasso$df
mBIC <- n * log(colMeans((y - predict(lasso, x))^2)) + (log(n) + 2 * log(p)) * lasso$df

d <- data.frame(
  lambda = rep(lasso$lambda, 4),
  value  = c(AIC, BIC, eBIC, mBIC),
  critere = factor(rep(c("AIC","BIC","eBIC","mBIC"), each = length(lasso$lambda)))
)
ggplot(d, aes(x = lambda, y = value, colour = critere, group = critere)) +
  geom_line() + scale_x_log10()

lambda.min.BIC  <- lasso$lambda[which.min(BIC)]
lambda.min.mBIC <- lasso$lambda[which.min(mBIC)]

# Demo prédiction sur 5 obs train
x0 <- as.matrix(Boston.train[1:5, -14])
predict(ridge, newx = x0, s = ridge.10cv$lambda.min)
predict(ridge, newx = x0, s = ridge.10cv$lambda.1se)
predict(lasso, newx = x0, s = lasso.10cv$lambda.min)
predict(lasso, newx = x0, s = lasso.loo$lambda.1se)
predict(lasso, newx = x0, s = lambda.min.BIC)
predict(lasso, newx = x0, s = lambda.min.mBIC)

# ===== Évaluation finale (MSE des prédictions sur test) =====
y.test <- log(Boston.test$medv)
x.test <- as.matrix(Boston.test[, -14])

err.null       <- mean((y.test - predict(null,      Boston.test))^2)
err.full       <- mean((y.test - predict(full,      Boston.test))^2)
err.sAIC       <- mean((y.test - predict(step.AIC,  Boston.test))^2)
err.sBIC       <- mean((y.test - predict(step.BIC,  Boston.test))^2)
err.ridge.min  <- mean((y.test - predict(ridge, newx = x.test, s = ridge.10cv$lambda.min))^2)
err.ridge.1se  <- mean((y.test - predict(ridge, newx = x.test, s = ridge.10cv$lambda.1se))^2)  # corrigé
err.lasso.min  <- mean((y.test - predict(lasso, newx = x.test, s = lasso.10cv$lambda.min))^2)
err.lasso.1se  <- mean((y.test - predict(lasso, newx = x.test, s = lasso.10cv$lambda.1se))^2)  # corrigé
err.lasso.BIC  <- mean((y.test - predict(lasso, newx = x.test, s = lambda.min.BIC))^2)
err.lasso.mBIC <- mean((y.test - predict(lasso, newx = x.test, s = lambda.min.mBIC))^2)

res <- data.frame(
  modele = c("null","full","step.AIC","step.BIC","ridge.CVmin","ridge.CV1se",
             "lasso.CVmin","lasso.CV1se","lasso.BIC","lasso.mBIC"),
  MSE = c(err.null, err.full, err.sAIC, err.sBIC, err.ridge.min, err.ridge.1se,
          err.lasso.min, err.lasso.1se, err.lasso.BIC, err.lasso.mBIC)
)
print(res)

# Courbes d'erreur vs lambda (test)
err.lasso <- colMeans((y.test - predict(lasso, newx = x.test))^2)
err.ridge <- colMeans((y.test - predict(ridge, newx = x.test))^2)

par(mfrow = c(1,1))
plot(log10(lasso$lambda), err.lasso, type = "l",
     xlab = "log10(lambda)", ylab = "Test MSE", main = "Lasso: Test MSE vs log10(lambda)")
axis(3, at = c(log10(lasso.10cv$lambda.min), log10(lasso.10cv$lambda.1se),
               log10(lambda.min.BIC), log10(lambda.min.mBIC)),
     labels = c("CV min","CV 1se","BIC","mBIC"))
abline(v = c(log10(lasso.10cv$lambda.min), log10(lasso.10cv$lambda.1se),
             log10(lambda.min.BIC), log10(lambda.min.mBIC)), lty = 3)

plot(log10(ridge$lambda), err.ridge, type = "l",
     xlab = "log10(lambda)", ylab = "Test MSE", main = "Ridge: Test MSE vs log10(lambda)")
axis(3, at = c(log10(ridge.10cv$lambda.min), log10(ridge.10cv$lambda.1se)),
     labels = c("CV min","CV 1se"))
abline(v = c(log10(ridge.10cv$lambda.min), log10(ridge.10cv$lambda.1se)), lty = 3)
