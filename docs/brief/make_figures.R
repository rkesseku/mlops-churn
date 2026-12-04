# Build brief figures from results.json (written by run_experiments.py).
# Run from the repo root:  Rscript docs/brief/make_figures.R
# Charts are saved close to the size they print (figure width in brief.qmd x 6.3 in text column).

suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(grid)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "theme_brief.R"))
fig <- file.path(here, "figures")
dir.create(fig, showWarnings = FALSE)
R <- fromJSON(file.path(here, "results.json"), simplifyVector = FALSE)

NAVY <- BRIEF_PAL[["navy"]]; OCHRE <- BRIEF_PAL[["ochre"]]; BRICK <- BRIEF_PAL[["brick"]]
TEAL <- BRIEF_PAL[["teal"]]; ARROW <- "#555555"
arr <- function(ends = "last") arrow(length = unit(0.11, "cm"), type = "closed", ends = ends)

# place ggplots side by side with grid viewports (different geometries, no patchwork)
save_row <- function(plots, widths, file, width, height) {
  ragg::agg_png(file, width = width, height = height, units = "in", res = 300, background = "white")
  grid.newpage()
  pushViewport(viewport(layout = grid.layout(1, length(plots), widths = unit(widths, "null"))))
  for (i in seq_along(plots)) print(plots[[i]], vp = viewport(layout.pos.row = 1, layout.pos.col = i))
  invisible(dev.off())
}

bx <- function(x, y, w, h, label, kind = "main")
  data.frame(id = label, x = x + w / 2, y = y + h / 2, w = w, h = h, label = label, kind = kind)
hdr <- function(p, x, y, label)
  p + annotate("text", x = x, y = y, label = label, hjust = 0, fontface = "bold", size = 3.0,
               family = BRIEF_FONT, colour = BRIEF_INK)
seg <- function(p, x, y, xend, yend, colour = ARROW, ends = "last")
  p + annotate("segment", x = x, y = y, xend = xend, yend = yend, colour = colour,
               linewidth = 0.45, arrow = arr(ends))
note <- function(p, x, y, label, hjust = 0.5, colour = BRIEF_MUTE, size = 2.55)
  p + annotate("text", x = x, y = y, label = label, hjust = hjust, size = size, lineheight = 0.95,
               family = BRIEF_FONT, colour = colour)

# ---- architecture ----------------------------------------------------------
# blue (main) boxes: training and serving path; orange (accent) boxes: drift-triggered retrain loop
nodes <- rbind(
  bx(0.1, 5.3, 2.1, 1.2, "Synthetic data\ngenerate/"),
  bx(2.5, 5.3, 2.1, 1.2, "Spark features\nfeatures/"),
  bx(4.9, 5.3, 2.1, 1.2, "Optuna + XGBoost\ntrain/"),
  bx(7.3, 5.3, 2.0, 1.2, "MLflow registry\naliases: staging,\nproduction"),
  bx(9.8, 5.3, 2.1, 1.2, "Postgres + MinIO\n(metadata, artifacts)", "plain"),
  # serving row ends at x = 8.9 so the promote arrow (x = 9.15) has a clear lane to the registry
  bx(6.8, 2.95, 2.1, 1.2, "FastAPI serving\n/predict, /health,\n/metrics"),
  bx(4.0, 2.95, 2.1, 1.2, "Prometheus"),
  bx(1.2, 2.95, 2.1, 1.2, "Grafana\ndashboard"),
  bx(0.1, 0.35, 2.3, 1.3, "Drift check\nPSI + KS per feature", "accent"),
  bx(3.0, 0.35, 2.3, 1.3, "Severe drift?\n(drift gate)", "accent"),
  bx(5.9, 0.35, 2.3, 1.3, "Train candidate\n(Optuna + XGBoost)", "accent"),
  bx(8.8, 0.35, 3.1, 1.3, "Champion vs candidate\non gate holdout; promote\nif CI lower bound ≥ margin", "accent")
)
edges <- data.frame(
  x    = c(2.2, 4.6, 7.0, 6.8, 4.0, 2.4, 5.3, 8.2),
  y    = c(5.9, 5.9, 5.9, 3.55, 3.55, 1.0, 1.0, 1.0),
  xend = c(2.5, 4.9, 7.3, 6.1, 3.3, 3.0, 5.9, 8.8),
  yend = c(5.9, 5.9, 5.9, 3.55, 3.55, 1.0, 1.0, 1.0)
)
p <- diagram_brief(nodes, edges, xlim = c(0, 12), ylim = c(0, 7), size = 2.9)
p <- seg(p, 9.3, 5.9, 9.8, 5.9, ends = "both")
p <- seg(p, 7.9, 5.3, 7.9, 4.15, colour = NAVY)
p <- note(p, 7.75, 4.72, "load model\nat startup", hjust = 1)
p <- seg(p, 9.15, 1.65, 9.15, 5.3, colour = OCHRE)
p <- note(p, 9.3, 3.55, "promote:\nrepoint alias", hjust = 0)
p <- hdr(p, 0.1, 6.78, "Training path")
p <- hdr(p, 0.1, 4.45, "Serving and monitoring")
p <- hdr(p, 0.1, 2.1, "Drift-triggered retraining (Kubernetes CronJob, daily)")
save_brief(p, file.path(fig, "architecture.png"), width = 6.6, height = 3.85)

# ---- drift PSI -------------------------------------------------------------
sw <- R$drift_sweep
rows_of <- function(s) do.call(rbind, lapply(sw[[s]], function(r)
  data.frame(feature = r$feature, method = r$method, score = r$score, severity = r$severity)))
strengths <- c("0.0", "0.3", "0.6", "1.0")
all_rows <- do.call(rbind, lapply(strengths, function(s) cbind(strength = s, rows_of(s))))
psi <- all_rows[all_rows$method == "psi", ]
ord <- psi[psi$strength == "1.0", ]
ord <- ord$feature[order(ord$score)]
psi$feature <- factor(psi$feature, levels = ord)
psi$strength <- factor(psi$strength, levels = strengths,
                       labels = c("none (fresh)", "0.3", "0.6", "1.0"))
ramp <- c("none (fresh)" = "#c4cad3", "0.3" = "#9db3d3", "0.6" = "#5f7fb0", "1.0" = NAVY)
p1 <- ggplot(psi, aes(score, feature, fill = strength)) +
  geom_col(position = position_dodge(width = 0.82), width = 0.8) +
  geom_vline(xintercept = 0.10, linetype = "dashed", colour = OCHRE, linewidth = 0.45) +
  geom_vline(xintercept = 0.25, linetype = "dashed", colour = BRICK, linewidth = 0.45) +
  annotate("text", x = c(0.105, 0.255), y = length(ord) + 1.0, label = c("0.10 moderate", "0.25 severe"),
           hjust = 0, size = 2.7, family = BRIEF_FONT, colour = BRIEF_INK) +
  scale_fill_manual(values = ramp, breaks = names(ramp), name = "Drift strength") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.05))) +
  scale_y_discrete(expand = expansion(add = c(0.6, 1.5))) +
  labs(x = "PSI vs. baseline", y = NULL) +
  theme_brief(base_size = 9, grid = "x") +
  theme(legend.position = "inside", legend.position.inside = c(0.98, 0.03),
        legend.justification = c(1, 0), legend.title = element_text(size = rel(0.85), colour = BRIEF_MUTE),
        legend.background = element_rect(fill = "white", colour = NA),
        legend.key.size = unit(0.65, "lines"), axis.line.x = element_blank(),
        axis.text.y = element_text(size = rel(0.85)))

feat_set <- function(s, sev) unique(all_rows$feature[all_rows$strength == s & all_rows$severity == sev])
fl <- do.call(rbind, lapply(strengths, function(s) {
  sev <- feat_set(s, "severe"); mod <- setdiff(feat_set(s, "moderate"), sev)
  data.frame(strength = s, part = c("severe", "moderate (only)"), n = c(length(sev), length(mod)))
}))
fl$strength <- factor(fl$strength, levels = strengths, labels = c("none", "0.3", "0.6", "1.0"))
fl$part <- factor(fl$part, levels = c("moderate (only)", "severe"))
tot <- aggregate(n ~ strength, fl, sum)
p2 <- ggplot(fl, aes(strength, n, fill = part)) +
  geom_col(width = 0.6) +
  geom_text(data = tot, aes(strength, n + 0.1, label = n), inherit.aes = FALSE, vjust = 0,
            size = 3.0, family = BRIEF_FONT, colour = BRIEF_INK) +
  scale_fill_manual(values = c(severe = BRICK, "moderate (only)" = OCHRE),
                    breaks = c("severe", "moderate (only)")) +
  scale_y_continuous(limits = c(0, max(tot$n) + 1.2), breaks = function(l) seq(0, floor(l[2]), 1),
                     expand = c(0, 0)) +
  labs(x = "Drift strength", y = "Features flagged (PSI or KS)") +
  theme_brief(base_size = 9) +
  theme(legend.direction = "vertical")
save_row(list(p1, p2), c(1.5, 1), file.path(fig, "drift_psi.png"), width = 6.2, height = 3.15)

# ---- training --------------------------------------------------------------
y <- unlist(R$roc$y); pr <- unlist(R$roc$p)
# ROC curve and AUC (rank form, ties count one half, same as roc_auc_score in scikit-learn)
o <- order(-pr); ys <- y[o]; ps <- pr[o]
last <- c(diff(ps) != 0, TRUE)
roc <- data.frame(fpr = c(0, cumsum(1 - ys)[last] / sum(1 - y)), tpr = c(0, cumsum(ys)[last] / sum(y)))
rk <- rank(pr); n1 <- sum(y == 1); n0 <- sum(y == 0)
auc <- (sum(rk[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)

t <- unlist(R$trial_val_auc)
tr <- data.frame(trial = seq_along(t) - 1, auc = t, best = cummax(t))
g1 <- ggplot(tr, aes(trial)) +
  geom_point(aes(y = auc, colour = "trial"), size = 1.4) +
  geom_line(aes(y = best, colour = "best so far"), linewidth = 0.6) +
  scale_colour_manual(values = c(trial = "#8c96a3", "best so far" = NAVY),
                      breaks = c("trial", "best so far")) +
  scale_x_continuous(breaks = tr$trial) +
  scale_y_continuous(labels = label_number(accuracy = 0.002)) +
  labs(x = "Optuna trial", y = "Validation AUC") +
  theme_brief(base_size = 8.5) + theme(legend.key.width = unit(0.9, "lines"))
g2 <- ggplot(roc, aes(fpr, tpr)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "#8c96a3", linewidth = 0.4) +
  geom_path(colour = NAVY, linewidth = 0.6) +
  annotate("text", x = 0.97, y = 0.06, label = sprintf("Test AUC %.3f", auc), hjust = 1,
           size = 2.8, family = BRIEF_FONT, colour = BRIEF_INK) +
  scale_x_continuous(breaks = seq(0, 1, 0.5), expand = c(0.01, 0)) +
  scale_y_continuous(breaks = seq(0, 1, 0.5), expand = c(0.01, 0)) +
  coord_equal() +
  labs(x = "False positive rate", y = "True positive rate") +
  theme_brief(base_size = 8.5, grid = "both") + theme(axis.line.x = element_blank())
imp <- unlist(R$importances)
imp <- sort(imp)[max(1, length(imp) - 7):length(imp)]
im <- data.frame(feature = factor(names(imp), levels = names(imp)), v = unname(imp))
g3 <- ggplot(im, aes(v, feature)) +
  geom_col(fill = NAVY, width = 0.65) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.05)), breaks = seq(0, 0.3, 0.1)) +
  labs(x = "Importance", y = NULL) +
  theme_brief(base_size = 8.5, grid = "x") +
  theme(axis.line.x = element_blank(), axis.text.y = element_text(size = rel(0.85)))
save_row(list(g1, g2, g3), c(1, 0.85, 1.25), file.path(fig, "training.png"), width = 6.2, height = 2.45)

# ---- retrain decision flow -------------------------------------------------
fnodes <- rbind(
  bx(0.1, 1.6, 1.9, 1.0, "Hash data\nwindows + config\n= run id"),
  bx(2.5, 1.6, 1.6, 1.0, "Seen before?", "accent"),
  bx(4.6, 1.6, 1.6, 1.0, "≥ min rows?", "accent"),
  bx(6.7, 1.6, 1.8, 1.0, "Severe drift\nfeatures ≥ N?", "accent"),
  bx(9.0, 1.6, 1.4, 1.0, "Train +\nevaluate"),
  bx(10.7, 1.6, 1.3, 1.0, "CI lower\n≥ margin?", "accent")
)
fedges <- data.frame(x = c(2.0, 4.1, 6.2, 8.5, 10.4), y = 2.1,
                     xend = c(2.5, 4.6, 6.7, 9.0, 10.7), yend = 2.1)
p <- diagram_brief(fnodes, fedges, xlim = c(0, 12.2), ylim = c(0.3, 3.85), size = 2.65)
for (x in c(3.3, 5.4, 7.6)) p <- seg(p, x, 1.6, x, 0.95)
p <- note(p, c(3.3, 5.4, 7.6), 0.7, c("duplicate", "insufficient_data", "no_drift"), size = 2.6)
p <- seg(p, 11.35, 1.6, 11.35, 0.95, colour = BRICK)
p <- note(p, 11.35, 0.7, "rejected", colour = BRICK, size = 2.6)
p <- seg(p, 11.35, 2.6, 11.35, 3.25, colour = TEAL)
p <- note(p, 11.35, 3.5, "promoted", colour = TEAL, size = 2.6)
save_brief(p, file.path(fig, "retrain_flow.png"), width = 6.4, height = 1.86)
cat("ok\n")
