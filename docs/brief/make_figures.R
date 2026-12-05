# Build brief figures from docs/results/replay.json (written by `python -m churn_platform.replay`).
# Run from the repo root:  Rscript docs/brief/make_figures.R  [path/to/replay.json]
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
user_args <- commandArgs(trailingOnly = TRUE)
res_path <- if (length(user_args)) user_args[1] else file.path(here, "..", "results", "replay.json")
R <- fromJSON(res_path, simplifyVector = FALSE)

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

# ---- replay results --------------------------------------------------------
POL_LAB <- c(never = "Never retrain", schedule_4q = "Every 4 quarters", drift = "Drift-triggered",
             drift_gate = "Drift + promotion gate", always = "Every quarter")
POL_COL <- c(never = BRIEF_PAL[["slate"]], schedule_4q = OCHRE, drift = TEAL,
             drift_gate = NAVY, always = BRIEF_PAL[["plum"]])
pols <- names(R$summary$per_period)
pp <- do.call(rbind, lapply(pols, function(pol) do.call(rbind, lapply(R$summary$per_period[[pol]],
  function(r) data.frame(policy = pol, period = r$period, auc = r$auc, auprc = r$auprc,
                         lo = r$auc_ci[[1]], hi = r$auc_ci[[2]], model = r$model)))))
periods <- unique(pp$period)
pp$t <- match(pp$period, periods)
pp$policy <- factor(pp$policy, levels = names(POL_LAB))
# a deployment marker wherever the live model changes
pp <- pp[order(pp$policy, pp$t), ]
pp$deployed <- ave(pp$model, pp$policy, FUN = function(m) c(FALSE, m[-1] != m[-length(m)])) == "TRUE"
brk <- which(grepl("Q1$", periods))
lab_q <- sub("Q1$", "", periods[brk])

POL_LT <- c(never = "22", schedule_4q = "solid", drift = "solid", drift_gate = "solid",
            always = "solid")
g1 <- ggplot(pp, aes(t, auc, colour = policy, linetype = policy)) +
  geom_line(linewidth = 0.55) +
  geom_point(data = pp[pp$deployed, ], size = 1.5, shape = 16) +
  scale_colour_manual(values = POL_COL, labels = POL_LAB) +
  scale_linetype_manual(values = POL_LT, labels = POL_LAB) +
  scale_x_continuous(breaks = brk, labels = lab_q, expand = expansion(add = 0.4)) +
  scale_y_continuous(labels = label_number(accuracy = 0.01)) +
  labs(x = "Issue quarter of the scored loans", y = "AUC on the quarter") +
  theme_brief(base_size = 8.6) +
  theme(legend.key.width = unit(0.9, "lines")) +
  guides(colour = guide_legend(nrow = 2, byrow = TRUE), linetype = guide_legend(nrow = 2, byrow = TRUE))
dr <- do.call(rbind, lapply(names(R$data$periods), function(p)
  data.frame(period = p, n = R$data$periods[[p]]$n, rate = R$data$periods[[p]]$default_rate)))
dr <- dr[dr$period %in% periods, ]
dr$t <- match(dr$period, periods)
g2 <- ggplot(dr, aes(t, rate)) +
  geom_col(fill = BRIEF_BASE, width = 0.75) +
  scale_x_continuous(breaks = brk, labels = lab_q, expand = expansion(add = 0.4)) +
  scale_y_continuous(labels = label_percent(accuracy = 1), expand = expansion(mult = c(0, 0.08))) +
  labs(x = "Issue quarter", y = "Default rate") +
  theme_brief(base_size = 8.6)
save_row(list(g1, g2), c(1.75, 1), file.path(fig, "replay_auc.png"), width = 6.4, height = 2.75)

# ---- drift of the initial model's training data, per feature and quarter -----
di <- R$drift_initial_model
dd <- do.call(rbind, lapply(names(di), function(p)
  data.frame(period = p, feature = names(di[[p]]), psi = unlist(di[[p]]))))
dd$t <- match(dd$period, periods)
top <- aggregate(psi ~ feature, dd, max)
top <- top[order(-top$psi), "feature"][1:min(12, nrow(top))]
dd <- dd[dd$feature %in% top, ]
dd$feature <- factor(dd$feature, levels = rev(top))
dd$band <- cut(dd$psi, c(-Inf, 0.10, 0.25, 0.5, Inf),
               labels = c("< 0.10", "0.10 to 0.25", "0.25 to 0.50", "> 0.50"))
g <- ggplot(dd, aes(t, feature, fill = band)) +
  geom_tile(colour = "white", linewidth = 0.4) +
  scale_fill_manual(values = c("< 0.10" = "#eef0f4", "0.10 to 0.25" = "#e7c98f",
                               "0.25 to 0.50" = "#c47b5e", "> 0.50" = BRICK), drop = FALSE,
                    name = "PSI vs. initial training data") +
  scale_x_continuous(breaks = brk, labels = lab_q, expand = c(0, 0)) +
  labs(x = "Issue quarter", y = NULL) +
  theme_brief(base_size = 8.6, grid = "none") +
  theme(axis.line.x = element_blank(), legend.title = element_text(size = rel(0.85), colour = BRIEF_MUTE))
save_brief(g, file.path(fig, "drift_psi.png"), width = 6.3, height = 2.85)

# ---- policy comparison: gain vs. never and number of retrains ------------------
ov <- R$summary$overall; dc <- R$decisions
pc <- do.call(rbind, lapply(pols, function(pol) data.frame(
  policy = pol, gain = ov[[pol]]$diff_auc_vs_never, lo = ov[[pol]]$diff_auc_vs_never_ci[[1]],
  hi = ov[[pol]]$diff_auc_vs_never_ci[[2]], trained = dc[[pol]]$retrains_trained,
  deployed = dc[[pol]]$deployments)))
pc$policy <- factor(pc$policy, levels = names(POL_LAB))
pc$label <- sprintf("%s
%d trained, %d deployed", POL_LAB[as.character(pc$policy)], pc$trained, pc$deployed)
g <- ggplot(pc, aes(gain, reorder(label, -as.integer(policy)), colour = policy)) +
  geom_vline(xintercept = 0, colour = "#9a9a9a", linewidth = 0.35) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.25, linewidth = 0.5, orientation = "y") +
  geom_point(size = 1.9) +
  scale_colour_manual(values = POL_COL, guide = "none") +
  scale_x_continuous(labels = label_number(accuracy = 0.005)) +
  labs(x = "Mean quarterly AUC minus never-retrain (95% bootstrap CI over loans)", y = NULL) +
  theme_brief(base_size = 8.6, grid = "x") +
  theme(axis.line.x = element_blank(), axis.text.y = element_text(size = rel(0.9), lineheight = 0.95))
save_brief(g, file.path(fig, "policy_cost.png"), width = 6.3, height = 2.5)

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
