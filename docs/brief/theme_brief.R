# Shared figure style for the paper-style briefs (ggplot2 + ragg).
# Source it from a brief's make_figures.R:  source(file.path(TEMPLATE_DIR, "theme_brief.R"))
# Every repo keeps its own copy at docs/brief/theme_brief.R so the brief builds stand-alone.

suppressPackageStartupMessages({
  library(ggplot2)
  library(scales)
})

BRIEF_FONT <- "Segoe UI"          # clean sans for figures; body text of the brief is serif
BRIEF_INK  <- "#222222"
BRIEF_MUTE <- "#6b6b6b"
BRIEF_GRID <- "#e6e6e6"

# Muted, colour-blind-safe palette. First colour is the "main" series.
BRIEF_PAL <- c(
  navy  = "#2f4b7c",
  teal  = "#3a8f8a",
  ochre = "#c9922e",
  plum  = "#8a5a83",
  slate = "#8c96a3",
  brick = "#a5543f"
)
BRIEF_HILITE <- BRIEF_PAL[["navy"]]
BRIEF_BASE   <- "#b9c2cf"         # de-emphasised comparison series

theme_brief <- function(base_size = 10, grid = "y") {
  t <- theme_minimal(base_size = base_size, base_family = BRIEF_FONT) +
    theme(
      text              = element_text(colour = BRIEF_INK),
      plot.title        = element_blank(),
      plot.subtitle     = element_text(colour = BRIEF_MUTE, size = rel(0.9), margin = margin(b = 6)),
      plot.caption      = element_text(colour = BRIEF_MUTE, size = rel(0.8), hjust = 0),
      axis.title        = element_text(colour = BRIEF_MUTE, size = rel(0.9)),
      axis.title.x      = element_text(margin = margin(t = 6)),
      axis.title.y      = element_text(margin = margin(r = 6)),
      axis.text         = element_text(colour = BRIEF_INK, size = rel(0.88)),
      axis.ticks        = element_blank(),
      axis.line.x       = element_line(colour = "#9a9a9a", linewidth = 0.35),
      panel.grid.minor  = element_blank(),
      panel.grid.major  = element_line(colour = BRIEF_GRID, linewidth = 0.35),
      legend.position   = "top",
      legend.justification = "left",
      legend.title      = element_blank(),
      legend.text       = element_text(size = rel(0.88)),
      legend.key.size   = unit(0.8, "lines"),
      legend.margin     = margin(0, 0, 0, 0),
      strip.text        = element_text(face = "bold", size = rel(0.92), hjust = 0, colour = BRIEF_INK),
      panel.spacing     = unit(1.1, "lines"),
      plot.margin       = margin(6, 10, 6, 6)
    )
  if (grid == "y") t <- t + theme(panel.grid.major.x = element_blank())
  if (grid == "x") t <- t + theme(panel.grid.major.y = element_blank())
  if (grid == "none") t <- t + theme(panel.grid.major = element_blank())
  t
}

scale_colour_brief <- function(...) scale_colour_manual(values = unname(BRIEF_PAL), ...)
scale_fill_brief   <- function(...) scale_fill_manual(values = unname(BRIEF_PAL), ...)

# Save at print size (inches) with ragg for crisp anti-aliased text.
save_brief <- function(plot, file, width = 6.5, height = 3.2, dpi = 300) {
  ggsave(file, plot, width = width, height = height, dpi = dpi, device = ragg::agg_png, bg = "white")
  invisible(file)
}

# ---- Diagram helpers (architecture / flow figures) -------------------------
# nodes: data.frame(id, x, y, w, h, label, kind) with kind in "main", "plain", "accent"
# edges: data.frame(from, to) or with explicit x, y, xend, yend
diagram_brief <- function(nodes, edges = NULL, notes = NULL, xlim = NULL, ylim = NULL, size = 3.3) {
  fill_map <- c(main = "#e8edf5", plain = "#f6f6f6", accent = "#f4ead6")
  line_map <- c(main = BRIEF_PAL[["navy"]], plain = "#9a9a9a", accent = BRIEF_PAL[["ochre"]])
  if (!"kind" %in% names(nodes)) nodes$kind <- "plain"
  nodes$fill <- fill_map[nodes$kind]
  nodes$line <- line_map[nodes$kind]
  p <- ggplot() + coord_equal(xlim = xlim, ylim = ylim, expand = FALSE, clip = "off") +
    theme_void(base_family = BRIEF_FONT) + theme(plot.margin = margin(4, 4, 4, 4))
  if (!is.null(edges) && nrow(edges)) {
    if (!all(c("x", "y", "xend", "yend") %in% names(edges))) {
      a <- nodes[match(edges$from, nodes$id), ]
      b <- nodes[match(edges$to, nodes$id), ]
      dx <- b$x - a$x; dy <- b$y - a$y
      horiz <- abs(dx) * (a$h + b$h) >= abs(dy) * (a$w + b$w)
      edges$x    <- ifelse(horiz, a$x + sign(dx) * a$w / 2, a$x)
      edges$y    <- ifelse(horiz, a$y, a$y + sign(dy) * a$h / 2)
      edges$xend <- ifelse(horiz, b$x - sign(dx) * b$w / 2, b$x)
      edges$yend <- ifelse(horiz, b$y, b$y - sign(dy) * b$h / 2)
    }
    p <- p + geom_segment(data = edges, aes(x = x, y = y, xend = xend, yend = yend),
                          colour = "#555555", linewidth = 0.45,
                          arrow = arrow(length = unit(0.12, "cm"), type = "closed"))
  }
  p <- p +
    geom_rect(data = nodes, aes(xmin = x - w / 2, xmax = x + w / 2, ymin = y - h / 2, ymax = y + h / 2),
              fill = nodes$fill, colour = nodes$line, linewidth = 0.5) +
    geom_text(data = nodes, aes(x = x, y = y, label = label), family = BRIEF_FONT,
              colour = BRIEF_INK, size = size, lineheight = 0.95)
  if (!is.null(notes) && nrow(notes))
    p <- p + geom_text(data = notes, aes(x = x, y = y, label = label), family = BRIEF_FONT,
                       colour = BRIEF_MUTE, size = size * 0.9, fontface = "italic", lineheight = 0.95)
  p
}
