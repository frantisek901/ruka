# Figures for the ruka project.
#
# The Python side never draws; it writes tidy CSVs under out/fig/<name>/data/
# and calls this script with the data directory and the figure type.  That keeps
# the figures reproducible from the tables alone and keeps ggplot2 in charge of
# how they look.
#
# Usage:
#   Rscript R/plots.R heatmap  out/fig/heatmap/data out/fig/heatmap/heatmap.png
#   Rscript R/plots.R paths    out/fig/paths/data   out/fig/paths/paths.png
#   Rscript R/plots.R basins   out/fig/basins/data  out/fig/basins/basins.png
#   Rscript R/plots.R section  out/fig/section/data out/fig/section/section.png

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(scales)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("čekám: plots.R <typ> <datový adresář> <výstupní png>")
}

kind <- args[1]
data_dir <- args[2]
out_path <- args[3]

read_csv_simple <- function(name) {
  path <- file.path(data_dir, name)
  if (!file.exists(path)) stop(sprintf("chybí datový soubor %s", path))
  utils::read.csv(path, stringsAsFactors = FALSE)
}

read_meta <- function() {
  path <- file.path(data_dir, "meta.json")
  if (!file.exists(path)) return(list())
  jsonlite::fromJSON(path, simplifyVector = TRUE)
}

# Shared look: a quiet grey ground, the hand in relief, no chartjunk.
theme_ruka <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = "grey92", linewidth = 0.3),
      plot.title = element_text(face = "bold", size = base_size * 1.1),
      plot.subtitle = element_text(colour = "grey30"),
      legend.position = "right"
    )
}

# The hand as a faint relief background.  Deliberately drawn with a fixed
# colour rather than a fill scale: the same panel also maps `fill` to the data
# being shown, and two fill scales in one plot is a recipe for a silent override.
hand_layer <- function(grid, alpha = 0.35) {
  grid$shade <- scales::rescale(grid$z, to = c(0.35, 0.85))
  list(
    geom_raster(
      data = grid,
      aes(x = x, y = y, alpha = shade),
      fill = "grey35", interpolate = TRUE, show.legend = FALSE
    ),
    scale_alpha_identity()
  )
}

# ------------------------------------------------------------------ heatmap
plot_heatmap <- function() {
  grid <- read_csv_simple("grid.csv")
  meta <- read_meta()

  ggplot(grid, aes(x = x, y = y, fill = z)) +
    geom_raster(interpolate = TRUE) +
    geom_contour(aes(z = z), breaks = seq(2, 30, by = 2),
                 colour = "white", linewidth = 0.18, alpha = 0.55) +
    scale_fill_viridis_c(
      option = "D", direction = -1,
      name = "výška nad\ndeskou (mm)"
    ) +
    coord_fixed() +
    labs(
      x = "x (mm) — zápěstí → konečky",
      y = "y (mm)",
      title = paste0(meta$name, ": výškové pole ruky"),
      subtitle = sprintf("sklon %g°, mřížka %g mm, max %.1f mm",
                         meta$tilt, meta$resolution, max(grid$z))
    ) +
    theme_ruka()
}

# -------------------------------------------------------------------- paths
plot_paths <- function() {
  grid <- read_csv_simple("grid.csv")
  paths <- read_csv_simple("paths.csv")
  meta <- read_meta()

  exit_colours <- c(
    edge = "#1f6fb2", stuck = "#c1272d",
    max_steps = "#8a8a8a", no_skin = "#cccccc"
  )

  ggplot() +
    hand_layer(grid, alpha = 0.30) +
    geom_path(
      data = paths, aes(x = x, y = y, group = trace, colour = exit),
      linewidth = 0.25, alpha = 0.30
    ) +
    geom_point(
      data = paths[paths$step == 0, ],
      aes(x = x, y = y), colour = "#f0a000", size = 1.6, shape = 16
    ) +
    scale_colour_manual(values = exit_colours, name = "konec", drop = FALSE) +
    coord_fixed() +
    labs(
      x = "x (mm)", y = "y (mm)",
      title = meta$title %||% "cesty kapek",
      subtitle = paste0(meta$n_drops %||% "?", " kapek",
                        if (!is.null(meta$model))
                          sprintf(", model %s, R = %g mm",
                                  meta$model, meta$drop_radius %||% NA)
                        else "")
    ) +
    theme_ruka()
}

`%||%` <- function(a, b) if (is.null(a)) b else a

# ------------------------------------------------------------------- basins
plot_basins <- function() {
  grid <- read_csv_simple("grid.csv")
  basins <- read_csv_simple("basins.csv")
  meta <- read_meta()

  # The labels may be coarse ("bok prstu") or per-finger ("index: bok"), so the
  # palette is built from whatever is actually present rather than from a fixed
  # list.  A fixed list silently turns unknown labels grey, which looks like
  # "no data" instead of "a category I forgot".
  present <- unique(basins$region)
  coarse_colours <- c(
    "koneček" = "#1f6fb2", "meziprstí" = "#d9534f", "bok prstu" = "#e08a1e",
    "okraj dlaně" = "#7a4fa3", "zápěstí" = "#2e8b57"
  )
  finger_colours <- c(
    "index: bok" = "#e08a1e", "index: koneček" = "#1f6fb2",
    "middle: bok" = "#b8860b", "middle: koneček" = "#2e8b57",
    "ring: bok" = "#8c6d1f", "ring: koneček" = "#4a90a4",
    "little: bok" = "#a0a0a0", "little: koneček" = "#6a4c93",
    "thumb: bok" = "#c06060", "thumb: koneček" = "#40826d"
  )
  palette <- c(coarse_colours, finger_colours)
  missing <- setdiff(present, names(palette))
  if (length(missing) > 0) {
    extra <- scales::hue_pal()(length(missing))
    names(extra) <- missing
    palette <- c(palette, extra)
  }
  region_colours <- palette[present]
  basins$region <- factor(basins$region, levels = present)

  p_where <- ggplot() +
    hand_layer(grid, alpha = 0.30) +
    geom_point(
      data = basins, aes(x = x, y = y, fill = region),
      shape = 22, size = 2.6, stroke = 0
    ) +
    scale_fill_manual(values = region_colours, name = "kam dojede", drop = FALSE) +
    coord_fixed() +
    labs(x = "x (mm)", y = "y (mm)", title = "kam kapka dojede") +
    theme_ruka() +
    theme(legend.position = "bottom")

  p_spread <- ggplot() +
    hand_layer(grid, alpha = 0.30) +
    geom_point(
      data = basins, aes(x = x, y = y, fill = spread),
      shape = 22, size = 2.6, stroke = 0
    ) +
    scale_fill_viridis_c(option = "inferno", name = "rozptyl\nkonců (mm)") +
    coord_fixed() +
    labs(x = "x (mm)", y = NULL,
         title = sprintf("rozptyl z %d replik", meta$n_reps %||% 1)) +
    theme_ruka()

  p_purity <- NULL
  if ("purity" %in% names(basins)) {
    p_purity <- ggplot() +
      hand_layer(grid, alpha = 0.30) +
      geom_point(
        data = basins, aes(x = x, y = y, fill = purity),
        shape = 22, size = 2.6, stroke = 0
      ) +
      scale_fill_gradientn(
        colours = c("#b2182b", "#f4a582", "#f7f7f7", "#92c5de", "#2166ac"),
        limits = c(0, 1), name = "podíl\nnejčastějšího\nkonce"
      ) +
      coord_fixed() +
      labs(x = "x (mm)", y = NULL, title = "jak je osud rozhodnutý") +
      theme_ruka()
  }

  panels <- Filter(Negate(is.null), list(p_where, p_spread, p_purity))
  combined <- wrap_plots(panels, nrow = 1) +
    plot_annotation(
      title = meta$title %||% "mapa povodí",
      subtitle = sprintf("%d startů, %d replik na start, mřížka %g mm",
                         meta$n_starts %||% nrow(basins),
                         meta$n_reps %||% 1, meta$resolution %||% NA),
      theme = theme_ruka()
    )
  combined
}

# ------------------------------------------------------------------ section
plot_section <- function() {
  section <- read_csv_simple("section.csv")
  meta <- read_meta()

  ggplot(section, aes(x = y, y = z)) +
    geom_area(fill = "#7fb2d6", alpha = 0.6) +
    geom_line(colour = "#1f4e79", linewidth = 0.7) +
    geom_hline(yintercept = 0, colour = "grey30", linewidth = 0.3) +
    labs(
      x = "y (mm)", y = "výška (mm)",
      title = sprintf("řez v x = %.1f mm", meta$at_x %||% 0),
      subtitle = "profil napříč rukou: hřebeny prstů a sedla mezi nimi"
    ) +
    theme_ruka()
}

# --------------------------------------------------------------- trajectories
plot_trajectories <- function() {
  grid <- read_csv_simple("grid.csv")
  paths <- read_csv_simple("paths.csv")
  meta <- read_meta()

  regions <- read_csv_simple("traces.csv")
  paths <- merge(paths, regions, by = "trace", all.x = TRUE)

  ggplot(paths, aes(x = x, y = y, group = trace, colour = reason)) +
    hand_layer(grid, alpha = 0.25) +
    geom_path(linewidth = 0.4, alpha = 0.5) +
    scale_colour_manual(
      values = c(L0 = "#1f6fb2", L1 = "#c1272d", L2 = "#2e8b57"),
      name = "model"
    ) +
    coord_fixed() +
    labs(x = "x (mm)", y = "y (mm)", title = meta$title %||% "srovnání modelů") +
    theme_ruka()
}

# ------------------------------------------------------- model comparison
plot_comparison <- function() {
  grid <- read_csv_simple("grid.csv")
  comp <- read_csv_simple("comparison.csv")
  starts <- read_csv_simple("starts.csv")
  meta <- read_meta()

  model_colours <- c(L0 = "#1f6fb2", L1 = "#c1272d", L2 = "#2e8b57")
  comp$model <- factor(comp$model, levels = names(model_colours))

  ggplot() +
    hand_layer(grid, alpha = 0.28) +
    geom_segment(
      data = merge(comp, starts, by = "start"),
      aes(x = x, y = y, xend = end_x, yend = end_y, colour = model),
      linewidth = 0.55, arrow = arrow(length = unit(0.08, "cm")),
      alpha = 0.85
    ) +
    geom_point(data = starts, aes(x = x, y = y), colour = "black",
               size = 1.5, shape = 16) +
    scale_colour_manual(values = model_colours, name = "model") +
    coord_fixed() +
    labs(
      x = "x (mm)", y = "y (mm)",
      title = meta$title %||% "srovnání modelů",
      subtitle = paste0("stejné starty, stejná ruka; ",
                        "šipka = kam který model kapku donese")
    ) +
    theme_ruka()
}

# -------------------------------------------------------------- patterns
plot_patterns <- function() {
  grid <- read_csv_simple("grid.csv")
  pat <- read_csv_simple("pattern_starts.csv")
  meta <- read_meta()

  pat$pattern <- factor(pat$pattern,
                        levels = c("poisson", "distal", "radial",
                                   "vortex", "feather", "aligned"))

  p_map <- ggplot(pat, aes(x = x, y = y, fill = purity)) +
    geom_point(shape = 22, size = 2.4, stroke = 0) +
    scale_fill_gradientn(
      colours = c("#b2182b", "#f4a582", "#f7f7f7", "#92c5de", "#2166ac"),
      limits = c(0, 1), name = "podíl\nnejčastějšího\nkonce"
    ) +
    coord_fixed() +
    facet_wrap(~pattern, ncol = 3) +
    labs(x = "x (mm)", y = "y (mm)",
         title = meta$title %||% "vliv patternu chlupů",
         subtitle = paste0("každý bod = start; modrý = osud je rozhodnutý, ",
                           "červený = kapka se rozhoduje podle šumu")) +
    theme_ruka(base_size = 9) +
    theme(panel.grid = element_blank())

  p_unc <- ggplot(pat, aes(x = pattern, y = purity, fill = pattern)) +
    geom_boxplot(outlier.size = 0.6, linewidth = 0.3) +
    scale_fill_brewer(palette = "Set2", guide = "none") +
    scale_y_continuous(limits = c(0, 1)) +
    labs(x = NULL, y = "podíl nejčastějšího konce",
         title = "jak moc pattern rozhoduje",
         subtitle = "nízko = kapka si vybírá podle šumu") +
    theme_ruka(base_size = 9) +
    theme(axis.text.x = element_text(angle = 20, hjust = 1))

  p_map / p_unc + plot_layout(heights = c(2.2, 1))
}

# ------------------------------------------------------------ hair field
plot_hair <- function() {
  d <- read_csv_simple("orientation.csv")
  meta <- read_meta()

  # angle is on a half-turn; map it to hue so opposite directions look alike
  d$angle_deg <- (d$angle * 180 / pi) %% 180
  d$trusted <- d$strength > 0.25

  ggplot(d[d$trusted, ], aes(x = col, y = -row, fill = angle_deg)) +
    geom_raster() +
    scale_fill_gradientn(
      colours = c("#1f6fb2", "#2e8b57", "#e08a1e", "#b2182b", "#7a4fa3",
                  "#1f6fb2"),
      breaks = c(0, 45, 90, 135), limits = c(0, 180),
      name = "směr chlupu"
    ) +
    coord_fixed() +
    labs(x = "px", y = "px",
         title = "směrové pole chlupů z fotky",
         subtitle = sprintf("průměrná síla orientace %.2f; netransparentní jen pixely nad prahem",
                            meta$mean_strength %||% NA)) +
    theme_ruka(base_size = 9) +
    theme(panel.grid = element_blank(),
          legend.key.width = unit(0.5, "cm"))
}

# ------------------------------------------------------------ calibration
plot_calibration <- function() {
  grid <- read_csv_simple("grid.csv")
  paths <- read_csv_simple("paths.csv")
  meta <- read_meta()

  ggplot() +
    hand_layer(grid, alpha = 0.30) +
    geom_path(data = paths, aes(x = x, y = y, colour = trace, group = trace),
              linewidth = 1.0) +
    geom_point(data = paths[paths$step == 0, ], aes(x = x, y = y),
               colour = "black", size = 2) +
    scale_colour_manual(
      values = c(measured = "#c1272d", simulated = "#1f6fb2"),
      name = NULL
    ) +
    coord_fixed() +
    labs(x = "x (mm)", y = "y (mm)",
         title = meta$title %||% "kalibrace",
         subtitle = sprintf("Fréchet %.1f mm, délky %.0f vs %.0f mm",
                            meta$frechet_mm %||% NA, meta$measured_mm %||% NA,
                            meta$simulated_mm %||% NA)) +
    theme_ruka()
}

# ------------------------------------------------------------------- driver
p <- switch(
  kind,
  heatmap = plot_heatmap(),
  paths = plot_paths(),
  basins = plot_basins(),
  section = plot_section(),
  trajectories = plot_trajectories(),
  comparison = plot_comparison(),
  patterns = plot_patterns(),
  hair = plot_hair(),
  calibration = plot_calibration(),
  stop(sprintf("neznámý typ grafu '%s'", kind))
)

width <- switch(kind, heatmap = 9, paths = 9, basins = 15, section = 6.4,
                trajectories = 9, comparison = 9, patterns = 10, hair = 7,
                calibration = 8, 9)
height <- switch(kind, heatmap = 5, paths = 5, basins = 5.2, section = 4.4,
                 trajectories = 5, comparison = 5.4, patterns = 8, hair = 7,
                 calibration = 5.5, 5)

dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
ggsave(out_path, p, width = width, height = height, dpi = 200, bg = "white")
cat(sprintf("-> %s\n", out_path))
