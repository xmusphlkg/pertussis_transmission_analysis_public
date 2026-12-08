source("scripts/bmjgh_figures/supplement_style.R")

d <- read.csv("source_data/figures/figureS4.csv")
for (field in c("period_start", "period_end", "plot_date")) d[[field]] <- as.Date(d[[field]])
stopifnot(nrow(d) == 1250, length(unique(d$country)) == 9)
figure_country_labels <- setNames(country_levels, figure_countries)
plots <- list()
for (i in seq_along(figure_countries)) {
  country <- figure_countries[i]
  z <- d[d$country == country, ]
  context <- unique(z[c("native_frequency", "train_start", "train_end")])
  zones <- do.call(rbind, lapply(unique(z$role), function(role) {
    x <- z[z$role == role, ]
    data.frame(start = min(x$period_start), end = max(x$period_end), role = role)
  }))
  zones$window <- factor(
    ifelse(zones$role == "other_nontraining", "posttraining_holdout", zones$role),
    levels = c("training", "posttraining_holdout", "pretraining_backcast"),
    labels = c("Fitting", "Post-training", "Pretraining backcast")
  )
  identity <- paste(
    figure_country_labels[[country]],
    if (country == "United_States") "annual" else switch(context$native_frequency,
      monthly = "monthly", weekly = "weekly", mixed_annual_quarterly_or_other = "annual / quarterly"
    ),
    sep = " | "
  )
  z$setting <- identity
  end_date <- max(z$period_end)
  cutoff <- as.Date(paste0(context$train_end + 1, "-01-01"))
  start_date <- min(z$period_start)
  first_yr <- as.Date(paste0(format(start_date, "%Y"), "-01-01"))
  last_yr <- as.Date(paste0(format(end_date - 1, "%Y"), "-01-01"))
  span_days <- as.numeric(last_yr - first_yr)
  if (span_days > 4500) {
    mid_yr <- as.Date(paste0(round((as.integer(format(first_yr, "%Y")) + as.integer(format(last_yr, "%Y"))) / 2), "-01-01"))
    breaks <- unique(c(first_yr, mid_yr, last_yr))
  } else {
    breaks <- seq(as.Date(paste0(context$train_start, "-01-01")), last_yr, by = "4 years")
    breaks <- breaks[as.numeric(last_yr - breaks) >= 700 & as.numeric(breaks - first_yr) >= 700]
    breaks <- unique(sort(c(first_yr, breaks, last_yr)))
    if (length(breaks) > 4) breaks <- breaks[c(1, ceiling(length(breaks) / 2), length(breaks))]
  }
  p <- ggplot(z) +
    geom_rect(data = zones, aes(xmin = start, xmax = end, ymin = -Inf, ymax = Inf, fill = window),
              inherit.aes = FALSE, colour = NA, show.legend = c(fill = TRUE, colour = FALSE)) +
    geom_vline(xintercept = cutoff, colour = "#777777", linetype = "dotted", linewidth = .3) +
    geom_point(aes(plot_date, observed_cases, colour = "Observed"), size = .9, alpha = .85,
               show.legend = c(colour = TRUE, fill = FALSE)) +
    geom_line(aes(plot_date, expected_cases, colour = "Fitted / predicted"), linewidth = .42,
              show.legend = c(colour = TRUE, fill = FALSE)) +
    facet_wrap(~setting) +
    scale_fill_manual(values = c("Fitting" = "#FFFFFF", "Post-training" = "#EBF3F9", "Pretraining backcast" = "#F4EFEA"),
                      name = NULL, drop = FALSE) +
    scale_colour_manual(values = c("Observed" = "#303030", "Fitted / predicted" = "#0072B2"), name = NULL) +
    scale_x_date(breaks = breaks, date_labels = "%Y", expand = expansion(mult = c(.02, .02))) +
    scale_y_continuous(breaks = scales::breaks_pretty(n = 3),
                       labels = scales::label_number(accuracy = NULL, scale_cut = scales::cut_short_scale()),
                       limits = c(0, NA), expand = expansion(mult = c(0, .09))) +
    labs(x = if (i >= 7) "Surveillance interval" else NULL, y = if (i %in% c(1, 4, 7)) "Reported cases" else NULL) +
    theme(legend.position = "bottom", legend.key.height = grid::unit(3, "mm"),
          legend.key.width = grid::unit(4, "mm"), legend.margin = margin(0, 0, 0, 0), legend.box = "vertical") +
    guides(colour = guide_legend(order = 1, override.aes = list(shape = c(16, NA), linetype = c(0, 1), linewidth = c(0, .45))),
           fill = guide_legend(order = 2, override.aes = list(colour = "#999999", linewidth = .2)))
  plots[[i]] <- p
}
composite <- wrap_plots(plots, ncol = 3, guides = "collect") +
  plot_annotation(tag_levels = "a") & theme(legend.position = "bottom")

export_supplement(composite, "S4", 183, 210)
