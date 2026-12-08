source("scripts/bmjgh_figures/theme.R")

input_files <- "outputs/core2026/02_sensitivity/review_round3/validation_windows.csv"
v <- read.csv(input_files, na.strings = c("", "Not available"))
v <- subset(v, !is.na(later_predicted_observed))
stopifnot(nrow(v) == 9)
d <- data.frame(country = v$country, year = as.character(v$later_window),
                ratio = v$later_predicted_observed, delay = v$peak_delay_days)
d$country <- factor(sub("_", " ", d$country), country_levels)
d <- d[order(d$country, d$year), ]
d$setting <- factor(paste(d$country, d$year, sep = ", "), rev(paste(d$country, d$year, sep = ", ")))
a <- ggplot(d, aes(ratio, setting)) +
  geom_vline(xintercept = 1, linewidth = .4, linetype = "dashed", colour = "#777D82") +
  geom_segment(aes(x = 1, xend = ratio, yend = setting), linewidth = .75, colour = "#B6C7D0") +
  geom_point(colour = bmj_outcome[["Cases"]], size = 2.3) +
  scale_x_log10(breaks = c(.2, .5, 1, 2, 5, 15), labels = c("0.2", "0.5", "1", "2", "5", "15")) +
  labs(title = "A: Predicted and observed case totals", x = "Predicted / observed", y = NULL)
b <- ggplot(d, aes(delay, setting)) +
  geom_vline(xintercept = 0, linewidth = .4, linetype = "dashed", colour = "#777D82") +
  geom_segment(aes(x = 0, xend = delay, yend = setting), linewidth = .75, colour = "#B6C7D0") +
  geom_point(colour = bmj_outcome[["Cases"]], size = 2.3) +
  scale_x_continuous(breaks = scales::breaks_pretty(5)) +
  labs(title = "B: Difference in peak timing", x = "Predicted minus observed peak (days)", y = NULL)
figure <- a | b
caption <- paste("**Figure S7. Case totals and peak timing in post-training holdout surveillance.**",
  "**A**, Ratio of predicted to observed cases in the post-training surveillance year excluded from fitting across all nine settings (2024 in Thailand; 2025 in the remaining eight settings).",
  "**B**, Difference between the midpoints of the predicted and observed peak reporting intervals. Positive values denote later predicted peaks.")
save_figure("S7", figure, list(A = a, B = b), list(A = d, B = d), caption, height = 98)
