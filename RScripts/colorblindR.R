# Installation (requires devtools/remotes)
remotes::install_github("clauswilke/colorblindr")

library(colorblindr)
library(ggplot2)

# Create a sample plot with your colors
p <- 
  ggplot(mtcars, aes(wt, mpg, color = factor(cyl))) +
  geom_point(size = 3) +
  scale_color_manual(values = c("gold", "blue", "violet"))

# Check for colorblindness issues
p|>cvd_grid()
