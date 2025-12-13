# file for profiling feature selection methods

# load necessary libraries
# Data manipulation
library(dplyr)
library(tidyr)

# Data visualization
library(ggplot2)
library(corrplot)
library(gridExtra)

# Profiling and feature selection
library(FactoMineR)
library(factoextra)

# Statistical tests
library(car)
library(MASS)

# Additional utilities
library(GGally)
library(reshape2)
library(e1071)  # For skewness and kurtosis


## Load dataset
# Create directory for outputs and figures
if (!dir.exists("outputs")) dir.create("outputs")
if (!dir.exists("outputs/figures/profilingFeatureSelection")) dir.create("outputs/figures/profilingFeatureSelection")
if (!dir.exists("outputs/figures/profilingFeatureSelection/profilingFeatureSelection")) dir.create("outputs/figures/profilingFeatureSelection/profilingFeatureSelection")


# Load the cleaned dataset from previous step
data_clean <- readRDS("aug_train_cleaned.rds")

cat("Dataset dimensions:", nrow(data_clean), "rows x", ncol(data_clean), "columns\n")
cat("\n=== Structure of cleaned data ===\n")
str(data_clean)

## Univariate profiling
cat("=== Target Variable Analysis ===\n\n")

# Target distribution
target_table <- table(data_clean$target)
target_prop <- prop.table(target_table)

cat("Target distribution:\n")
print(target_table)
cat("\nTarget proportions:\n")
print(round(target_prop, 4))

# Calculate imbalance ratio
imbalance_ratio <- target_table[1] / target_table[2]
cat("\nImbalance ratio (0:1):", round(imbalance_ratio, 2), "\n")
cat("Dataset is", ifelse(imbalance_ratio > 1.5, "IMBALANCED", "relatively balanced"), "\n")

# Visualization
target_var_distrib <- ggplot(data_clean, aes(x = factor(target), fill = factor(target))) +
  geom_bar() +
  geom_text(stat = 'count', aes(label = after_stat(count)), vjust = -0.5) +
  scale_fill_manual(values = c("0" = "steelblue", "1" = "coral")) +
  labs(title = "Target Variable Distribution",
       subtitle = paste("Not looking for job change (0) vs Looking for job change (1)"),
       x = "Target",
       y = "Count",
       fill = "Target") +
  theme_minimal() +
  theme(legend.position = "bottom")
print(target_var_distrib)

# Save the plot
ggsave("outputs/figures/profilingFeatureSelection/01_target_variable_distribution.png", 
       plot = target_var_distrib, width = 6, height = 4)

cat("\n=== Numeric Variables Profiling ===\n\n")

# Select numeric variables (excluding derived outlier indicators)
numeric_vars <- c("city_development_index", "training_hours", 
                  "experience_years", "last_new_job_years", 
                  "company_size_numeric")

# Summary statistics
cat("Summary statistics for numeric variables:\n")
summary(data_clean[, numeric_vars])

# Detailed statistics
cat("\n=== Detailed Statistics ===\n")
for (var in numeric_vars) {
  cat("\n", var, ":\n")
  cat("  Mean:", round(mean(data_clean[[var]], na.rm = TRUE), 3), "\n")
  cat("  Median:", round(median(data_clean[[var]], na.rm = TRUE), 3), "\n")
  cat("  SD:", round(sd(data_clean[[var]], na.rm = TRUE), 3), "\n")
  cat("  Min:", round(min(data_clean[[var]], na.rm = TRUE), 3), "\n")
  cat("  Max:", round(max(data_clean[[var]], na.rm = TRUE), 3), "\n")
  cat("  Skewness:", round(e1071::skewness(data_clean[[var]], na.rm = TRUE), 3), "\n")
  cat("  Kurtosis:", round(e1071::kurtosis(data_clean[[var]], na.rm = TRUE), 3), "\n")
}

# Histograms
par(mfrow = c(2, 3), mar = c(4, 4, 2, 1))
for (var in numeric_vars) {
  hist(data_clean[[var]], 
       main = paste("Distribution:", var),
       xlab = var,
       col = "lightblue",
       breaks = 30)
  
  # Add density curve
  lines(density(data_clean[[var]], na.rm = TRUE), col = "red", lwd = 2)
}
par(mfrow = c(1, 1))

cat("\n", strrep("=", 80), "\n")
cat("=== PROFILING BY TARGET VARIABLE ===\n")
cat(strrep("=", 80), "\n\n")

cat("Assignment Emphasis: 'Profiling: Binary Target'\n\n")

cat("OBJECTIVE: Understand how each feature differs between:\n")
cat("  - Group 0: Not looking for job change (n =", sum(data_clean$target == 0), ")\n")
cat("  - Group 1: Looking for job change (n =", sum(data_clean$target == 1), ")\n\n")

cat(strrep("-", 80), "\n")
cat("PART 1: NUMERIC VARIABLES BY TARGET\n")
cat(strrep("-", 80), "\n\n")

# Side-by-side comparison for numeric variables
for (var in numeric_vars) {
  cat("\n=== ", var, " ===\n")
  
  # Calculate statistics by target group
  stats_by_target <- data_clean %>%
    group_by(target) %>%
    summarise(
      Mean = round(mean(.data[[var]], na.rm = TRUE), 3),
      Median = round(median(.data[[var]], na.rm = TRUE), 3),
      SD = round(sd(.data[[var]], na.rm = TRUE), 3),
      Min = round(min(.data[[var]], na.rm = TRUE), 3),
      Max = round(max(.data[[var]], na.rm = TRUE), 3),
      Q1 = round(quantile(.data[[var]], 0.25, na.rm = TRUE), 3),
      Q3 = round(quantile(.data[[var]], 0.75, na.rm = TRUE), 3)
    ) %>%
    mutate(target = ifelse(target == 0, "Not_Looking", "Looking"))
  
  print(stats_by_target)
  
  # T-test or Wilcoxon test
  group0 <- data_clean %>% filter(target == 0) %>% pull(.data[[var]])
  group1 <- data_clean %>% filter(target == 1) %>% pull(.data[[var]])
  
  # Remove NA values
  group0 <- group0[!is.na(group0)]
  group1 <- group1[!is.na(group1)]
  
  # Perform t-test
  t_test_result <- t.test(group0, group1)
  
  cat("\nStatistical Test (t-test):\n")
  cat("  t-statistic:", round(t_test_result$statistic, 4), "\n")
  cat("  p-value:", format.pval(t_test_result$p.value, digits = 4), "\n")
  cat("  Significance:", ifelse(t_test_result$p.value < 0.001, "***",
                                 ifelse(t_test_result$p.value < 0.01, "**",
                                        ifelse(t_test_result$p.value < 0.05, "*", "NS"))), "\n")
  
  # Effect size (Cohen's d)
  pooled_sd <- sqrt(((length(group0) - 1) * sd(group0)^2 + (length(group1) - 1) * sd(group1)^2) / 
                    (length(group0) + length(group1) - 2))
  cohens_d <- (mean(group0) - mean(group1)) / pooled_sd
  
  cat("  Cohen's d (effect size):", round(cohens_d, 4), "\n")
  cat("  Interpretation:", ifelse(abs(cohens_d) < 0.2, "negligible",
                                  ifelse(abs(cohens_d) < 0.5, "small",
                                         ifelse(abs(cohens_d) < 0.8, "medium", "large"))), "\n")
}

cat("\n", strrep("-", 80), "\n")
cat("PART 2: CATEGORICAL VARIABLES BY TARGET\n")
cat(strrep("-", 80), "\n\n")

categorical_vars_profile <- c("gender", "relevent_experience", "enrolled_university",
                              "education_level", "major_discipline", "company_size",
                              "company_type")

for (var in categorical_vars_profile) {
  cat("\n=== ", var, " ===\n\n")
  
  # Create contingency table
  contingency <- table(data_clean[[var]], data_clean$target)
  
  # Calculate proportions within each category
  prop_by_category <- prop.table(contingency, margin = 1)
  
  # Create detailed comparison table
  comparison_df <- as.data.frame(contingency)
  names(comparison_df) <- c(var, "Target", "Count")
  
  comparison_wide <- comparison_df %>%
    pivot_wider(names_from = Target, values_from = Count, names_prefix = "Count_") %>%
    mutate(
      Total = Count_0 + Count_1,
      Prop_Not_Looking = round(Count_0 / Total * 100, 1),
      Prop_Looking = round(Count_1 / Total * 100, 1),
      Looking_Rate = round(Count_1 / Total * 100, 1)
    ) %>%
    arrange(desc(Looking_Rate))
  
  print(comparison_wide)
  
  # Chi-square test
  chi_test <- chisq.test(contingency)
  
  # Cramer's V
  n <- sum(contingency)
  min_dim <- min(nrow(contingency), ncol(contingency)) - 1
  cramers_v <- sqrt(chi_test$statistic / (n * min_dim))
  
  cat("\nStatistical Test (Chi-square):\n")
  cat("  Chi-square statistic:", round(chi_test$statistic, 4), "\n")
  cat("  p-value:", format.pval(chi_test$p.value, digits = 4), "\n")
  cat("  Significance:", ifelse(chi_test$p.value < 0.001, "***",
                                 ifelse(chi_test$p.value < 0.01, "**",
                                        ifelse(chi_test$p.value < 0.05, "*", "NS"))), "\n")
  cat("  Cramer's V (effect size):", round(cramers_v, 4), "\n")
  cat("  Interpretation:", ifelse(cramers_v < 0.1, "negligible",
                                  ifelse(cramers_v < 0.3, "small",
                                         ifelse(cramers_v < 0.5, "medium", "large"))), "\n")
  
  # Highlight categories with highest/lowest looking rates
  if (nrow(comparison_wide) > 0) {
    highest_cat <- as.character(comparison_wide[1, var, drop = TRUE])
    lowest_cat <- as.character(comparison_wide[nrow(comparison_wide), var, drop = TRUE])
    
    cat("\nKey Findings:\n")
    cat("  Highest 'looking' rate:", highest_cat, "(", 
        comparison_wide$Looking_Rate[1], "%)\n")
    cat("  Lowest 'looking' rate:", lowest_cat, "(", 
        comparison_wide$Looking_Rate[nrow(comparison_wide)], "%)\n")
  }
}

cat("\n", strrep("-", 80), "\n")
cat("PART 3: VISUAL COMPARISON - NUMERIC VARIABLES BY TARGET\n")
cat(strrep("-", 80), "\n\n")

cat("Generating boxplots for all numeric variables by target...\n\n")

plots_list <- list()
for (var in numeric_vars) {
  p <- ggplot(data_clean, aes(x = factor(target), y = .data[[var]], fill = factor(target))) +
    geom_boxplot(alpha = 0.7) +
    scale_fill_manual(values = c("0" = "steelblue", "1" = "coral"),
                     labels = c("Not Looking", "Looking")) +
    labs(title = paste(var, "by Target"),
         x = "Target",
         y = var,
         fill = "Job Change") +
    theme_minimal() +
    theme(legend.position = "bottom")
  plots_list[[var]] <- p
}

# Create a grob from the list of ggplot objects without drawing immediately
g_num_box <- do.call(arrangeGrob, c(plots_list, ncol = 2))

# Save the arranged plot
ggsave("outputs/figures/profilingFeatureSelection/02_numeric_boxplots_by_target.png", plot = g_num_box,
    width = 12, height = 10, dpi = 150)

cat("Boxplots saved to: outputs/figures/profilingFeatureSelection/02_numeric_boxplots_by_target.png\n")
cat("\n", strrep("=", 80), "\n\n")


cat("\n=== Categorical Variables Profiling ===\n\n")

# Select categorical variables
categorical_vars <- c("gender", "relevent_experience", "enrolled_university",
                      "education_level", "major_discipline", "company_size",
                      "company_type", "experience", "last_new_job")

# Frequency tables
for (var in categorical_vars) {
  cat("\n=== ", var, " ===\n")
  freq_table <- table(data_clean[[var]], useNA = "always")
  prop_table <- prop.table(freq_table)
  
  result <- data.frame(
    Category = names(freq_table),
    Frequency = as.vector(freq_table),
    Percentage = round(as.vector(prop_table) * 100, 2)
  )
  print(result)
}

# Visualizations for key categorical variables
key_cat_vars <- c("gender", "relevent_experience", "enrolled_university", 
                  "education_level", "company_type")

plots_list2 <- list()
for (var in key_cat_vars) {
  # Create frequency table
  freq_data <- data_clean %>%
    count(.data[[var]]) %>%
    mutate(percentage = n / sum(n) * 100) %>%
    arrange(desc(n))
  
  p <- ggplot(freq_data, aes(x = reorder(.data[[var]], n), y = n, fill = .data[[var]])) +
    geom_bar(stat = "identity") +
    geom_text(aes(label = paste0(n, "\n(", round(percentage, 1), "%)")), 
              hjust = -0.1, size = 3) +
    coord_flip() +
    labs(title = paste("Distribution:", var),
         x = var,
         y = "Count") +
    theme_minimal() +
    theme(legend.position = "none")
  
  plots_list2[[var]] <- p
}

for (i in seq(1, length(plots_list2), by = 2)) {
  if (i + 1 <= length(plots_list2)) {
    g_arr <- grid.arrange(plots_list2[[i]], plots_list2[[i + 1]], ncol = 2)
    ggsave(paste0("outputs/figures/profilingFeatureSelection/03_categorical_distribution_", i, "_", i+1, ".png"), plot = g_arr,
           width = 12, height = 6, dpi = 150)
  } else {
    print(plots_list2[[i]])
  }
}


## Bivariate analysis
cat("\n=== Bivariate Analysis ===\n\n")
cat("\n=== Correlation Analysis ===\n\n")

# Correlation matrix for numeric variables
numeric_data <- data_clean[, c(numeric_vars, "target")]
cor_matrix <- cor(numeric_data, use = "complete.obs")

cat("Correlation matrix:\n")
print(round(cor_matrix, 3))

# Visualize correlation matrix
png("outputs/figures/profilingFeatureSelection/05_correlation_matrix.png", width = 1000, height = 1000, res = 120)
corrplot(cor_matrix, 
         method = "color",
         type = "upper",
         addCoef.col = "black",
         tl.col = "black",
         tl.srt = 45,
         number.cex = 0.7,
         title = "Correlation Matrix - Numeric Variables",
         mar = c(0, 0, 2, 0))
dev.off()

# Correlation with target
cat("\n=== Correlation with Target ===\n")
target_cor <- cor_matrix[, "target"]
target_cor <- target_cor[names(target_cor) != "target"]
target_cor_sorted <- sort(abs(target_cor), decreasing = TRUE)

cat("\nAbsolute correlation with target (sorted):\n")
print(round(target_cor_sorted, 4))

# Visualize correlation with target
png("outputs/figures/profilingFeatureSelection/06_correlation_with_target.png", width = 1000, height = 600, res = 120)
barplot(target_cor[order(abs(target_cor), decreasing = TRUE)],
        main = "Correlation with Target Variable",
        las = 2,
        col = ifelse(target_cor[order(abs(target_cor), decreasing = TRUE)] > 0, 
                     "steelblue", "coral"),
        ylim = c(-0.3, 0.3))
abline(h = 0, lty = 2)
dev.off()


cat("\n=== Categorical Variables vs Target (Chi-square Tests) ===\n\n")

# Chi-square tests
chi_results <- data.frame(
  Variable = character(),
  ChiSquare = numeric(),
  P_value = numeric(),
  Cramers_V = numeric(),
  Significant = character(),
  stringsAsFactors = FALSE
)

for (var in categorical_vars) {
  # Remove NA for chi-square test
  contingency_table <- table(data_clean[[var]], data_clean$target)
  
  # Perform chi-square test
  chi_test <- chisq.test(contingency_table)
  
  # Calculate Cramer's V (effect size)
  n <- sum(contingency_table)
  min_dim <- min(nrow(contingency_table), ncol(contingency_table)) - 1
  cramers_v <- sqrt(chi_test$statistic / (n * min_dim))
  
  # Store results
  chi_results <- rbind(chi_results, data.frame(
    Variable = var,
    ChiSquare = chi_test$statistic,
    P_value = chi_test$p.value,
    Cramers_V = as.numeric(cramers_v),
    Significant = ifelse(chi_test$p.value < 0.05, "***", 
                        ifelse(chi_test$p.value < 0.10, "*", "NS"))
  ))
}

# Sort by Cramer's V (effect size)
chi_results <- chi_results %>% arrange(desc(Cramers_V))

cat("Chi-square test results (sorted by Cramer's V):\n")
print(chi_results)

cat("\n*** p < 0.05 (significant)\n")
cat("*   p < 0.10 (marginally significant)\n")
cat("NS  p >= 0.10 (not significant)\n")

# Visualize Cramer's V
ass_strength_target <- ggplot(chi_results, aes(x = reorder(Variable, Cramers_V), y = Cramers_V, 
                        fill = Significant)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  scale_fill_manual(values = c("***" = "darkgreen", "*" = "orange", "NS" = "gray")) +
  labs(title = "Association Strength with Target (Cramer's V)",
       x = "Variable",
       y = "Cramer's V",
       fill = "Significance") +
  theme_minimal()

print(ass_strength_target)

ggsave("outputs/figures/profilingFeatureSelection/07_association_strength_target.png", plot = ass_strength_target,
       width = 10, height = 6, dpi = 150)

cat("\n=== Target Proportions by Categorical Variables ===\n\n")

# For each significant categorical variable, show proportions
significant_vars <- chi_results %>% 
  filter(P_value < 0.05) %>% 
  pull(Variable)

for (var in significant_vars[1:min(5, length(significant_vars))]) {
  cat("\n=== ", var, " ===\n")
  
  # Create contingency table with proportions
  prop_table <- prop.table(table(data_clean[[var]], data_clean$target), margin = 1)
  
  # Create data frame for plotting
  prop_df <- as.data.frame(prop_table)
  names(prop_df) <- c(var, "Target", "Proportion")
  
  # Print table
  wide_table <- prop_df %>%
    pivot_wider(names_from = Target, values_from = Proportion)
  print(wide_table)
  
  # Plot
  p <- ggplot(prop_df, aes(x = .data[[var]], y = Proportion, fill = Target)) +
    geom_bar(stat = "identity", position = "dodge") +
    scale_fill_manual(values = c("0" = "steelblue", "1" = "coral"),
                     labels = c("Not looking", "Looking")) +
    labs(title = paste("Target Proportions by", var),
         x = var,
         y = "Proportion") +
    theme_minimal() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  
  print(p)
  ggsave(paste0("outputs/figures/profilingFeatureSelection/08_target_proportions_by_", var, ".png"), 
         plot = p, width = 8, height = 5)
}


## FactoMineR analysis
cat("\n=== Continuous Variables Description with Target (condes) ===\n\n")

# Prepare data for condes
# Convert target to factor for condes
data_for_condes <- data_clean %>%
  mutate(target_factor = factor(target, labels = c("Not_Looking", "Looking")))

# Select relevant columns for analysis
condes_data <- data_for_condes %>%
  dplyr::select(target_factor, all_of(numeric_vars))

# Perform condes analysis
condes_result <- condes(condes_data, num.var = 1)

cat("=== Continuous Variables Description Results ===\n\n")

# Quantitative variables
if (!is.null(condes_result$quanti)) {
  cat("Quantitative variables significantly associated with target:\n")
  print(condes_result$quanti)
  
  cat("\nInterpretation:\n")
  cat("- Correlation: Pearson correlation coefficient\n")
  cat("- p.value: Significance level (< 0.05 indicates significant association)\n")
} else {
  cat("No significant quantitative associations found.\n")
}

# Category description
if (!is.null(condes_result$category)) {
  cat("\n\nCategory means:\n")
  print(condes_result$category)
  
  cat("\nInterpretation:\n")
  cat("- Shows mean values of numeric variables for each target category\n")
}

cat("\n=== Categorical Variables Description with Target (catdes) ===\n\n")

# Prepare data for catdes
catdes_data <- data_for_condes %>%
  dplyr::select(target_factor, all_of(categorical_vars))

# Perform catdes analysis
catdes_result <- catdes(catdes_data, num.var = 1, proba = 0.05)

cat("=== Categorical Variables Description Results ===\n\n")

# Test statistics (chi-square)
if (!is.null(catdes_result$test.chi2)) {
  cat("Chi-square test results:\n")
  print(catdes_result$test.chi2)
  cat("\nVariables are sorted by p-value (most significant first)\n")
  cat("p.value < 0.05 indicates significant association with target\n\n")
}

# Category 1: Not Looking for job change
if (!is.null(catdes_result$category$`Not_Looking`)) {
  cat("\n=== Characteristics of 'Not Looking for Job Change' (0) ===\n")
  print(catdes_result$category$`Not_Looking`)
  cat("\nInterpretation:\n")
  cat("- Cla/Mod: % of this category in the modality\n")
  cat("- Mod/Cla: % of this modality in the category\n")
  cat("- Global: % of this modality in overall dataset\n")
  cat("- p.value: Significance of over/under-representation\n")
  cat("- v.test: Test statistic (|v.test| > 1.96 roughly equals p < 0.05)\n")
}

# Category 2: Looking for job change
if (!is.null(catdes_result$category$`Looking`)) {
  cat("\n\n=== Characteristics of 'Looking for Job Change' (1) ===\n")
  print(catdes_result$category$`Looking`)
  cat("\nInterpretation: Same as above\n")
}

# Quantitative variables by category (if any numeric variables were included)
if (!is.null(catdes_result$quanti)) {
  cat("\n\n=== Quantitative Variables by Category ===\n")
  print(catdes_result$quanti)
}



cat("\n=== Visualizing Most Important Categorical Associations ===\n\n")

# Extract most significant categories for each target level
if (!is.null(catdes_result$category$`Not_Looking`)) {
  not_looking_top <- head(catdes_result$category$`Not_Looking`, 10)
  
  # Convert to data frame if it's a matrix
  if (is.matrix(not_looking_top)) {
    not_looking_top <- as.data.frame(not_looking_top)
  }
  
  # Create a clean variable name
  not_looking_df <- data.frame(
    Category = rownames(not_looking_top),
    V_test = not_looking_top$v.test,
    P_value = not_looking_top$p.value
  )
  
  p1 <- ggplot(not_looking_df, aes(x = reorder(Category, V_test), y = V_test)) +
    geom_bar(stat = "identity", fill = "steelblue") +
    coord_flip() +
    labs(title = "Top 10 Characteristics: Not Looking for Job Change",
         subtitle = "Positive v.test = over-represented",
         x = "Category",
         y = "V-test statistic") +
    theme_minimal()
  
  print(p1)
  ggsave("outputs/figures/profilingFeatureSelection/06_top_characteristics_not_looking.png", plot = p1,
         width = 10, height = 6, dpi = 150)
}

if (!is.null(catdes_result$category$`Looking`)) {
  looking_top <- head(catdes_result$category$`Looking`, 10)
  
  # Convert to data frame if it's a matrix
  if (is.matrix(looking_top)) {
    looking_top <- as.data.frame(looking_top)
  }
  
  looking_df <- data.frame(
    Category = rownames(looking_top),
    V_test = looking_top$v.test,
    P_value = looking_top$p.value
  )
  
  p2 <- ggplot(looking_df, aes(x = reorder(Category, V_test), y = V_test)) +
    geom_bar(stat = "identity", fill = "coral") +
    coord_flip() +
    labs(title = "Top 10 Characteristics: Looking for Job Change",
         subtitle = "Positive v.test = over-represented",
         x = "Category",
         y = "V-test statistic") +
    theme_minimal()
  
  print(p2)
  ggsave("outputs/figures/profilingFeatureSelection/07_top_characteristics_looking.png", plot = p2,
         width = 10, height = 6, dpi = 150)
}


cat("\n=== ADVANCED FACTOMINER VISUALIZATIONS ===\n\n")

# 1. FAMD (Factor Analysis of Mixed Data) - for mixed numeric/categorical data
cat("Performing FAMD (Factor Analysis of Mixed Data)...\n")
cat("This simultaneously analyzes numeric and categorical variables\n\n")

# Prepare data for FAMD
famd_data <- data_for_condes %>%
  dplyr::select(target_factor, all_of(numeric_vars), all_of(categorical_vars[1:min(5, length(categorical_vars))])) %>%
  na.omit()  # FAMD requires complete cases

cat("Data for FAMD:", nrow(famd_data), "complete observations\n")
cat("Variables:", ncol(famd_data) - 1, "(excluding target)\n\n")

# Perform FAMD
famd_result <- FAMD(famd_data, 
                   sup.var = 1,  # target_factor as supplementary
                   ncp = 5,      # Number of components
                   graph = FALSE)

cat("FAMD completed. Variance explained by first 5 dimensions:\n")
print(famd_result$eig)

# Visualize eigenvalues (scree plot)
cat("\n1. Scree Plot - Variance Explained\n")
fviz_screeplot(famd_result, addlabels = TRUE, ylim = c(0, 50),
              main = "FAMD Scree Plot - Variance Explained by Dimensions")

# Visualize variables contribution
cat("\n2. Variable Contributions to Dimension 1\n")
fviz_contrib(famd_result, choice = "var", axes = 1, top = 15,
            title = "Top 15 Variables Contributing to Dimension 1")

cat("\n3. Variable Contributions to Dimension 2\n")
fviz_contrib(famd_result, choice = "var", axes = 2, top = 15,
            title = "Top 15 Variables Contributing to Dimension 2")

# Variables plot (all variables)
cat("\n4. FAMD Variables Plot\n")
fviz_famd_var(famd_result, 
             repel = TRUE,
             col.var = "contrib",
             gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
             title = "FAMD - All Variables",
             legend.title = "Contribution")

# Individuals plot colored by target
cat("\n5. FAMD Individuals Plot (colored by target)\n")
fviz_famd_ind(famd_result, 
             habillage = famd_data$target_factor, # Use habillage for grouping
             palette = c("#00AFBB", "#FC4E07"),
             addEllipses = TRUE,
             ellipse.level = 0.95,
             repel = TRUE,
             title = "FAMD - Individuals colored by Target",
             legend.title = "Target")

# Quantitative variables only
cat("\n6. FAMD - Quantitative Variables\n")
fviz_famd_var(famd_result, "quanti.var", 
             col.var = "contrib",
             gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
             repel = TRUE,
             title = "FAMD - Quantitative Variables")

# Qualitative variables only
cat("\n7. FAMD - Qualitative Variables\n")
fviz_famd_var(famd_result, "quali.var",
             col.var = "contrib",
             gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
             repel = TRUE,
             title = "FAMD - Qualitative Variables")

# 2. MCA (Multiple Correspondence Analysis) - for categorical variables only
cat("\n\n=== MCA (Multiple Correspondence Analysis) for Categorical Variables ===\n\n")

mca_data <- data_for_condes %>%
  dplyr::select(target_factor, all_of(categorical_vars[1:min(6, length(categorical_vars))])) %>%
  na.omit()

cat("Data for MCA:", nrow(mca_data), "complete observations\n")
cat("Categorical variables:", ncol(mca_data) - 1, "\n\n")

# Perform MCA (without sup.var parameter - MCA doesn't support it)
mca_result <- MCA(mca_data,
                 quali.sup = 1,  # target as supplementary qualitative variable
                 ncp = 5,
                 graph = FALSE)

cat("MCA completed. Variance explained:\n")
print(mca_result$eig)

# MCA scree plot
cat("\n8. MCA Scree Plot\n")
fviz_screeplot(mca_result, addlabels = TRUE,
              main = "MCA Scree Plot - Variance Explained")

# MCA variables plot
cat("\n9. MCA Variables Plot\n")
fviz_mca_var(mca_result, 
            col.var = "contrib",
            gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
            repel = TRUE,
            title = "MCA - Categorical Variables")

# MCA individuals colored by target
cat("\n10. MCA Individuals (colored by target)\n")
fviz_mca_ind(mca_result,
            col.ind = mca_data$target_factor,
            palette = c("#00AFBB", "#FC4E07"),
            addEllipses = TRUE,
            ellipse.level = 0.95,
            repel = FALSE,  # Too many points
            alpha.ind = 0.3,
            title = "MCA - Individuals colored by Target")

# Contribution of categories to dimensions
cat("\n11. MCA - Category Contributions to Dim 1 & 2\n")
fviz_contrib(mca_result, choice = "var", axes = 1:2, top = 20,
            title = "Top 20 Category Contributions to Dimensions 1-2")

# 3. Dimension description using dimdesc
cat("\n\n=== Dimension Description (dimdesc) ===\n\n")

# Describe FAMD dimensions
famd_dimdesc <- dimdesc(famd_result, axes = 1:3)

cat("Description of FAMD Dimension 1:\n")
cat("\nQuantitative variables:\n")
if (!is.null(famd_dimdesc$Dim.1$quanti)) {
  print(head(famd_dimdesc$Dim.1$quanti, 10))
}

cat("\nQualitative variables:\n")
if (!is.null(famd_dimdesc$Dim.1$quali)) {
  print(head(famd_dimdesc$Dim.1$quali, 10))
}

cat("\n\nDescription of FAMD Dimension 2:\n")
cat("\nQuantitative variables:\n")
if (!is.null(famd_dimdesc$Dim.2$quanti)) {
  print(head(famd_dimdesc$Dim.2$quanti, 10))
}

cat("\nQualitative variables:\n")
if (!is.null(famd_dimdesc$Dim.2$quali)) {
  print(head(famd_dimdesc$Dim.2$quali, 10))
}

# 4. PCA for numeric variables only (additional analysis)
cat("\n\n=== PCA (Principal Component Analysis) for Numeric Variables ===\n\n")

pca_data <- data_for_condes %>%
  dplyr::select(all_of(numeric_vars)) %>%
  na.omit()

cat("Data for PCA:", nrow(pca_data), "observations\n")
cat("Numeric variables:", ncol(pca_data), "\n\n")

# Perform PCA
pca_result <- PCA(pca_data, 
                 ncp = min(5, ncol(pca_data)),
                 graph = FALSE)

cat("PCA completed. Variance explained:\n")
print(pca_result$eig)

# PCA scree plot
cat("\n12. PCA Scree Plot\n")
fviz_screeplot(pca_result, addlabels = TRUE,
              main = "PCA Scree Plot - Numeric Variables Only")

# PCA variables plot
cat("\n13. PCA Variables (correlation circle)\n")
fviz_pca_var(pca_result,
            col.var = "contrib",
            gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
            repel = TRUE,
            title = "PCA - Numeric Variables Correlation Circle")

# PCA biplot
cat("\n14. PCA Biplot\n")
fviz_pca_biplot(pca_result,
               repel = TRUE,
               col.var = "#FC4E07",
               col.ind = "#00AFBB",
               alpha.ind = 0.3,
               title = "PCA Biplot - Individuals and Variables")

# Variable contributions to PC1 and PC2
cat("\n15. Variable Contributions to PC1\n")
fviz_contrib(pca_result, choice = "var", axes = 1, top = 10,
            title = "Top 10 Variables Contributing to PC1")

cat("\n16. Variable Contributions to PC2\n")
fviz_contrib(pca_result, choice = "var", axes = 2, top = 10,
            title = "Top 10 Variables Contributing to PC2")

# Save FAMD and MCA results for potential use
saveRDS(famd_result, "outputs/famd_result.rds")
saveRDS(mca_result, "outputs/mca_result.rds")
saveRDS(pca_result, "outputs/pca_result.rds")

cat("\n\nFactoMineR analysis objects saved to outputs/\n")



## Feature Importance Summary
cat("\n=== Numeric Variables Importance Ranking ===\n\n")

# Combine different metrics
numeric_importance <- data.frame(
  Variable = names(target_cor),
  Correlation = abs(target_cor),
  stringsAsFactors = FALSE
)

# Add statistical test (t-test for difference in means)
for (var in numeric_vars) {
  t_test <- t.test(data_clean[[var]] ~ data_clean$target)
  numeric_importance$T_statistic[numeric_importance$Variable == var] <- abs(t_test$statistic)
  numeric_importance$P_value[numeric_importance$Variable == var] <- t_test$p.value
}

# Calculate composite score (normalized)
numeric_importance <- numeric_importance %>%
  mutate(
    Norm_Correlation = (Correlation - min(Correlation)) / (max(Correlation) - min(Correlation)),
    Norm_T_stat = (T_statistic - min(T_statistic)) / (max(T_statistic) - min(T_statistic)),
    Composite_Score = (Norm_Correlation + Norm_T_stat) / 2,
    Significant = ifelse(P_value < 0.05, "***", "NS")
  ) %>%
  arrange(desc(Composite_Score))

cat("Numeric variables ranked by importance:\n")
print(numeric_importance)

# Visualize
num_var_importance <- ggplot(numeric_importance, aes(x = reorder(Variable, Composite_Score), 
                               y = Composite_Score, fill = Significant)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  scale_fill_manual(values = c("***" = "darkgreen", "NS" = "gray")) +
  labs(title = "Numeric Variables Importance",
       subtitle = "Composite score based on correlation and t-test",
       x = "Variable",
       y = "Composite Importance Score") +
  theme_minimal()
print(num_var_importance)

ggsave("outputs/figures/profilingFeatureSelection/09_numeric_variables_importance.png", plot = num_var_importance,
       width = 10, height = 6, dpi = 150)


cat("\n=== Categorical Variables Importance Ranking ===\n\n")

# Use chi-square results
categorical_importance <- chi_results %>%
  mutate(
    Norm_ChiSq = (ChiSquare - min(ChiSquare)) / (max(ChiSquare) - min(ChiSquare)),
    Norm_Cramers = (Cramers_V - min(Cramers_V)) / (max(Cramers_V) - min(Cramers_V)),
    Composite_Score = (Norm_ChiSq + Norm_Cramers) / 2
  ) %>%
  arrange(desc(Composite_Score))

cat("Categorical variables ranked by importance:\n")
print(categorical_importance)

# Visualize
cat_var_imp <- ggplot(categorical_importance, aes(x = reorder(Variable, Composite_Score), 
                                   y = Composite_Score, fill = Significant)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  scale_fill_manual(values = c("***" = "darkgreen", "*" = "orange", "NS" = "gray")) +
  labs(title = "Categorical Variables Importance",
       subtitle = "Composite score based on Chi-square and Cramer's V",
       x = "Variable",
       y = "Composite Importance Score") +
  theme_minimal()
print(cat_var_imp)
ggsave("outputs/figures/profilingFeatureSelection/10_categorical_variables_importance.png", plot = cat_var_imp,
       width = 10, height = 6, dpi = 150)

## Feature Selection Recommendations
cat("\n=== Feature Selection Recommendations ===\n\n")

# Select features based on statistical significance and importance

# Numeric features
selected_numeric <- numeric_importance %>%
  filter(P_value < 0.05 | Composite_Score > 0.5) %>%
  pull(Variable)

cat("Selected numeric features (", length(selected_numeric), "):\n")
print(selected_numeric)

# Categorical features
selected_categorical <- categorical_importance %>%
  filter(P_value < 0.05 | Composite_Score > 0.5) %>%
  pull(Variable)

cat("\n\nSelected categorical features (", length(selected_categorical), "):\n")
print(selected_categorical)

# Create final feature list
selected_features <- list(
  numeric = selected_numeric,
  categorical = selected_categorical,
  all = c(selected_numeric, selected_categorical)
)

cat("\n\nTotal selected features:", length(selected_features$all), "\n")

# Create dataset with selected features
data_selected <- data_clean %>%
  dplyr::select(enrollee_id, all_of(selected_features$all), target)

cat("\nDimensions of dataset with selected features:", 
    nrow(data_selected), "rows x", ncol(data_selected), "columns\n")

# Save selected features
saveRDS(selected_features, "selected_features.rds")
cat("\nSelected features list saved to: selected_features.rds\n")

# Save dataset with selected features
saveRDS(data_selected, "data_selected_features.rds")
cat("Dataset with selected features saved to: data_selected_features.rds\n")

# Create directory for outputs if it doesn't exist
if (!dir.exists("outputs")) dir.create("outputs")
if (!dir.exists("outputs/figures/profilingFeatureSelection/profilingFeatureSelection")) dir.create("outputs/figures/profilingFeatureSelection/profilingFeatureSelection")

# Save key figures for report
cat("\nSaving figures for report...\n")

# 1. Target distribution plot
png("outputs/figures/profilingFeatureSelection/target_distribution.png", width = 800, height = 600, res = 120)
target_df <- data.frame(
  Category = c("Not Looking", "Looking"),
  Count = as.numeric(target_table),
  Percentage = as.numeric(target_prop) * 100
)
p <- ggplot(target_df, aes(x = Category, y = Count, fill = Category)) +
  geom_bar(stat = "identity", width = 0.6) +
  geom_text(aes(label = paste0(Count, "\n(", round(Percentage, 1), "%)")), 
            vjust = -0.5, size = 4) +
  scale_fill_manual(values = c("#2E86AB", "#A23B72")) +
  labs(title = "Target Variable Distribution",
       subtitle = "Job Change Intention",
       x = "", y = "Number of Candidates") +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title = element_text(hjust = 0.5, face = "bold"),
        plot.subtitle = element_text(hjust = 0.5))
print(p)
dev.off()

# 2. Correlation matrix
png("outputs/figures/profilingFeatureSelection/correlation_matrix.png", width = 800, height = 800, res = 120)
cor_vars <- c(numeric_vars, "target")
cor_data <- data_clean %>%
  dplyr::select(all_of(cor_vars)) %>%
  na.omit()
cor_matrix <- cor(cor_data)
corrplot(cor_matrix, method = "color", type = "upper",
         addCoef.col = "black", number.cex = 0.7,
         tl.col = "black", tl.srt = 45,
         col = colorRampPalette(c("#6D1A36", "white", "#2E86AB"))(200),
         title = "Correlation Matrix",
         mar = c(0,0,2,0))
dev.off()

# 3. Feature importance ranking
png("outputs/figures/profilingFeatureSelection/feature_importance.png", width = 1000, height = 600, res = 120)

# Standardize columns before combining
numeric_feat <- numeric_importance %>% 
  dplyr::select(Variable, Composite_Score, P_value) %>%
  mutate(Type = "Numeric")

categorical_feat <- categorical_importance %>% 
  dplyr::select(Variable, Composite_Score, P_value) %>%
  mutate(Type = "Categorical")

all_features <- bind_rows(numeric_feat, categorical_feat) %>%
  arrange(desc(Composite_Score)) %>% 
  head(10)

p <- ggplot(all_features, aes(x = reorder(Variable, Composite_Score), y = Composite_Score, fill = Type)) +
  geom_bar(stat = "identity", alpha = 0.8) +
  coord_flip() +
  scale_fill_manual(values = c("Categorical" = "#2E86AB", "Numeric" = "#A23B72")) +
  labs(title = "Top 10 Features by Importance",
       x = "", y = "Composite Importance Score") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"),
        legend.position = "bottom")
print(p)
dev.off()

# 4. Categorical variables by target
png("outputs/figures/profilingFeatureSelection/categorical_by_target.png", width = 1200, height = 1000, res = 120)
key_vars <- c("relevent_experience", "education_level", "company_type", "enrolled_university")
plot_list_cat <- list()

for (var in key_vars) {
  prop_data <- data_clean %>%
    filter(!is.na(.data[[var]])) %>%
    group_by(.data[[var]], target) %>%
    summarise(n = n(), .groups = 'drop') %>%
    group_by(.data[[var]]) %>%
    mutate(prop = n / sum(n)) %>%
    filter(target == 1)
  
  p <- ggplot(prop_data, aes(x = reorder(.data[[var]], prop), y = prop)) +
    geom_bar(stat = "identity", fill = "#2E86AB", alpha = 0.8) +
    geom_text(aes(label = paste0(round(prop*100, 1), "%")), 
              hjust = -0.1, size = 3) +
    coord_flip() +
    scale_y_continuous(labels = scales::percent, limits = c(0, max(prop_data$prop) * 1.15)) +
    labs(title = gsub("_", " ", var),
         x = "", y = "% Looking for Job Change") +
    theme_minimal() +
    theme(plot.title = element_text(hjust = 0.5, face = "bold"))
  
  plot_list_cat[[var]] <- p
}
do.call(grid.arrange, c(plot_list_cat, ncol = 2))
dev.off()

# Save profiling summary
profiling_summary <- list(
  target_table = target_table,
  target_prop = target_prop,
  imbalance_ratio = target_table[1] / target_table[2],
  numeric_importance = numeric_importance,
  categorical_importance = categorical_importance,
  chi_results = chi_results,
  selected_features = selected_features,
  cor_matrix = cor_matrix
)

saveRDS(profiling_summary, "outputs/profiling_summary.rds")
cat("Profiling summary saved to: outputs/profiling_summary.rds\n")


## Multi-collinearity Check
cat("\n=== Multicollinearity Check for Numeric Variables ===\n\n")

# Check VIF (Variance Inflation Factor) for selected numeric variables
if (length(selected_numeric) > 1) {
  # Create a simple linear model with all numeric predictors
  formula_vif <- as.formula(paste("target ~", paste(selected_numeric, collapse = " + ")))
  model_vif <- lm(formula_vif, data = data_clean)
  
  # Calculate VIF
  vif_values <- vif(model_vif)
  
  cat("VIF values for selected numeric variables:\n")
  print(vif_values)
  
  cat("\nInterpretation:\n")
  cat("- VIF < 5: No multicollinearity concern\n")
  cat("- VIF 5-10: Moderate multicollinearity\n")
  cat("- VIF > 10: High multicollinearity (consider removing variable)\n\n")
  
  if (any(vif_values > 10)) {
    cat("WARNING: High multicollinearity detected for:\n")
    print(names(vif_values[vif_values > 10]))
  } else if (any(vif_values > 5)) {
    cat("NOTE: Moderate multicollinearity detected for:\n")
    print(names(vif_values[vif_values > 5]))
  } else {
    cat("No significant multicollinearity detected.\n")
  }
  
  # Visualize VIF
  vif_df <- data.frame(
    Variable = names(vif_values),
    VIF = as.numeric(vif_values)
  )
  
  vif <- ggplot(vif_df, aes(x = reorder(Variable, VIF), y = VIF)) +
    geom_bar(stat = "identity", fill = ifelse(vif_df$VIF > 10, "red",
                                               ifelse(vif_df$VIF > 5, "orange", "steelblue"))) +
    coord_flip() +
    geom_hline(yintercept = 5, linetype = "dashed", color = "orange") +
    geom_hline(yintercept = 10, linetype = "dashed", color = "red") +
    labs(title = "Variance Inflation Factor (VIF)",
         subtitle = "Checking for multicollinearity among numeric predictors",
         x = "Variable",
         y = "VIF") +
    theme_minimal()
    print(vif)
    ggsave("outputs/figures/profilingFeatureSelection/11_vif_multicollinearity.png", plot = vif,
             width = 10, height = 6, dpi = 150)
}


cat("\n\n==============================================================\n")
cat("=== BUSINESS INSIGHTS FROM PROFILING ===\n")
cat("==============================================================\n\n")

cat("1. EMPLOYEE RETENTION PATTERNS:\n\n")

cat("   A. City Development Index Impact:\n")
cat("      - Strong negative correlation (-0.24) with job change\n")
cat("      - Employees in LOW development cities are MORE likely to leave\n")
cat("      - IMPLICATION: Consider location-based retention strategies\n\n")

cat("   B. Experience Level Patterns:\n")
cat("      - Mid-career employees (2-8 years) show HIGHER attrition\n")
cat("      - Very experienced (>20 years) employees are MORE stable\n")
cat("      - Entry-level (<1 year) also at risk\n")
cat("      - IMPLICATION: Target retention at mid-career transition points\n\n")

cat("   C. Company Size Effect:\n")
cat("      - Employees in 50-99 size companies: 32.8% attrition (HIGHEST)\n")
cat("      - Large companies (1000+): Lower attrition (~15%)\n")
cat("      - IMPLICATION: Small/mid companies need stronger retention programs\n\n")

cat("   D. Education Enrollment Status:\n")
cat("      - Full-time students: 37.6% attrition\n")
cat("      - Not enrolled: 21.5% attrition\n")
cat("      - IMPLICATION: Active learners seeking better opportunities\n\n")

cat("   E. Relevant Experience:\n")
cat("      - NO relevant experience: 33.8% attrition\n")
cat("      - HAS relevant experience: 21.5% attrition\n")
cat("      - IMPLICATION: Career switchers are higher risk\n\n")

cat("2. TRAINING INVESTMENT RISKS:\n")
cat("   - Training hours show WEAK correlation with retention (-0.012)\n")
cat("   - Training alone won't prevent attrition\n")
cat("   - Must combine training with:\n")
cat("     • Career development opportunities\n")
cat("     • Competitive compensation\n")
cat("     • Work environment improvements\n\n")

cat("3. HIGH-RISK CANDIDATE PROFILE:\n")
cat("   Candidates most likely to leave after training:\n")
cat("   - Located in low-CDI cities (< 0.7)\n")
cat("   - Mid-career (2-8 years experience)\n")
cat("   - Working in small companies (<100 employees)\n")
cat("   - Currently enrolled in courses\n")
cat("   - No relevant prior experience\n")
cat("   RECOMMENDATION: Screen carefully or require service commitments\n\n")

cat("4. LOW-RISK CANDIDATE PROFILE:\n")
cat("   Candidates likely to stay:\n")
cat("   - Located in high-CDI cities (> 0.9)\n")
cat("   - Senior professionals (15+ years)\n")
cat("   - Working in large companies (1000+)\n")
cat("   - Not pursuing additional education\n")
cat("   - Have relevant experience\n")
cat("   RECOMMENDATION: Prioritize for intensive training programs\n\n")


## Summary and key findings
cat("\n\n==============================================================\n")
cat("=== PROFILING AND FEATURE SELECTION SUMMARY ===\n")
cat("==============================================================\n\n")

cat("1. TARGET VARIABLE:\n")
cat("   - Distribution: Imbalanced (", round(target_prop[1] * 100, 1), "% vs ", 
    round(target_prop[2] * 100, 1), "%)\n", sep = "")
cat("   - This will require attention during modeling (class weights, stratified sampling)\n\n")

cat("2. NUMERIC VARIABLES:\n")
cat("   - Total numeric variables analyzed:", length(numeric_vars), "\n")
cat("   - Selected numeric features:", length(selected_numeric), "\n")
cat("   - Most important numeric features:\n")
print(head(numeric_importance$Variable, 3))

cat("\n3. CATEGORICAL VARIABLES:\n")
cat("   - Total categorical variables analyzed:", length(categorical_vars), "\n")
cat("   - Selected categorical features:", length(selected_categorical), "\n")
cat("   - Most important categorical features:\n")
print(head(categorical_importance$Variable, 3))

cat("\n4. KEY ASSOCIATIONS FOUND:\n")
cat("   - Numeric variables with significant t-test:\n")
significant_numeric <- numeric_importance %>% filter(P_value < 0.05)
print(significant_numeric$Variable)

cat("\n   - Categorical variables with significant chi-square:\n")
significant_categorical <- categorical_importance %>% filter(P_value < 0.05)
print(significant_categorical$Variable)

cat("\n5. MULTICOLLINEARITY:\n")
if (exists("vif_values")) {
  if (any(vif_values > 10)) {
    cat("   - HIGH multicollinearity detected - consider removing some variables\n")
  } else if (any(vif_values > 5)) {
    cat("   - MODERATE multicollinearity detected - monitor during modeling\n")
  } else {
    cat("   - No significant multicollinearity issues\n")
  }
}

cat("\n6. RECOMMENDATIONS FOR MODELING:\n")
cat("   - Start with selected features (", length(selected_features$all), " features)\n", sep = "")
cat("   - Consider addressing class imbalance\n")
cat("   - Use GLM with both numeric and categorical predictors\n")
cat("   - Test interactions between top features\n")
cat("   - Monitor for multicollinearity if VIF values are concerning\n")

cat("\n7. FILES SAVED:\n")
cat("   - selected_features.rds: List of selected features\n")
cat("   - data_selected_features.rds: Dataset with selected features only\n")
