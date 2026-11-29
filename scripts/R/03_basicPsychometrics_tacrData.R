
# Load libraries ----------------------------------------------------------

required_packages <- c("tidyverse","data.table","janitor","readxl","labelled","purrr","psych","tidyr","writexl",
                       "lubridate","stringr","forcats","readr","here","dataMaid","jsonlite", "EGAnet", "qgraph",
                       "lavaan", "visdat","naniar")

# Install only the missing packages
missing_packages <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(missing_packages)) {
  install.packages(missing_packages)
}

# Load all packages
invisible(lapply(required_packages, library, character.only = TRUE))

# Read data ---------------------------------------------------------------

d_psych <- readRDS(here("data/processed_data/cognitive_test_data/cognitiveTestRdata_cleaned.rds"))

# Subset data -------------------------------------------------------------

item_subsets <- list(
  wj_v_1a = paste0("WJ_V_1A_", 1:29),
  wj_v_1b = paste0("WJ_V_1B_", 1:30),
  # wj_ns_a = paste0("WJ_NS_A_", 1:10),
  # wj_ns_b = paste0("WJ_NS_B_", 11:42),
  wj_ns_ab = c(paste0("WJ_NS_A_", 1:10), paste0("WJ_NS_B_", 11:42)),
  wj_va = paste0("WJ_VA_", 1:37),
  rcft_task001 = paste0("rcftTask001_", 1:18),
  rcft_task002 = paste0("rcftTask002_", 1:18),
  hpsqc = paste0("hpsqc", 1:10),
  hlsDictat = c("hlsDictatA_ledgibility","hlsDictatB_effort","hlsDictatC_pageLayout",
                "hlsDictatD_letterFormation","hlsDictatE_alterations"),
  dib = c("task0014_dib_borders_1","task0014_dib_truncation_1","task0014_dib_omission_1",
          "task0014_dib_inversion_1","task0014_dib_insertion_1","task0014_dib_vc_1",
          "task0014_dib_ac_1","task0014_dib_softening_1","task0014_dib_others_1","task0014_dib_length_1",
          "task0014_dib_hiss_1","task0014_dib_diacritics_1","task0014_dib_grammar_1"),
  pa_d = paste0("pa_d", 1:16),
  ps_b = paste0("ps_b", 1:16),
  bach_vd_a = paste0("bachVD_A", 11:106),
  bach_vd_b = paste0("bachVD_B", 111:206),
  # bach_pm_a = paste0("bachPM_A", 1:7),
  # bach_pm_b = paste0("bachPM_B", 8:14),
  # bach_pm_c = paste0("bachPM_C", 15:20),
  # bach_pm_d = paste0("bachPM_D", 21:26),
  bach_pm_abcd = c(paste0("bachPM_A", 1:7),paste0("bachPM_B", 8:14),paste0("bachPM_C", 15:20),paste0("bachPM_D", 21:26))
  
  )


# Graphs and alphas -------------------------------------------------------
cfa_alpha_results <- data.frame(
  subset = character(),
  cronbach_alpha = numeric(),
  SRMR = numeric(),
  RMSEA = numeric(),
  TLI = numeric(),
  CFI = numeric(),
  stringsAsFactors = FALSE
)

pdf("info/psychometric_validation/psychometric_analyses.pdf", width = 10, height = 8)

for (subset_name in names(item_subsets)) {
  
  cat("Processing subset:", subset_name, "\n")
  
  tryCatch({
    subset_items <- d %>%
      dplyr::select(any_of(item_subsets[[subset_name]])) %>%
      mutate(across(everything(), ~replace_na(.x, 0)))
    
    # Remove zero-variance columns
    zero_var_cols <- sapply(subset_items, function(x) sd(x, na.rm = TRUE) == 0)
    subset_items <- subset_items[, !zero_var_cols, drop = FALSE]
    
    if (ncol(subset_items) < 2) {
      warning(subset_name, ": less than 2 valid items. Skipping.")
      next
    }
    
    # Correlation matrix
    cor_matrix <- cor(subset_items, use = "pairwise.complete.obs")
    
    # Parallel analysis
    tryCatch({
      fa.parallel(subset_items, fm = "ml", fa = "fa", main = paste("Parallel Analysis -", subset_name))
    }, error = function(e) {
      warning(paste("Parallel analysis failed for", subset_name, ":", e$message))
    })
    
    # Cronbach's alpha
    alpha_val <- NA
    tryCatch({
      alpha_res <- psych::alpha(subset_items)
      alpha_val <- alpha_res$total$raw_alpha
    }, error = function(e) {
      warning(paste("Cronbach alpha failed for", subset_name, ":", e$message))
    })
    
    # CFA (unidimensional model)
    cfa_fit <- NA
    fit_indices <- data.frame(SRMR = NA, RMSEA = NA, TLI = NA, CFI = NA)
    
    tryCatch({
      # Create a simple 1-factor model syntax dynamically
      item_names <- colnames(subset_items)
      model_syntax <- paste0("F1 =~ ", paste(item_names, collapse = " + "))
      
      cfa_fit <- lavaan::cfa(model_syntax, data = subset_items, std.lv = TRUE, missing = "fiml")
      fit_indices <- lavaan::fitMeasures(cfa_fit, c("srmr", "rmsea", "tli", "cfi")) %>% 
        as.data.frame.list()
      
      # Print brief fit summary to console
      cat(sprintf(
        "CFA Fit for %s: SRMR = %.3f | RMSEA = %.3f | TLI = %.3f | CFI = %.3f\n",
        subset_name,
        fit_indices$srmr, fit_indices$rmsea, fit_indices$tli, fit_indices$cfi
      ))
    }, error = function(e) {
      warning(paste("CFA failed for", subset_name, ":", e$message))
    })
    
    # EGA network plot
    tryCatch({
      EGA(subset_items, model = "glasso", plot = TRUE, main = paste("EGAnet -", subset_name))
    }, error = function(e) {
      warning(paste("EGA failed for", subset_name, ":", e$message))
    })
    
    # Combine all metrics into results
    cfa_alpha_results <- rbind(
      cfa_alpha_results,
      data.frame(
        subset = subset_name,
        cronbach_alpha = alpha_val,
        SRMR = fit_indices$srmr,
        RMSEA = fit_indices$rmsea,
        TLI = fit_indices$tli,
        CFI = fit_indices$cfi
      )
    )
    
  }, error = function(e) {
    warning(paste("Skipping subset", subset_name, "due to error:", e$message))
  })
}

dev.off()


# Save cfa and alpha results to Excel
write_xlsx(cfa_alpha_results, "cfa_fit_cronbach_alpha_results.xlsx")



# Mahalanobis distance outliers -------------------------------------------

mahalanobis_outliers <- data.frame(
  subset = character(),
  n_items = numeric(),
  n_outliers = numeric(),
  stringsAsFactors = FALSE
)

pdf("mahalanobis_outliars.pdf", width = 10, height = 8)

for (subset_name in names(item_subsets)) {
  
  cat("Checking outliers in subset:", subset_name, "\n")
  
  tryCatch({
    subset_items <- d %>%
      dplyr::select(any_of(item_subsets[[subset_name]])) %>%
      mutate(across(everything(), ~replace_na(.x, 0)))
    
    # Remove zero-variance columns
    zero_var_cols <- sapply(subset_items, function(x) sd(x, na.rm = TRUE) == 0)
    subset_items <- subset_items[, !zero_var_cols, drop = FALSE]
    
    if (ncol(subset_items) < 2) {
      warning(subset_name, ": less than 2 valid items. Skipping.")
      next
    }
    
    # Compute Mahalanobis distances
    cov_matrix <- cov(subset_items, use = "pairwise.complete.obs")
    center <- colMeans(subset_items, na.rm = TRUE)
    
    mahal_dist <- mahalanobis(subset_items, center, cov_matrix)
    
    # Cutoff: chi-square critical value (p < 0.001)
    cutoff <- qchisq(0.999, df = ncol(subset_items))
    outlier_flag <- mahal_dist > cutoff
    
    # Store results in original data
    subset_items_out <- subset_items %>%
      mutate(
        subset = subset_name,
        mahalanobis_distance = mahal_dist,
        is_outlier = outlier_flag
      )
    
    # Count outliers
    n_out <- sum(outlier_flag, na.rm = TRUE)
    
    mahalanobis_outliers <- rbind(
      mahalanobis_outliers,
      data.frame(subset = subset_name,
                 n_items = ncol(subset_items),
                 n_outliers = n_out)
    )
    
    # Optional: print summary
    cat(sprintf("→ %s: %d outliers (cutoff = %.2f)\n", subset_name, n_out, cutoff))
    
    # Optional: visualize distances
    plot(
      mahal_dist, pch = 19, col = ifelse(outlier_flag, "red", "black"),
      main = paste("Mahalanobis Distance -", subset_name),
      ylab = "Mahalanobis Distance", xlab = "Observation Index"
    )
    abline(h = cutoff, col = "red", lty = 2)
    
  }, error = function(e) {
    warning(paste("Skipping subset", subset_name, "due to error:", e$message))
  })
}

dev.off()


# Save outliers numbers results to Excel
write_xlsx(mahalanobis_outliers, "mahalanobis_outliers.xlsx")




# Missing data ------------------------------------------------------------

# Count missing values per variable


pdf("missingness_patterns.pdf", width = 10, height = 8)

vis_dat(d) +
  ggplot2::labs(title = "Data Structure and Missingness")
vis_miss(d, cluster = TRUE) +
  ggplot2::labs(title = "Clustered Missing Data Patterns")

naniar::miss_var_summary(d)   # Summary per variable
naniar::miss_case_summary(d)  # Summary per case
naniar::gg_miss_var(d)        # ggplot version (bar chart)
naniar::gg_miss_upset(d)      # UpSet plot of missing combinations

for (subset_name in names(item_subsets)) {
  subset_data <- d %>%
    dplyr::select(any_of(item_subsets[[subset_name]]))
  
  cat("Visualizing missingness for:", subset_name, "\n")
  
  print(
    vis_miss(subset_data, cluster = TRUE) +
      ggplot2::labs(title = paste("Missing Data Pattern -", subset_name))
  )
  
  print(
    vis_dat(subset_data) +
      ggplot2::labs(title = paste("Data Structure -", subset_name))
  )
}

dev.off()



