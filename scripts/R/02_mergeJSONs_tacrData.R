
###########################################################################
#
#           Title: OP JAC: VZ4: publication of the TA CR dataset
#           Subtitle: merging psych. and graphom. data JSONs
#           Authors: Zvončáková, Mekyska, Mucha, Galaz, Klocek
#           Date created: 8.9.2025
#
###########################################################################

# Load libraries ----------------------------------------------------------

required_packages <- c("tidyverse","data.table","janitor","readxl","labelled","purrr","psych",
                       "lubridate","stringr","forcats","readr","here","dataMaid","jsonlite")

# Install only the missing packages
missing_packages <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(missing_packages)) {
  install.packages(missing_packages)
}

# Load all packages
invisible(lapply(required_packages, library, character.only = TRUE))


# Read data ---------------------------------------------------------------

# psychological data
d_psych <- readRDS(here("data/processed_data/cognitive_test_data/cognitiveTestRdata_cleaned.rds"))

# graphomotoric data
base_path <- "data/processed_data/handwriting_data/data_JSON"
subfolders <- list.dirs(base_path, full.names = FALSE, recursive = FALSE)
d_grapho <- list()

# Loop through each subfolder
for (folder in subfolders) {
  folder_path <- file.path(base_path, folder)
  
  # Get all JSON files in the subfolder
  json_files <- list.files(folder_path, pattern = "\\.json$", full.names = TRUE)
  
  # Print which folder is being processed
  cat("Processing folder:", folder, "\n")
  
  # Read each JSON file into a named list with verbose printing
  json_list <- list()
  for (f in json_files) {
    cat("  Reading file:", basename(f), "\n")
    json_list[[basename(f)]] <- fromJSON(f, simplifyVector = FALSE)
  }
  
  # Store in main list under the folder name
  d_grapho[[folder]] <- json_list
}


# -------------------------------------------------------------------------

d_JSON <- d_grapho

# Loop through each row in d_psych
for (i in seq_len(nrow(d_psych))) {
  participant_id <- d_psych$id_participant[i]
  
  # Extract one row as a tibble/data.frame
  participant_data <- d_psych[i, , drop = FALSE]
  
  # Name for the cognitive tests data file
  psych_file_name <- paste0(participant_id, "_cognitive_test_data")
  
  if (participant_id %in% names(d_JSON)) {
    # Folder exists, add cognitive tests data
    d_JSON[[participant_id]][[psych_file_name]] <- participant_data
    cat("Added cognitive tests data to existing folder:", participant_id, "\n")
    
  } else {
    # Folder does not exist, create new folder with just the cognitive tests data
    d_JSON[[participant_id]] <- list()
    d_JSON[[participant_id]][[psych_file_name]] <- participant_data
    cat("Created new folder and added cognitive tests data for participant:", participant_id, "\n")
  }
}

View(d_JSON)
names(d_JSON$BR10301)


# Export to JSON ----------------------------------------------------------

# Output folder 
out_dir <- file.path("data", "clean_data")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Ensure d_JSON is a *named* list
ids <- names(d_JSON)
if (is.null(ids) || any(ids == "")) {
  stop("d_JSON must be a named list where names(d_JSON) are participant IDs (e.g., 'ID1').")
}

# Filenames (in case IDs contain odd characters)
safe_name <- function(x) gsub("[^A-Za-z0-9_\\-]", "_", x)

for (i in seq_along(d_JSON)) {
  id <- ids[i]
  out_file <- file.path(out_dir, paste0(safe_name(id), "_merged.json"))
  
  message(sprintf("[%d/%d] Writing %s", i, length(d_JSON), out_file))
  
  # Write each ID separately 
  write_json(
    x = d_JSON[[i]],
    path = out_file,
    pretty = TRUE,      # set FALSE if you want faster/smaller files
    auto_unbox = TRUE,
    null = "null",
    na = "null"
  )
}

