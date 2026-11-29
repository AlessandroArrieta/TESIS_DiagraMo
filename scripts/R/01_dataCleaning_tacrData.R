

###########################################################################
#
#           Title: OP JAC: VZ4: publication of the TA CR dataset
#           Subtitle: Psychological data cleaning script
#           Authors: Zvončáková, Mekyska, Mucha, Galaz, Klocek
#           Date created: 16.6.2025
#
###########################################################################


# Switches ----------------------------------------------------------------

keepOmittedParticipants_switch <- 1 # 0 = delete participants to be omitted; 1 = keep all participants even those selected for deleting
snake_case_switch <- 1 # 0 = keep labels as they were; 1 = change labels to the snake case notation.

# Load libraries ----------------------------------------------------------

required_packages <- c("tidyverse","data.table","janitor","readxl","labelled","purrr","psych",
                       "lubridate","stringr","forcats","readr","here","dataMaid")

# Install only the missing packages
missing_packages <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(missing_packages)) {
  install.packages(missing_packages)
}

# Load all packages
invisible(lapply(required_packages, library, character.only = TRUE))


# Read data ---------------------------------------------------------------

d_psych <- readRDS(here("data/raw_data/cognitive_test_data/cognitiveTestRdata.rds"))

# flag problematic cases --------------------------------------------------

d <- d_psych %>%
  mutate(
    # group other than 0 or 1 are to be omitted
    groupProblems_flagToOmit = ifelse(!group %in% c(0, 1),1,0),
    # not czech language are to be omitted
    language_is_czech = str_detect(language, regex("CZ|český|czech", ignore_case = TRUE)),
    country_is_czech = country_of_birth %in% c("Česká republika", "Czech Republic"),
    # nonCzechLanguageCountry_flagToOmit = !(language_is_czech | country_is_czech), # ask if needed
    nonCzechLanguage_flagToOmit = ifelse(!(language_is_czech),1,0),
    special_care_type_notRelevant_flagToOmit = ifelse((special_care_type_typical_development == 1 | special_care_type_dysgraphia == 1 | special_care_type_diagnosis_ongoing == 1),0,1),
    careTypeMissing_flagToOmit = ifelse((is.na(special_care_type)), 1, 0),
  ) %>% 
  dplyr::select(-c(language_is_czech,country_is_czech))

# create a final variable "toOmit" -----------------------------------------

d <- d %>%
  mutate(flagToOmit_total = if_else((groupProblems_flagToOmit== 1|nonCzechLanguage_flagToOmit== 1|
                                       special_care_type_notRelevant_flagToOmit== 1|
                                       careTypeMissing_flagToOmit== 1),1, 0))



# new count variable ------------------------------------------------------
d$participant_count <- seq_len(nrow(d)) # replacing the original participant_count (using nrow)

# Omit participants based on flags ----------------------------------------

if (exists("keepOmittedParticipants_switch") && keepOmittedParticipants_switch == 0) {
  d <- d %>% dplyr::filter(flagToOmit_total == 0)
}

# Change to snake_case all variable labels --------------------------------

if (snake_case_switch == 1) {
  d <- d %>%
    janitor::clean_names(case = "snake")
}

# Store the data in multiple formats --------------------------------------

saveRDS(d, file = "data/processed_data/cognitive_test_data/cognitiveTestRdata_cleaned.rds", compress = TRUE)
write.csv(d, file = "data/processed_data/cognitive_test_data/cognitiveTestCSV1data_cleaned.csv", row.names = FALSE, fileEncoding = "Windows-1250")
write.csv2(d, file = "data/processed_data/cognitive_test_data/cognitiveTestCSV2data_cleaned.csv", row.names = FALSE, fileEncoding = "Windows-1250")

# Automatic codebook ------------------------------------------------------

dataMaid::makeDataReport(d, file = "info/dataReport_TACR.Rmd")
dataMaid::makeCodebook(d, file = "info/codebook_TACR.html") 


# Empirical ranges of all variables ---------------------------------------

descriptives <- round(describe(d),3)
descriptives$vars <- row.names(descriptives)
write.csv2(descriptives, file = "info/variableDescriptives.csv", row.names = FALSE, fileEncoding = "Windows-1250")


