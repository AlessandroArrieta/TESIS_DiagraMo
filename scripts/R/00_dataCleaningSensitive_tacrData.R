

###########################################################################
#
#           Title: OP JAC: VZ4: publication of the TA CR dataset
#           Subtitle: Psychological data cleaning script
#           Authors: Zvončáková, Mekyska, Mucha, Galaz, Klocek
#           Date created: 16.6.2025
#
###########################################################################


# Switches ----------------------------------------------------------------

personalVars_switch <- 0 # 0 = delete personal variables; 1 = keep personal variables.
emptyVars_switch <- 0 # 0 = delete empty variables; 1 = keep empty variables.
notesVars_switch <- 0 # 0 = delete notes variables; 1 = keep notes variables.
dictationVars_switch <- 1 # 0 = delete dictation variables; 1 = keep dictation variables.
dibVars_switch <- 1 # 0 = delete dib variables; 1 = keep dib variables.
obsoleteVars_switch <- 0 # 0 = delete obsolete variables (e.g., originally manually computed sums and other useless things); 1 = keep obsolete variables
anonymizeID_switch <- 0 # 0 = keep the old ID with "AAXXXXX" format; 1 = replace ID with anonymized values such as "id104".
keepOmittedParticipants_switch <- 1 # 0 = delete participants to be omitted; 1 = keep all participants even those selected for deleting

# Load libraries ----------------------------------------------------------

required_packages <- c("tidyverse","data.table","janitor","readxl","labelled","purrr","psych",
                       "lubridate","stringr","forcats","readr","here","dataMaid","haven")

# Install only the missing packages
missing_packages <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(missing_packages)) {
  install.packages(missing_packages)
}

# Load all packages
invisible(lapply(required_packages, library, character.only = TRUE))


# Read data ---------------------------------------------------------------

file_path <- "./data/not_shareable_data/TAČR_Corpus.xlsx"
file_path2 <- "./data/not_shareable_data/final_dataset_norms.xlsx"

# Get all sheet names
sheet_names <- excel_sheets(file_path)
sheet_names2 <- excel_sheets(file_path2)

# Read all sheets into a named list
all_sheets <- lapply(sheet_names, read_excel, path = file_path,na = c("", "NA"))
names(all_sheets) <- sheet_names

all_sheets2 <- lapply(sheet_names2, read_excel, path = file_path2,na = c("", "NA"))
names(all_sheets2) <- sheet_names2

# Create separate datasets from all the sheets

d_og_old <- all_sheets$`Datový soubor`
d_new_old <- all_sheets$`Vyčištěný dataset`

d_og <- all_sheets$`Datový soubor new`
d_new <- all_sheets$`Vyčištěný dataset new`
d_norms <- all_sheets2$`Sheet1`


# Read additional OG files ------------------------------------------------

d_separate_PM <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/PM.xlsx"),na = c("", "NA"))
d_separate_all_elementy_presnost <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/all_elementy_presnost.xlsx"),na = c("", "NA"))
d_separate_all_elementy_rychlost <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/all_elementy_rychlost.xlsx"),na = c("", "NA"))
d_separate_BIA_TACR <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/BIA_TACR9.7..xlsx"),na = c("", "NA"))
d_separate_BIA_AE_TACR <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/BIA_TACR9.7..xlsx"),sheet = "AE",na = c("", "NA"))
d_separate_HLS_task_003_dictation_task <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/HLS_task_003_dictation_task.xlsx"),na = c("", "NA"))
d_separate_HLS_task_014_transcription_task <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/HLS_task_014_transcription_task.xlsx"),na = c("", "NA"))
d_separate_RCTF_C_task_001 <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/RCTF_C_task_001.xlsx"),na = c("", "NA"))
d_separate_RCFT_R_task_002 <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/RCFT_R_task_002.xlsx"),na = c("", "NA"))
d_separate_SKORY_ANALYZA_SYNTEZA_1 <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/SKORY_ANALYZA_SYNTEZA_1.xlsx"),na = c("", "NA"))
d_separate_Štěpán_dataset_final_check_čas.normy <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/Štěpán_dataset_final_check_čas.normy.xlsx"),na = c("", "NA"))
d_separate_Terezka_Tomik_data <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/Terezka_Tomik_data.xlsx"),na = c("", "NA"))

d_separate_lukas_files_0003_RESULTS <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/lukas_files_0003_RESULTS.xlsx"),na = c("", "NA"))
d_separate_lukas_files_0014_RESULTS<- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/lukas_files_0014_RESULTS.xlsx"),na = c("", "NA"))
d_separate_pavla_files_0003_SCORES <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/pavla_files_0003_SCORES.xlsx"),na = c("", "NA"))
d_separate_pavla_files_0014_SCORES <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/pavla_files_0014_SCORES.xlsx"),na = c("", "NA"))
d_separate_radek_files_0003_RESULTS <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/radek_files_0003_RESULTS.xlsx"),na = c("", "NA"))
d_separate_radek_files_0014_RESULTS <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/radek_files_0014_RESULTS.xlsx"),na = c("", "NA"))
d_separate_stepan_files_0003_RESULTS <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/stepan_files_0003_RESULTS.xlsx"),na = c("", "NA"))
d_separate_stepan_files_0014_RESULTS <- read_excel(path = here("./data/not_shareable_data/data_do_Scientific_DATA/stepan_files_0014_RESULTS.xlsx"),na = c("", "NA"))

# d_og wrangling ----------------------------------------------------------

# changing values in sex to be 0/1
d_og$sex <- ifelse(d_og$sex == 1, 0,ifelse(d_og$sex == 2, 1, NA))

# deleting duplicated IDs
duplicate_id <- ifelse(is.na(d_og$id), FALSE,
                       duplicated(d_og$id) | duplicated(d_og$id, fromLast = TRUE))
d_og$duplicate_id <- duplicate_id
d_og <- d_og[!duplicated(d_og$id) | is.na(d_og$id), ]

# renaming labels of variables
d_og <- d_og %>%
  rename(
    reward = Odměna,
    participant_count = Count, # missing number is 192, therefore, not 300 in total but 299
    FTP = FTP,
    id_ftp_matched_personalData = id_ftp_matched,
    group = skupina,
    id = id,
    date_informed_consent = informed_consent,
    date_of_administration = date_of_administration,
    school_PPP_personalData = school_PPP,
    firstname_personalData = firstname,
    surname_personalData = surname,
    date_of_birth = date_of_birth,
    sexFemale = sex, 
    class = class,
    country_of_birth = country_of_birth,
    language = language,
    
    mark_czech_0.5 = `grade_czech_1/2`,
    mark_czech_1 = grade_czech_1,
    mark_math_0.5 = `grade_math_1/2...19`,
    mark_math_1 = `grade_math_1/2...20`,
    mark_english_0.5 = `grade_english_1/2`,
    mark_english_1 = grade_english_1,
    
    special_care_type = special_care,
    current_care_type = current_care,
    
    hpsqc1 = hpsqc_1,
    hpsqc2 = hpsqc_2,
    hpsqc3 = hpsqc_3,
    hpsqc4 = hpsqc_4,
    hpsqc5 = hpsqc_5,
    hpsqc6 = hpsqc_6,
    hpsqc7 = hpsqc_7,
    hpsqc8 = hpsqc_8,
    hpsqc9 = hpsqc_9,
    hpsqc10 = hpsqc_10,
    hpsqc_legibility = hpsqc_legibility,
    hpsqc_performance_time = hpsqc_performance_time,
    hpsqc_wellbeing = `hpsqc-wellbeing`,
    hpsqc_sum = hpsqc_sum
  )

# changing BR10304 special_care_type

d_og$special_care_type[d_og$id == "BR10304"] <- "Dysgrafie"


# clean problematic entries -----------------------------------------------

d_og <- d_og %>%
  mutate(
    # reward categories unification and translation to English
    reward = case_when(
      reward %in% c("dinosaurus") ~ "dinosaur",
      reward %in% c("mačkací míček", "míček") ~ "ball",
      reward %in% c("ořezávátko", "Ořezávátko", "strouhátko", "Strouhátko", "Strouhátko svítící") ~ "sharpener",
      reward %in% c("písek", "pohyblivý písek") ~ "sand",
      reward == "Plastelína" ~ "clay",
      reward == "Propiska" ~ "pen",
      reward == "Reflexní přívěsek" ~ "keychain",
      reward %in% c("Samolepka", "samolepky", "Samolepky") ~ "sticker",
      reward == "skákací hmota" ~ "bouncy",
      reward %in% c("sliz", "Sliz", "sliz - popelnice", "sliz - slimy", "sliz - Fun lab","svítící sliz - Fun lab") ~ "slime",
      reward == "tetovačky" ~ "tattoo",
      reward == "NA" ~ NA,
      is.na(reward) ~ NA,
      TRUE ~ "other_toRecode"),
    
    # FTP translate to English
    FTP = case_when(
      FTP == "PRAVDA" ~ TRUE,
      FTP == "NEPRAVDA" ~ FALSE,
      TRUE ~ NA),
    
    # groups unification
    group = case_when(
      group == "0" ~ 0,
      group == "1" ~ 1,
      group == "X" ~ NA,
      group == "?" ~ NA,
      TRUE ~ NA),
    
    # dates
    date_informed_consent = parse_date_time(date_informed_consent, orders = c("ymd", "dmy", "mdy")),
    date_of_administration = parse_date_time(date_of_administration, orders = c("ymd", "dmy", "mdy")),
    date_of_birth = parse_date_time(date_of_birth, orders = c("ymd", "dmy", "mdy")),
    
    # some date_of_birth entries are not correct, updating by subtracting 10 years
    date_of_birth = case_when(id == "HK01511" ~ update(date_of_birth, year = 2011),
                              id == "BR7315"  ~ update(date_of_birth, year = 2014),
                              TRUE ~ date_of_birth),
    
    # now we can create the age variable
    age = time_length(interval(start = date_of_birth, end = date_of_administration), unit = "years"),
    
    # school_PPP unification
    school_PPP_personalData = case_when(str_detect(school_PPP_personalData, regex("PPP\\s*(HK|Hradec Králové)", ignore_case = TRUE)) ~ "PPP Hradec Králové",
                                 str_detect(school_PPP_personalData, regex("PPP\\s*J[ií]č[ií]n", ignore_case = TRUE)) ~ "PPP Jičín",
                                 str_detect(school_PPP_personalData, regex("ZŠ Pod Skalkou", ignore_case = TRUE)) ~ "ZŠ Pod Skalkou",
                                 str_detect(school_PPP_personalData, regex("ZŠ Mladá Boleslav", ignore_case = TRUE)) ~ "ZŠ Mladá Boleslav",
                                 TRUE ~ school_PPP_personalData),
    siteTypePPP = if_else(str_detect(school_PPP_personalData, regex("PPP", ignore_case = TRUE)), 1, 0),
    
    # country_of_birth translate to English
    country_of_birth = case_when(country_of_birth == "Česká republika" ~ "Czech Republic",
                                 country_of_birth == "Ukrajina" ~ "Ukraine",
                                 country_of_birth == "Velká Británie" ~ "United Kingdom",
                                 TRUE ~ country_of_birth),
    
    # language translate and unify
    language = case_when(
      str_detect(language, regex("^CZ$", ignore_case = TRUE)) ~ "Czech",
      str_detect(language, regex("arabsky|bulharsky", ignore_case = TRUE)) ~ "Czech + some Arabic and Bulgarian",
      str_detect(language, regex("francoužština", ignore_case = TRUE)) ~ "Czech + French",
      str_detect(language, regex("italsky", ignore_case = TRUE)) ~ "Czech + Italian",
      str_detect(language, regex("možná holandsky", ignore_case = TRUE)) ~ "Czech + possibly Dutch",
      str_detect(language, regex("Větnamský jazyk", ignore_case = TRUE)) ~ "Vietnamese",
      str_detect(language, regex("SK|slovenský", ignore_case = TRUE)) ~ "Czech + Slovak",
      str_detect(language, regex("ENG|English", ignore_case = TRUE)) ~ "Czech + English",
      str_detect(language, regex("ESP|Spanish", ignore_case = TRUE)) ~ "Czech + Spanish",
      str_detect(language, regex("Ukrajinština", ignore_case = TRUE)) ~ "Ukrainian",
      TRUE ~ NA),
    
    # marks correction
    mark_czech_0.5 = case_when(
      mark_czech_0.5 == "1" ~ "1 (Excellent)",
      mark_czech_0.5 == "1-" ~ "1- (Almost Excellent)",
      mark_czech_0.5 == "2" ~ "2 (Very Good)",
      mark_czech_0.5 == "3" ~ "3 (Good)",
      mark_czech_0.5 == "4" ~ "4 (Satisfactory)",
      mark_czech_0.5 == "slovní hodnocení" ~ "Verbal assessment",
      mark_czech_0.5 == "nehodnoceno" ~ "Not evaluated",
      mark_czech_0.5 == "44958" ~ "1- (Almost Excellent)",
      TRUE ~ NA),
    mark_czech_1 = case_when(
      mark_czech_1 == "1" ~ "1 (Excellent)",
      mark_czech_1 == "2" ~ "2 (Very Good)",
      mark_czech_1 == "3" ~ "3 (Good)",
      mark_czech_1 == "4" ~ "4 (Satisfactory)",
      mark_czech_1 == "slovní hodnocení" ~ "Verbal assessment",
      TRUE ~ NA),
    mark_math_0.5 = case_when(
      mark_math_0.5 == "1" ~ "1 (Excellent)",
      mark_math_0.5 == "2" ~ "2 (Very Good)",
      mark_math_0.5 == "3" ~ "3 (Good)",
      mark_math_0.5 == "3-" ~ "3- (Almost Good)",
      mark_math_0.5 == "4" ~ "4 (Satisfactory)",
      mark_math_0.5 == "slovní hodnocení" ~ "Verbal assessment",
      mark_math_0.5 == "nehodnoceno" ~ "Not evaluated",
      mark_math_0.5 == "44958" ~ "1- (Almost Excellent)",
      TRUE ~ NA),
    mark_math_1 = case_when(
      mark_math_1 == "1" ~ "1 (Excellent)",
      mark_math_1 == "2" ~ "2 (Very Good)",
      mark_math_1 == "3" ~ "3 (Good)",
      mark_math_1 == "4" ~ "4 (Satisfactory)",
      mark_math_1 == "slovní hodnocení" ~ "Verbal assessment",
      TRUE ~ NA),
    mark_english_0.5 = case_when(
      mark_english_0.5 == "1" ~ "1 (Excellent)",
      mark_english_0.5 == "2" ~ "2 (Very Good)",
      mark_english_0.5 == "3" ~ "3 (Good)",
      mark_english_0.5 == "4" ~ "4 (Satisfactory)",
      mark_english_0.5 == "-" ~ NA,
      mark_english_0.5 == "slovní hodnocení" ~ "Verbal assessment",
      mark_english_0.5 == "nehodnoceno" ~ "Not evaluated",
      mark_english_0.5 == "nevyučováno" ~ "Not in the class schedule",
      mark_english_0.5 == "44958" ~ "1- (Almost Excellent)",
      TRUE ~ NA),
    mark_english_1 = case_when(
      mark_english_1 == "1" ~ "1 (Excellent)",
      mark_english_1 == "2" ~ "2 (Very Good)",
      mark_english_1 == "3" ~ "3 (Good)",
      mark_english_1 == "4" ~ "4 (Satisfactory)",
      mark_english_1 == "-" ~ NA,
      mark_english_1 == "slovní hodnocení" ~ "Verbal assessment",
      mark_english_1 == "nehodnoceno" ~ "Not evaluated",
      mark_english_1 == "Nehodnoceno" ~ "Not evaluated",
      mark_english_1 == "nevyučováno" ~ "Not in the class schedule",
      TRUE ~ NA),
    
    # marks numeric alternatives
    mark_czech_0.5_numeric = case_when(
      mark_czech_0.5 == "1 (Excellent)" ~ 1,
      mark_czech_0.5 == "1- (Almost Excellent)" ~ 1.5,
      mark_czech_0.5 == "2 (Very Good)" ~ 2,
      mark_czech_0.5 == "3 (Good)" ~ 3,
      mark_czech_0.5 == "4 (Satisfactory)" ~ 4,
      mark_czech_0.5 == "Verbal assessment" ~ NA,
      mark_czech_0.5 == "Not evaluated" ~ NA,
      TRUE ~ NA),
    mark_czech_1_numeric = case_when(
      mark_czech_1 == "1 (Excellent)" ~ 1,
      mark_czech_1 == "1- (Almost Excellent)" ~ 1.5,
      mark_czech_1 == "2 (Very Good)" ~ 2,
      mark_czech_1 == "3 (Good)" ~ 3,
      mark_czech_1 == "4 (Satisfactory)" ~ 4,
      mark_czech_1 == "Verbal assessment" ~ NA,
      TRUE ~ NA),
    mark_math_0.5_numeric = case_when(
      mark_math_0.5 == "1 (Excellent)" ~ 1,
      mark_math_0.5 == "1- (Almost Excellent)" ~ 1.5,
      mark_math_0.5 == "2 (Very Good)" ~ 2,
      mark_math_0.5 == "3 (Good)" ~ 3,
      mark_math_0.5 == "3- (Almost Good)" ~ 3.5,
      mark_math_0.5 == "4 (Satisfactory)" ~ 4,
      mark_math_0.5 == "Verbal assessment" ~ NA,
      mark_math_0.5 == "Not evaluated" ~ NA,
      TRUE ~ NA),
    mark_math_1_numeric = case_when(
      mark_math_1 == "1 (Excellent)" ~ 1,
      mark_math_1 == "1- (Almost Excellent)" ~ 1.5,
      mark_math_1 == "2 (Very Good)" ~ 2,
      mark_math_1 == "3 (Good)" ~ 3,
      mark_math_1 == "4 (Satisfactory)" ~ 4,
      mark_math_1 == "Verbal assessment" ~ NA,
      TRUE ~ NA),
    mark_english_0.5_numeric = case_when(
      mark_english_0.5 == "1 (Excellent)" ~ 1,
      mark_english_0.5 == "1- (Almost Excellent)" ~ 1.5,
      mark_english_0.5 == "2 (Very Good)" ~ 2,
      mark_english_0.5 == "3 (Good)" ~ 3,
      mark_english_0.5 == "4 (Satisfactory)" ~ 4,
      mark_english_0.5 == "Verbal assessment" ~ NA,
      mark_english_0.5 == "Not evaluated" ~ NA,
      mark_english_0.5 == "-" ~ NA,
      mark_english_0.5 == "Not in the class schedule" ~ NA,
      TRUE ~ NA),
    mark_english_1_numeric = case_when(
      mark_english_1 == "1 (Excellent)" ~ 1,
      mark_english_1 == "2 (Very Good)" ~ 2,
      mark_english_1 == "3 (Good)" ~ 3,
      mark_english_1 == "4 (Satisfactory)" ~ 4,
      mark_english_1 == "Verbal assessment" ~ NA,
      mark_english_1 == "Not evaluated" ~ NA,
      mark_english_1 == "-" ~ NA,
      mark_english_1 == "Not in the class schedule" ~ NA,
      TRUE ~ NA),
    
    # problematic HPSQC entries
    hpsqc3 = case_when(hpsqc3 == "(dvě položky)" ~ NA, 
                        TRUE ~ hpsqc3),
    
    across(hpsqc1:hpsqc10, as.numeric)) %>%
  rowwise() %>%
  mutate(hpsqc_Sum = sum(c_across(hpsqc1:hpsqc10), na.rm = FALSE), # in sums when any NA, result also NA
        hpsqc_Average = round(mean(c_across(hpsqc1:hpsqc10), na.rm = TRUE),2),
        hpsqcLegibility_Sum = sum(hpsqc1,hpsqc2,hpsqc10, na.rm = FALSE),
        hpsqcLegibility_Average = round(mean(c(hpsqc1,hpsqc2,hpsqc10), na.rm = TRUE),2),
        hpsqcPerformanceTime_Sum = sum(hpsqc3,hpsqc4,hpsqc9, na.rm = FALSE),
        hpsqcPerformanceTime_Average = round(mean(c(hpsqc3,hpsqc4,hpsqc9), na.rm = TRUE),2),
        hpsqcWellbeing_Sum = sum(hpsqc5,hpsqc6,hpsqc7,hpsqc8, na.rm = FALSE),
        hpsqcWellbeing_Average = round(mean(c(hpsqc5,hpsqc6,hpsqc7,hpsqc8), na.rm = TRUE),2),
        ) %>%
  ungroup() %>% 
  dplyr::select(-c(hpsqc_sum,hpsqc_legibility,hpsqc_performance_time,hpsqc_wellbeing))


# Additionally unify and translate the special care types

d_og <- d_og %>%
  mutate(special_care_type = case_when(
    special_care_type == "Diagnostika dysgrafie probíhá" ~ "Diagnosis ongoing",
    special_care_type == "Diagnostika probíhá" ~ "Diagnosis ongoing",
    special_care_type == "Dysgrafie" ~ "Dysgraphia",
    special_care_type == "Dysgrafie, Dyskalkulie" ~ "Dysgraphia; Dyscalculia",
    special_care_type == "Dysgrafie, dyslexie" ~ "Dysgraphia; Dyslexia",
    special_care_type == "Dysgrafie, Dyslexie" ~ "Dysgraphia; Dyslexia",
    special_care_type == "Dysgrafie, Dyslexie, Dysortografie" ~ "Dysgraphia; Dyslexia; Dysortographia",
    special_care_type == "Dysgrafie, Dysortografie" ~ "Dysgraphia; Dysortographia",
    special_care_type == "Dysgrafie, Dyspraxie" ~ "Dysgraphia; Dyspraxia",
    special_care_type == "Dysgrafie, Probíhá diagnostika Dyslexie" ~ "Dysgraphia; Diagnosis of Dyslexia ongoing",
    special_care_type == "Dysgrefie" ~ "Dysgraphia",
    special_care_type == "Dyslexice, Dysgrafie" ~ "Dysgraphia; Dyslexia",
    special_care_type == "Dyslexie" ~ "Dyslexia",
    special_care_type == "Dyslexie, Dyortografie, grafomotorická neobratnost" ~ "Dyslexia; Dysortographia; Dysgraphia",
    special_care_type == "Dyslexie, Dysgrafie" ~ "Dysgraphia; Dyslexia",
    special_care_type == "Dyslexie, Dysgrafie, Dyskalkulie" ~ "Dysgraphia; Dyslexia; Dyscalculia",
    special_care_type == "Dyslexie, Dysgrafie, Dysortografie" ~ "Dysgraphia; Dyslexia; Dysortographia",
    special_care_type == "Dyslexie, Dysgrafie, Dysortografie, Dyskalkulie" ~ "Dysgraphia; Dyslexia; Dysortographia; Dyscalculia",
    special_care_type == "Dyslexie, Dysgrafie, Dysortografie." ~ "Dysgraphia; Dyslexia; Dysortographia",
    special_care_type == "Dyslexie, Dysortografie" ~ "Dyslexia; Dysortographia",
    special_care_type == "Dyslexie, Dysortografie, Lateralita" ~ "Dyslexia; Dysortographia; Laterality",
    special_care_type == "Dyslexie, Dysortografie, porucha jemné motoriky" ~ "Dysgraphia; Dyslexia; Dysortographia",
    special_care_type == "Dysortografie" ~ "Dysortographia",
    special_care_type == "Dyspraxie, potíže se psaním" ~ "Dyspraxia; Dysgraphia",
    special_care_type == "Ne" ~ "Typical development",
    special_care_type == "Oslabená vizuomotorická koordinace, zřejmá záměna některých písmen" ~ "Dysgraphia",
    special_care_type == "Problém s psaním" ~ "Dysgraphia",
    special_care_type == "suspektní Dysortografie" ~ "Dysortographia",
    TRUE ~ special_care_type  # keep unchanged if no match
  ))

special_care_conditions <- c("Dysgraphia", "Dyscalculia", "Dyslexia", "Dysortographia", "Dyspraxia", "Diagnosis ongoing", "Typical development")

d_og <- d_og %>%
  mutate(across(
    .cols = special_care_type,
    .fns = list(
      dysgraphia = ~ str_detect(., "Dysgraphia"),
      dyscalculia = ~ str_detect(., "Dyscalculia"),
      dyslexia = ~ str_detect(., "Dyslexia"),
      dysortographia = ~ str_detect(., "Dysortographia"),
      dyspraxia = ~ str_detect(., "Dyspraxia"),
      diagnosis_ongoing = ~ str_detect(., "Diagnosis ongoing"),
      typical_development = ~ str_detect(., "Typical development")
    ),
    .names = "special_care_type_{fn}"
  )) %>%
  mutate(across(starts_with("special_care_type_"), as.integer)) # convert TRUE/FALSE to 1/0

# Additionally current care type

d_og$current_care_type <- recode(d_og$current_care_type,
                                 "Ne" = "No",
                                 "Neurologie" = "Neurology",
                                 "Neurologie (ADHD)" = "Neurology (ADHD)",
                                 "Neurologie, Epilepsie" = "Neurology; Epilepsy",
                                 "Oční vada" = "Sight problems",
                                 "Oční vada v šetření" = "Sight problems",
                                 "Oční vada, krátkozrakost" = "Sight problems",
                                 "Ortopedie v šetření" = "Orthopedy",
                                 "Pedagogická poradna" = "PPP",
                                 "PPP" = "PPP",
                                 "Psychiatrie" = "Psychiatry",
                                 "Psychiatrie, ADHD, hyperaktivita, Oční vada, Astigmatismus (pod kontrolou)" = 
                                   "Psychiatry; ADHD; Hyperactivity; Sight problems; Astigmatism (under control)")

# Additionally, school names will be deleted, adding school counter
schoolPPPUniqueLabels <- unique(d_og$school_PPP_personalData)
schoolPPPUniqueNonNA_labels <- schoolPPPUniqueLabels[!is.na(schoolPPPUniqueLabels)]
schoolPPPAnonLabels <- setNames(paste0("site_", seq_along(schoolPPPUniqueNonNA_labels)), schoolPPPUniqueNonNA_labels)

# Add the anonymized school ID
d_og <- d_og %>%
  mutate(id_schoolPPP = schoolPPPAnonLabels[school_PPP_personalData])


# flag problematic cases --------------------------------------------------

d_og <- d_og %>%
  mutate(
    # missing informed consents are to be omitted
    missingInformedConsent_flagToOmit = ifelse(is.na(date_informed_consent),1,0),
    # 5th grade are to be omitted
    class_is_5_flagToOmit = ifelse(class == 5,1,0))

d_og <- d_og %>%
  mutate(flagToOmit_firstUsecase = if_else((missingInformedConsent_flagToOmit== 1|class_is_5_flagToOmit== 1),1, 0)) %>% 
  filter(flagToOmit_firstUsecase != 1) %>% 
  dplyr::select(-c(missingInformedConsent_flagToOmit,class_is_5_flagToOmit,flagToOmit_firstUsecase))

# deleting duplicated participant

d_og <- d_og %>%
  filter(!(id == "HK12401" & duplicated(id)))


# Adding flags already ----------------------------------------------------

d_og <- d_og %>%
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

d_og <- d_og %>%
  mutate(flagToOmit_total = if_else((groupProblems_flagToOmit== 1|nonCzechLanguage_flagToOmit== 1|
                                       special_care_type_notRelevant_flagToOmit== 1|
                                       careTypeMissing_flagToOmit== 1),1, 0))

# diffs in vars across datasets -------------------------------------------

setdiff(names(d_og), names(d_new))  # in d_og but not in d_new
setdiff(names(d_new), names(d_og))  # in d_new but not in d_og


# check if cleaned d_og is the same as d_new ------------------------------

table(d_og$flagToOmit_total)

d_modified <- d_og %>% filter(flagToOmit_total !=1)
id_og <- d_og$id
id_modified <- d_modified$id
id_new <- d_new$id

diffs_id_og_new <- setdiff(id_og,id_new)
diffs_id_new_modified <- setdiff(id_new,id_modified)  

diffs_id_both <- setdiff(diffs_id_og_new,diffs_id_new_modified)
diffs_id_both2 <- setdiff(diffs_id_new_modified,diffs_id_og_new)

problemsIDs_both <- d_og %>% filter(id %in% c(diffs_id_both2,diffs_id_both)) %>% 
  dplyr::select(id,FTP,flagToOmit_total,groupProblems_flagToOmit,nonCzechLanguage_flagToOmit,special_care_type_notRelevant_flagToOmit,careTypeMissing_flagToOmit)
problemsIDs_1 <- d_og %>% filter(id %in% c(diffs_id_both)) %>% 
  dplyr::select(id,FTP,flagToOmit_total,groupProblems_flagToOmit,nonCzechLanguage_flagToOmit,special_care_type_notRelevant_flagToOmit,careTypeMissing_flagToOmit)

# merge with norms data ---------------------------------------------------

# to not merge the duplicated labels and use the modified ones from d_og:
d_norms <- d_norms %>% 
  rename(id = ID)
cols_to_keep <- setdiff(names(d_norms), setdiff(names(d_og), "id"))
cols_to_exclude <- c("admin", "skupina", "sex", "informed_consent","special_care...22","special_care...23")
cols_to_keep <- cols_to_keep[!cols_to_keep %in% cols_to_exclude]
d_norms_filtered <- d_norms[, names(d_norms) %in% cols_to_keep | names(d_norms) == "ID"]

# to join datasets
d_joined <- left_join(d_og, d_norms_filtered, by = "id")

order_d_joined <- c(
  # Variables flagging ids to be omitted:
  "groupProblems_flagToOmit",
  "nonCzechLanguage_flagToOmit",
  "special_care_type_notRelevant_flagToOmit",
  "careTypeMissing_flagToOmit",
  "flagToOmit_total",
  # Variables with personal data to be omitted:
  "firstname_personalData",
  "surname_personalData",
  "school_PPP_personalData",
  # Variables with participant information:
  "id_schoolPPP",
  "siteTypePPP",
  "participant_count",
  "id",
  "FTP",
  "id_ftp_matched_personalData",
  "group",
  "reward",
  "date_informed_consent",
  "date_of_administration",
  "months_between",
  "date_of_birth",
  "lightCov",
  "harshCov",
  "age",
  "sexFemale",
  "class",
  "country_of_birth",
  "language",
  "mark_czech_0.5",
  "mark_czech_1",
  "mark_math_0.5",
  "mark_math_1",
  "mark_english_0.5",
  "mark_english_1",
  "mark_czech_0.5_numeric",
  "mark_czech_1_numeric",
  "mark_math_0.5_numeric",
  "mark_math_1_numeric",
  "mark_english_0.5_numeric",
  "mark_english_1_numeric",
  "special_care_type",
  "special_care_type_dysgraphia",
  "special_care_type_dyscalculia",
  "special_care_type_dyslexia",
  "special_care_type_dysortographia",
  "special_care_type_dyspraxia",
  "special_care_type_diagnosis_ongoing",
  "special_care_type_typical_development",
  "current_care_type",
  # HPSQC results:
  # "hpsqc_legibility",
  "hpsqc_leg",
  # "hpsqc_performance_time",
  # "hpsqc_wellbeing",
  "hpsqc_sum",
  "hpsqc_Sum",
  "hpsqc_Average",
  "hpsqc_pt",
  "hpsqc.wb",
  "hpsqc1",
  "hpsqc2",
  "hpsqc3",
  "hpsqc4",
  "hpsqc5",
  "hpsqc6",
  "hpsqc7",
  "hpsqc8",
  "hpsqc9",
  "hpsqc10",
  # Woodcock-Johnson's results
  "wj_bia",
  "wj_se_bia",
  "wj_iq",
  "wj_synonyms",
  "wj_antonyms",
  "wj_vocabulary",
  "wj_voc_AE",
  "wj_number_series",
  "wj_ns_AE",
  "wj_verbal_attention",
  "wj_va_AE",
  # BACH achievement test results:
  "bach_D_MEASURE",
  "bach_D_NORM",
  "bach_D_HS",
  "bach_D_SE",
  "bach_B_MEASURE",
  "bach_B_NORM",
  "bach_B_HS",
  "bach_B_SE",
  "bach_pm.measure",
  "bach_pm_NORM",
  "bach_pm_SUMA",
  "bach_pm_S.E.",
  "bach_pm_a",
  "bach_pm_b",
  "bach_pm_c",
  "bach_pm_d",
  "bach_vd_MEASURE",
  "bach_vd_norm",
  "bach_vd_HS",
  "bach_vd_S.E.",
  "bach_vd_a",
  "bach_vd_a_time",
  "bach_vd_b",
  "bach_vd_b_time",
  "bach_vd_b_time_sec",
  "bach_vd_b_time_NORM",
  "bach_pc_atime_sec",
  "bach_pc_stime_sec",
  "bach_pc_analysis_d",
  "bach_pc_analysis_time",
  "bach_pc_synthesis_b",
  "bach_pc_synthesis_time",
  # Dictation results:
  "dictation_borders_1",
  "dictation_borders_2",
  "dictation_truncation_1",
  "dictation_truncation_2",
  "dictation_omission_1",
  "dictation_omission_2",
  "dictation_inversion_1",
  "dictation_inversion_2",
  "dictation_insertion_1",
  "dictation_insertion_2",
  "dictation_vc_1",
  "dictation_vc_2",
  "dictation_ac_1",
  "dictation_ac_2",
  "dictation_softening_1",
  "dictation_softening_2",
  "dictation_others_1",
  "dictation_others_2",
  "dictation_length_1",
  "dictation_length_2",
  "dictation_hiss_1",
  "dictation_hiss_2",
  "dictation_diacritics_1",
  "dictation_diacritics_2",
  "dictation_grammar_1",
  "dictation_grammar_2",
  "dictation_time_1",
  "dictation_time_2",
  "dictation_RS_sum",
  "dikt_hs",
  "dikt_NORM",
  # DIB results:
  "dib_borders_1",
  "dib_borders_2",
  "dib_truncation_1",
  "dib_truncation_2",
  "dib_omission_1",
  "dib_omission_2",
  "dib_inversion_1",
  "dib_inversion_2",
  "dib_insertion_1",
  "dib_insertion_2",
  "dib_vc_1",
  "dib_vc_2",
  "dib_ac_1",
  "dib_ac_2",
  "dib_softening_1",
  "dib_softening_2",
  "dib_others_1",
  "dib_others_2",
  "dib_length_1",
  "dib_length_2",
  "dib_hiss_1",
  "dib_hiss_2",
  "dib_diacritics_1",
  "dib_diacritics_2",
  "dib_grammar_1",
  "dib_grammar_2",
  "dib_time_1",
  "dib_time_2",
  "dib_RS_SUM",
  "dib_level",
  "dib_trans_hs",
  "dib_trans_NORM",
  # other results:
  "HLS_SUM_DICT",
  "HLS_SUM_TRANS",
  "SUMA_RCFT.C",
  "RCFT_C_NORM",
  "SUMA_RCFT.R",
  "RCFT_R_NORM",
  "percentile",
  "SUMA_big.spiral_F",
  "SUMA_small.spiral_F",
  "SUMA_saw_F",
  "SUMA_upper.loops_F",
  "SUMA_lower.loops_F",
  "SUMA_rainbow_F",
  "SUMA_combined.loops_F",
  "SUMA_small.spiral_P",
  "SUMA_lower.loops_P",
  "SUMA_combined.loops_P",
  "X.raw15..Higher.duration.of.writing.",
  "X.raw15..Lower.variability.of.velocity",
  "X.raw15..Gradualy.decreasing.velocity",
  "X.raw15..Lower.variability.of.acceleration",
  "X.raw15..Gradually.decreasing.acceleration",
  "X.raw15..Visuospatial.deficits",
  "X.raw15..Unstable.pressure.on.pen.tip",
  "X.raw15..Disability.to.perform.longer.strokes",
  "X.raw15..All.letters.have.the.same.amplitude.",
  "X.raw8..Dysfluency.in.velocity",
  "X.raw8..Low.velocity",
  "X.raw8..Low.acceleration",
  "X.raw8..Unstable.tilt.of.pen",
  "X.raw8..Instability.in.amplitude.of.letters",
  "X.raw8..Unstable.density",
  "X.raw8..Inability.to.maintain.handwriting.on.a.line",
  "X.raw16..Higher.duration.of.writing.",
  "X.raw16..Higher.variability.of.velocity",
  "X.raw16..Gradualy.decreasing.velocity",
  "X.raw16..Higher.variability.of.acceleration",
  "X.raw16..Gradually.decreasing.acceleration",
  "X.raw16..Visuospatial.deficits",
  "X.raw16..Unstable.pressure.on.pen.tip",
  "X.raw16..Disability.to.perform.longer.strokes",
  "X.raw16..All.letters.have.the.same.amplitude.",
  "X.transformed..All.letters.have.the.same.amplitude",
  "X.transformed..Disability.to.perform.longer.strokes",
  "X.transformed..Dysfluency.in.velocity",
  "X.transformed..Gradually.decreasing.acceleration",
  "X.transformed..Gradually.decreasing.velocity",
  "X.transformed..Higher.duration.of.writing",
  "X.transformed..Higher.variability.of.acceleration",
  "X.transformed..Higher.variability.of.velocity",
  "X.transformed..Inability.to.maintain.handwriting.on.a.line",
  "X.transformed..Instability.in.amplitude.of.letters",
  "X.transformed..Low.acceleration",
  "X.transformed..Low.velocity",
  "X.transformed..Unstable.density",
  "X.transformed..Unstable.pressure.on.pen.tip",
  "X.transformed..Unstable.tilt.of.pen",
  "X.transformed..Visuospatial.deficits",
  "X.transformed_g..Kinematic.abilities..graphomotor.task.",
  "X.transformed_g..Kinematic.abilities..handwriting.task.",
  "X.transformed_g..Spatial.abilities..graphomotor.task.",
  "X.transformed_g..Visuo.spatial.and.cognitive.abilities..handwriting.task.",
  "X.score..All.letters.have.the.same.amplitude",
  "X.score..Disability.to.perform.longer.strokes",
  "X.score..Dysfluency.in.velocity",
  "X.score..Gradually.decreasing.acceleration",
  "X.score..Gradually.decreasing.velocity",
  "X.score..Higher.duration.of.writing",
  "X.score..Higher.variability.of.acceleration",
  "X.score..Higher.variability.of.velocity",
  "X.score..Inability.to.maintain.handwriting.on.a.line",
  "X.score..Instability.in.amplitude.of.letters",
  "X.score..Low.acceleration",
  "X.score..Low.velocity",
  "X.score..Unstable.density",
  "X.score..Unstable.pressure.on.pen.tip",
  "X.score..Unstable.tilt.of.pen",
  "X.score..Visuospatial.deficits",
  "X.score_g..Kinematic.abilities..graphomotor.task.",
  "X.score_g..Kinematic.abilities..handwriting.task.",
  "X.score_g..Spatial.abilities..graphomotor.task.",
  "X.score_g..Visuo.spatial.and.cognitive.abilities..handwriting.task.",
  # Variables with notes:
  "poznámka",
  "NOTES",
  "...131",
  "...132",
  "...133")

d_joined <- d_joined %>%
  dplyr::select(all_of(order_d_joined), everything()) %>% 
  dplyr::select(-c(school_PPP,current_care,reward,FTP,id_ftp_matched_personalData,starts_with("grade"),starts_with("X.")))



# change class of variables -----------------------------------------------

str(d_joined)

# information from ID -----------------------------------------------------

d_joined <- d_joined %>%
  mutate(city_personalData = substr(id, 1, 2)) %>%
  mutate(city_personalData = factor(city_personalData),
    id_city = paste0("city", as.integer(city_personalData))
  ) 


# new ID variable if switch is on -----------------------------------------

d_joined <- d_joined %>%
  mutate(id_participant = if (exists("anonymizeID_switch") && anonymizeID_switch == 1) {
    paste0("id", participant_count)
  } else {
    id
  })


d_joined <- d_joined %>%
  dplyr::select(id_participant,participant_count,
                id_city,city_personalData,
                id_schoolPPP,school_PPP_personalData,siteTypePPP, everything()) %>% 
  dplyr::select(-id)

# Omit personal data ------------------------------------------------------

personal_vars <- names(d_joined)[str_detect(names(d_joined), "_personalData")]

if (exists("personalVars_switch") && personalVars_switch == 0) {
  d_joined <- d_joined %>% select(-all_of(personal_vars))
}

# Omit notes variables ----------------------------------------------------

notes_vars <- c("poznámka","NOTES","...131","...132","...133")

if (exists("notesVars_switch") && notesVars_switch == 0) {
  d_joined <- d_joined %>% select(-all_of(notes_vars))
}


# Omit Dictation variables ------------------------------------------------

dictation_vars <- names(d_joined)[grepl("^dictation", names(d_joined))]

if (exists("dictationVars_switch") && dictationVars_switch == 0) {
  d_joined <- d_joined %>% select(-all_of(dictation_vars))
}

# Omit dib variables ------------------------------------------------------

dib_vars <- names(d_joined)[grepl("^dib", names(d_joined))]

if (exists("dibVars_switch") && dibVars_switch == 0) {
  d_joined <- d_joined %>% select(-all_of(dib_vars))
}


# Omit empty variables ----------------------------------------------------

empty_vars <- names(d_joined)[sapply(d_joined, function(col) all(is.na(col)))]

if (exists("emptyVars_switch") && emptyVars_switch == 0) {
  d_joined <- d_joined %>% select(-all_of(empty_vars))
}



# new count variable ------------------------------------------------------
d_joined$participant_count <- seq_len(nrow(d_joined)) # replacing the original participant_count (using nrow)


d_joined <- d_joined %>% 
  dplyr::select(-c(flagToOmit_total,groupProblems_flagToOmit,nonCzechLanguage_flagToOmit,
                   special_care_type_notRelevant_flagToOmit,careTypeMissing_flagToOmit))

# -------------------------------------------------------------------------
# Changes to other datasets before merging --------------------------------
# -------------------------------------------------------------------------


# Helper functions --------------------------------------------------------

# Function to change the dataset to camelCase
fun_toCamelCase <- function(x) {
  x %>%
    str_to_lower() %>%
    str_replace_all("_", " ") %>%
    str_replace_all("\\s+", " ") %>%
    str_trim() %>%
    str_split(" ") %>%
    lapply(function(words) {
      words <- ifelse(seq_along(words) == 1, words, str_to_title(words))
      paste(words, collapse = "")
    }) %>%
    unlist()
}
# Function to find column after X consecutive zeros
fun_findNextColAfterXZeros <- function(vec, item_cols, target_zeros = 5) {
  run_length <- 0
  for (i in seq_along(vec)) {
    if (!is.na(vec[i]) && vec[i] == "0") {
      run_length <- run_length + 1
      if (run_length == target_zeros) {
        next_index <- i + 1
        if (next_index <= length(vec)) {
          return(item_cols[next_index])
        } else {
          return(item_cols[i])
        }
      }
    } else {
      run_length <- 0
    }
  }
  return(NA_character_)
}


# Function to replace values with "N" based on "replacement" matrix
fun_replace_range_with_N <- function(data, replace_map) {
  for (i in seq_len(nrow(replace_map))) {
    pid <- replace_map$id_participant[i]
    col_start <- replace_map$X[i]
    col_end <- replace_map$Y[i]
    
    row_index <- which(data$id_participant == pid)
    
    if (length(row_index) == 1) { # Convert column names to positions
      start_col_index <- which(names(data) == col_start)
      end_col_index <- which(names(data) == col_end)
      data[row_index, start_col_index:end_col_index] <- lapply( # Replace values from start_col to end_col in the selected row
        data[row_index, start_col_index:end_col_index],
        function(x) "N"
      )
    } else {
      warning(paste("Participant ID", pid, "not found or duplicated. Skipping."))
    }
  }
  return(data)
}


#  ANALYSIS-SYNTHESIS -----------------------------------------------------

# renaming and formatting
d_separate_Terezka_Tomik_data <- d_separate_Terezka_Tomik_data %>%
  rename_with(fun_toCamelCase) 
d_separate_Terezka_Tomik_data %<>% 
  rename(id_participant = id,
         pa_d1 = d1,
         pa_d2 = d2,
         pa_d3 = d3,
         pa_d4 = d4,
         pa_d5 = d5,
         pa_d6 = d6,
         pa_d7 = d7,
         pa_d8 = d8,
         pa_d9 = d9,
         pa_d10 = d10,
         pa_d11 = d11,
         pa_d12 = d12,
         pa_d13 = d13,
         pa_d14 = d14,
         pa_d15 = d15,
         pa_d16 = d16,
         bachPA.DSum_hs = sumaBachD,
         bachPA.DSum_measure = sumaBachDMeasure,
         bachPA.DSum_se = sumaBachDSe,
         bachPA.DSum_norm = sumaBachDNorm,
         ps_b1 = b1,
         ps_b2 = b2,
         ps_b3 = b3,
         ps_b4 = b4,
         ps_b5 = b5,
         ps_b6 = b6,
         ps_b7 = b7,
         ps_b8 = b8,
         ps_b9 = b9,
         ps_b10 = b10,
         ps_b11 = b11,
         ps_b12 = b12,
         ps_b13 = b13,
         ps_b14 = b14,
         ps_b15 = b15,
         ps_b16 = b16,
         bachPS.BSum_hs = sumaBachB,
         bachPS.BSum_measure = sumaBachBMeasure,
         bachPS.BSum_se = sumaBachBSe,
         bachPS.BSum_norm = sumaBachBNorm,
         ) %>% 
  mutate(across(starts_with("pa_d"), as.character)) %>% 
  mutate(across(starts_with("ps_b"), as.character)) %>% 
  dplyr::select(-c(check,updateIdFtpMatched,informedConsent,dateOfBirth))


# checking if correct stopping rules for PA: D
stopping_rule_pa_d <- 5

d_pa_d <- d_separate_Terezka_Tomik_data %>% select(starts_with("pa_d")) # separately per each set of items
d_pa_d <- d_pa_d %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_pa_d = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_pa_d = case_when(
      max0Run_pa_d == stopping_rule_pa_d ~ "skipped",
      max0Run_pa_d > stopping_rule_pa_d ~ "should skip",
      max0Run_pa_d < stopping_rule_pa_d ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_pa_d)

d_pa_d$id_participant <- d_separate_Terezka_Tomik_data$id_participant
d_pa_d %>% filter(skipping_pa_d == "should skip") %>% View()

item_cols_pa_d <- d_pa_d %>%  select(starts_with("pa_d")) %>%  names()
replacements_pa_d <- d_pa_d %>%
  filter(skipping_pa_d == "should skip" ) %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_pa_d)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_pa_d, target_zeros = stopping_rule_pa_d)
    }),
    Y = tail(item_cols_pa_d, 1)
  ) %>%
  select(id_participant, X, Y)
d_pa_d_forcedSkipped <- fun_replace_range_with_N(d_pa_d, replacements_pa_d)

d_pa_d_forcedSkipped_done <- d_pa_d_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_pa_d), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_pa_d))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_pa_d)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_pa_d
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_pa_d_forcedSkipped_done[item_cols_pa_d] <- do.call(rbind, d_pa_d_forcedSkipped_done$updated_vals)
d_pa_d_forcedSkipped_done <- d_pa_d_forcedSkipped_done %>% select(-updated_vals)


# checking if correct stopping rules for PS: B
stopping_rule_ps_b <- 5

d_ps_b <- d_separate_Terezka_Tomik_data %>% select(starts_with("ps_b")) # separately per each set of items
d_ps_b <- d_ps_b %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_ps_b = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_ps_b = case_when(
      max0Run_ps_b == stopping_rule_ps_b ~ "skipped",
      max0Run_ps_b > stopping_rule_ps_b ~ "should skip",
      max0Run_ps_b < stopping_rule_ps_b ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_ps_b)

d_ps_b$id_participant <- d_separate_Terezka_Tomik_data$id_participant

item_cols_ps_b <- d_ps_b %>%  select(starts_with("ps_b")) %>%  names()

replacements_ps_b <- d_ps_b %>%
  filter(skipping_ps_b == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_ps_b)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_ps_b, target_zeros = stopping_rule_ps_b)
    }),
    Y = tail(item_cols_ps_b, 1)
  ) %>%
  select(id_participant, X, Y)

d_ps_b %>% filter(skipping_ps_b == "should skip") %>% View()

d_ps_b_forcedSkipped <- fun_replace_range_with_N(d_ps_b, replacements_ps_b)

d_ps_b_forcedSkipped_done <- d_ps_b_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_ps_b), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_ps_b))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_ps_b)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_ps_b
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_ps_b_forcedSkipped_done[item_cols_ps_b] <- do.call(rbind, d_ps_b_forcedSkipped_done$updated_vals)
d_ps_b_forcedSkipped_done <- d_ps_b_forcedSkipped_done %>% select(-updated_vals)


# # -------------------------------------------------------------------------


# # NOT USE OG ANALYZA-SYNTEZA


# # -------------------------------------------------------------------------

d_pa_d_forcedSkipped_done_sum <- d_pa_d_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("pa_d"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(bachPA.D.sum_hs_new = sum(pa_d1,pa_d2,pa_d3,pa_d4,pa_d5,pa_d6,pa_d7,pa_d8,
                                  pa_d9,pa_d10,pa_d11,pa_d12,pa_d13,pa_d14,pa_d15,pa_d16,na.rm = TRUE),
         bachPA.D.avg_hs_new = mean(c(pa_d1,pa_d2,pa_d3,pa_d4,pa_d5,pa_d6,pa_d7,pa_d8,
                                  pa_d9,pa_d10,pa_d11,pa_d12,pa_d13,pa_d14,pa_d15,pa_d16),na.rm = TRUE),
         bachPA.D.sd_hs_new = sd(c(pa_d1,pa_d2,pa_d3,pa_d4,pa_d5,pa_d6,pa_d7,pa_d8,
                                  pa_d9,pa_d10,pa_d11,pa_d12,pa_d13,pa_d14,pa_d15,pa_d16),na.rm = TRUE))

selected_vars_d_pa_d <- d_separate_Terezka_Tomik_data %>%
  dplyr::select(id_participant, starts_with("bachPA.DSum"))
selected_vars_bach_D_HS <- d_joined %>%
  dplyr::select(id_participant, bach_D_HS)
selected_vars_d_pa_d <- selected_vars_d_pa_d %>%
  left_join(selected_vars_bach_D_HS, by = "id_participant")
d_pa_d_forcedSkipped_done_sum <- d_pa_d_forcedSkipped_done_sum %>%
  left_join(selected_vars_d_pa_d, by = "id_participant")
d_pa_d_forcedSkipped_done_sum <- d_pa_d_forcedSkipped_done_sum %>% 
  mutate(flagged_bachPA.DSum_difference1 = ifelse(bachPA.DSum_hs != bachPA.D.sum_hs_new, 1,0),
         flagged_bachPA.DSum_difference2 = ifelse(bachPA.DSum_hs != bach_D_HS, 1,0),
         flagged_bachPA.DSum_difference = ifelse(((flagged_bachPA.DSum_difference1 == 1) |
                                                   (flagged_bachPA.DSum_difference2 == 1)), 1,0)) %>% 
  dplyr::select(-c(flagged_bachPA.DSum_difference1,flagged_bachPA.DSum_difference2))
  



d_ps_b_forcedSkipped_done_sum <- d_ps_b_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("ps_b"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(bachPS.B.sum_hs_new = sum(ps_b1,ps_b2,ps_b3,ps_b4,ps_b5,ps_b6,ps_b7,ps_b8,
                                   ps_b9,ps_b10,ps_b11,ps_b12,ps_b13,ps_b14,ps_b15,ps_b16,na.rm = TRUE),
         bachPS.B.avg_hs_new = mean(c(ps_b1,ps_b2,ps_b3,ps_b4,ps_b5,ps_b6,ps_b7,ps_b8,
                                      ps_b9,ps_b10,ps_b11,ps_b12,ps_b13,ps_b14,ps_b15,ps_b16),na.rm = TRUE),
         bachPS.B.sd_hs_new = sd(c(ps_b1,ps_b2,ps_b3,ps_b4,ps_b5,ps_b6,ps_b7,ps_b8,
                                   ps_b9,ps_b10,ps_b11,ps_b12,ps_b13,ps_b14,ps_b15,ps_b16),na.rm = TRUE))

selected_vars_d_ps_b <- d_separate_Terezka_Tomik_data %>%
  dplyr::select(id_participant, starts_with("bachPS.BSum"))
selected_vars_bach_B_HS <- d_joined %>%
  dplyr::select(id_participant, bach_B_HS)
selected_vars_d_ps_b <- selected_vars_d_ps_b %>%
  left_join(selected_vars_bach_B_HS, by = "id_participant")
d_ps_b_forcedSkipped_done_sum <- d_ps_b_forcedSkipped_done_sum %>%
  left_join(selected_vars_d_ps_b, by = "id_participant")
d_ps_b_forcedSkipped_done_sum <- d_ps_b_forcedSkipped_done_sum %>% 
  mutate(flagged_bachPS.BSum_difference1 = ifelse(bachPS.BSum_hs != bachPS.B.sum_hs_new, 1,0),
         flagged_bachPS.BSum_difference2 = ifelse(bachPS.BSum_hs != bach_B_HS, 1,0),
         flagged_bachPS.BSum_difference = ifelse(((flagged_bachPS.BSum_difference1 == 1) |
                                                    (flagged_bachPS.BSum_difference2 == 1)), 1,0)) %>% 
  dplyr::select(-c(flagged_bachPS.BSum_difference1,flagged_bachPS.BSum_difference2))



# d_separate_PM -----------------------------------------------------------


# renaming and formatting
d_separate_PM <- d_separate_PM %>%
  rename_with(fun_toCamelCase) 
d_separate_PM %<>% 
  rename(id_participant = id,
         bachPM_A1 = bachPmA1,
         bachPM_A2 = bachPmA2, 
         bachPM_A3 = bachPmA3,
         bachPM_A4 = bachPmA4,
         bachPM_A5 = bachPmA5,
         bachPM_A6 = bachPmA6,
         bachPM_A7 = bachPmA7,
         bachPM_B8 = bachPmB8,
         bachPM_B9 = bachPmB9,
         bachPM_B10 = bachPmB10,
         bachPM_B11 = bachPmB11,
         bachPM_B12 = bachPmB12,
         bachPM_B13 = bachPmB13,
         bachPM_B14 = bachPmB14,
         bachPM_C15 = bachPmC15,
         bachPM_C16 = bachPmC16,
         bachPM_C17 = bachPmC17,
         bachPM_C18 = bachPmC18,
         bachPM_C19 = bachPmC19,
         bachPM_C20 = bachPmC20,
         bachPM_D21 = bachPmD21,
         bachPM_D22 = bachPmD22,
         bachPM_D23 = bachPmD23,
         bachPM_D24 = bachPmD24,
         bachPM_D25 = bachPmD25,
         bachPM_D26 = bachPmD26
  ) %>% 
  mutate(across(starts_with("bachPM_A"), as.character)) %>% 
  mutate(across(starts_with("bachPM_B"), as.character)) %>% 
  mutate(across(starts_with("bachPM_C"), as.character)) %>% 
  mutate(across(starts_with("bachPM_D"), as.character))


# checking if correct stopping rules for PM:A
stopping_rule_pm_a <- 4

d_pm_a <- d_separate_PM %>% select(starts_with("bachPM_A")) # separately per each set of items
d_pm_a <- d_pm_a %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_pm_a = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_pm_a = case_when(
      max0Run_pm_a == stopping_rule_pm_a ~ "skipped",
      max0Run_pm_a > stopping_rule_pm_a ~ "should skip",
      max0Run_pm_a < stopping_rule_pm_a ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_pm_a)

d_pm_a$id_participant <- d_separate_PM$id_participant
d_pm_a %>% filter(skipping_pm_a == "should skip"| is.na(skipping_pm_a)) %>% View()

item_cols_pm_a <- d_pm_a %>%  select(starts_with("bachPM_A")) %>%  names()
replacements_pm_a <- d_pm_a %>%
  filter(skipping_pm_a == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_pm_a)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_pm_a, target_zeros = stopping_rule_pm_a)
    }),
    Y = tail(item_cols_pm_a, 1)
  ) %>%
  select(id_participant, X, Y)
d_pm_a_forcedSkipped <- fun_replace_range_with_N(d_pm_a, replacements_pm_a)

d_pm_a_forcedSkipped_done <- d_pm_a_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_pm_a), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_pm_a))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_pm_a)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_pm_a
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_pm_a_forcedSkipped_done[item_cols_pm_a] <- do.call(rbind, d_pm_a_forcedSkipped_done$updated_vals)
d_pm_a_forcedSkipped_done <- d_pm_a_forcedSkipped_done %>% select(-updated_vals)



d_pm_a_forcedSkipped_done_sum <- d_pm_a_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("bachPM_A"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(bachPM.A.sum_hs_new = sum(bachPM_A1,bachPM_A2,bachPM_A3,bachPM_A4,
                                   bachPM_A5,bachPM_A6,bachPM_A7,na.rm = TRUE),
         bachPM.A.avg_hs_new = mean(c(bachPM_A1,bachPM_A2,bachPM_A3,bachPM_A4,
                                      bachPM_A5,bachPM_A6,bachPM_A7),na.rm = TRUE),
         bachPM.A.sd_hs_new = sd(c(bachPM_A1,bachPM_A2,bachPM_A3,bachPM_A4,
                                   bachPM_A5,bachPM_A6,bachPM_A7),na.rm = TRUE))

selected_vars_d_pm_a <- d_joined %>%
  dplyr::select(id_participant, bach_pm_a)
d_pm_a_forcedSkipped_done_sum <- d_pm_a_forcedSkipped_done_sum %>%
  left_join(selected_vars_d_pm_a, by = "id_participant")
d_pm_a_forcedSkipped_done_sum <- d_pm_a_forcedSkipped_done_sum %>% 
  mutate(flagged_bachPM.A.sum_difference = ifelse(bach_pm_a != bachPM.A.sum_hs_new, 1,0)) 



# checking if correct stopping rules for PM:B
stopping_rule_pm_b <- 4

d_pm_b <- d_separate_PM %>% select(starts_with("bachPM_B")) # separately per each set of items
d_pm_b <- d_pm_b %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_pm_b = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_pm_b = case_when(
      max0Run_pm_b == stopping_rule_pm_b ~ "skipped",
      max0Run_pm_b > stopping_rule_pm_b ~ "should skip",
      max0Run_pm_b < stopping_rule_pm_b ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_pm_b)

d_pm_b$id_participant <- d_separate_PM$id_participant
d_pm_b %>% filter(skipping_pm_b == "should skip") %>% View()

item_cols_pm_b <- d_pm_b %>%  select(starts_with("bachPM_B")) %>%  names()
replacements_pm_b <- d_pm_b %>%
  filter(skipping_pm_b == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_pm_b)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_pm_b, target_zeros = stopping_rule_pm_b)
    }),
    Y = tail(item_cols_pm_b, 1)
  ) %>%
  select(id_participant, X, Y)
d_pm_b_forcedSkipped <- fun_replace_range_with_N(d_pm_b, replacements_pm_b)

d_pm_b_forcedSkipped_done <- d_pm_b_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_pm_b), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_pm_b))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_pm_b)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_pm_b
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_pm_b_forcedSkipped_done[item_cols_pm_b] <- do.call(rbind, d_pm_b_forcedSkipped_done$updated_vals)
d_pm_b_forcedSkipped_done <- d_pm_b_forcedSkipped_done %>% select(-updated_vals)



d_pm_b_forcedSkipped_done_sum <- d_pm_b_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("bachPM_B"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(bachPM.B.sum_hs_new = sum(bachPM_B8,bachPM_B9,bachPM_B10,bachPM_B11,
                                   bachPM_B12,bachPM_B13,bachPM_B14,na.rm = TRUE),
         bachPM.B.avg_hs_new = mean(c(bachPM_B8,bachPM_B9,bachPM_B10,bachPM_B11,
                                      bachPM_B12,bachPM_B13,bachPM_B14),na.rm = TRUE),
         bachPM.B.sd_hs_new = sd(c(bachPM_B8,bachPM_B9,bachPM_B10,bachPM_B11,
                                   bachPM_B12,bachPM_B13,bachPM_B14),na.rm = TRUE))

selected_vars_d_pm_b <- d_joined %>%
  dplyr::select(id_participant, bach_pm_b)
d_pm_b_forcedSkipped_done_sum <- d_pm_b_forcedSkipped_done_sum %>%
  left_join(selected_vars_d_pm_b, by = "id_participant")
d_pm_b_forcedSkipped_done_sum <- d_pm_b_forcedSkipped_done_sum %>% 
  mutate(flagged_bachPM.B.sum_difference = ifelse(bach_pm_b != bachPM.B.sum_hs_new, 1,0)) 



# checking if correct stopping rules for PM:C
stopping_rule_pm_c <- 4

d_pm_c <- d_separate_PM %>% select(starts_with("bachPM_C")) # separately per each set of items
d_pm_c <- d_pm_c %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_pm_c = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_pm_c = case_when(
      max0Run_pm_c == stopping_rule_pm_c ~ "skipped",
      max0Run_pm_c > stopping_rule_pm_c ~ "should skip",
      max0Run_pm_c < stopping_rule_pm_c ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_pm_c)

d_pm_c$id_participant <- d_separate_PM$id_participant
d_pm_c %>% filter(skipping_pm_c == "should skip") %>% View()

item_cols_pm_c <- d_pm_c %>%  select(starts_with("bachPM_C")) %>%  names()
replacements_pm_c <- d_pm_c %>%
  filter(skipping_pm_c == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_pm_c)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_pm_c, target_zeros = stopping_rule_pm_c)
    }),
    Y = tail(item_cols_pm_c, 1)
  ) %>%
  select(id_participant, X, Y)
d_pm_c_forcedSkipped <- fun_replace_range_with_N(d_pm_c, replacements_pm_c)

d_pm_c_forcedSkipped_done <- d_pm_c_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_pm_c), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_pm_c))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_pm_c)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_pm_c
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_pm_c_forcedSkipped_done[item_cols_pm_c] <- do.call(rbind, d_pm_c_forcedSkipped_done$updated_vals)
d_pm_c_forcedSkipped_done <- d_pm_c_forcedSkipped_done %>% select(-updated_vals)


d_pm_c_forcedSkipped_done_sum <- d_pm_c_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("bachPM_C"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(bachPM.C.sum_hs_new = sum(bachPM_C15,bachPM_C16,bachPM_C17,bachPM_C18,
                                   bachPM_C19,bachPM_C20,na.rm = TRUE),
         bachPM.C.avg_hs_new = mean(c(bachPM_C15,bachPM_C16,bachPM_C17,bachPM_C18,
                                      bachPM_C19,bachPM_C20),na.rm = TRUE),
         bachPM.C.sd_hs_new = sd(c(bachPM_C15,bachPM_C16,bachPM_C17,bachPM_C18,
                                   bachPM_C19,bachPM_C20),na.rm = TRUE))

selected_vars_d_pm_c <- d_joined %>%
  dplyr::select(id_participant, bach_pm_c)
d_pm_c_forcedSkipped_done_sum <- d_pm_c_forcedSkipped_done_sum %>%
  left_join(selected_vars_d_pm_c, by = "id_participant")
d_pm_c_forcedSkipped_done_sum <- d_pm_c_forcedSkipped_done_sum %>% 
  mutate(flagged_bachPM.C.sum_difference = ifelse(bach_pm_c != bachPM.C.sum_hs_new, 1,0)) 



# checking if correct stopping rules for PM:D
stopping_rule_pm_d <- 4

d_pm_d <- d_separate_PM %>% select(starts_with("bachPM_D")) # separately per each set of items
d_pm_d <- d_pm_d %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_pm_d = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_pm_d = case_when(
      max0Run_pm_d == stopping_rule_pm_d ~ "skipped",
      max0Run_pm_d > stopping_rule_pm_d ~ "should skip",
      max0Run_pm_d < stopping_rule_pm_d ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_pm_d)

d_pm_d$id_participant <- d_separate_PM$id_participant
d_pm_d %>% filter(skipping_pm_d == "should skip") %>% View()

item_cols_pm_d <- d_pm_d %>%  select(starts_with("bachPM_D")) %>%  names()
replacements_pm_d <- d_pm_d %>%
  filter(skipping_pm_d == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_pm_d)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_pm_d, target_zeros = stopping_rule_pm_d)
    }),
    Y = tail(item_cols_pm_d, 1)
  ) %>%
  select(id_participant, X, Y)
d_pm_d_forcedSkipped <- fun_replace_range_with_N(d_pm_d, replacements_pm_d)

d_pm_d_forcedSkipped_done <- d_pm_d_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_pm_d), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_pm_d))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_pm_d)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_pm_d
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_pm_d_forcedSkipped_done[item_cols_pm_d] <- do.call(rbind, d_pm_d_forcedSkipped_done$updated_vals)
d_pm_d_forcedSkipped_done <- d_pm_d_forcedSkipped_done %>% select(-updated_vals)


d_pm_d_forcedSkipped_done_sum <- d_pm_d_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("bachPM_D"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(bachPM.D.sum_hs_new = sum(bachPM_D21,bachPM_D22,bachPM_D23,bachPM_D24,
                                   bachPM_D25,bachPM_D26,na.rm = TRUE),
         bachPM.D.avg_hs_new = mean(c(bachPM_D21,bachPM_D22,bachPM_D23,bachPM_D24,
                                      bachPM_D25,bachPM_D26),na.rm = TRUE),
         bachPM.D.sd_hs_new = sd(c(bachPM_D21,bachPM_D22,bachPM_D23,bachPM_D24,
                                   bachPM_D25,bachPM_D26),na.rm = TRUE))

selected_vars_d_pm_d <- d_joined %>%
  dplyr::select(id_participant, bach_pm_d)
d_pm_d_forcedSkipped_done_sum <- d_pm_d_forcedSkipped_done_sum %>%
  left_join(selected_vars_d_pm_d, by = "id_participant")
d_pm_d_forcedSkipped_done_sum <- d_pm_d_forcedSkipped_done_sum %>% 
  mutate(flagged_bachPM.D.sum_difference = ifelse(bach_pm_d != bachPM.D.sum_hs_new, 1,0)) 




# d_separate_RCTF_C_task_001 ----------------------------------------------

# renaming and formatting
d_separate_RCTF_C_task_001 <- d_separate_RCTF_C_task_001 %>%
  rename_with(fun_toCamelCase) 
d_separate_RCTF_C_task_001 %<>% 
  rename(id_participant = id,
         rcftTask001_1 = `1`,
         rcftTask001_2 = `2`,
         rcftTask001_3 = `3`,
         rcftTask001_4 = `4`,
         rcftTask001_5 = `5`,
         rcftTask001_6 = `6`,
         rcftTask001_7 = `7`,
         rcftTask001_8 = `8`,
         rcftTask001_9 = `9`,
         rcftTask001_10 = `10`,
         rcftTask001_11 = `11`,
         rcftTask001_12 = `12`,
         rcftTask001_13 = `13`,
         rcftTask001_14 = `14`,
         rcftTask001_15 = `15`,
         rcftTask001_16 = `16`,
         rcftTask001_17 = `17`,
         rcftTask001_18 = `18`,
         rcft.Task001_sum = suma,
         rcft.Task001_task = task,
         rcft.Task001_evaluator = hodnotitel
  ) %>% 
  mutate(across(starts_with("rcftTask001"), as.character)) %>% 
  dplyr::select(-c(rcft.Task001_task))


d_separate_RCTF_C_task_001_sum <- d_separate_RCTF_C_task_001 %>% # sums 
  mutate(across(starts_with("rcftTask001"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(rcft.Task001_sum_hs_new = sum(rcftTask001_1,rcftTask001_2,rcftTask001_3,rcftTask001_4,
                                   rcftTask001_5,rcftTask001_6,rcftTask001_7,rcftTask001_8,
                                   rcftTask001_9,rcftTask001_10,rcftTask001_11,rcftTask001_12,
                                   rcftTask001_13,rcftTask001_14,rcftTask001_15,rcftTask001_16,
                                   rcftTask001_17,rcftTask001_18,na.rm = TRUE),
         rcft.Task001_avg_hs_new = mean(c(rcftTask001_1,rcftTask001_2,rcftTask001_3,rcftTask001_4,
                                      rcftTask001_5,rcftTask001_6,rcftTask001_7,rcftTask001_8,
                                      rcftTask001_9,rcftTask001_10,rcftTask001_11,rcftTask001_12,
                                      rcftTask001_13,rcftTask001_14,rcftTask001_15,rcftTask001_16,
                                      rcftTask001_17,rcftTask001_18),na.rm = TRUE),
         rcft.Task001_sd_hs_new = sd(c(rcftTask001_1,rcftTask001_2,rcftTask001_3,rcftTask001_4,
                                   rcftTask001_5,rcftTask001_6,rcftTask001_7,rcftTask001_8,
                                   rcftTask001_9,rcftTask001_10,rcftTask001_11,rcftTask001_12,
                                   rcftTask001_13,rcftTask001_14,rcftTask001_15,rcftTask001_16,
                                   rcftTask001_17,rcftTask001_18),na.rm = TRUE))

selected_vars_SUMA_RCFT.C <- d_joined %>%
  dplyr::select(id_participant, SUMA_RCFT.C) 
d_separate_RCTF_C_task_001_sum <- d_separate_RCTF_C_task_001_sum %>%
  left_join(selected_vars_SUMA_RCFT.C, by = "id_participant")
d_separate_RCTF_C_task_001_sum <- d_separate_RCTF_C_task_001_sum %>% 
  mutate(flagged_rcft.Task001_sum_difference1 = ifelse(rcft.Task001_sum != rcft.Task001_sum_hs_new, 1,0),
         flagged_rcft.Task001_sum_difference2 = ifelse(rcft.Task001_sum != SUMA_RCFT.C, 1,0),
         flagged_rcft.Task001_sum_difference = ifelse(((flagged_rcft.Task001_sum_difference1 == 1) |
                                                    (flagged_rcft.Task001_sum_difference2 == 1)), 1,0)) %>% 
  dplyr::select(-c(flagged_rcft.Task001_sum_difference1,flagged_rcft.Task001_sum_difference2))



# d_separate_RCFT_R_task_002 ----------------------------------------------

# renaming and formatting
d_separate_RCFT_R_task_002 <- d_separate_RCFT_R_task_002 %>%
  rename_with(fun_toCamelCase) 
d_separate_RCFT_R_task_002 %<>% 
  rename(id_participant = id,
         rcftTask002_1 = `1`,
         rcftTask002_2 = `2`,
         rcftTask002_3 = `3`,
         rcftTask002_4 = `4`,
         rcftTask002_5 = `5`,
         rcftTask002_6 = `6`,
         rcftTask002_7 = `7`,
         rcftTask002_8 = `8`,
         rcftTask002_9 = `9`,
         rcftTask002_10 = `10`,
         rcftTask002_11 = `11`,
         rcftTask002_12 = `12`,
         rcftTask002_13 = `13`,
         rcftTask002_14 = `14`,
         rcftTask002_15 = `15`,
         rcftTask002_16 = `16`,
         rcftTask002_17 = `17`,
         rcftTask002_18 = `18`,
         rcft.Task002_sum = suma,
         rcft.Task002_task = task,
         rcft.Task002_evaluator = hodnotitel
  ) %>% 
  mutate(across(starts_with("rcftTask002"), as.character)) %>% 
  dplyr::select(-c(rcft.Task002_task))


d_separate_RCFT_R_task_002_sum <- d_separate_RCFT_R_task_002 %>% # sums 
  mutate(across(starts_with("rcftTask002"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(rcft.Task002_sum_hs_new = sum(rcftTask002_1,rcftTask002_2,rcftTask002_3,rcftTask002_4,
                                       rcftTask002_5,rcftTask002_6,rcftTask002_7,rcftTask002_8,
                                       rcftTask002_9,rcftTask002_10,rcftTask002_11,rcftTask002_12,
                                       rcftTask002_13,rcftTask002_14,rcftTask002_15,rcftTask002_16,
                                       rcftTask002_17,rcftTask002_18,na.rm = TRUE),
         rcft.Task002_avg_hs_new = mean(c(rcftTask002_1,rcftTask002_2,rcftTask002_3,rcftTask002_4,
                                          rcftTask002_5,rcftTask002_6,rcftTask002_7,rcftTask002_8,
                                          rcftTask002_9,rcftTask002_10,rcftTask002_11,rcftTask002_12,
                                          rcftTask002_13,rcftTask002_14,rcftTask002_15,rcftTask002_16,
                                          rcftTask002_17,rcftTask002_18),na.rm = TRUE),
         rcft.Task002_sd_hs_new = sd(c(rcftTask002_1,rcftTask002_2,rcftTask002_3,rcftTask002_4,
                                       rcftTask002_5,rcftTask002_6,rcftTask002_7,rcftTask002_8,
                                       rcftTask002_9,rcftTask002_10,rcftTask002_11,rcftTask002_12,
                                       rcftTask002_13,rcftTask002_14,rcftTask002_15,rcftTask002_16,
                                       rcftTask002_17,rcftTask002_18),na.rm = TRUE))

selected_vars_SUMA_RCFT.R <- d_joined %>%
  dplyr::select(id_participant, SUMA_RCFT.R) 
d_separate_RCFT_R_task_002_sum <- d_separate_RCFT_R_task_002_sum %>%
  left_join(selected_vars_SUMA_RCFT.R, by = "id_participant")
d_separate_RCFT_R_task_002_sum <- d_separate_RCFT_R_task_002_sum %>% 
  mutate(flagged_rcft.Task002_sum_difference1 = ifelse(rcft.Task002_sum != rcft.Task002_sum_hs_new, 1,0),
         flagged_rcft.Task002_sum_difference2 = ifelse(rcft.Task002_sum != SUMA_RCFT.R, 1,0),
         flagged_rcft.Task002_sum_difference = ifelse(((flagged_rcft.Task002_sum_difference1 == 1) |
                                                         (flagged_rcft.Task002_sum_difference2 == 1)), 1,0)) %>% 
  dplyr::select(-c(flagged_rcft.Task002_sum_difference1,flagged_rcft.Task002_sum_difference2))



# d_separate_HLS_task_003_dictation_task ----------------------------------

# renaming and formatting
d_separate_HLS_task_003_dictation_task <- d_separate_HLS_task_003_dictation_task %>%
  rename_with(fun_toCamelCase) 
d_separate_HLS_task_003_dictation_task %<>% 
  rename(id_participant = id,
         hlsDictatA_ledgibility = hlsA,
         hlsDictatB_effort = hlsB,
         hlsDictatC_pageLayout = hlsC,
         hlsDictatD_letterFormation = hlsD,
         hlsDictatE_alterations = hlsE,
         hlsDictat_sum = hlsSum,
         hlsDictat_task = task,
         hlsDictat_evaluator = hodnotitel
  ) %>% 
  mutate(across(starts_with("hlsDictat"), as.character)) %>% 
  dplyr::select(-c(hlsDictat_task))

# d_separate_HLS_task_014_transcription_task ------------------------------

# renaming and formatting
d_separate_HLS_task_014_transcription_task <- d_separate_HLS_task_014_transcription_task %>%
  rename_with(fun_toCamelCase) 
d_separate_HLS_task_014_transcription_task %<>% 
  rename(id_participant = id,
         hlsTranscriptA_ledgibility = hlsA,
         hlsTranscriptB_effort = hlsB,
         hlsTranscriptC_pageLayout = hlsC,
         hlsTranscriptD_letterFormation = hlsD,
         hlsTranscriptE_alterations = hlsE,
         hlsTranscript_sum = hlsSum,
         hlsTranscript_task = task,
         hlsTranscript_evaluator = hodnotitel
  ) %>% 
  mutate(across(starts_with("hlsTranscript"), as.character)) %>% 
  dplyr::select(-c(hlsTranscript_task))

# Štěpán_dataset_final_check_čas.normy ------------------------------------

# renaming and formatting
d_separate_Štěpán_dataset_final_check_čas.normy <- d_separate_Štěpán_dataset_final_check_čas.normy %>%
  rename_with(fun_toCamelCase) 
d_separate_Štěpán_dataset_final_check_čas.normy %<>% 
  rename(id_participant = `id...1`,
         bachVD_A11 = `11`,
         bachVD_A12 = `12`,
         bachVD_A13 = `13`,
         bachVD_A14 = `14`,
         bachVD_A15 = `15`,
         bachVD_A16 = `16`,
         bachVD_A21 = `21`,
         bachVD_A22 = `22`,
         bachVD_A23 = `23`,
         bachVD_A24 = `24`,
         bachVD_A25 = `25`,
         bachVD_A26 = `26`,
         bachVD_A31 = `31`,
         bachVD_A32 = `32`,
         bachVD_A33 = `33`,
         bachVD_A34 = `34`,
         bachVD_A35 = `35`,
         bachVD_A36 = `36`,
         bachVD_A41 = `41`,
         bachVD_A42 = `42`,
         bachVD_A43 = `43`,
         bachVD_A44 = `44`,
         bachVD_A45 = `45`,
         bachVD_A46 = `46`,
         bachVD_A51 = `51`,
         bachVD_A52 = `52`,
         bachVD_A53 = `53`,
         bachVD_A54 = `54`,
         bachVD_A55 = `55`,
         bachVD_A56 = `56`,
         bachVD_A61 = `61`,
         bachVD_A62 = `62`,
         bachVD_A63 = `63`,
         bachVD_A64 = `64`,
         bachVD_A65 = `65`,
         bachVD_A66 = `66`,
         bachVD_A71 = `71`,
         bachVD_A72 = `72`,
         bachVD_A73 = `73`,
         bachVD_A74 = `74`,
         bachVD_A75 = `75`,
         bachVD_A76 = `76`,
         bachVD_A81 = `81`,
         bachVD_A82 = `82`,
         bachVD_A83 = `83`,
         bachVD_A84 = `84`,
         bachVD_A85 = `85`,
         bachVD_A86 = `86`,
         bachVD_A91 = `91`,
         bachVD_A92 = `92`,
         bachVD_A93 = `93`,
         bachVD_A94 = `94`,
         bachVD_A95 = `95`,
         bachVD_A96 = `96`,
         bachVD_A101 = `101`,
         bachVD_A102 = `102`,
         bachVD_A103 = `103`,
         bachVD_A104 = `104`,
         bachVD_A105 = `105`,
         bachVD_A106 = `106`,
         bachVD_B111 = `111`,
         bachVD_B112 = `112`,
         bachVD_B113 = `113`,
         bachVD_B114 = `114`,
         bachVD_B115 = `115`,
         bachVD_B116 = `116`,
         bachVD_B121 = `121`,
         bachVD_B122 = `122`,
         bachVD_B123 = `123`,
         bachVD_B124 = `124`,
         bachVD_B125 = `125`,
         bachVD_B126 = `126`,
         bachVD_B131 = `131`,
         bachVD_B132 = `132`,
         bachVD_B133 = `133`,
         bachVD_B134 = `134`,
         bachVD_B135 = `135`,
         bachVD_B136 = `136`,
         bachVD_B141 = `141`,
         bachVD_B142 = `142`,
         bachVD_B143 = `143`,
         bachVD_B144 = `144`,
         bachVD_B145 = `145`,
         bachVD_B146 = `146`,
         bachVD_B151 = `151`,
         bachVD_B152 = `152`,
         bachVD_B153 = `153`,
         bachVD_B154 = `154`,
         bachVD_B155 = `155`,
         bachVD_B156 = `156`,
         bachVD_B161 = `161`,
         bachVD_B162 = `162`,
         bachVD_B163 = `163`,
         bachVD_B164 = `164`,
         bachVD_B165 = `165`,
         bachVD_B166 = `166`,
         bachVD_B171 = `171`,
         bachVD_B172 = `172`,
         bachVD_B173 = `173`,
         bachVD_B174 = `174`,
         bachVD_B175 = `175`,
         bachVD_B176 = `176`,
         bachVD_B181 = `181`,
         bachVD_B182 = `182`,
         bachVD_B183 = `183`,
         bachVD_B184 = `184`,
         bachVD_B185 = `185`,
         bachVD_B186 = `186`,
         bachVD_B191 = `191`,
         bachVD_B192 = `192`,
         bachVD_B193 = `193`,
         bachVD_B194 = `194`,
         bachVD_B195 = `195`,
         bachVD_B196 = `196`,
         bachVD_B201 = `201`,
         bachVD_B202 = `202`,
         bachVD_B203 = `203`,
         bachVD_B204 = `204`,
         bachVD_B205 = `205`,
         bachVD_B206 = `206`,
         bachVDSum_hs = hs,
         bachVDSum_checkHS = chcekHs,
         bachVDSum_measure = measure,
         bachVDSum_se = s.e.,
         bachVDSum_monthsBetween = monthsBetween,
         bachVDSum_iq = iq,
         bachVDSum_notes = poznámky,
         checkID = chcekId,
         bachVDASum = bachVdA,
         bachVDASum_time = bachVdATime,
         bachVDBSum = bachVdB,
         bachVDBSum_time = bachVdBTime,
         bachVDBSum_timeSec = bachVdBTimeSec,
         bachVDSum_timeNorm = timeNorms,
         id_delete1 = `id...125`,
         id_delete2 = `id...129`,
         id_delete3 = `id...131`,
  ) %>% 
  mutate(across(
    starts_with("bachVD_"),
    ~ case_when(
      .x == "0" ~ "1",
      .x == "1" ~ "0",
      .x == "N/A" ~ NA,
      TRUE ~ .x
    ))) %>% 
  mutate(across(starts_with("bachVD_"), as.character)) %>% 
  dplyr::select(-c(id_delete1,id_delete2,id_delete3,d,pl,hd,fn,tn,fp,tp,hpsqcSum,bachVdS.e.,bachVdHs,bachVdBTimeNorm,
                   `hpsqc-wb`,hpsqcPt,hpsqcLeg,class,sex,skupina,poznámka,bachVdNorm,bachVdMeasure))


d_separate_Štěpán_dataset_final_check_čas.normy_sum <- d_separate_Štěpán_dataset_final_check_čas.normy %>% # sums 
  mutate(across(starts_with("bachVD_"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(bachVDA_sum_hs_new = sum(bachVD_A11,bachVD_A13,bachVD_A22,bachVD_A24,bachVD_A25,bachVD_A31,bachVD_A34,bachVD_A36,bachVD_A41,bachVD_A43,bachVD_A44,bachVD_A46,bachVD_A52,bachVD_A55,bachVD_A61,bachVD_A63,bachVD_A64,bachVD_A72,bachVD_A74,bachVD_A76,bachVD_A83,bachVD_A85,bachVD_A91,bachVD_A93,bachVD_A96,bachVD_A102,bachVD_A104,bachVD_A105,na.rm = TRUE),
         bachVDA_avg_hs_new = mean(c(bachVD_A11,bachVD_A13,bachVD_A22,bachVD_A24,bachVD_A25,bachVD_A31,bachVD_A34,bachVD_A36,bachVD_A41,bachVD_A43,bachVD_A44,bachVD_A46,bachVD_A52,bachVD_A55,bachVD_A61,bachVD_A63,bachVD_A64,bachVD_A72,bachVD_A74,bachVD_A76,bachVD_A83,bachVD_A85,bachVD_A91,bachVD_A93,bachVD_A96,bachVD_A102,bachVD_A104,bachVD_A105),na.rm = TRUE),
         bachVDA_sd_hs_new = sd(c(bachVD_A11,bachVD_A13,bachVD_A22,bachVD_A24,bachVD_A25,bachVD_A31,bachVD_A34,bachVD_A36,bachVD_A41,bachVD_A43,bachVD_A44,bachVD_A46,bachVD_A52,bachVD_A55,bachVD_A61,bachVD_A63,bachVD_A64,bachVD_A72,bachVD_A74,bachVD_A76,bachVD_A83,bachVD_A85,bachVD_A91,bachVD_A93,bachVD_A96,bachVD_A102,bachVD_A104,bachVD_A105),na.rm = TRUE)) %>% 
  mutate(bachVDB_sum_hs_new = sum(bachVD_B113,bachVD_B122,bachVD_B124,bachVD_B126,bachVD_B131,bachVD_B134,bachVD_B143,bachVD_B145,bachVD_B152,bachVD_B154,bachVD_B156,bachVD_B161,bachVD_B164,bachVD_B165,bachVD_B172,bachVD_B173,bachVD_B175,bachVD_B183,bachVD_B186,bachVD_B191,bachVD_B194,bachVD_B203,bachVD_B206,na.rm = TRUE),
         bachVDB_avg_hs_new = mean(c(bachVD_B113,bachVD_B122,bachVD_B124,bachVD_B126,bachVD_B131,bachVD_B134,bachVD_B143,bachVD_B145,bachVD_B152,bachVD_B154,bachVD_B156,bachVD_B161,bachVD_B164,bachVD_B165,bachVD_B172,bachVD_B173,bachVD_B175,bachVD_B183,bachVD_B186,bachVD_B191,bachVD_B194,bachVD_B203,bachVD_B206),na.rm = TRUE),
         bachVDB_sd_hs_new = sd(c(bachVD_B113,bachVD_B122,bachVD_B124,bachVD_B126,bachVD_B131,bachVD_B134,bachVD_B143,bachVD_B145,bachVD_B152,bachVD_B154,bachVD_B156,bachVD_B161,bachVD_B164,bachVD_B165,bachVD_B172,bachVD_B173,bachVD_B175,bachVD_B183,bachVD_B186,bachVD_B191,bachVD_B194,bachVD_B203,bachVD_B206),na.rm = TRUE))
  

selected_vars_bach_vd_ab <- d_joined %>%
  dplyr::select(id_participant, bach_vd_a,bach_vd_b) 
d_separate_Štěpán_dataset_final_check_čas.normy_sum <- d_separate_Štěpán_dataset_final_check_čas.normy_sum %>%
  left_join(selected_vars_bach_vd_ab, by = "id_participant")
d_separate_Štěpán_dataset_final_check_čas.normy_sum <- d_separate_Štěpán_dataset_final_check_čas.normy_sum %>% 
  mutate(flagged_bachVDA_sum_difference1 = ifelse(bachVDASum != bachVDA_sum_hs_new, 1,0),
         flagged_bachVDA_sum_difference2 = ifelse(bachVDASum != bach_vd_a, 1,0),
         flagged_bachVDA_sum_difference = ifelse(((flagged_bachVDA_sum_difference1 == 1) |
                                                         (flagged_bachVDA_sum_difference2 == 1)), 1,0)) %>% 
  mutate(flagged_bachVDB_sum_difference1 = ifelse(bachVDBSum != bachVDB_sum_hs_new, 1,0),
         flagged_bachVDB_sum_difference2 = ifelse(bachVDBSum != bach_vd_b, 1,0),
         flagged_bachVDB_sum_difference = ifelse(((flagged_bachVDB_sum_difference1 == 1) |
                                                    (flagged_bachVDB_sum_difference2 == 1)), 1,0)) %>% 
  dplyr::select(-c(flagged_bachVDA_sum_difference1,flagged_bachVDA_sum_difference2,
                   flagged_bachVDB_sum_difference1,flagged_bachVDB_sum_difference2))


# d_separate_all_elementy_rychlost ----------------------------------------

d_separate_all_elementy_rychlost

# renaming and formatting
d_separate_all_elementy_rychlost <- d_separate_all_elementy_rychlost %>%
  rename_with(fun_toCamelCase) 
d_separate_all_elementy_rychlost %<>% 
  rename(id_participant = `id...1`,
        elementSpeedBS_fluencyT = bsPlynulostt,
        elementSpeedBS_fluencyC = bsPlynulostc,
        elementSpeedBS_gaps = bsRozestupy,
        elementSpeedBS_turnsLeft = bsTocidoleva,
        elementSpeedBS_shape = bsTvar,
        elementSpeedBS_notCrossing = bsNekrizi,
        elementSpeedBS_correctP = bsSpravnyp,
        elementSpeedBS_sum = bsSuma,
        elementSpeedBS_count = bsPocet,
        elementSpeedSS_fluencyT = ssPlynulostt,
        elementSpeedSS_fluencyC = ssPlynulostc,
        elementSpeedSS_gaps = ssRozestupy,
        elementSpeedSS_notCrossing = ssNekrizi,
        elementSpeedSS_turnsLeft = ssTocidoleva,
        elementSpeedSS_shape = ssTvar,
        elementSpeedSS_correctP = ssSpravnyp,
        elementSpeedSS_sum = ssSuma,
        elementSpeedSS_count = ssPocet,
        elementSpeedZZ_fluencyT = zzPlynulostt,
        elementSpeedZZ_fluencyC = zzPlynulostc,
        elementSpeedZZ_height = zzVyska,
        elementSpeedZZ_angle = zzUhel,
        elementSpeedZZ_peak = zzVrchol,
        elementSpeedZZ_line = zzRadek,
        elementSpeedZZ_correctP = zzSpravnyp,
        elementSpeedZZ_sum = zzSuma,
        elementSpeedZZ_count = zzPocet,
        elementSpeedUL_fluencyT = ulPlynulostt,
        elementSpeedUL_fluencyC = ulPlynulostc,
        elementSpeedUL_height = upVyska, #perhaps UL instead of UP?
        elementSpeedUL_crossing = ulKrizeni,
        elementSpeedUL_peak = ulVrchol,
        elementSpeedUL_line = ulRadek,
        elementSpeedUL_correctP = ulSpravnyp,
        elementSpeedUL_sum = sumaulSuma,
        elementSpeedUL_count = ulPocet,
        elementSpeedLL_fluencyT = llPlynulostt,
        elementSpeedLL_fluencyC = llPlynulostc,
        elementSpeedLL_height = llVyska,
        elementSpeedLL_crossing = llKrizeni,
        elementSpeedLL_curves = llOblouky,
        elementSpeedLL_line = llRadek,
        elementSpeedLL_correctP = llSpravnyp,
        elementSpeedLL_sum = llSuma,
        elementSpeedLL_count = llPocet,
        elementSpeedR_fluencyT = rPlynulostt, 
        elementSpeedR_fluencyC = rPlynulostc,
        elementSpeedR_height = rVyska,
        elementSpeedR_reversible = rVratny,
        elementSpeedR_peak = rVrchol,
        elementSpeedR_line = rRadek,
        elementSpeedR_correctP = rSpravnyp,
        elementSpeedR_sum = rSuma,
        elementSpeedR_count = rPocet,
        elementSpeedCL_fluencyT = clPlynulostt,
        elementSpeedCL_fluencyC = clPlynulostc,
        elementSpeedCL_height = clVyska,
        elementSpeedCL_alternation = clStridani,
        elementSpeedCL_space = clProstor,
        elementSpeedCL_line = clRadek,
        elementSpeedCL_correctP = clSpravnyp,
        elementSpeedCL_sum = clSuma,
        elementSpeedCL_count = clPocet
  ) %>% 
  mutate(across(starts_with("elementSpeed"), as.character)) %>% 
  dplyr::select(-c(`id...11`,`id...13`,`check...12`,`id...23`,`check...24`,`id...25`,`id...35`,`check...36`,
                   `id...37`,`id...47`,`check...48`,`id...49`,`id...59`,`check...60`,`id...61`,`id...71`,
                   `check...72`,`id...73`,`id...83`))

# d_separate_all_elementy_presnost ----------------------------------------

# renaming and formatting
d_separate_all_elementy_presnost <- d_separate_all_elementy_presnost %>%
  rename_with(fun_toCamelCase) 
d_separate_all_elementy_presnost <- d_separate_all_elementy_presnost %>%
  rename(
    id_participant = `id...1`,
    elementPrecisionSS_fluencyT = pSsPlynulostt,
    elementPrecisionSS_fluencyC = pSsPlynulostc,
    elementPrecisionSS_notCrossing = pSsNekrizi,
    elementPrecisionSS_turnsLeft = pSsTocidoleva,
    elementPrecisionSS_shape = pSsTvar,
    elementPrecisionSS_gaps = pSsRozestupy,
    elementPrecisionSS_correctP = pSsSpravnyp,
    elementPrecisionSS_sum = pSsSuma,
    elementPrecisionSS_count = pSsPocet,
    elementPrecisionLL_fluencyT = pLlPlynulostt,
    elementPrecisionLL_fluencyC = `pLlPlynulostc...15`,
    elementPrecisionLL_height = `pLlVyska...16`,
    elementPrecisionLL_crossing = pLlKrizeni,
    elementPrecisionLL_curves = pLlOblouk,
    elementPrecisionLL_line = pLlRadek,
    elementPrecisionLL_correctP = pLlSpravnyp,
    elementPrecisionLL_sum = pLlSuma,
    elementPrecisionLL_count = pLlPocet,
    elementPrecisionCL_fluencyT = pClPlynulostt,
    elementPrecisionCL_fluencyC = `pLlPlynulostc...27`,
    elementPrecisionCL_height = `pLlVyska...28`,
    elementPrecisionCL_alternation = pLlStridani,
    elementPrecisionCL_space = pClProstor,
    elementPrecisionCL_line = pClRadek,
    elementPrecisionCL_correctDirection = pClSpravnyp,
    elementPrecisionCLsum = pClSuma,
    elementPrecisionCL_count = pClPocet
  )


# d_separate_BIA_TACR -----------------------------------------------------

d_separate_BIA_TACR

d_separate_BIA_TACR <- d_separate_BIA_TACR %>%
  rename(id_participant = id) %>% 
  mutate(across(everything(), as.character))
  

# checking if correct stopping rules for Vocabulary 1A
stopping_rule_v1a <- 6

d_v1a <- d_separate_BIA_TACR %>% select(starts_with("WJ_V_1A")) # separately per each set of items
d_v1a <- d_v1a %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_v1a = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_v1a = case_when(
      max0Run_v1a == stopping_rule_v1a ~ "skipped",
      max0Run_v1a > stopping_rule_v1a ~ "should skip",
      max0Run_v1a < stopping_rule_v1a ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_v1a)

d_v1a$id_participant <- d_separate_BIA_TACR$id_participant
d_v1a %>% filter(skipping_v1a == "should skip") %>% View()

item_cols_v1a <- d_v1a %>%  select(starts_with("WJ_V_1A")) %>%  names()
replacements_v1a <- d_v1a %>%
  filter(skipping_v1a == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_v1a)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_v1a, target_zeros = stopping_rule_v1a)
    }),
    Y = tail(item_cols_v1a, 1)
  ) %>%
  select(id_participant, X, Y)
d_v1a_forcedSkipped <- fun_replace_range_with_N(d_v1a, replacements_v1a)


d_v1a_forcedSkipped_done <- d_v1a_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_v1a), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_v1a))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_v1a)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_v1a
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_v1a_forcedSkipped_done[item_cols_v1a] <- do.call(rbind, d_v1a_forcedSkipped_done$updated_vals)
d_v1a_forcedSkipped_done <- d_v1a_forcedSkipped_done %>% select(-updated_vals)


d_v1a_forcedSkipped_done_sum <- d_v1a_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("WJ_V_1A"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(wj.v1a.sum_hs_new = sum(WJ_V_1A_1,WJ_V_1A_2,WJ_V_1A_3,WJ_V_1A_4,WJ_V_1A_5,WJ_V_1A_6,WJ_V_1A_7,
                                   WJ_V_1A_8,WJ_V_1A_9,WJ_V_1A_10,WJ_V_1A_11,WJ_V_1A_12,WJ_V_1A_13,
                                   WJ_V_1A_14,WJ_V_1A_15,WJ_V_1A_16,WJ_V_1A_17,WJ_V_1A_18,WJ_V_1A_19,
                                   WJ_V_1A_20,WJ_V_1A_21,WJ_V_1A_22,WJ_V_1A_23,WJ_V_1A_24,WJ_V_1A_25,
                                   WJ_V_1A_26,WJ_V_1A_27,WJ_V_1A_28,WJ_V_1A_29,na.rm = TRUE),
         wj.v1a.avg_hs_new = mean(c(WJ_V_1A_1,WJ_V_1A_2,WJ_V_1A_3,WJ_V_1A_4,WJ_V_1A_5,WJ_V_1A_6,WJ_V_1A_7,
                                      WJ_V_1A_8,WJ_V_1A_9,WJ_V_1A_10,WJ_V_1A_11,WJ_V_1A_12,WJ_V_1A_13,
                                      WJ_V_1A_14,WJ_V_1A_15,WJ_V_1A_16,WJ_V_1A_17,WJ_V_1A_18,WJ_V_1A_19,
                                      WJ_V_1A_20,WJ_V_1A_21,WJ_V_1A_22,WJ_V_1A_23,WJ_V_1A_24,WJ_V_1A_25,
                                      WJ_V_1A_26,WJ_V_1A_27,WJ_V_1A_28,WJ_V_1A_29),na.rm = TRUE),
         wj.v1a.sd_hs_new = sd(c(WJ_V_1A_1,WJ_V_1A_2,WJ_V_1A_3,WJ_V_1A_4,WJ_V_1A_5,WJ_V_1A_6,WJ_V_1A_7,
                                   WJ_V_1A_8,WJ_V_1A_9,WJ_V_1A_10,WJ_V_1A_11,WJ_V_1A_12,WJ_V_1A_13,
                                   WJ_V_1A_14,WJ_V_1A_15,WJ_V_1A_16,WJ_V_1A_17,WJ_V_1A_18,WJ_V_1A_19,
                                   WJ_V_1A_20,WJ_V_1A_21,WJ_V_1A_22,WJ_V_1A_23,WJ_V_1A_24,WJ_V_1A_25,
                                   WJ_V_1A_26,WJ_V_1A_27,WJ_V_1A_28,WJ_V_1A_29),na.rm = TRUE))


selected_vars_wj_v1a <- d_joined %>%
  dplyr::select(id_participant, wj_synonyms) 
d_v1a_forcedSkipped_done_sum <- d_v1a_forcedSkipped_done_sum %>%
  left_join(selected_vars_wj_v1a, by = "id_participant")
d_v1a_forcedSkipped_done_sum <- d_v1a_forcedSkipped_done_sum %>% 
  mutate(flagged_wj.v1a.sum_difference = ifelse(wj_synonyms != wj.v1a.sum_hs_new, 1,0))




# checking if correct stopping rules for Vocabulary 1B
stopping_rule_v1b <- 6

d_v1b <- d_separate_BIA_TACR %>% select(starts_with("WJ_V_1B")) # separately per each set of items
d_v1b <- d_v1b %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_v1b = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_v1b = case_when(
      max0Run_v1b == stopping_rule_v1b ~ "skipped",
      max0Run_v1b > stopping_rule_v1b ~ "should skip",
      max0Run_v1b < stopping_rule_v1b ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_v1b)

d_v1b$id_participant <- d_separate_BIA_TACR$id_participant
d_v1b %>% filter(skipping_v1b == "should skip") %>% View()

item_cols_v1b <- d_v1b %>%  select(starts_with("WJ_V_1B")) %>%  names()
replacements_v1b <- d_v1b %>%
  filter(skipping_v1b == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_v1b)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_v1b, target_zeros = stopping_rule_v1b)
    }),
    Y = tail(item_cols_v1b, 1)
  ) %>%
  select(id_participant, X, Y)
d_v1b_forcedSkipped <- fun_replace_range_with_N(d_v1b, replacements_v1b)


d_v1b_forcedSkipped_done <- d_v1b_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_v1b), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_v1b))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_v1b)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_v1b
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_v1b_forcedSkipped_done[item_cols_v1b] <- do.call(rbind, d_v1b_forcedSkipped_done$updated_vals)
d_v1b_forcedSkipped_done <- d_v1b_forcedSkipped_done %>% select(-updated_vals)


d_v1b_forcedSkipped_done_sum <- d_v1b_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("WJ_V_1B"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(wj.v1b.sum_hs_new = sum(WJ_V_1B_1,WJ_V_1B_2,WJ_V_1B_3,WJ_V_1B_4,WJ_V_1B_5,WJ_V_1B_6,WJ_V_1B_7,
                                 WJ_V_1B_8,WJ_V_1B_9,WJ_V_1B_10,WJ_V_1B_11,WJ_V_1B_12,WJ_V_1B_13,
                                 WJ_V_1B_14,WJ_V_1B_15,WJ_V_1B_16,WJ_V_1B_17,WJ_V_1B_18,WJ_V_1B_19,
                                 WJ_V_1B_20,WJ_V_1B_21,WJ_V_1B_22,WJ_V_1B_23,WJ_V_1B_24,WJ_V_1B_25,
                                 WJ_V_1B_26,WJ_V_1B_27,WJ_V_1B_28,WJ_V_1B_29,WJ_V_1B_30,na.rm = TRUE),
         wj.v1b.avg_hs_new = mean(c(WJ_V_1B_1,WJ_V_1B_2,WJ_V_1B_3,WJ_V_1B_4,WJ_V_1B_5,WJ_V_1B_6,WJ_V_1B_7,
                                    WJ_V_1B_8,WJ_V_1B_9,WJ_V_1B_10,WJ_V_1B_11,WJ_V_1B_12,WJ_V_1B_13,
                                    WJ_V_1B_14,WJ_V_1B_15,WJ_V_1B_16,WJ_V_1B_17,WJ_V_1B_18,WJ_V_1B_19,
                                    WJ_V_1B_20,WJ_V_1B_21,WJ_V_1B_22,WJ_V_1B_23,WJ_V_1B_24,WJ_V_1B_25,
                                    WJ_V_1B_26,WJ_V_1B_27,WJ_V_1B_28,WJ_V_1B_29,WJ_V_1B_30),na.rm = TRUE),
         wj.v1b.sd_hs_new = sd(c(WJ_V_1B_1,WJ_V_1B_2,WJ_V_1B_3,WJ_V_1B_4,WJ_V_1B_5,WJ_V_1B_6,WJ_V_1B_7,
                                 WJ_V_1B_8,WJ_V_1B_9,WJ_V_1B_10,WJ_V_1B_11,WJ_V_1B_12,WJ_V_1B_13,
                                 WJ_V_1B_14,WJ_V_1B_15,WJ_V_1B_16,WJ_V_1B_17,WJ_V_1B_18,WJ_V_1B_19,
                                 WJ_V_1B_20,WJ_V_1B_21,WJ_V_1B_22,WJ_V_1B_23,WJ_V_1B_24,WJ_V_1B_25,
                                 WJ_V_1B_26,WJ_V_1B_27,WJ_V_1B_28,WJ_V_1B_29,WJ_V_1B_30),na.rm = TRUE))


selected_vars_wj_v1b <- d_joined %>%
  dplyr::select(id_participant, wj_antonyms)
d_v1b_forcedSkipped_done_sum <- d_v1b_forcedSkipped_done_sum %>%
  left_join(selected_vars_wj_v1b, by = "id_participant")
d_v1b_forcedSkipped_done_sum <- d_v1b_forcedSkipped_done_sum %>% 
  mutate(flagged_wj.v1b.sum_difference = ifelse(wj_antonyms != wj.v1b.sum_hs_new, 1,0))




# checking if correct stopping rules for NSA (number series)
stopping_rule_ns <- 5

d_ns <- d_separate_BIA_TACR %>% select(starts_with("WJ_NS_")) 
d_ns <- d_ns %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_ns = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_ns = case_when(
      max0Run_ns == stopping_rule_ns ~ "skipped",
      max0Run_ns > stopping_rule_ns ~ "should skip",
      max0Run_ns < stopping_rule_ns ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_ns)


d_ns$id_participant <- d_separate_BIA_TACR$id_participant
d_ns %>% filter(skipping_ns == "should skip") %>% View()

item_cols_ns <- d_ns %>%  select(starts_with("WJ_NS_")) %>%  names()
replacements_ns <- d_ns %>%
  filter(skipping_ns == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_ns)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_ns, target_zeros = stopping_rule_ns)
    }),
    Y = tail(item_cols_ns, 1)
  ) %>%
  select(id_participant, X, Y)
d_ns_forcedSkipped <- fun_replace_range_with_N(d_ns, replacements_ns)

d_ns_forcedSkipped_done <- d_ns_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_ns), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_ns))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_ns)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_ns
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_ns_forcedSkipped_done[item_cols_ns] <- do.call(rbind, d_ns_forcedSkipped_done$updated_vals)
d_ns_forcedSkipped_done <- d_ns_forcedSkipped_done %>% select(-updated_vals)

d_ns_forcedSkipped_done_sum <- d_ns_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("WJ_NS_"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(wj.ns.sum_hs_new = sum(WJ_NS_A_1,WJ_NS_A_2,WJ_NS_A_3,WJ_NS_A_4,WJ_NS_A_5,WJ_NS_A_6,WJ_NS_A_7,
                                 WJ_NS_A_8,WJ_NS_A_9,WJ_NS_A_10,
                                WJ_NS_B_11,WJ_NS_B_12,WJ_NS_B_13,WJ_NS_B_14,
                                WJ_NS_B_15,WJ_NS_B_16,WJ_NS_B_17,WJ_NS_B_18,WJ_NS_B_19,WJ_NS_B_20,
                                WJ_NS_B_21,WJ_NS_B_22,WJ_NS_B_23,WJ_NS_B_24,WJ_NS_B_25,WJ_NS_B_26,
                                WJ_NS_B_27,WJ_NS_B_28,WJ_NS_B_29,WJ_NS_B_30,WJ_NS_B_31,WJ_NS_B_32,
                                WJ_NS_B_33,WJ_NS_B_34,WJ_NS_B_35,WJ_NS_B_36,WJ_NS_B_37,WJ_NS_B_38,
                                WJ_NS_B_39,WJ_NS_B_40,WJ_NS_B_41,WJ_NS_B_42,
                                na.rm = TRUE),
         wj.ns.avg_hs_new = mean(c(WJ_NS_A_1,WJ_NS_A_2,WJ_NS_A_3,WJ_NS_A_4,WJ_NS_A_5,WJ_NS_A_6,WJ_NS_A_7,
                                    WJ_NS_A_8,WJ_NS_A_9,WJ_NS_A_10,
                                   WJ_NS_B_11,WJ_NS_B_12,WJ_NS_B_13,WJ_NS_B_14,
                                   WJ_NS_B_15,WJ_NS_B_16,WJ_NS_B_17,WJ_NS_B_18,WJ_NS_B_19,WJ_NS_B_20,
                                   WJ_NS_B_21,WJ_NS_B_22,WJ_NS_B_23,WJ_NS_B_24,WJ_NS_B_25,WJ_NS_B_26,
                                   WJ_NS_B_27,WJ_NS_B_28,WJ_NS_B_29,WJ_NS_B_30,WJ_NS_B_31,WJ_NS_B_32,
                                   WJ_NS_B_33,WJ_NS_B_34,WJ_NS_B_35,WJ_NS_B_36,WJ_NS_B_37,WJ_NS_B_38,
                                   WJ_NS_B_39,WJ_NS_B_40,WJ_NS_B_41,WJ_NS_B_42),na.rm = TRUE),
         wj.ns.sd_hs_new = sd(c(WJ_NS_A_1,WJ_NS_A_2,WJ_NS_A_3,WJ_NS_A_4,WJ_NS_A_5,WJ_NS_A_6,WJ_NS_A_7,
                                 WJ_NS_A_8,WJ_NS_A_9,WJ_NS_A_10,
                                WJ_NS_B_11,WJ_NS_B_12,WJ_NS_B_13,WJ_NS_B_14,
                                WJ_NS_B_15,WJ_NS_B_16,WJ_NS_B_17,WJ_NS_B_18,WJ_NS_B_19,WJ_NS_B_20,
                                WJ_NS_B_21,WJ_NS_B_22,WJ_NS_B_23,WJ_NS_B_24,WJ_NS_B_25,WJ_NS_B_26,
                                WJ_NS_B_27,WJ_NS_B_28,WJ_NS_B_29,WJ_NS_B_30,WJ_NS_B_31,WJ_NS_B_32,
                                WJ_NS_B_33,WJ_NS_B_34,WJ_NS_B_35,WJ_NS_B_36,WJ_NS_B_37,WJ_NS_B_38,
                                WJ_NS_B_39,WJ_NS_B_40,WJ_NS_B_41,WJ_NS_B_42),na.rm = TRUE))


selected_vars_wj_ns <- d_joined %>%
  dplyr::select(id_participant, wj_number_series) 
d_ns_forcedSkipped_done_sum <- d_ns_forcedSkipped_done_sum %>%
  left_join(selected_vars_wj_ns, by = "id_participant")
d_ns_forcedSkipped_done_sum <- d_ns_forcedSkipped_done_sum %>% 
  mutate(flagged_wj.ns.sum_difference = ifelse(wj_number_series != wj.ns.sum_hs_new, 1,0))


# checking if correct stopping rules for Verbal attention (VA)
stopping_rule_va <- 5

d_va <- d_separate_BIA_TACR %>% select(starts_with("WJ_VA")) # separately per each set of items
d_va <- d_va %>% # counting 0 values in a seq nd creating use cases
  rowwise() %>%
  mutate(
    max0Run_va = {
      vals <- c_across(everything())
      rle_vals <- rle(vals)
      max_run <- max(ifelse(rle_vals$values == "0", rle_vals$lengths, 0))
      max_run
    },
    skipping_va = case_when(
      max0Run_va == stopping_rule_va ~ "skipped",
      max0Run_va > stopping_rule_va ~ "should skip",
      max0Run_va < stopping_rule_va ~ "not skipped"
    )
  ) %>%
  ungroup() %>% 
  dplyr::select(-max0Run_va)

d_va$id_participant <- d_separate_BIA_TACR$id_participant
d_va %>% filter(skipping_va == "should skip") %>% View()

item_cols_va <- d_va %>%  select(starts_with("WJ_VA")) %>%  names()
replacements_va <- d_va %>%
  filter(skipping_va == "should skip") %>%
  mutate(
    X = pmap_chr(select(., all_of(item_cols_va)), function(...) {
      fun_findNextColAfterXZeros(c(...), item_cols = item_cols_va, target_zeros = stopping_rule_va)
    }),
    Y = tail(item_cols_va, 1)
  ) %>%
  select(id_participant, X, Y)
d_va_forcedSkipped <- fun_replace_range_with_N(d_va, replacements_va)


d_va_forcedSkipped_done <- d_va_forcedSkipped %>%
  rowwise() %>%
  mutate(
    across(all_of(item_cols_va), as.character),
    updated_vals = list({
      vals <- c_across(all_of(item_cols_va))
      rle_vals <- rle(vals)
      len <- rle_vals$lengths
      val <- rle_vals$values
      
      stop_index <- which(val == "0" & len >= stopping_rule_va)
      
      if (length(stop_index) > 0) {
        # Where the run starts in the full vector
        run_start <- sum(len[1:(stop_index[1] - 1)]) + 1
        # Replace after the *sixth* 0
        replace_from <- run_start + stopping_rule_va
        
        if (replace_from <= length(vals)) {
          vals[replace_from:length(vals)] <- "N"
        }
      }
      
      vals
    })
  ) %>%
  ungroup()


d_va_forcedSkipped_done[item_cols_va] <- do.call(rbind, d_va_forcedSkipped_done$updated_vals)
d_va_forcedSkipped_done <- d_va_forcedSkipped_done %>% select(-updated_vals)


d_va_forcedSkipped_done_sum <- d_va_forcedSkipped_done %>% # sums 
  mutate(across(starts_with("WJ_VA_"), ~ as.numeric(replace(., . %in% c("N", "NA", ""), NA)))) %>%
  rowwise() %>% 
  mutate(wj.va.sum_hs_new = sum(WJ_VA_1,WJ_VA_2,WJ_VA_3,WJ_VA_4,WJ_VA_5,WJ_VA_6,WJ_VA_7,WJ_VA_8,WJ_VA_9,
                                 WJ_VA_10,WJ_VA_11,WJ_VA_12,WJ_VA_13,WJ_VA_14,WJ_VA_15,WJ_VA_16,WJ_VA_17,
                                 WJ_VA_18,WJ_VA_19,WJ_VA_20,WJ_VA_21,WJ_VA_22,WJ_VA_23,WJ_VA_24,WJ_VA_25,
                                 WJ_VA_26,WJ_VA_27,WJ_VA_28,WJ_VA_29,WJ_VA_30,WJ_VA_31,WJ_VA_32,WJ_VA_33,
                                 WJ_VA_34,WJ_VA_35,WJ_VA_36,WJ_VA_37,na.rm = TRUE),
         wj.va.avg_hs_new = mean(c(WJ_VA_1,WJ_VA_2,WJ_VA_3,WJ_VA_4,WJ_VA_5,WJ_VA_6,WJ_VA_7,WJ_VA_8,WJ_VA_9,
                                    WJ_VA_10,WJ_VA_11,WJ_VA_12,WJ_VA_13,WJ_VA_14,WJ_VA_15,WJ_VA_16,WJ_VA_17,
                                    WJ_VA_18,WJ_VA_19,WJ_VA_20,WJ_VA_21,WJ_VA_22,WJ_VA_23,WJ_VA_24,WJ_VA_25,
                                    WJ_VA_26,WJ_VA_27,WJ_VA_28,WJ_VA_29,WJ_VA_30,WJ_VA_31,WJ_VA_32,WJ_VA_33,
                                    WJ_VA_34,WJ_VA_35,WJ_VA_36,WJ_VA_37),na.rm = TRUE),
         wj.va.sd_hs_new = sd(c(WJ_VA_1,WJ_VA_2,WJ_VA_3,WJ_VA_4,WJ_VA_5,WJ_VA_6,WJ_VA_7,WJ_VA_8,WJ_VA_9,
                                 WJ_VA_10,WJ_VA_11,WJ_VA_12,WJ_VA_13,WJ_VA_14,WJ_VA_15,WJ_VA_16,WJ_VA_17,
                                 WJ_VA_18,WJ_VA_19,WJ_VA_20,WJ_VA_21,WJ_VA_22,WJ_VA_23,WJ_VA_24,WJ_VA_25,
                                 WJ_VA_26,WJ_VA_27,WJ_VA_28,WJ_VA_29,WJ_VA_30,WJ_VA_31,WJ_VA_32,WJ_VA_33,
                                 WJ_VA_34,WJ_VA_35,WJ_VA_36,WJ_VA_37),na.rm = TRUE))


selected_vars_wj_va <- d_joined %>%
  dplyr::select(id_participant, wj_verbal_attention)  
d_va_forcedSkipped_done_sum <- d_va_forcedSkipped_done_sum %>%
  left_join(selected_vars_wj_va, by = "id_participant")
d_va_forcedSkipped_done_sum <- d_va_forcedSkipped_done_sum %>% 
  mutate(flagged_wj.va.sum_difference = ifelse(wj_verbal_attention != wj.va.sum_hs_new, 1,0))



# adding agreement data from dictation ------------------------------------

# renaming and formatting

d_separate_lukas_files_0003_RESULTS <- d_separate_lukas_files_0003_RESULTS %>%
  rename(
    id_participant = ID,
    task = TASK,
    evaluator = HODNOTITEL) %>% 
    rename_with(~ paste0("evaluator1_task0003_", .)) %>% 
  rename(id_participant = evaluator1_task0003_id_participant) %>% 
  mutate(evaluator1_task0003_evaluator1 = evaluator1_task0003_evaluator,
         evaluator1_task0003_evaluator = case_when(
    evaluator1_task0003_evaluator == "lukas" ~ "evaluator1",
    evaluator1_task0003_evaluator == "pavla" ~ "evaluator2",
    evaluator1_task0003_evaluator == "radek" ~ "evaluator3",
    evaluator1_task0003_evaluator == "stepan" ~ "evaluator4",
    evaluator1_task0003_evaluator == "lukas_sample" ~ "multiple_evaluators",
    evaluator1_task0003_evaluator == "pavla_sample" ~ "multiple_evaluators",
    evaluator1_task0003_evaluator == "radek_sample" ~ "multiple_evaluators",
    evaluator1_task0003_evaluator == "stepan_sample" ~ "multiple_evaluators",
    ))

d_separate_lukas_files_0014_RESULTS <- d_separate_lukas_files_0014_RESULTS %>%
  rename(
    id_participant = ID,
    task = TASK,
    evaluator = HODNOTITEL) %>% 
  rename_with(~ paste0("evaluator1_task0014_", .)) %>% 
  rename(id_participant = evaluator1_task0014_id_participant) %>% 
  mutate(evaluator1_task0014_evaluator1 = evaluator1_task0014_evaluator,
         evaluator1_task0014_evaluator = case_when(
           evaluator1_task0014_evaluator == "lukas" ~ "evaluator1",
           evaluator1_task0014_evaluator == "pavla" ~ "evaluator2",
           evaluator1_task0014_evaluator == "radek" ~ "evaluator3",
           evaluator1_task0014_evaluator == "stepan" ~ "evaluator4",
           evaluator1_task0014_evaluator == "lukas_sample" ~ "multiple_evaluators",
           evaluator1_task0014_evaluator == "pavla_sample" ~ "multiple_evaluators",
           evaluator1_task0014_evaluator == "radek_sample" ~ "multiple_evaluators",
           evaluator1_task0014_evaluator == "stepan_sample" ~ "multiple_evaluators",
         ))

d_separate_pavla_files_0003_SCORES <- d_separate_pavla_files_0003_SCORES %>%
  rename(
    id_participant = ID,
    task = TASK,
    evaluator = HODNOTITEL...4) %>% 
  rename_with(~ paste0("evaluator2_task0003_", .)) %>% 
  rename(id_participant = evaluator2_task0003_id_participant) %>% 
  mutate(evaluator2_task0003_evaluator1 = evaluator2_task0003_evaluator,
         evaluator2_task0003_evaluator = case_when(
           evaluator2_task0003_evaluator == "lukas" ~ "evaluator1",
           evaluator2_task0003_evaluator == "pavla" ~ "evaluator2",
           evaluator2_task0003_evaluator == "radek" ~ "evaluator3",
           evaluator2_task0003_evaluator == "stepan" ~ "evaluator4",
           evaluator2_task0003_evaluator == "lukas_sample" ~ "multiple_evaluators",
           evaluator2_task0003_evaluator == "pavla_sample" ~ "multiple_evaluators",
           evaluator2_task0003_evaluator == "radek_sample" ~ "multiple_evaluators",
           evaluator2_task0003_evaluator == "stepan_sample" ~ "multiple_evaluators",
         ))

d_separate_pavla_files_0014_SCORES <- d_separate_pavla_files_0014_SCORES %>%
  rename(
    id_participant = ID,
    task = TASK,
    evaluator = HODNOTITEL) %>% 
  rename_with(~ paste0("evaluator2_task0014_", .)) %>% 
  rename(id_participant = evaluator2_task0014_id_participant) %>% 
  mutate(evaluator2_task0014_evaluator1 = evaluator2_task0014_evaluator,
         evaluator2_task0014_evaluator = case_when(
           evaluator2_task0014_evaluator == "lukas" ~ "evaluator1",
           evaluator2_task0014_evaluator == "pavla" ~ "evaluator2",
           evaluator2_task0014_evaluator == "radek" ~ "evaluator3",
           evaluator2_task0014_evaluator == "stepan" ~ "evaluator4",
           evaluator2_task0014_evaluator == "lukas_sample" ~ "multiple_evaluators",
           evaluator2_task0014_evaluator == "pavla_sample" ~ "multiple_evaluators",
           evaluator2_task0014_evaluator == "radek_sample" ~ "multiple_evaluators",
           evaluator2_task0014_evaluator == "stepan_sample" ~ "multiple_evaluators",
         ))

d_separate_radek_files_0003_RESULTS <- d_separate_radek_files_0003_RESULTS %>%
  rename(
    id_participant = ID,
    task = TASK,
    evaluator = HODNOTITEL) %>% 
  rename_with(~ paste0("evaluator3_task0003_", .)) %>% 
  rename(id_participant = evaluator3_task0003_id_participant) %>% 
  mutate(evaluator3_task0003_evaluator1 = evaluator3_task0003_evaluator,
         evaluator3_task0003_evaluator = case_when(
           evaluator3_task0003_evaluator == "lukas" ~ "evaluator1",
           evaluator3_task0003_evaluator == "pavla" ~ "evaluator2",
           evaluator3_task0003_evaluator == "radek" ~ "evaluator3",
           evaluator3_task0003_evaluator == "stepan" ~ "evaluator4",
           evaluator3_task0003_evaluator == "lukas_sample" ~ "multiple_evaluators",
           evaluator3_task0003_evaluator == "pavla_sample" ~ "multiple_evaluators",
           evaluator3_task0003_evaluator == "radek_sample" ~ "multiple_evaluators",
           evaluator3_task0003_evaluator == "stepan_sample" ~ "multiple_evaluators",
         ))

d_separate_radek_files_0014_RESULTS <- d_separate_radek_files_0014_RESULTS %>%
  rename(
    id_participant = ID,
    task = TASK,
    evaluator = HODNOTITEL) %>% 
  rename_with(~ paste0("evaluator3_task0014_", .)) %>% 
  rename(id_participant = evaluator3_task0014_id_participant) %>% 
  mutate(evaluator3_task0014_evaluator1 = evaluator3_task0014_evaluator,
         evaluator3_task0014_evaluator = case_when(
           evaluator3_task0014_evaluator == "lukas" ~ "evaluator1",
           evaluator3_task0014_evaluator == "pavla" ~ "evaluator2",
           evaluator3_task0014_evaluator == "radek" ~ "evaluator3",
           evaluator3_task0014_evaluator == "stepan" ~ "evaluator4",
           evaluator3_task0014_evaluator == "lukas_sample" ~ "multiple_evaluators",
           evaluator3_task0014_evaluator == "pavla_sample" ~ "multiple_evaluators",
           evaluator3_task0014_evaluator == "radek_sample" ~ "multiple_evaluators",
           evaluator3_task0014_evaluator == "stepan_sample" ~ "multiple_evaluators",
         ))

d_separate_stepan_files_0003_RESULTS <- d_separate_stepan_files_0003_RESULTS %>%
  rename(
    id_participant = ID,
    task = TASK,
    evaluator = HODNOTITEL) %>% 
  rename_with(~ paste0("evaluator4_task0003_", .)) %>% 
  rename(id_participant = evaluator4_task0003_id_participant) %>% 
  mutate(evaluator4_task0003_evaluator1 = evaluator4_task0003_evaluator,
         evaluator4_task0003_evaluator = case_when(
           evaluator4_task0003_evaluator == "lukas" ~ "evaluator1",
           evaluator4_task0003_evaluator == "pavla" ~ "evaluator2",
           evaluator4_task0003_evaluator == "radek" ~ "evaluator3",
           evaluator4_task0003_evaluator == "stepan" ~ "evaluator4",
           evaluator4_task0003_evaluator == "lukas_sample" ~ "multiple_evaluators",
           evaluator4_task0003_evaluator == "pavla_sample" ~ "multiple_evaluators",
           evaluator4_task0003_evaluator == "radek_sample" ~ "multiple_evaluators",
           evaluator4_task0003_evaluator == "stepan_sample" ~ "multiple_evaluators",
         ))

d_separate_stepan_files_0014_RESULTS <- d_separate_stepan_files_0014_RESULTS %>%
  rename(
    id_participant = ID,
    task = TASK,
    evaluator = HODNOTITEL) %>% 
  rename_with(~ paste0("evaluator4_task0014_", .)) %>% 
  rename(id_participant = evaluator4_task0014_id_participant) %>% 
  mutate(evaluator4_task0014_evaluator1 = evaluator4_task0014_evaluator,
         evaluator4_task0014_evaluator = case_when(
           evaluator4_task0014_evaluator == "lukas" ~ "evaluator1",
           evaluator4_task0014_evaluator == "pavla" ~ "evaluator2",
           evaluator4_task0014_evaluator == "radek" ~ "evaluator3",
           evaluator4_task0014_evaluator == "stepan" ~ "evaluator4",
           evaluator4_task0014_evaluator == "lukas_sample" ~ "multiple_evaluators",
           evaluator4_task0014_evaluator == "pavla_sample" ~ "multiple_evaluators",
           evaluator4_task0014_evaluator == "radek_sample" ~ "multiple_evaluators",
           evaluator4_task0014_evaluator == "stepan_sample" ~ "multiple_evaluators",
         ))

# merging

d_separate_0003_dictate <- as.data.frame(d_joined$id_participant)
names(d_separate_0003_dictate) <- c("id_participant")
d_separate_0003_dictate <- d_separate_0003_dictate %>% left_join(d_separate_lukas_files_0003_RESULTS, by = "id_participant")
d_separate_0003_dictate <- d_separate_0003_dictate %>% left_join(d_separate_pavla_files_0003_SCORES, by = "id_participant")
d_separate_0003_dictate <- d_separate_0003_dictate %>% left_join(d_separate_radek_files_0003_RESULTS, by = "id_participant")
d_separate_0003_dictate <- d_separate_0003_dictate %>% left_join(d_separate_stepan_files_0003_RESULTS, by = "id_participant")

d_separate_0003_dictate <- d_separate_0003_dictate %>% 
  mutate(across(matches("^evaluator[1-4]_task0003_dictation_"), ~ as.numeric(as.character(.)))) %>%
  rowwise() %>% 
  mutate(
    task0003_dictation_borders_1 = mean(c_across(contains("task0003_dictation_borders_1")), na.rm = TRUE),
    task0003_dictation_borders_2 = mean(c_across(contains("task0003_dictation_borders_2")), na.rm = TRUE),
    task0003_dictation_truncation_1 = mean(c_across(contains("task0003_dictation_truncation_1")), na.rm = TRUE),
    task0003_dictation_truncation_2 = mean(c_across(contains("task0003_dictation_truncation_2")), na.rm = TRUE),
    task0003_dictation_omission_1 = mean(c_across(contains("task0003_dictation_omission_1")), na.rm = TRUE),
    task0003_dictation_omission_2 = mean(c_across(contains("task0003_dictation_omission_2")), na.rm = TRUE),
    task0003_dictation_inversion_1 = mean(c_across(contains("task0003_dictation_inversion_1")), na.rm = TRUE),
    task0003_dictation_inversion_2 = mean(c_across(contains("task0003_dictation_inversion_2")), na.rm = TRUE),
    task0003_dictation_insertion_1 = mean(c_across(contains("task0003_dictation_insertion_1")), na.rm = TRUE),
    task0003_dictation_insertion_2 = mean(c_across(contains("task0003_dictation_insertion_2")), na.rm = TRUE),
    task0003_dictation_vc_1 = mean(c_across(contains("task0003_dictation_vc_1")), na.rm = TRUE),
    task0003_dictation_vc_2 = mean(c_across(contains("task0003_dictation_vc_2")), na.rm = TRUE),
    task0003_dictation_ac_1 = mean(c_across(contains("task0003_dictation_ac_1")), na.rm = TRUE),
    task0003_dictation_ac_2 = mean(c_across(contains("task0003_dictation_ac_2")), na.rm = TRUE),
    task0003_dictation_softening_1 = mean(c_across(contains("task0003_dictation_softening_1")), na.rm = TRUE),
    task0003_dictation_softening_2 = mean(c_across(contains("task0003_dictation_softening_2")), na.rm = TRUE),
    task0003_dictation_others_1 = mean(c_across(contains("task0003_dictation_others_1")), na.rm = TRUE),
    task0003_dictation_others_2 = mean(c_across(contains("task0003_dictation_others_2")), na.rm = TRUE),
    task0003_dictation_length_1 = mean(c_across(contains("task0003_dictation_length_1")), na.rm = TRUE),
    task0003_dictation_length_2 = mean(c_across(contains("task0003_dictation_length_2")), na.rm = TRUE),
    task0003_dictation_hiss_1 = mean(c_across(contains("task0003_dictation_hiss_1")), na.rm = TRUE),
    task0003_dictation_hiss_2 = mean(c_across(contains("task0003_dictation_hiss_2")), na.rm = TRUE),
    task0003_dictation_diacritics_1 = mean(c_across(contains("task0003_dictation_diacritics_1")), na.rm = TRUE),
    task0003_dictation_diacritics_2 = mean(c_across(contains("task0003_dictation_diacritics_2")), na.rm = TRUE),
    task0003_dictation_grammar_1 = mean(c_across(contains("task0003_dictation_grammar_1")), na.rm = TRUE),
    task0003_dictation_grammar_2 = mean(c_across(contains("task0003_dictation_grammar_2")), na.rm = TRUE)
  ) %>% 
  dplyr::select(-c(evaluator1_task0003_Diktát,evaluator1_task0003_task,evaluator1_task0003_evaluator1,
                   evaluator2_task0003_Diktát,evaluator3_task0003_Diktát,evaluator4_task0003_Diktát,
                   evaluator2_task0003_task,evaluator3_task0003_task,evaluator4_task0003_task,
                   evaluator2_task0003_evaluator1,evaluator3_task0003_evaluator1,evaluator4_task0003_evaluator1,
                   evaluator2_task0003_HODNOTITEL...32,evaluator2_task0003_dictation_sum,
  )) %>% 
  mutate(task0003_dictation_sum = round(sum(task0003_dictation_borders_1,task0003_dictation_borders_2,
                                            task0003_dictation_truncation_1,task0003_dictation_truncation_2,
                                            task0003_dictation_omission_1,task0003_dictation_omission_2,
                                            task0003_dictation_inversion_1,task0003_dictation_inversion_2,
                                            task0003_dictation_insertion_1,task0003_dictation_insertion_2,
                                            task0003_dictation_vc_1,task0003_dictation_vc_2,task0003_dictation_ac_1,
                                            task0003_dictation_ac_2,task0003_dictation_softening_1,
                                            task0003_dictation_softening_2,task0003_dictation_others_1,
                                            task0003_dictation_others_2,task0003_dictation_length_1,
                                            task0003_dictation_length_2,task0003_dictation_hiss_1,
                                            task0003_dictation_hiss_2,task0003_dictation_diacritics_1,
                                            task0003_dictation_diacritics_2,task0003_dictation_grammar_1,
                                            task0003_dictation_grammar_2,na.rm=TRUE),0)) %>% 
  ungroup()

d_separate_0014_transcription <- as.data.frame(d_joined$id_participant)
names(d_separate_0014_transcription) <- c("id_participant")
d_separate_0014_transcription <- d_separate_0014_transcription %>% left_join(d_separate_lukas_files_0014_RESULTS, by = "id_participant")
d_separate_0014_transcription <- d_separate_0014_transcription %>% left_join(d_separate_pavla_files_0014_SCORES, by = "id_participant")
d_separate_0014_transcription <- d_separate_0014_transcription %>% left_join(d_separate_radek_files_0014_RESULTS, by = "id_participant")
d_separate_0014_transcription <- d_separate_0014_transcription %>% left_join(d_separate_stepan_files_0014_RESULTS, by = "id_participant")

d_separate_0014_transcription <- d_separate_0014_transcription %>% 
  mutate(across(matches("^evaluator[1-4]_task0014_dib_"), ~ as.numeric(as.character(.)))) %>%
  rowwise() %>% 
  mutate(
    task0014_dib_borders_1 = mean(c_across(contains("task0014_dib_borders_1")), na.rm = TRUE),
    task0014_dib_truncation_1 = mean(c_across(contains("task0014_dib_truncation_1")), na.rm = TRUE),
    task0014_dib_omission_1 = mean(c_across(contains("task0014_dib_omission_1")), na.rm = TRUE),
    task0014_dib_inversion_1 = mean(c_across(contains("task0014_dib_inversion_1")), na.rm = TRUE),
    task0014_dib_insertion_1 = mean(c_across(contains("task0014_dib_insertion_1")), na.rm = TRUE),
    task0014_dib_vc_1 = mean(c_across(contains("task0014_dib_vc_1")), na.rm = TRUE),
    task0014_dib_ac_1 = mean(c_across(contains("task0014_dib_ac_1")), na.rm = TRUE),
    task0014_dib_softening_1 = mean(c_across(contains("task0014_dib_softening_1")), na.rm = TRUE),
    task0014_dib_others_1 = mean(c_across(contains("task0014_dib_others_1")), na.rm = TRUE),
    task0014_dib_length_1 = mean(c_across(contains("task0014_dib_length_1")), na.rm = TRUE),
    task0014_dib_hiss_1 = mean(c_across(contains("task0014_dib_hiss_1")), na.rm = TRUE),
    task0014_dib_diacritics_1 = mean(c_across(contains("task0014_dib_diacritics_1")), na.rm = TRUE),
    task0014_dib_grammar_1 = mean(c_across(contains("task0014_dib_grammar_1")), na.rm = TRUE)) %>% 
  dplyr::select(-c(evaluator1_task0014_Přepis,evaluator2_task0014_Přepis,
                   evaluator3_task0014_Přepis,evaluator4_task0014_Přepis,
                   evaluator1_task0014_task,evaluator2_task0014_task,evaluator3_task0014_task,evaluator4_task0014_task,
                   evaluator1_task0014_evaluator1,evaluator2_task0014_evaluator1,evaluator3_task0014_evaluator1,
                   evaluator4_task0014_evaluator1,evaluator2_task0014_dib_sum
  )) %>% 
  mutate(task0014_dib_sum = round(sum(task0014_dib_borders_1,task0014_dib_truncation_1,task0014_dib_omission_1,
                                      task0014_dib_inversion_1,task0014_dib_insertion_1,task0014_dib_vc_1,
                                      task0014_dib_ac_1,task0014_dib_softening_1,task0014_dib_others_1,
                                      task0014_dib_length_1,task0014_dib_hiss_1,task0014_dib_diacritics_1,
                                      task0014_dib_grammar_1,na.rm=TRUE),0)) %>% 
  ungroup()
    

# Adding AE to WJ subtests ------------------------------------------------

d_separate_BIA_AE_TACR
d_separate_BIA_AE_TACR <- d_separate_BIA_AE_TACR %>%
  rename_with(fun_toCamelCase) 
d_separate_BIA_AE_TACR <- d_separate_BIA_AE_TACR %>%
  rename(vocabularyAE_hs = slovník,
    vocabularyAE_ae = `...2`,
    numberSeriesAE_hs = číselnéŘady,
    numberSeriesAE_ae = `...6`,
    verbalAttentionAE_hs = verbálníPozornost,
    verbalAttentionAE_ae = `...10`) %>% 
  dplyr::select(vocabularyAE_hs,vocabularyAE_ae,numberSeriesAE_hs,
                numberSeriesAE_ae,verbalAttentionAE_hs,verbalAttentionAE_ae)
    
d_separate_BIA_AE_TACR <- d_separate_BIA_AE_TACR[-c(1, 2), ]



wj_bia_ae_key_voc <- d_separate_BIA_AE_TACR %>%
  dplyr::select(vocabularyAE_hs,vocabularyAE_ae)  %>% 
  mutate(vocabularyAE_hs = as.numeric(vocabularyAE_hs),
         vocabularyAE_ae = as.character(vocabularyAE_ae))
d_voc1_forcedSkipped_done_sum <- d_v1a_forcedSkipped_done_sum %>%
  dplyr::select(id_participant,wj.v1a.sum_hs_new)
d_voc2_forcedSkipped_done_sum <- d_v1b_forcedSkipped_done_sum %>%
  dplyr::select(id_participant,wj.v1b.sum_hs_new)
d_voc_forcedSkipped_done_sum <- d_voc1_forcedSkipped_done_sum %>% 
  left_join(d_voc2_forcedSkipped_done_sum, by = "id_participant") %>% 
  mutate(wj.voc.sum_hs_new = sum(wj.v1a.sum_hs_new,wj.v1b.sum_hs_new, na.rm = TRUE))
d_voc_forcedSkipped_done_sum <- d_voc_forcedSkipped_done_sum %>%
  left_join(wj_bia_ae_key_voc, 
            by = c("wj.voc.sum_hs_new" = "vocabularyAE_hs"))
d_voc_forcedSkipped_done_sum <- d_voc_forcedSkipped_done_sum %>%
  rename(wj.voc.ae_score = vocabularyAE_ae)
selected_vars_wj_voc_ae <- d_joined %>%
  dplyr::select(id_participant, wj_voc_AE)  
d_voc_forcedSkipped_done_sum <- d_voc_forcedSkipped_done_sum %>%
  left_join(selected_vars_wj_voc_ae, by = "id_participant")
d_voc_forcedSkipped_done_sum <- d_voc_forcedSkipped_done_sum %>% 
  mutate(flagged_wj.voc.ae_difference = ifelse(wj_voc_AE != wj.voc.ae_score, 1,0))



wj_bia_ae_key_ns <- d_separate_BIA_AE_TACR %>%
  dplyr::select(numberSeriesAE_hs,numberSeriesAE_ae)  %>% 
  mutate(numberSeriesAE_hs = as.numeric(numberSeriesAE_hs),
         numberSeriesAE_ae = as.character(numberSeriesAE_ae))
d_ns_forcedSkipped_done_sum <- d_ns_forcedSkipped_done_sum %>%
  left_join(wj_bia_ae_key_ns, 
            by = c("wj.ns.sum_hs_new" = "numberSeriesAE_hs"))
d_ns_forcedSkipped_done_sum <- d_ns_forcedSkipped_done_sum %>%
  rename(wj.ns.ae_score = numberSeriesAE_ae)
selected_vars_wj_ns_ae <- d_joined %>%
  dplyr::select(id_participant, wj_ns_AE)  
d_ns_forcedSkipped_done_sum <- d_ns_forcedSkipped_done_sum %>%
  left_join(selected_vars_wj_ns_ae, by = "id_participant")
d_ns_forcedSkipped_done_sum <- d_ns_forcedSkipped_done_sum %>% 
  mutate(flagged_wj.ns.ae_difference = ifelse(wj_ns_AE != wj.ns.ae_score, 1,0))


wj_bia_ae_key_va <- d_separate_BIA_AE_TACR %>%
  dplyr::select(verbalAttentionAE_hs,verbalAttentionAE_ae)  %>% 
  mutate(verbalAttentionAE_hs = as.numeric(verbalAttentionAE_hs),
    verbalAttentionAE_ae = as.character(verbalAttentionAE_ae))
d_va_forcedSkipped_done_sum <- d_va_forcedSkipped_done_sum %>%
  left_join(wj_bia_ae_key_va, 
            by = c("wj.va.sum_hs_new" = "verbalAttentionAE_hs"))
d_va_forcedSkipped_done_sum <- d_va_forcedSkipped_done_sum %>%
  rename(wj.va.ae_score = verbalAttentionAE_ae)
selected_vars_wj_va_ae <- d_joined %>%
  dplyr::select(id_participant, wj_va_AE)  
d_va_forcedSkipped_done_sum <- d_va_forcedSkipped_done_sum %>%
  left_join(selected_vars_wj_va_ae, by = "id_participant")
d_va_forcedSkipped_done_sum <- d_va_forcedSkipped_done_sum %>% 
  mutate(flagged_wj.va.ae_difference = ifelse(wj_va_AE != wj.va.ae_score, 1,0))


# Merging with other datasets ---------------------------------------------

d_test <- left_join(d_joined,d_pa_d_forcedSkipped_done_sum, by = c("id_participant","bach_D_HS"))
d_test1 <- left_join(d_test,d_ps_b_forcedSkipped_done_sum, by = c("id_participant","bach_B_HS"))
d_test2 <- left_join(d_test1,d_pm_a_forcedSkipped_done_sum, by = c("id_participant","bach_pm_a"))
d_test3 <- left_join(d_test2,d_pm_b_forcedSkipped_done_sum, by = c("id_participant","bach_pm_b"))
d_test4 <- left_join(d_test3,d_pm_c_forcedSkipped_done_sum, by = c("id_participant","bach_pm_c"))
d_test5 <- left_join(d_test4,d_pm_d_forcedSkipped_done_sum, by = c("id_participant","bach_pm_d"))
d_test6 <- left_join(d_test5,d_separate_RCTF_C_task_001_sum, by = c("id_participant","SUMA_RCFT.C"))
d_test7 <- left_join(d_test6,d_separate_RCFT_R_task_002_sum, by = c("id_participant","SUMA_RCFT.R"))
d_test8 <- left_join(d_test7,d_separate_HLS_task_003_dictation_task, by = "id_participant")
d_test9 <- left_join(d_test8,d_separate_HLS_task_014_transcription_task, by = "id_participant")
d_test10 <- left_join(d_test9,d_separate_Štěpán_dataset_final_check_čas.normy_sum, by = c("id_participant","bach_vd_a","bach_vd_b"))
d_test11 <- left_join(d_test10,d_separate_all_elementy_rychlost, by = "id_participant")
d_test12 <- left_join(d_test11,d_separate_all_elementy_presnost, by = "id_participant")
d_test13 <- left_join(d_test12,d_v1a_forcedSkipped_done_sum, by = c("id_participant","wj_synonyms"))
d_test14 <- left_join(d_test13,d_v1b_forcedSkipped_done_sum, by = c("id_participant","wj_antonyms"))
d_test15 <- left_join(d_test14,d_ns_forcedSkipped_done_sum, by =c("id_participant","wj_number_series","wj_ns_AE"))
d_test16 <- left_join(d_test15,d_va_forcedSkipped_done_sum, by = c("id_participant","wj_verbal_attention","wj_va_AE"))
d_test17 <- left_join(d_test16,d_voc_forcedSkipped_done_sum, by = c("id_participant","wj_voc_AE","wj.v1a.sum_hs_new","wj.v1b.sum_hs_new"))
d_test17 <- d_test17 %>% 
  filter(!is.na(id_participant))
d_test18 <- left_join(d_test17,d_separate_0003_dictate, by = "id_participant")
d_test19 <- left_join(d_test18,d_separate_0014_transcription, by = "id_participant")

# -------------------------------------------------------------------------

# deleting unnecessary variables ------------------------------------------

d_test19 %<>% 
  dplyr::select(-c()) %>% 
  dplyr::select(-starts_with("skipping_")) %>% 
  dplyr::select(-starts_with("check...")) %>% 
  dplyr::select(-starts_with("id..."))

d_joined_new <- d_test19


# Reordering according to the order administered --------------------------

d_joined_new<- d_joined_new %>% 
  dplyr::select(id_participant:current_care_type, ends_with("flagToOmit"),starts_with("flagToOmit"),starts_with("flagged_"),
                starts_with("WJ_V_1A_"),wj.v1a.sum_hs_new,wj.v1a.avg_hs_new,wj.v1a.sd_hs_new,
                starts_with("WJ_V_1B_"),wj.v1b.sum_hs_new,wj.v1b.avg_hs_new,wj.v1b.sd_hs_new,wj.voc.sum_hs_new,
                starts_with("WJ_NS_"),wj.ns.sum_hs_new,wj.ns.avg_hs_new,wj.ns.sd_hs_new,
                starts_with("WJ_VA_"),wj.va.sum_hs_new,wj.va.avg_hs_new,wj.va.sd_hs_new,
                starts_with("rcftTask001_"),rcft.Task001_sum_hs_new,rcft.Task001_avg_hs_new,rcft.Task001_sd_hs_new,
                rcft.Task001_evaluator,starts_with("hpsqc"),hpsqc_Sum,hpsqc_Average,
                starts_with("rcftTask002_"),rcft.Task002_sum_hs_new,rcft.Task002_avg_hs_new,
                rcft.Task002_sd_hs_new,rcft.Task002_evaluator,
                starts_with("pa_d"),bachPA.D.sum_hs_new,bachPA.D.avg_hs_new,bachPA.D.sd_hs_new,
                starts_with("ps_b"),bachPS.B.sum_hs_new,bachPS.B.avg_hs_new,bachPS.B.sd_hs_new,
                starts_with("bachVD_A"),starts_with("bachVD_B"),bachVDA_sum_hs_new,bachVDA_avg_hs_new,bachVDA_sd_hs_new,
                bachVDB_sum_hs_new,bachVDB_avg_hs_new,bachVDB_sd_hs_new,
                starts_with("bachPM_A"),bachPM.A.sum_hs_new,bachPM.A.avg_hs_new,bachPM.A.sd_hs_new,
                starts_with("bachPM_B"),bachPM.B.sum_hs_new,bachPM.B.avg_hs_new,bachPM.B.sd_hs_new,
                starts_with("bachPM_C"),bachPM.C.sum_hs_new,bachPM.C.avg_hs_new,bachPM.C.sd_hs_new,
                starts_with("bachPM_D"),bachPM.D.sum_hs_new,bachPM.D.avg_hs_new,bachPM.D.sd_hs_new,
                starts_with("hlsDictat"),starts_with("evaluator1_task0003"),starts_with("evaluator2_task0003"),
                starts_with("evaluator3_task0003"),starts_with("evaluator4_task0003"),starts_with("task0003_dictation"),
                starts_with("elementSpeed"),starts_with("elementPrecision"),
                starts_with("hlsTranscript"),starts_with("evaluator1_task0014"),starts_with("evaluator2_task0014"),
                starts_with("evaluator3_task0014"),starts_with("evaluator4_task0014"),starts_with("task0014_dib"), 
                everything()
                )



# Omit obsolete variables -------------------------------------------------

obsolete_vars <- c("participant_count","hpsqc_leg","hpsqc_sum","hpsqc_pt","bach_vd_b_time_NORM","bach_pc_analysis_d",
                   "hpsqc.wb","wj_bia","wj_se_bia","wj_iq","wj_synonyms","wj_antonyms","wj_vocabulary","bach_pc_synthesis_b",
                   "wj_voc_AE","wj_number_series","wj_ns_AE","wj_verbal_attention","wj_va_AE","bach_vd_b",
                   "bach_D_MEASURE","bach_D_NORM","bach_D_HS","bach_D_SE","bach_B_MEASURE","bach_B_NORM","bach_B_HS",
                   "bach_B_SE","bach_pm.measure","bach_pm_NORM","bach_pm_SUMA","bach_pm_S.E.","bach_pm_a",
                   "bach_pm_b","bach_pm_c","bach_pm_d","bach_vd_MEASURE","bach_vd_norm","bach_vd_HS","bach_vd_S.E.","bach_vd_a",
                   # "bach_vd_a_time","bach_vd_b_time","bach_vd_b_time_sec","bach_pc_atime_sec","bach_pc_stime_sec","bach_pc_analysis_time","bach_pc_synthesis_time",
                   # "dictation_borders_1","dictation_borders_2","dictation_truncation_1","dictation_truncation_2",
                   # "dictation_omission_1","dictation_omission_2","dictation_inversion_1","dictation_inversion_2",
                   # "dictation_insertion_1","dictation_insertion_2","dictation_vc_1","dictation_vc_2","dictation_ac_1","dictation_ac_2",
                   # "dictation_softening_1","dictation_softening_2","dictation_others_1","dictation_others_2","dictation_length_1",
                   # "dictation_length_2","dictation_hiss_1","dictation_hiss_2","dictation_diacritics_1","dictation_diacritics_2",
                   # "dictation_grammar_1","dictation_grammar_2","dictation_time_1","dictation_time_2",
                   # "dictation_RS_sum",
                   "dikt_hs","dikt_NORM","HLS_SUM_DICT","HLS_SUM_TRANS","SUMA_RCFT.C","RCFT_C_NORM","SUMA_RCFT.R","RCFT_R_NORM","percentile",
                   "SUMA_big.spiral_F","SUMA_small.spiral_F","SUMA_saw_F","SUMA_upper.loops_F","SUMA_lower.loops_F","SUMA_rainbow_F",
                   "SUMA_combined.loops_F","SUMA_small.spiral_P","SUMA_lower.loops_P","SUMA_combined.loops_P"
                   # "data_on_ftp","labeller","labeller_notes","labeling_status",
                   # "folder_creation","completed_tasks","number_of_files","visual_check","notebook_type",
                   # "rcft_copy","rcft_recall"
)


if (exists("obsoleteVars_switch") && obsoleteVars_switch == 0) {
  d_joined_new <- d_joined_new %>% select(-all_of(obsolete_vars))
}

# Omit participants based on flags ----------------------------------------

if (exists("keepOmittedParticipants_switch") && keepOmittedParticipants_switch == 0) {
  d_joined_new <- d_joined_new %>% dplyr::filter(flagToOmit_total == 0)
}


# Omit variables not needed anymore ---------------------------------------

d_joined_new <- d_joined_new %>%
  select(-ends_with("_difference"))

other_vars_to_drop <- c(
  "duplicate_id",
  "bachPA.DSum_hs","bachPA.DSum_measure","bachPA.DSum_se","bachPA.DSum_norm",
  "bachPS.BSum_hs","bachPS.BSum_measure","bachPS.BSum_se","bachPS.BSum_norm",
  "rcft.Task001_sum","rcft.Task002_sum","rcft.Task001_evaluator", "rcft.Task002_evaluator", 
  "hlsTranscript_evaluator","hlsDictat_evaluator","evaluator4_task0014_Unnamed: 18",
  "bachVDSum_hs","bachVDSum_measure","bachVDSum_se","bachVDSum_monthsBetween",
  "bachVDSum_iq","bachVDSum_notes","lightCov","harshCov",
  "dictation_time_1","dictation_time_2",
  # "bachVDASum_time","bachVDBSum_time","bachVDBSum_timeSec",
  "bachVDBSum","checkID","bachVDASum",
  "bachVDSum_checkHS","bachVDSum_timeNorm",
  "dictation_borders_1",  "dictation_borders_2",  "dictation_truncation_1",  "dictation_truncation_2",
  "dictation_omission_1",  "dictation_omission_2",  "dictation_inversion_1",  "dictation_inversion_2",
  "dictation_insertion_1",  "dictation_insertion_2",  "dictation_vc_1",  "dictation_vc_2",
  "dictation_ac_1",  "dictation_ac_2",  "dictation_softening_1",  "dictation_softening_2",
  "dictation_others_1",  "dictation_others_2",  "dictation_length_1",  "dictation_length_2",
  "dictation_hiss_1",  "dictation_hiss_2",  "dictation_diacritics_1",  "dictation_diacritics_2",
  "dictation_grammar_1",  "dictation_grammar_2",  "dib_borders_1",  "dib_truncation_1",
  "dib_omission_1",  "dib_inversion_1",  "dib_insertion_1",  "dib_vc_1",  "dib_ac_1",  "dib_softening_1",
  "dib_others_1",  "dib_length_1",  "dib_hiss_1",  "dib_diacritics_1",  "dib_grammar_1",  "dib_trans_hs",
    "wj.ns.ae_score","wj.va.ae_score","wj.voc.ae_score","evaluator1_task0003_dictation_time_1",
  "evaluator1_task0003_dictation_time_2","evaluator3_task0003_dictation_time_1",
  "evaluator3_task0003_dictation_time_2","evaluator4_task0003_dictation_time_1",
  "evaluator4_task0003_dictation_time_2","evaluator1_task0014_dib_time_1",
  "evaluator3_task0014_dib_time_1","evaluator4_task0014_dib_time_1","evaluator4_task0014_dib_time_2"
)

d_joined_new <- d_joined_new %>%
  select(-any_of(other_vars_to_drop)) %>%
  rename(dib_trans_norm = dib_trans_NORM)
d_joined_new <- d_joined_new %>%
  rename_with(~ gsub("_new", "", .x), contains("_new"))

# omitting also school names from the attributes of the variable
d_joined_new$id_schoolPPP <- as.character(d_joined_new$id_schoolPPP)


# other additional adjustments --------------------------------------------

# changing labels of PA and PS variables to bachPA and bachPS
pa_ps_vars_to_rename <- c(
  paste0("pa_d", 1:16),
  paste0("ps_b", 1:16)
)

d_joined_new <- d_joined_new %>%
  rename_with(
    ~ paste0("bach_", .x),
    all_of(pa_ps_vars_to_rename)
  )
# changing labels to be more aligned with the measured construct (it's more mangling than truncation)

d_joined_new <- d_joined_new %>%
  rename_with(
    ~ gsub("truncation", "mangling", .x, fixed = TRUE),
    contains("truncation")
  )
grep("mangling", names(d_joined_new), value = TRUE)

# creating time variables in seconds only
# bach_vd_a_time --> omit
bach_vd_a_time_posix <- as.POSIXct(d_joined_new$bach_vd_a_time, tz = "UTC")
d_joined_new$bach_vd_a_time_sec <-
  as.integer(format(bach_vd_a_time_posix, "%H")) * 60 +
  as.integer(format(bach_vd_a_time_posix, "%M"))
# bach_vd_b_time --> omit
# bach_vd_b_time_sec
d_joined_new$bach_vd_b_time_sec <- as.numeric(d_joined_new$bach_vd_b_time_sec) 

# bach_pc_atime_sec
d_joined_new$bach_pc_atime_sec <- as.numeric(d_joined_new$bach_pc_atime_sec) 

# bach_pc_stime_sec
d_joined_new$bach_pc_stime_sec <- as.numeric(d_joined_new$bach_pc_stime_sec) 

# bach_pc_analysis_time
bach_pc_analysis_time_posix <- as.POSIXct(d_joined_new$bach_pc_analysis_time, tz = "UTC")
d_joined_new$bach_pc_analysis_time_sec <-
  as.integer(format(bach_pc_analysis_time_posix, "%H")) * 60 +
  as.integer(format(bach_pc_analysis_time_posix, "%M"))
# bach_pc_synthesis_time
bach_pc_synthesis_time_posix <- as.POSIXct(d_joined_new$bach_pc_synthesis_time, tz = "UTC")
d_joined_new$bach_pc_synthesis_time_sec <-
  as.integer(format(bach_pc_synthesis_time_posix, "%H")) * 60 +
  as.integer(format(bach_pc_synthesis_time_posix, "%M"))
# bachVDASum_time
bachVDASum_time_posix <- as.POSIXct(d_joined_new$bachVDASum_time, tz = "UTC")
d_joined_new$bachVDASum_time_sec <-
  as.integer(format(bachVDASum_time_posix, "%H")) * 60 +
  as.integer(format(bachVDASum_time_posix, "%M"))
# bachVDBSum_time --> bachVDBSum_timeSec

grep("time", names(d_joined_new), value = TRUE)
library(magrittr)
d_joined_new %<>% 
  dplyr::select(-c(bach_vd_a_time,bach_vd_b_time,bach_pc_analysis_time,
                   bach_pc_synthesis_time,bachVDASum_time,bachVDBSum_time))

# some variable labels are not informative, adding information to them
nms <- names(d_joined_new)

# DIB – transcription (task0014)
nms <- gsub("evaluator1_task0014_dib_", "dib_transription_evaluator1_", nms, fixed = TRUE)
nms <- gsub("evaluator2_task0014_dib_", "dib_transription_evaluator2_", nms, fixed = TRUE)
nms <- gsub("evaluator3_task0014_dib_", "dib_transription_evaluator3_", nms, fixed = TRUE)
nms <- gsub("evaluator4_task0014_dib_", "dib_transription_evaluator4_", nms, fixed = TRUE)

# BACH – dictation (task0003)
nms <- gsub("evaluator1_task0003_dictation_", "bach_dictation_evaluator1_", nms, fixed = TRUE)
nms <- gsub("evaluator2_task0003_dictation_", "bach_dictation_evaluator2_", nms, fixed = TRUE)
nms <- gsub("evaluator3_task0003_dictation_", "bach_dictation_evaluator3_", nms, fixed = TRUE)
nms <- gsub("evaluator4_task0003_dictation_", "bach_dictation_evaluator4_", nms, fixed = TRUE)


nms[nms == "evaluator1_task0003_evaluator"] <- "bach_dictation_evaluator1_evaluator"
nms[nms == "evaluator2_task0003_evaluator"] <- "bach_dictation_evaluator2_evaluator"
nms[nms == "evaluator3_task0003_evaluator"] <- "bach_dictation_evaluator3_evaluator"
nms[nms == "evaluator4_task0003_evaluator"] <- "bach_dictation_evaluator4_evaluator"

nms[nms == "evaluator1_task0014_evaluator"] <- "dib_transription_evaluator1_evaluator"
nms[nms == "evaluator2_task0014_evaluator"] <- "dib_transription_evaluator2_evaluator"
nms[nms == "evaluator3_task0014_evaluator"] <- "dib_transription_evaluator3_evaluator"
nms[nms == "evaluator4_task0014_evaluator"] <- "dib_transription_evaluator4_evaluator"

nms <- gsub(
  "^task0003_dictation_(.+)_([12])$",
  "bach_dictation_\\1_\\2_avg",
  nms
)

nms[nms == "task0003_dictation_sum"] <- "bach_dictation_sum"

nms <- gsub(
  "^task0014_dib_(.+)_1$",
  "dib_transription_\\1_1_avg",
  nms
)

nms[nms == "task0014_dib_sum"] <- "dib_transription_sum"

names(d_joined_new) <- nms
grep("dictation|dib_transription", names(d_joined_new), value = TRUE)


nms <- names(d_joined_new)

# Final renaming of some variables to avoid mistakes
nms[nms == "elementPrecisionCL_correctDirection"] <- "element_precision_cl_correct_p"
nms[nms == "elementPrecisionCLsum"]              <- "element_precision_cl_sum"

nms <- gsub("_fluencyC", "_fluencyS", nms, fixed = TRUE)
nms <- gsub("_fluencyT", "_fluencyL", nms, fixed = TRUE)

names(d_joined_new) <- nms

grep("element_precision|fluency", names(d_joined_new), value = TRUE)


# anonymization of dates --------------------------------------------------

d_joined_new <- d_joined_new %>%
  dplyr::select(-c(date_informed_consent,date_of_birth))

d_joined_new <- d_joined_new %>%
  mutate(
    date_admin_parsed = ymd(date_of_administration),
    dateOfAdministration = case_when(
      is.na(date_admin_parsed) ~ NA_character_,
      month(date_admin_parsed) %in% 1:3  ~ paste(year(date_admin_parsed), "January-March"),
      month(date_admin_parsed) %in% 4:6  ~ paste(year(date_admin_parsed), "April-June"),
      month(date_admin_parsed) %in% 7:9  ~ paste(year(date_admin_parsed), "July-September"),
      month(date_admin_parsed) %in% 10:12 ~ paste(year(date_admin_parsed), "October-December")
    )
  ) %>%
  select(-c(date_admin_parsed,date_of_administration))


# Store the data in multiple formats --------------------------------------

saveRDS(d_joined_new, file = "data/raw_data/cognitive_test_data/cognitiveTestRdata.rds", compress = TRUE)
write.csv(d_joined_new, file = "data/raw_data/cognitive_test_data/cognitiveTestCSV1data.csv", row.names = FALSE, fileEncoding = "Windows-1250")
write.csv2(d_joined_new, file = "data/raw_data/cognitive_test_data/cognitiveTestCSV2data.csv", row.names = FALSE, fileEncoding = "Windows-1250")


