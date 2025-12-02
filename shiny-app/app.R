library(shiny)

## ========== PATHS & PRELOADED DATA ==========by YZ

# Project root: assume you run runApp(".") inside v4-intrinsic/shiny-app
# ROOT_DIR points one level up, i.e. the v4-intrinsic directory.
ROOT_DIR   <- normalizePath("..", mustWork = TRUE)              # e.g. /Users/canokii/Desktop/v4-intrinsic
TMP_DIR    <- file.path(ROOT_DIR, "shiny_tmp")                  # temp dir for uploaded files, features, etc.
MODELS_DIR <- file.path(ROOT_DIR, "models")                     # directory storing MkB/MkC model JSONs

# Create temp directory if it does not yet exist
if (!dir.exists(TMP_DIR)) dir.create(TMP_DIR, recursive = TRUE)

# Paths to Go sub-commands (relative to ROOT_DIR).
# These should match what you successfully ran in the terminal.
DECOMPOSE_CMD    <- "./go-engine/cmd/decompose"
FEAT_CMD         <- "./go-engine/cmd/feat"
RIDGEPREDICT_CMD <- "./go-engine/cmd/ridgepredict"

# Helper to read summary CSV for each monkey (used for across-FOV summary plot)
read_summary <- function(path) {
  if (file.exists(path)) read.csv(path, stringsAsFactors = FALSE) else NULL
}

# Try to load MkB summary (same path checked twice for safety)
summary_mkB <- read_summary(file.path(ROOT_DIR, "summary/summary_mkB_best.csv"))
if (is.null(summary_mkB)) {
  summary_mkB <- read_summary(file.path(ROOT_DIR, "summary/summary_mkB_best.csv"))
}

# Load MkC summary (note the capital C in path)
summary_mkC <- read_summary(file.path(ROOT_DIR, "summary/summary_MkC_best.csv"))

# Attach a "monkey" label so we can combine both data frames later
add_monkey <- function(df, label) {
  if (is.null(df)) return(NULL)
  df$monkey <- label
  df
}

# Combined summary data for both monkeys
summary_all <- rbind(
  add_monkey(summary_mkB, "MkB"),
  add_monkey(summary_mkC, "MkC")
)

## ========== SMALL UTILITY FUNCTIONS ==========by YZ

# Append a new log line to reactive log_lines with timestamp
log_append <- function(rv, msg) {
  stamp <- format(Sys.time(), "%H:%M:%S")
  rv$log_lines <- c(rv$log_lines, sprintf("%s - %s", stamp, msg))
}

# Run a "go" command inside ROOT_DIR and return combined stdout+stderr as character vector.
# This keeps the Shiny app independent of the working directory where runApp() is called.
run_go <- function(args) {
  out <- tryCatch(
    {
      old_dir <- getwd()
      setwd(ROOT_DIR)
      on.exit(setwd(old_dir), add = TRUE)

      # system2 returns a character vector with each line of output
      system2("go", args = args, stdout = TRUE, stderr = TRUE)
    },
    error = function(e) {
      # In case system2 or setwd fails, return a descriptive error string
      paste("ERROR:", conditionMessage(e))
    }
  )
  out
}

# Parse numeric prediction from ridgepredict output.
# We expect ridgepredict to print a single number, but we are robust to extra blank lines.
parse_pred_value <- function(x) {
  x <- x[!is.na(x) & nzchar(x)]  # drop NA and empty strings
  if (length(x) == 0) return(NA_real_)
  suppressWarnings(as.numeric(x[1]))  # convert first non-empty line to numeric
}

## ========== UI ==========by YZ

ui <- fluidPage(
  # Custom CSS for prettier layout
  tags$head(
    tags$style(HTML("
      body { background-color: #fafafa; }

      .img-card {
        width: 50%;
        max-width: 260px;
        margin: 10px auto;
        padding: 10px;
        background: white;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.12);
        text-align: center;
      }

      .img-card img {
        width: 100%;
        height: auto;
        border-radius: 8px;
      }

      .title-text {
        font-size: 18px;
        font-weight: 600;
        margin-bottom: 8px;
      }

      .container-center {
        display: flex;
        flex-direction: column;
        align-items: center;
      }
    "))
  ),

  titlePanel("Intrinsic Image → V4 Model Demo"),

  sidebarLayout(
    sidebarPanel(
      width = 3,
      # Image upload input
      fileInput(
        "upload",
        "Upload an image (JPG/PNG):",
        accept = c("image/png", "image/jpeg")
      ),
      # Drop-down to choose which monkey model to use (MkC / MkB)
      selectInput(
        "model_set",
        "Model set:",
        choices = c("MkC" = "MkC", "MkB" = "MkB"),
        selected = "MkC"
      ),
      # Main button: triggers the whole pipeline (decompose → feat → ridgepredict)
      actionButton("run", "Run V4 prediction", class = "btn btn-primary"),
      tags$hr(),
      # Download all intermediate/output files as a zip
      downloadButton("download_zip", "Download results (.zip)", class = "btn btn-success"),
      tags$hr(),
      h4("Log"),
      # Text area showing the chronological pipeline log
      verbatimTextOutput("log", placeholder = TRUE)
    ),

    mainPanel(
      width = 9,
      tabsetPanel(
        id = "tabs",

        # ---------- Tab 1: Images ----------
        tabPanel(
          "Images",
          h3("Intrinsic Decomposition"),
          div(
            class = "container-center",
            div(
              class = "img-card",
              div(class = "title-text", "Original"),
              imageOutput("img_original", height = "auto")
            ),
            div(
              class = "img-card",
              div(class = "title-text", "Reflectance"),
              imageOutput("img_reflect", height = "auto")
            ),
            div(
              class = "img-card",
              div(class = "title-text", "Shading"),
              imageOutput("img_shading", height = "auto")
            )
          )
        ),

        # ---------- Tab 2: Single-image V4 prediction ----------
        tabPanel(
          "V4 Prediction",
          h3("Predicted V4 Response"),
          tags$hr(),
          verbatimTextOutput("pred_text", placeholder = TRUE),  # textual summary of predictions
          tags$hr(),
          plotOutput("pred_plot", height = "300px")             # barplot of reflect vs shading prediction
        ),

        # ---------- Tab 3: Across-FOV summary ----------
        tabPanel(
          "Across-FOV summary",
          h3("Best r across FOVs (MkB & MkC)"),
          plotOutput("scatter_fov", height = "400px")           # scatter of best r for both monkeys
        )
      )
    )
  )
)

## ========== SERVER ==========by YZ

server <- function(input, output, session) {

  # Reactive container for all important paths and prediction values
  rv <- reactiveValues(
    upload_path  = NULL,   # path to original uploaded image (in TMP_DIR)
    reflect_path = NULL,   # path to reflectance image produced by Go
    shading_path = NULL,   # path to shading image produced by Go
    reflect_pred = NA_real_,  # scalar prediction from reflect model
    shading_pred = NA_real_,  # scalar prediction from shading model
    log_lines    = character() # vector of log strings
  )

  # Render log text whenever rv$log_lines changes
  output$log <- renderText({
    paste(rv$log_lines, collapse = "\n")
  })

  # When user uploads a new image:
  #   1) clear old tmp files
  #   2) copy new file into TMP_DIR
  #   3) reset reflect/shading paths and predictions
  #   4) reset log
  observeEvent(input$upload, {
    file <- input$upload
    if (is.null(file)) return()

    # Clear old temp files, but do not touch MODELS_DIR
    old_files <- list.files(TMP_DIR, full.names = TRUE)
    if (length(old_files) > 0) unlink(old_files, recursive = TRUE)

    # Copy uploaded file into TMP_DIR with a prefixed name
    dest <- file.path(TMP_DIR, paste0("upload_", basename(file$datapath)))
    file.copy(file$datapath, dest, overwrite = TRUE)

    # Reset reactive state
    rv$upload_path  <- dest
    rv$reflect_path <- NULL
    rv$shading_path <- NULL
    rv$reflect_pred <- NA_real_
    rv$shading_pred <- NA_real_
    rv$log_lines    <- character()

    log_append(rv, sprintf("Saved upload → %s", dest))
  })

  # Main pipeline triggered by "Run V4 prediction"
  observeEvent(input$run, {
    # Safety check: must have an uploaded image
    if (is.null(rv$upload_path) || !file.exists(rv$upload_path)) {
      showNotification("请先上传一张图片。", type = "error")
      return()
    }

    log_append(rv, sprintf("Start pipeline with model set: %s ...", input$model_set))

    # Choose model prefix (MkB or MkC)
    model_prefix <- if (input$model_set %in% c("MkB", "MkC")) input$model_set else "MkC"
    reflect_model_path <- file.path(MODELS_DIR, paste0(model_prefix, "_reflect_model.json"))
    shading_model_path <- file.path(MODELS_DIR, paste0(model_prefix, "_shading_model.json"))

    # ---- Step 1: Intrinsic decomposition via Go "decompose" command ----
    log_append(rv, "Running intrinsic decomposition (go-engine/cmd/decompose)...")
    dec_args <- c(
      "run", DECOMPOSE_CMD,
      "-in",  rv$upload_path,
      "-out", TMP_DIR,
      "-sigmas",  "15,80,250",   # Retinex scales
      "-weights", "0.33,0.33,0.34"
    )
    dec_out <- run_go(dec_args)
    log_append(rv, "decompose output:")
    log_append(rv, paste(dec_out, collapse = "\n"))

    # ---- Step 2: locate reflectance / shading images in TMP_DIR ----
    ref_candidates <- list.files(
      TMP_DIR,
      pattern = "reflect.*\\.(png|jpg|jpeg)$",
      full.names = TRUE,
      ignore.case = TRUE
    )
    shade_candidates <- list.files(
      TMP_DIR,
      pattern = "shad(ing)?.*\\.(png|jpg|jpeg)$",
      full.names = TRUE,
      ignore.case = TRUE
    )

    if (length(ref_candidates) > 0) {
      rv$reflect_path <- ref_candidates[1]
      log_append(rv, paste("Reflect image:", rv$reflect_path))
    } else {
      rv$reflect_path <- NA_character_
      log_append(rv, "WARNING: reflect image not found in shiny_tmp")
    }

    if (length(shade_candidates) > 0) {
      rv$shading_path <- shade_candidates[1]
      log_append(rv, paste("Shading image:", rv$shading_path))
    } else {
      rv$shading_path <- NA_character_
      log_append(rv, "WARNING: shading image not found in shiny_tmp")
    }

    # ---- Step 3: feature extraction via Go "feat" command ----
    ref_feat_csv <- file.path(TMP_DIR, "feats_reflect_one.csv")
    sha_feat_csv <- file.path(TMP_DIR, "feats_shading_one.csv")

    # Run feat on reflectance image (if present)
    if (!is.null(rv$reflect_path) && is.character(rv$reflect_path) &&
        !is.na(rv$reflect_path) && file.exists(rv$reflect_path)) {
      log_append(rv, "Running feat (reflect)...")
      feat_ref_args <- c(
        "run", FEAT_CMD,
        "-in",  rv$reflect_path,
        "-out", ref_feat_csv
      )
      feat_ref_out <- run_go(feat_ref_args)
      log_append(rv, "feat reflect output:")
      log_append(rv, paste(feat_ref_out, collapse = "\n"))
    } else {
      log_append(rv, "SKIP feat_reflect: reflect image not found")
    }

    # Run feat on shading image (if present)
    if (!is.null(rv$shading_path) && is.character(rv$shading_path) &&
        !is.na(rv$shading_path) && file.exists(rv$shading_path)) {
      log_append(rv, "Running feat (shading)...")
      feat_sha_args <- c(
        "run", FEAT_CMD,
        "-in",  rv$shading_path,
        "-out", sha_feat_csv
      )
      feat_sha_out <- run_go(feat_sha_args)
      log_append(rv, "feat shading output:")
      log_append(rv, paste(feat_sha_out, collapse = "\n"))
    } else {
      log_append(rv, "SKIP feat_shading: shading image not found")
    }

    # ---- Step 4: ridgepredict using selected MkB/MkC models ----
    rv$reflect_pred <- NA_real_
    rv$shading_pred <- NA_real_

    # Predict reflectance response
    if (file.exists(reflect_model_path) && file.exists(ref_feat_csv)) {
      log_append(rv, sprintf("Running ridgepredict (reflect, model=%s)...", basename(reflect_model_path)))
      rp_ref_args <- c(
        "run", RIDGEPREDICT_CMD,
        "-model", reflect_model_path,
        "-feat",  ref_feat_csv
      )
      rp_ref_out <- run_go(rp_ref_args)
      log_append(rv, "ridgepredict reflect output:")
      log_append(rv, paste(rp_ref_out, collapse = "\n"))
      rv$reflect_pred <- parse_pred_value(rp_ref_out)
    } else {
      log_append(rv, sprintf("SKIP ridgepredict_reflect: model or feat not found (%s)", reflect_model_path))
    }

    # Predict shading response
    if (file.exists(shading_model_path) && file.exists(sha_feat_csv)) {
      log_append(rv, sprintf("Running ridgepredict (shading, model=%s)...", basename(shading_model_path)))
      rp_sha_args <- c(
        "run", RIDGEPREDICT_CMD,
        "-model", shading_model_path,
        "-feat",  sha_feat_csv
      )
      rp_sha_out <- run_go(rp_sha_args)
      log_append(rv, "ridgepredict shading output:")
      log_append(rv, paste(rp_sha_out, collapse = "\n"))
      rv$shading_pred <- parse_pred_value(rp_sha_out)
    } else {
      log_append(rv, sprintf("SKIP ridgepredict_shading: model or feat not found (%s)", shading_model_path))
    }

    log_append(rv, "Pipeline done.")
  })

  ## ---- Image outputs (with NA checks to avoid errors) ----

  output$img_original <- renderImage({
    p <- rv$upload_path
    if (is.null(p) || !is.character(p) || length(p) == 0 || is.na(p) || !file.exists(p)) {
      return(NULL)
    }
    list(src = p)
  }, deleteFile = FALSE)

  output$img_reflect <- renderImage({
    p <- rv$reflect_path
    if (is.null(p) || !is.character(p) || length(p) == 0 || is.na(p) || !file.exists(p)) {
      return(NULL)
    }
    list(src = p)
  }, deleteFile = FALSE)

  output$img_shading <- renderImage({
    p <- rv$shading_path
    if (is.null(p) || !is.character(p) || length(p) == 0 || is.na(p) || !file.exists(p)) {
      return(NULL)
    }
    list(src = p)
  }, deleteFile = FALSE)

  ## ---- Textual prediction summary (reflect vs shading) ----

  output$pred_text <- renderText({
    r_ref <- rv$reflect_pred
    r_sha <- rv$shading_pred

    if (is.na(r_ref) && is.na(r_sha)) {
      return("No prediction yet. Please upload an image and click 'Run V4 prediction'.")
    }

    lines <- c(
      sprintf("Model set: %s", input$model_set),
      sprintf("Reflect prediction: %s",
              ifelse(is.na(r_ref), "NA", sprintf("%.4f", r_ref))),
      sprintf("Shading prediction: %s",
              ifelse(is.na(r_sha), "NA", sprintf("%.4f", r_sha))),
      ""
    )

    # Add a simple interpretation if both predictions exist
    if (!is.na(r_ref) && !is.na(r_sha)) {
      if (r_ref > r_sha) {
        lines <- c(lines, "V4 seems more driven by: Reflectance")
      } else if (r_ref < r_sha) {
        lines <- c(lines, "V4 seems more driven by: Shading")
      } else {
        lines <- c(lines, "V4 shows similar prediction for reflectance and shading.")
      }
    }

    paste(lines, collapse = "\n")
  })

  ## ---- Bar plot: reflect vs shading prediction ----

  output$pred_plot <- renderPlot({
    r_ref <- rv$reflect_pred
    r_sha <- rv$shading_pred

    # No barplot if we have no prediction
    if (is.na(r_ref) && is.na(r_sha)) return(NULL)

    vals <- c(Reflect = r_ref, Shading = r_sha)
    vals_num <- vals
    vals_num[is.na(vals_num)] <- 0  # missing values plotted as 0

    ymin <- min(0, min(vals_num, na.rm = TRUE)) * 1.2
    ymax <- max(0, max(vals_num, na.rm = TRUE)) * 1.2

    op <- par(bg = "white")
    on.exit(par(op), add = TRUE)

    barplot(
      vals_num,
      col = c("steelblue", "orange"),
      ylim = c(ymin, ymax),
      main = "Predicted V4 response (single image)",
      ylab = "Prediction (a.u.)"
    )
    abline(h = 0, lty = 2, col = "grey60")
  })

  ## ---- Across-FOV scatter plot using summary_mkB / summary_mkC ----

  output$scatter_fov <- renderPlot({
    if (is.null(summary_all) || nrow(summary_all) == 0) {
      plot.new()
      text(0.5, 0.5,
           "summary_MkB_best.csv / summary_MkC_best.csv not found",
           cex = 1.2)
      return()
    }

    df <- summary_all
    n  <- nrow(df)

    # x-axis is just index across all (FOV × channel) rows;
    # y-axis is best_r for each FOV and channel.
    x  <- seq_len(n)
    y  <- df$best_r

    op <- par(bg = "white")
    on.exit(par(op), add = TRUE)

    ylim <- range(y, na.rm = TRUE)
    ylim <- c(ylim[1] - 0.05, ylim[2] + 0.05)

    plot(
      x, y,
      type = "n",
      xlab = "Index (FOV × channel)",
      ylab = "Best r",
      main = "Across-FOV best r (reflect vs shading)"
    )
    grid(col = "grey90")

    # Color encodes channel (reflect / shading); shape encodes monkey (MkB / MkC)
    cols <- ifelse(df$channel == "reflect", "steelblue", "orange")
    pch  <- ifelse(df$monkey == "MkB", 16, 17)
    points(x, y, col = cols, pch = pch)
    abline(h = 0, lty = 2, col = "grey60")
    legend(
      "topright",
      legend = c("Reflect", "Shading", "MkB", "MkC"),
      col    = c("steelblue", "orange", "black", "black"),
      pch    = c(16, 16, 16, 17),
      bg     = "white"
    )
  })

  ## ---- Download handler: pack images + features + prediction into a zip ----

  output$download_zip <- downloadHandler(
    filename = function() {
      paste0("v4_result_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".zip")
    },
    content = function(file) {
      files <- c()

      # Add original and decomposed images if they exist
      if (!is.null(rv$upload_path) && file.exists(rv$upload_path)) {
        files <- c(files, rv$upload_path)
      }
      if (!is.null(rv$reflect_path) && file.exists(rv$reflect_path)) {
        files <- c(files, rv$reflect_path)
      }
      if (!is.null(rv$shading_path) && file.exists(rv$shading_path)) {
        files <- c(files, rv$shading_path)
      }

      # Add single-image feature CSVs if present
      ref_feat_csv <- file.path(TMP_DIR, "feats_reflect_one.csv")
      sha_feat_csv <- file.path(TMP_DIR, "feats_shading_one.csv")
      if (file.exists(ref_feat_csv)) files <- c(files, ref_feat_csv)
      if (file.exists(sha_feat_csv)) files <- c(files, sha_feat_csv)

      # Create a small prediction.txt summarizing results
      pred_txt <- file.path(TMP_DIR, "prediction.txt")
      txt_lines <- c(
        sprintf("Model set: %s", input$model_set),
        sprintf("Reflect prediction: %s",
                ifelse(is.na(rv$reflect_pred), "NA", sprintf("%.6f", rv$reflect_pred))),
        sprintf("Shading prediction: %s",
                ifelse(is.na(rv$shading_pred), "NA", sprintf("%.6f", rv$shading_pred)))
      )
      writeLines(txt_lines, pred_txt)
      files <- c(files, pred_txt)

      # Create the zip inside TMP_DIR and write it to `file`
      oldwd <- getwd()
      setwd(TMP_DIR)
      on.exit(setwd(oldwd), add = TRUE)

      base_names <- basename(files)
      utils::zip(zipfile = file, files = base_names)
    }
  )
}

# Launch Shiny app
shinyApp(ui, server)