# TRACKVISION paper package

This folder contains the complete paper in Markdown and editable Word formats, a PDF copy, all supplied experiment figures, the error-analysis contact sheet, numerical CSV tables, figure captions, results discussion and dataset card.

## Main files
- `research_paper.md` — canonical editable paper source.
- `TRACKVISION_Research_Paper.docx` — editable Word document.
- `TRACKVISION_Research_Paper.pdf` — PDF for reading/submission.
- `figures/` — five experiment plots plus error-analysis contact sheet.
- `tables/` — CSV outputs for ablation, seed stability and lowest-scoring YOLO cases.
- `results_analysis.md` — detailed results interpretation.
- `dataset_card.md` — dataset and binary-mask documentation.
- `figure_captions.md` — captions.

## Important reporting boundaries
- All segmentation means are from the 27-image fixed test split.
- The three seeds apply to K-means initialization only.
- Hausdorff is an approximate symmetric distance-transform estimate in pixels.
- Binary masks combine all pedestrian instances into one foreground class.
- Tracking is an engineering demonstration without labelled MOT identity ground truth.
- No controlled FPS benchmark is reported; “real-time” is a design goal, not a measured claim.
