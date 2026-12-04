# Round-trip measured counts through anndataR and read CellScreen predictions in R.
# Rscript bioconductor_audit.R INPUT.h5ad MAPPING.json RUN OUTPUT.h5ad
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4L)
suppressPackageStartupMessages(library(anndataR))
suppressPackageStartupMessages(library(SingleCellExperiment))
suppressPackageStartupMessages(library(SeuratObject))

measured <- read_h5ad(args[1], as = "InMemoryAnnData")
stopifnot(!anyDuplicated(measured$obs_names), !anyDuplicated(measured$var_names))
local_copy <- tempfile(fileext = ".h5ad")
write_h5ad(measured, local_copy)
status <- system2("cellscreen", c("eval", shQuote(args[3]), "--measured-h5ad",
                  shQuote(local_copy), "--mapping", shQuote(args[2])))
unlink(local_copy)
stopifnot(status == 0L)
stopifnot(system2("cellscreen", c("export-h5ad", shQuote(args[3]), "-o", shQuote(args[4]))) == 0L)

pred <- read_h5ad(args[4], as = "InMemoryAnnData")
sce <- pred$as_SingleCellExperiment(x_mapping = "predicted_expression")
x <- assay(sce, "predicted_expression")
seurat_assay <- CreateAssay5Object(data = x)
seurat <- CreateSeuratObject(counts = seurat_assay, assay = "RNA", meta.data = as.data.frame(colData(sce)))
p <- assay(sce, "predicted_expr")
c <- assay(sce, "ctrl_expr")
d <- assay(sce, "predicted_lfc")
stopifnot(identical(colnames(sce), colnames(seurat)), identical(rownames(sce), rownames(seurat)))
stopifnot(isTRUE(all.equal(as.matrix(x), as.matrix(p), tolerance = 1e-6)))
stopifnot(isTRUE(all.equal(as.matrix(d), as.matrix(p - c), tolerance = 1e-6)))
stopifnot(isTRUE(all.equal(as.matrix(x), as.matrix(LayerData(seurat, layer = "data")),
                           tolerance = 1e-6, check.attributes = FALSE)))
print(as.data.frame(colData(sce))[, c("item_id", "perturbation", "cell_line")])
