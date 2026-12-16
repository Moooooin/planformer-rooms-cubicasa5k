# latexmk settings of the paper: pdflatex with BibTeX, all output in build/ (see README.md).
$pdf_mode = 1;                 # PDF via pdflatex
$out_dir = 'build';            # Aux files and main.pdf
$bibtex_use = 2;               # Run BibTeX when needed; clean also removes the .bbl
$pdflatex = 'pdflatex -interaction=nonstopmode -halt-on-error -file-line-error %O %P';
@default_files = ('main.tex');
