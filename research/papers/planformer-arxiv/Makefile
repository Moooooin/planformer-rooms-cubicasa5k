# Build the PlanFormer room-stage arXiv paper with latexmk (pdflatex + BibTeX); see README.md.
LATEXMK ?= latexmk
PYTHON ?= uv run --no-sync python
REPO = ../../..
PDF = build/main.pdf

.PHONY: tables pdf final watch arxiv clean pages

# generated/ and figures/ from the frozen Study A result files (run from the repo root)
tables:
	cd $(REPO) && $(PYTHON) research/papers/planformer-arxiv/make_tables.py

# Draft build: pending values are marked in red and counted under the author
pdf:
	$(LATEXMK) main.tex

# Final build: fails while any \pending is left
final:
	$(LATEXMK) -g -usepretex='\def\PaperFinal{}' main.tex

# Rebuild on every save
watch:
	$(LATEXMK) -pvc -view=none main.tex

# arXiv upload: sources, generated inputs, figures and the .bbl of the final build
arxiv: final
	rm -rf build/arxiv && mkdir -p build/arxiv
	cp -R main.tex preamble.tex claims.tex sections generated figures build/arxiv/
	cp build/main.bbl build/arxiv/
	# arXiv compiles main.tex as it is: switch on the final mode there (no draft note, no pending)
	perl -pi -e 's/^% (\\def\\PaperFinal\{\})/$$1/' build/arxiv/main.tex
	grep -q '^\\def\\PaperFinal{}' build/arxiv/main.tex
	# arXiv publishes the sources: drop comment lines and the text after every unescaped %
	find build/arxiv -name '*.tex' -exec perl -ni -e 'next if /^\s*%/; s/(?<!\\)%.*$$/%/; print' {} +
	! grep -rqE '(^|[^\\])%.' build/arxiv --include='*.tex'
	cd build/arxiv && tar -czf ../arxiv.tar.gz .
	@echo "-> build/arxiv.tar.gz"

clean:
	$(LATEXMK) -C main.tex
	rm -rf build

# Page count of the last build (needs pdfinfo: brew install poppler)
pages:
	@test -f $(PDF) || { echo "$(PDF) not found: run make pdf first"; exit 1; }
	@if command -v pdfinfo >/dev/null 2>&1; then pdfinfo $(PDF) | grep "^Pages"; \
	else echo "pdfinfo not found (brew install poppler)"; fi
