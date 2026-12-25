.PHONY: figures pdf clean

figures:
	uv run --with matplotlib python scripts/generate_figures.py

pdf: main.tex references.bib
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.fdb_latexmk main.fls
