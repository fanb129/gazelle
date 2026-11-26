.PHONY: pdf preview

pdf:
	mkdir -p _build
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=_build main.tex
	cp _build/main.pdf main.pdf

preview: pdf
	pdftoppm -r 150 -png main.pdf _build/page
