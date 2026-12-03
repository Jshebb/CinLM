# Artigo Técnico — CinLM (IEEEtran)

Este diretório contém o manuscrito completo em formato **IEEEtran (conference)** e os scripts reprodutíveis de geração das 11 figuras baseadas exclusivamente em logs experimentais reais.

## Arquivos
- [`cinlm_ieee_preliminary.tex`](cinlm_ieee_preliminary.tex): manuscrito completo em PT-BR (com *abstract* em inglês), tabelas e **todas as 11 figuras em TikZ/pgfplots nativo** (compila direto no Overleaf sem precisar subir arquivos externos de imagem).
- [`generate_figures.py`](generate_figures.py): gera versões vetoriais independentes (`PDF` + `PNG` em `paper/figs/`) de todas as 11 figuras via `matplotlib` (com fallback automático para SVG puro caso `matplotlib` não esteja disponível).
- [`generate_figures_svg.py`](generate_figures_svg.py): gerador vetorial `SVG` zero-dependências para as Figuras 8–11.
- `figs/`: figuras pré-geradas prontas para visualização no GitHub ou inclusão externa.

## Como compilar o PDF
- **Overleaf (recomendado):** faça upload apenas de `cinlm_ieee_preliminary.tex` e compile com **pdfLaTeX** (TeX Live 2023+ com `pgfplots`, `tikz`, `booktabs`, `adjustbox`, `babel`). Todos os caracteres estão em Latin-1/ASCII seguro.
- **Localmente (TeX Live / MiKTeX):**
  ```bash
  cd paper
  pdflatex cinlm_ieee_preliminary.tex
  pdflatex cinlm_ieee_preliminary.tex
  ```

## Como regenerar as figuras
```bash
python paper/generate_figures.py
```
