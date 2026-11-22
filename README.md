# Learned Bloom Filters for Malicious URL Blacklists

Semester project for the course:
Tópicos en Manejo de Grandes Volúmenes de Datos
Universidad de Concepción - 2026

## Objective

Compare a traditional Bloom Filter and a Learned Bloom Filter
for representing a known blacklist of malicious URLs.

The comparison focuses on:
- False Positive Rate (FPR)
- Memory usage
- Query latency

## Dataset

ISCX-URL2016 - Canadian Institute for Cybersecurity

https://www.unb.ca/cic/datasets/url-2016.html

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Installation (Windows)

Create a virtual environment:

    py -m venv .venv

Activate it:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

## Project organization

- src/: Python implementations
- notebooks/: Data exploration and experiments
- data/: Dataset
- results/: Experimental results
- plots/: Generated figures
- config.py: Experimental parameters

## References

- Mitzenmacher (2018): A Model for Learned Bloom Filters
  and Optimizing by Sandwiching.
- Kraska et al. (2018): The Case for Learned Index Structures.