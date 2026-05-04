# Datasets

Datasets are not included in this repository due to file size.
Download from Google Drive and place in this folder before running ingestion.

## Download All

[Download All — Google Drive Folder](https://drive.google.com/drive/folders/1BbpwPV3Y6UmLR_txUGmVj555V1PXbX5A?usp=sharing)

## Individual Files

### 1. Real Estate USA — 99,999 listings
- File: real_estate_100k.xlsx
- [Download](https://docs.google.com/spreadsheets/d/1CWLKNNedgE4fz-7BgX76NkQxn5iKL5DF/edit?usp=sharing)
- Used by: EstateAI (port 8000)

### 2. Pakistan E-Commerce — 100,000 orders
- File: Pakistan_Ecommerce_100k.csv
- [Download](https://drive.google.com/file/d/1dOCPC4GNLJPgxwMAbIZmIYZDtq6415ZD/view?usp=sharing)
- Used by: BazarPK (port 8001)

### 3. arXiv Research Papers — 100,000 papers
- File: arxiv_100k_enriched.csv
- [Download](https://drive.google.com/file/d/10kg-CJFqbwKYWRwPTt35rqju9uGXoWXb/view?usp=sharing)
- Used by: ScholarAI (port 8002)
- Note: This is a processed version with Year column extracted. Use this exact file.

## After Downloading

Place all 3 files in backend/datasets/ then run:

    cd backend
    python ingest_realestate.py
    python ingest_ecommerce.py
    python ingest_arxiv.py
