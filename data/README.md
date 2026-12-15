# Dataset UCI
The canonical `credit_card_clients.csv` was generated on 15 December 2026 from the official UCI download by `prepare_data.py`. It contains 30,000 rows and 25 columns, with no missing values. SHA-256: `8c05bc24646b74bec483f240be19bd21483170f029c5a7e30c6553a8ab452e91`. No substitute or synthetic rows are bundled.

From the repository root: `python prepare_data.py` (official UCI download). Alternatively download https://archive.ics.uci.edu/static/public/350/default%2Bof%2Bcredit%2Bcard%2Bclients.zip and run `python prepare_data.py --source "path/to/download.zip"`. The output is `data/credit_card_clients.csv`.

Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. CC BY 4.0. Renaming of target and sorting by ID only.
