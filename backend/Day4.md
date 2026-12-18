# Day 4: Data Preprocessing
- Added `backend/preprocess.py`
- Keeps numeric columns, removes duplicates, fills missing values with the median
- 80/20 train-test split
- Min-max normalisation fitted on training data only
- Added `GET /data/preprocess` endpoint

Next: build the baseline PINN model in PyTorch.
