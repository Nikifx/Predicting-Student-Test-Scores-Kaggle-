# Models

CatBoost:
- Uses CatBoostRegressor with automatic handling of categorical columns.
- Simple CV with KFold.

Neural Network:
- Embeddings for each categorical column, concatenated with standardized numeric features.
- MLP with BatchNorm and Dropout.
- Trains with MSELoss and reports RMSE.

Notes:
- If you use GPU, torch must be installed with CUDA support. Otherwise CPU training is used.
