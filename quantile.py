import pandas as pd
import numpy as np

# Load your submission
sub = pd.read_csv('test_out_initial.csv')  # current predictions

# Load training data to get true price distribution
train = pd.read_csv('student_resource/dataset/train.csv')
train_prices = train['price'].values

# Sort both
pred_sorted = np.sort(sub['price'].values)
train_sorted = np.sort(train_prices)

# Create mapping: for each predicted price, find its rank, then assign training price at that rank
# This is quantile matching
ranks = np.searchsorted(pred_sorted, sub['price'].values, side='left')
adjusted_prices = train_sorted[ranks]

# Clip to reasonable range 
adjusted_prices = np.clip(adjusted_prices, 0.01, 500.0)

# Save
sub['price'] = adjusted_prices
sub.to_csv('test_out.csv', index=False)