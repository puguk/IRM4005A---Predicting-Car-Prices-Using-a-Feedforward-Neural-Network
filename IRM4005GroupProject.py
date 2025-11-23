import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

df = pd.read_csv("data/car_sales_data.csv")

y = df["Price"].astype(float).values
X = df.drop(columns=["Price"])


num_cols = ["Engine size", "Year of manufacture", "Mileage"]
cat_cols = ["Manufacturer", "Model", "Fuel type"]


pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
])

X = pre.fit_transform(X)


X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)


tr_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                      torch.tensor(y_train, dtype=torch.float32))
tr_dl = DataLoader(tr_ds, batch_size=256, shuffle=True)
va_X = torch.tensor(X_val, dtype=torch.float32)
va_y = torch.tensor(y_val, dtype=torch.float32)
te_X = torch.tensor(X_test, dtype=torch.float32)
te_y = torch.tensor(y_test, dtype=torch.float32)


class FFN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 128),
            nn.ReLU(),          
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),          
            nn.Dropout(0.1),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(1)

device = torch.device("cpu")
model = FFN(X_train.shape[1]).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

best_mae, wait, patience = float("inf"), 0, 5
for epoch in range(50):
    model.train()
    total = 0
    for xb, yb in tr_dl:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        opt.step()
        total += loss.item() * xb.size(0)
    train_mse = total / len(tr_ds)

    model.eval()
    with torch.no_grad():
        pv = model(va_X.to(device)).cpu()
        val_mae = torch.mean(torch.abs(pv - va_y)).item()

    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:3d}  train MSE {train_mse:.4f}  val MAE {val_mae:.4f}")

    if val_mae < best_mae:
        best_mae, best_state, wait = val_mae, {k:v.cpu().clone() for k,v in model.state_dict().items()}, 0
    else:
        wait += 1
        if wait >= patience: break

model.load_state_dict(best_state)

model.eval()
with torch.no_grad():
    preds = model(te_X.to(device)).cpu().numpy().squeeze()

mae = mean_absolute_error(y_test, preds)
mse = mean_squared_error(y_test, preds)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, preds)
print({"MAE": mae, "RMSE": rmse, "R2": r2})


plt.figure()
plt.scatter(y_test, preds, s=10, alpha=0.7)
lo, hi = float(np.min(y_test)), float(np.max(y_test))
plt.plot([lo, hi], [lo, hi])
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Predicted vs Actual Price")
plt.tight_layout()
plt.show()
