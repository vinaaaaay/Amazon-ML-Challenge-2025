# Imports
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Use only one gpu 
print("Using GPU 0")

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, TrainingArguments, Trainer, TrainerCallback
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Load Data
train = pd.read_csv("student_resource/dataset/train.csv")
test = pd.read_csv("student_resource/dataset/test.csv")

X_train, X_val, y_train, y_val = train_test_split(
    train[["catalog_content"]],
    train["price"],
    test_size=0.1,
    random_state=42
)

X_test = test[["catalog_content"]]
test_ids = test["sample_id"]

# Dataset Class
class PriceDataset(Dataset):
    def __init__(self, texts, labels=None, tokenizer=None, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts.iloc[idx])
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        item = {k: v.squeeze() for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels.iloc[idx], dtype=torch.float)
        return item

# Model Class (With a Deeper regression head)
class PriceRegressor(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased"):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        
        # Deeper regression head
        self.regressor = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]
        preds = self.regressor(pooled).squeeze(-1)
        loss = None
        if labels is not None:
            eps = 1e-8
            smape = 100 * torch.mean(
                2 * torch.abs(preds - labels) / (torch.abs(preds) + torch.abs(labels) + eps)
            )
            loss = smape
        return {"loss": loss, "logits": preds}

# Tokenizer & Datasets
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_ds = PriceDataset(X_train["catalog_content"], y_train, tokenizer)
val_ds = PriceDataset(X_val["catalog_content"], y_val, tokenizer)
test_ds = PriceDataset(X_test["catalog_content"], labels=None, tokenizer=tokenizer)

# SMAPE Callback
class SMAPESaverCallback(TrainerCallback):
    def __init__(self, val_dataset, test_dataset, tokenizer, test_ids, device):
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.tokenizer = tokenizer
        self.test_ids = test_ids
        self.device = device

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        if int(state.epoch) % 2 != 0:
            return

        # Validation predictions
        val_loader = DataLoader(self.val_dataset, batch_size=16, shuffle=False)
        all_preds, all_labels = [], []

        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = outputs["logits"]

                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        eps = 1e-8
        smape_val = 100 * np.mean(2 * np.abs(all_preds - all_labels) / (np.abs(all_preds) + np.abs(all_labels) + eps))
        print(f"Epoch {state.epoch:.0f} SMAPE on validation set: {smape_val:.4f}")

        # Test predictions
        test_loader = DataLoader(self.test_dataset, batch_size=16, shuffle=False)
        test_preds = []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = outputs["logits"].detach().cpu().numpy()
                test_preds.extend(preds)

        pred_prices = np.array(test_preds).flatten()

        # Save submission
        os.makedirs("submissions", exist_ok=True)
        submission = pd.DataFrame({
            "sample_id": self.test_ids,
            "price": pred_prices
        })
        submission.to_csv(f"submissions/submission_epoch{int(state.epoch)+1000}_smape{smape_val:.4f}.csv", index=False)
        print(f"Saved submission for epoch {int(state.epoch)}")

# Training Arguments
args = TrainingArguments(
    output_dir="./price_model",
    num_train_epochs=300,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs",
    logging_steps=50,
    save_total_limit=5,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=torch.cuda.is_available(),
)

# Trainer & Train
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PriceRegressor(MODEL_NAME).to(device)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    callbacks=[SMAPESaverCallback(val_ds, test_ds, tokenizer, test_ids, device)]
)

trainer.train()  