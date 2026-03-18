# ML Challenge 2025: Smart Product Pricing Solution Template

**Team Name:** IISc team 

**Team Members:** Saksham Maitri, Subhadeep Sing, Vinay, Kanthala Sai Sandesh Reddy

**Submission Date:** 13/10/25

---

## 1. Executive Summary

We developed a deep learning based solution using a fine-tuned DistilBERT model to predict prices solely from textual product descriptions (catalog_content). Our approach uses a transformer-based language understanding model with a custom regression head optimized directly for SMAPE loss function. Although the product images were available and given, we focused on text-only modelling due the richness of information in the concatenated title, description and pack quantity fields and computational contraints. This yielded a strong baseline with competitive SMAPE performance. 

---

## 2. Methodology Overview

### 2.1 Problem Analysis

The core challenge is to predict continuous product prices from multimodal inputs (text + image), where pricing depends on brand, specifications, quantity, and market positioning. 
We performed exploratary data analysis on the training dataset to understand the structure of product descriptions, pricing behaviour and potential modelling changes.

**Key Observations**:
1) Data Completeness & Uniqueness:

    No missing values in catalog_content, image_link, or price —> ensuring robust training.

    Zero duplicate sample_id entries; however, 100 duplicate catalog_content entries suggest some products are listed multiple times with identical descriptions. We retained all for training to capture real-world redundancy.

    2,712 duplicate image_link entries indicate shared images across products —> a signal that visual features may be less discriminative than text.

2) Price Distribution is Highly Skewed:

    Mean price: $23.65, Median: $14.00, Max: $2,796.00 —> confirming extreme right-skewness.

    99.9th percentile = $322.12; only 17 items exceed $500, including luxury goods like caviar ($1,280) and bulk protein kits ($1,188).

    The linear scale histogram shows a massive spike near $0–$10, while the log scale plot reveals a more Gaussian like shape -> suggesting log-transformed prices or SMAPE-optimized loss is essential to handle scale variance.

3) Textual Signals Are Rich and Structured:

    Sample entries confirm that catalog_content contains:

        Brand names (Log Cabin, Walden Farms, Amoretti) — often correlated with premium pricing.

        Quantities (Value: 304.8, Unit: Fl Oz) — directly influencing price per unit.

    Marketing keywords (Sugar-Free, Keto-Friendly, Premium, Organic) — acting as implicit price multipliers.

    Redundancy (e.g., repeated bullet points in description) — handled well by transformer models via attention mechanisms.

4) No Non-Positive Prices:

    All prices > $0.13 — eliminating the need for special handling of zero/negative values.

These insights guided our modeling strategy: we focused on text-only prediction using DistilBERT, optimized for SMAPE to mitigate skew, and avoided image features due to high duplication and computational cost. The structured nature of catalog_content proved sufficient for strong predictive performance.

### 2.2 Solution Strategy

We adopted a text first, metric aligned deep learning strategy to predict prices using only the ```catalog_content``` field. Given the richness of structured textual signals and high image duplication, we prioritized efficiency over multimodal complexity. We have chosen the ```test_out.csv``` which has the least val score. 

**Approach Type**: Single Model (Text-only)

**Core Innovation**: End-to-end training with SMAPE as the loss function, directly optimizing for the competition metric instead of losses like MSE or RMSE.

---

## 3. Model Architecture

### 3.1 Architecture Overview
Our pipeline uses a pre-trained transformer encoder followed by a custom regression head:

```text
Model: PriceRegressor (DistilBERT + MLP Head)
├── Input: catalog_content (str)
│
├── Tokenizer: distilbert-base-uncased
│   ├── max_length = 256
│   ├── truncation = True
│   └── padding = "max_length"
│
├── Encoder: DistilBERT
│   ├── backbone: AutoModel.from_pretrained("distilbert-base-uncased")
│   └── output: last_hidden_state → [CLS] token (768-dim)
│
├── Regression Head: MLP (3 layers)
│   ├── Layer 1: Linear(768 → 512) + ReLU + Dropout(0.2)
│   ├── Layer 2: Linear(512 → 128) + ReLU + Dropout(0.1)
│   └── Layer 3: Linear(128 → 1) → scalar price
│
├── Loss: SMAPE (custom)
│   └── Formula: 100 * mean(2 * |pred - true| / (|pred| + |true| + 1e-8))
│
├── Training: Hugging Face Trainer
│   ├── epochs = 300
│   ├── batch_size = 16
│   ├── lr = 2e-5
│   └── eval_strategy = "epoch"
│
└── Output: predicted_price (float) → saved to test_out.csv
```


### 3.2 Model Components

**Text Processing Pipeline:**
- Preprocessing steps: Cast to string; no cleaning or external parsing (to avoid leakage).
- Model type: distill-bert-uncased (lightweight BERT variant)
- Key Parameters: Max length = 256, batch size = 16, learning rate = 2e-5 

**Image Processing Pipeline:**
- Not Used. High image duplicates (2,712 duplicates) and computational constraints led us to focus solely on text, which captures relevant info such as brand, quantity and attributes effectively.


---


## 4. Model Performance

### 4.1 Validation Results
- **SMAPE Score:** 43.3227
- **Other Metrics:** None. We have done training with SMAPE as the loss function, directly optimizing for the competition metric instead of losses like MSE or RMSE.
- **Post_Processing:** To further align our predictions with the true price distribution and address systematic overprediction on low-priced items, we applied a zero-compute, post-hoc quantile mapping technique to our raw model outputs. Relevant code can be found in ```quantile.py```.


## 5. Conclusion

Our DistilBERT-based regressor, trained directly on SMAPE loss, achieves strong performance using only textual product descriptions demonstrating that structured catalog content contains sufficient signal for accurate pricing. The approach is efficient, compliant, and avoids reliance on noisy or redundant image data.

---

## Appendix

### A. Code artefacts

Link: https://drive.google.com/drive/folders/1sgeaVE_XZnAXPRVk9fw3FSlj_sFo7Wam?usp=sharing 

### B. Additional Results

#### Price Distribution Visualization

The training set price distribution is highly skewed. Below are histograms showing:

- **Left**: Linear scale → massive spike near $0–$10
- **Right**: Log scale (`log(1 + price)`) → more Gaussian-like shape, useful for modeling

![Price Distribution](assets/data.png)

> *Image generated from training data. Used to justify SMAPE loss and log-aware modeling.*

#### Experimental Approaches 

We explored several alternatives before finalizing our approach:

1. **Multi-modal XGBoost**  
   Combined text (DistilBERT), image (ResNet), and TF-IDF features → SMAPE ~50% (too high).

2. **Large Vision-Language Models**  
   Tested CLIP/VL models for joint encoding — failed due to GPU memory limits.

3. **Image-to-Text Augmentation**  
   Generated descriptions from images using VLMs — output was noisy and hurt performance.

Final choice -> (text-only DistilBERT + SMAPE loss) achieved **43.3227% SMAPE** — simple and effective.

---
