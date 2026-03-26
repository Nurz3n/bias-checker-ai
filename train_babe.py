import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "trained_bias_model"

# Load BABE dataset
dataset = load_dataset("mediabiasgroup/BABE")

print(dataset)
print("Available splits:", list(dataset.keys()))

if "train" not in dataset:
    raise ValueError("Expected a train split in the BABE dataset.")

if "test" in dataset:
    eval_split_name = "test"
elif "validation" in dataset:
    eval_split_name = "validation"
else:
    dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)
    eval_split_name = "test"

train_dataset = dataset["train"]
eval_dataset = dataset[eval_split_name]

print("Train size:", len(train_dataset))
print("Eval size:", len(eval_dataset))
print("Columns:", train_dataset.column_names)

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

if TEXT_COLUMN not in train_dataset.column_names:
    for candidate in ["sentence", "content", "article"]:
        if candidate in train_dataset.column_names:
            TEXT_COLUMN = candidate
            break

if LABEL_COLUMN not in train_dataset.column_names:
    for candidate in ["bias", "target", "labels"]:
        if candidate in train_dataset.column_names:
            LABEL_COLUMN = candidate
            break

print("Using text column:", TEXT_COLUMN)
print("Using label column:", LABEL_COLUMN)

# -----------------------------
# Label preprocessing
# -----------------------------
def map_label(example):
    value = example[LABEL_COLUMN]

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"biased", "bias", "1", "yes", "true"}:
            example[LABEL_COLUMN] = 1
        elif normalized in {"non-biased", "non biased", "neutral", "no-bias", "no bias", "0", "no", "false"}:
            example[LABEL_COLUMN] = 0
        else:
            raise ValueError(f"Unexpected string label: {value}")
    else:
        example[LABEL_COLUMN] = int(value)

    return example

train_dataset = train_dataset.map(map_label)
eval_dataset = eval_dataset.map(map_label)

# -----------------------------
# Class distribution / weights
# -----------------------------
train_labels = np.array(train_dataset[LABEL_COLUMN])
class_counts = np.bincount(train_labels, minlength=2)
print("Training label distribution:", class_counts.tolist())

total_count = class_counts.sum()
class_weights = total_count / (len(class_counts) * np.maximum(class_counts, 1))
class_weights = torch.tensor(class_weights, dtype=torch.float)

imbalance_ratio = class_counts.max() / max(class_counts.min(), 1)
use_weighted_loss = imbalance_ratio > 1.2
print("Using weighted loss:", use_weighted_loss)
print("Class weights:", class_weights.tolist())

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(batch):
    return tokenizer(
        batch[TEXT_COLUMN],
        truncation=True,
        padding=True,
        max_length=256
    )

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_eval = eval_dataset.map(tokenize_function, batched=True)

columns_to_keep = ["input_ids", "attention_mask", LABEL_COLUMN]
if "token_type_ids" in tokenized_train.column_names:
    columns_to_keep.append("token_type_ids")

tokenized_train = tokenized_train.remove_columns(
    [c for c in tokenized_train.column_names if c not in columns_to_keep]
)
tokenized_eval = tokenized_eval.remove_columns(
    [c for c in tokenized_eval.column_names if c not in columns_to_keep]
)

if LABEL_COLUMN != "labels":
    tokenized_train = tokenized_train.rename_column(LABEL_COLUMN, "labels")
    tokenized_eval = tokenized_eval.rename_column(LABEL_COLUMN, "labels")

tokenized_train.set_format("torch")
tokenized_eval.set_format("torch")

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

id2label = {
    0: "neutral",
    1: "biased"
}
label2id = {
    "neutral": 0,
    "biased": 1
}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label=id2label,
    label2id=label2id
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    accuracy = accuracy_score(labels, preds)
    cm = confusion_matrix(labels, preds)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm.tolist()
    }

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    save_total_limit=2,
    seed=42
)

class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, use_weighted_loss=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.use_weighted_loss = use_weighted_loss

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self.use_weighted_loss and self.class_weights is not None:
            loss_fct = torch.nn.CrossEntropyLoss(
                weight=self.class_weights.to(logits.device)
            )
        else:
            loss_fct = torch.nn.CrossEntropyLoss()

        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    class_weights=class_weights,
    use_weighted_loss=use_weighted_loss
)

trainer.train()

metrics = trainer.evaluate()
print("\nFinal Evaluation Metrics:")
for k, v in metrics.items():
    print(f"{k}: {v}")