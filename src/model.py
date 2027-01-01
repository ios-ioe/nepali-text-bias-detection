
"""Building and training one transformer (linear probe, full fine-tuning or LoRA)."""

import shutil

import numpy as np
import torch

from datasets import Dataset
from sklearn.metrics import f1_score

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common import LABELS


class WeightedTrainer(Trainer):

    def __init__(self, *args, pos_weight, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):

        inputs = dict(inputs)
        labels = inputs.pop("labels")

        outputs = model(**inputs)

        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            outputs.logits,
            labels.float(),
            pos_weight=self.pos_weight.to(outputs.logits.device)
        )

        return (loss, outputs) if return_outputs else loss

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only,
        ignore_keys=None
    ):

        inputs = self._prepare_inputs(dict(inputs))
        labels = inputs.pop("labels").float()

        model.eval()

        with torch.no_grad():
            logits = model(**inputs).logits

        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            labels
        )

        return (
            (loss, None, None)
            if prediction_loss_only
            else (loss, logits, labels)
        )


def build_model(cfg, dropout):

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"],
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
        hidden_dropout_prob=dropout,
        attention_probs_dropout_prob=dropout
    ).float()

    if cfg["method"] == "linear":

        for p in model.base_model.parameters():
            p.requires_grad = False

    elif cfg["method"] == "lora":

        from peft import LoraConfig, TaskType, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=0.1
            )
        )

    elif cfg["method"] != "full":

        raise ValueError(f"Unknown method: {cfg['method']}")

    return model


class Run:
    """Train once; then predict probabilities for any list of texts."""

    def __init__(
        self,
        cfg,
        params,
        seed,
        train_texts,
        train_y,
        val_texts,
        val_y,
        work_dir
    ):

        set_seed(seed)

        self.max_length = cfg["max_length"]

        self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"])

        model = build_model(cfg, params["dropout"])

        self.trainable = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        pos = train_y.sum(0)

        weight = np.clip(
            (len(train_y) - pos) / np.maximum(pos, 1),
            1,
            10
        )

        steps = (
            int(np.ceil(len(train_y) / params["batch"]))
            * cfg["max_epochs"]
        )

        args = TrainingArguments(
            str(work_dir),
            learning_rate=params["lr"],
            weight_decay=params["weight_decay"],
            warmup_steps=int(params["warmup"] * steps),
            num_train_epochs=cfg["max_epochs"],
            per_device_train_batch_size=params["batch"],
            per_device_eval_batch_size=32,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            save_total_limit=1,
            save_only_model=True,
            label_names=["labels"],
            seed=seed,
            report_to="none",
            disable_tqdm=True
        )

        def metrics(p):

            return {
                "macro_f1": f1_score(
                    p.label_ids,
                    p.predictions >= 0,
                    average="macro",
                    zero_division=0
                )
            }

        self.trainer = WeightedTrainer(
            model=model,
            args=args,
            pos_weight=torch.tensor(
                weight,
                dtype=torch.float32
            ),
            train_dataset=self._dataset(train_texts, train_y),
            eval_dataset=self._dataset(val_texts, val_y),
            data_collator=DataCollatorWithPadding(self.tokenizer),
            compute_metrics=metrics,
            callbacks=[
                EarlyStoppingCallback(cfg["patience"])
            ]
        )

        self.trainer.train()

        self.history = self.trainer.state.log_history

        self.best_score = max(
            h["eval_macro_f1"]
            for h in self.history
            if "eval_macro_f1" in h
        )

        shutil.rmtree(work_dir, ignore_errors=True)

    def _dataset(self, texts, y):

        data = Dataset.from_dict({
            "text": [str(t) for t in texts],
            "labels": np.asarray(y).tolist()
        })

        return data.map(
            lambda b: self.tokenizer(
                b["text"],
                truncation=True,
                max_length=self.max_length
            ),
            batched=True,
            remove_columns=["text"]
        )

    def predict(self, texts):

        if len(texts) == 0:
            return np.zeros((0, len(LABELS)))

        data = self._dataset(
            texts,
            np.zeros(
                (len(texts), len(LABELS)),
                dtype=np.float32
            )
        )

        logits = self.trainer.predict(data).predictions

        return 1 / (1 + np.exp(-logits))
