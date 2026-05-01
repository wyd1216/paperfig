# Classification Input Standard

The standard classification input supports `predictions.csv` and `predictions.parquet`.
Both formats use the **exact same schema**. Format differences live only inside
the input loading layer.

After loading, predictions are converted into a standardized `pandas.DataFrame`.
All downstream modules (metrics, plotting, analysis, export) depend only on this
DataFrame schema and must not read raw files or paths.

Each row = one sample prediction from one model / run / split.

## Required columns

| Column      | Type   | Notes                                            |
|-------------|--------|--------------------------------------------------|
| `sample_id` | string | Unique sample identifier within the file         |
| `split`     | string | One of `train`, `val`, `test`, `external_test`   |
| `y_true`    | int    | Ground-truth class index, starting from 0        |
| `y_pred`    | int    | Predicted class index, starting from 0           |
| `prob_{i}`  | float  | Predicted probability for class `i`, in `[0, 1]` |

At least two `prob_*` columns are required. For an `n`-class task, every class
`0..n-1` must have a `prob_i` column. For each row, `prob_*` values should sum
to ~1 (tolerance 1e-3); the loader warns but does not fail otherwise.

## Recommended optional columns

`dataset_name`, `experiment_id`, `run_id`, `model_name`, `model_version`,
`fold`, `threshold`.

## Medical imaging optional columns

`patient_id`, `study_id`, `image_id`, `center_id`, `modality`.

## Schema rules

1. `y_true` and `y_pred` are integer class indices starting at 0.
2. Probability columns follow the pattern `prob_{class_index}`, contiguous from 0.
3. For binary tasks, `prob_1` is the positive-class probability by default
   unless `metadata.yaml` overrides via `positive_class`.
4. Class names, positive class, task type, and `n_classes` are **not** stored
   in the predictions file. They live in `metadata.yaml`.
5. The predictions file must not contain plotting styles, figure titles,
   colors, model hyperparameters, training logs, or full clinical variables.

## metadata.yaml (sibling to predictions file)

```yaml
task_type: binary           # binary | multiclass
n_classes: 2
class_names: ["stable", "unstable"]
positive_class: 1            # index into class_names, binary only
default_threshold: 0.5       # optional
dataset_name: "plaque_2cls"
notes: "Free-text notes about the experiment."
```

## Internal architecture

- `io` layer: `load_predictions(path) -> pd.DataFrame` for `.csv` / `.parquet`.
- `schema` layer: `validate_predictions(df, metadata)` raises clear errors for
  missing columns, non-integer labels, invalid probabilities, or class-count
  mismatch.
- Internal representation: standardized `pandas.DataFrame`.
- `metrics` layer: consumes DataFrame only.
- `plots` layer: consumes DataFrame only, returns `(fig, ax)`.
- `export` layer: persists figures or reports.

## Minimal binary example

```csv
sample_id,split,y_true,y_pred,prob_0,prob_1
case_001,test,0,0,0.91,0.09
case_002,test,1,1,0.12,0.88
case_003,test,1,0,0.67,0.33
```
