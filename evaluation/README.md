# Labeled Evaluation Set

Use `labeled_queries.csv` to tune and compare retrieval behavior.

Start by copying `labeled_queries_template.csv` to `labeled_queries.csv`, then add one row per test query.

Required columns:

- `query_id`: stable identifier for the test case.
- `incident_text`: the query text.
- `relevant_inc_ids`: pipe-separated historical `inc_id` values considered relevant.

Optional columns:

- Any structured similarity field, such as `explosive_type`, `target`, `state`, or casualty counts.
- Any hard filter field, such as `filter_state`, `filter_incident_type`, or `filter_date_from`.
- `top_k`: result count for that query. Defaults to 10.

Run:

```bash
python3 scripts/evaluate_retrieval.py
```
