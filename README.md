# 📊 AI Analytics Copilot

Ask questions about your data in plain English. The Copilot writes the SQL, runs it **safely**, charts the result and explains it in a few sentences, like a junior analyst who answers in seconds.

> *"Which region has the highest total sales?"* → SQL → table + bar chart → "The West region leads with ..."

## Why it's more than a ChatGPT wrapper

| Feature | What it does |
|---|---|
| **Schema grounding** | Reads your table and shows the model real column names, types, value examples and ranges, so it doesn't invent columns. |
| **Read-only SQL guard** | Every generated query is untrusted: only a single `SELECT`/`WITH` is allowed (no writes, DDL, comments or multiple statements), a row cap is added, and the database is opened in read-only mode as a second layer. |
| **Self-correction loop** | If the query errors, the database error is fed back to the model for a fix (up to 2 retries). |
| **Conversation memory** | Follow-ups like *"now only the West region"* work. |
| **Auto charts + insights** | Line chart for time series, bar chart for categories, plus a 2-3 sentence plain-English summary restricted to numbers in the result. |
| **Accuracy benchmark** | 20 business questions with hand-written "golden" SQL; the benchmark scores generated results against them, so accuracy is measured, not claimed. |

## Architecture

```
Question -> [schema + history prompt] -> LLM -> SQL -> Guard (validate, row cap)
          -> read-only SQLite -> result table -> (error? feed back to LLM, retry)
          -> chart suggestion + LLM insight -> Streamlit UI
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Paste an API key in the sidebar (or set `OPENAI_API_KEY` / `GEMINI_API_KEY`). Gemini offers a free API tier; pick it in the provider dropdown. Model names change over time, so edit the Model box if a default is retired.

Upload your own CSV, or use the built-in sample retail dataset (`python make_sample_data.py` regenerates it).

## Measure accuracy

```bash
python -m benchmark.run_benchmark --provider openai      # or gemini
```

Prints accuracy and writes `benchmark/results.csv` (each question, pass/fail, SQL used). **Put the number you actually get on your CV.**

## Tests (no API key needed)

```bash
python -m unittest discover -s tests -v
```

18 tests cover the SQL guard (injection / write attempts), read-only enforcement, self-correction, follow-up context, chart choice and the benchmark scorer, all using a scripted fake LLM.

## Limitations (be upfront about these in interviews)

- Single table per upload; no multi-table joins yet.
- Accuracy depends on the model and on how clear the column names are.
- The insight text is model-written: it is instructed to use only numbers in the result, but always check it against the table.

## Ideas to extend

Multi-table joins with a schema graph · saving favourite questions · deploying free on Streamlit Community Cloud · a Databricks / Spark SQL backend.

**Tech:** Python · SQL (SQLite) · pandas · OpenAI API (or Gemini) · Streamlit · Plotly · unittest
<img width="3806" height="1809" alt="image" src="https://github.com/user-attachments/assets/50ad0d53-7157-41ef-bfa3-8c576ca7ff58" />
