import json
import warnings

import pandas as pd
import plotly.express as px
from langchain_core.tools import tool
from google.cloud import bigquery
from src.config import GOOGLE_CLOUD_PROJECT

warnings.filterwarnings("ignore", message="Your application has authenticated using end user credentials")

PUBLIC_PROJECT = "bigquery-public-data"


def _get_bq_client() -> bigquery.Client:
    return bigquery.Client(project=GOOGLE_CLOUD_PROJECT)


@tool
def list_datasets() -> str:
    """List all available BigQuery datasets in the public data project."""
    client = _get_bq_client()
    datasets = list(client.list_datasets(PUBLIC_PROJECT))
    if not datasets:
        return f"No datasets found in project {PUBLIC_PROJECT}."
    return f"Available datasets in '{PUBLIC_PROJECT}':\n" + "\n".join(f"  - {ds.dataset_id}" for ds in datasets)


@tool
def list_tables(dataset_id: str) -> str:
    """List all tables in a BigQuery public dataset with schema info."""
    client = _get_bq_client()
    dataset_ref = f"{PUBLIC_PROJECT}.{dataset_id}"
    tables = list(client.list_tables(dataset_ref))
    if not tables:
        return f"No tables found in dataset '{dataset_ref}'."
    lines = []
    for t in tables:
        full_table = client.get_table(t.reference)
        lines.append(
            f"  - {t.table_id} ({t.table_type}, {full_table.num_rows:,} rows, "
            f"columns: {[f.name for f in full_table.schema]})"
        )
    return f"Tables in '{dataset_ref}':\n" + "\n".join(lines)


@tool
def run_sql_query(sql: str) -> str:
    """Execute a read-only SQL query against BigQuery. Use fully qualified table names."""
    sql_stripped = sql.strip()
    if ";" in sql_stripped:
        return "Error: Multi-statement queries are not allowed."
    sql_upper = sql_stripped.upper()
    for forbidden in ("DELETE", "UPDATE", "INSERT", "DROP", "CREATE", "ALTER", "TRUNCATE"):
        if forbidden in sql_upper:
            return f"Error: {forbidden} statements are not allowed. This tool is read-only."
    client = _get_bq_client()
    try:
        df = client.query(sql).to_dataframe()
    except Exception as e:
        return f"BigQuery error: {type(e).__name__}: {e}"
    total_rows = len(df)
    if total_rows == 0:
        return "Query returned 0 rows."
    head = df.head(50)
    try:
        preview = head.to_markdown(index=False)
    except (ValueError, TypeError):
        preview = head.to_string(index=False)
    result = f"Query returned {total_rows} rows. Showing first {min(50, total_rows)}:\n\n{preview}"
    if total_rows > 50:
        result += f"\n\n... ({total_rows - 50} more rows not shown)"
    return result


@tool
def create_chart(chart_type: str, chart_title: str, x_column: str, y_column: str, data_json: str) -> str:
    """Create a Plotly chart. chart_type: bar/line/scatter/pie. data_json: JSON list of records."""
    try:
        df = pd.DataFrame(json.loads(data_json))
    except Exception as e:
        return f"Error parsing data: {e}"
    chart_functions = {"bar": px.bar, "line": px.line, "scatter": px.scatter, "pie": px.pie}
    fn = chart_functions.get(chart_type.lower())
    if fn is None:
        return f"Unsupported chart type '{chart_type}'. Use: bar, line, scatter, pie."
    try:
        if chart_type.lower() == "pie":
            fig = fn(df, names=x_column, values=y_column, title=chart_title)
        else:
            fig = fn(df, x=x_column, y=y_column, title=chart_title)
        return fig.to_json()
    except Exception as e:
        return f"Error creating chart: {e}"


TOOLS = [list_datasets, list_tables, run_sql_query, create_chart]
