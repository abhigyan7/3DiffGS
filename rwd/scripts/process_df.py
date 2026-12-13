import sys

sys.path.append(".")
from pathlib import Path

import pandas as pd
import tyro

from rwd.utils.eval_table import process_results_from_df


@tyro.cli
def main(df_paths: list[Path]):
    full_df = []
    for df_path in df_paths:
        df = pd.read_csv(df_path, index_col=0)
        full_df.append(df)
    full_df = pd.concat(full_df)
    global_table, percat, _ = process_results_from_df(full_df)
    print(f"{global_table=}")
