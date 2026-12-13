from pathlib import Path

import pandas as pd
import tyro

from rwd.utils.eval_table import process_results_from_df


def get_results_df(df_paths: list[Path]) -> pd.DataFrame:
    full_df = []
    for df_path in df_paths:
        df = pd.read_csv(df_path, index_col=0)
        full_df.append(df)
    full_df = pd.concat(full_df)
    return full_df


@tyro.cli
def main(m1: list[Path]):

    merged_df = get_results_df(m1)

    glo, percat, full = process_results_from_df(merged_df)
    print(percat.to_string())
    print(glo.to_string())
    print(
        "Worst category has rot error of"
        f" +{percat['r_accuracy'].groupby('category').mean().min()}"
        " and trans of "
        f"+{percat['cc_accuracy'].groupby('category').mean().min()}"
    )

    percat_sort_by_racc = percat.sort_values(by="r_accuracy", ascending=False)
    print("Worst r acc")
    print(percat_sort_by_racc.to_string())

    percat_sort_by_ccacc = percat.sort_values(by="cd", ascending=True)
    print()
    print()
    print("-----------------------------")
    print("Worst cc acc")
    print(percat_sort_by_ccacc.to_string())
