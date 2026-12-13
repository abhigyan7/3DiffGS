from pathlib import Path

import pandas as pd
import tyro

from rwd.utils.eval_table import process_results_from_df

pd.set_option("display.precision", 3)
pd.set_option('display.float_format', lambda x: '%.3f' % x)

def get_results_df(df_paths: list[Path]) -> pd.DataFrame:
    full_df = []
    for df_path in df_paths:
        df = pd.read_csv(df_path, index_col=0)
        full_df.append(df)
    full_df = pd.concat(full_df)
    return full_df


@tyro.cli
def main(m1: list[Path], m2: list[Path]):

    m1_df = get_results_df(m1)
    m2_df = get_results_df(m2)

    merged_df = pd.merge(
        m1_df,
        m2_df,
        on=["timestep", "num_images", "category", "scene", "sample_num", "split"],
        suffixes=("_m1", "_m2"),
        validate='one_to_one',
    )

    merged_df["r_accuracy"] = merged_df["r_accuracy_m1"] - merged_df["r_accuracy_m2"]
    merged_df["cc_accuracy"] = merged_df["cc_accuracy_m1"] - merged_df["cc_accuracy_m2"]
    # merged_df["_psnr"] = merged_df["psnr_m1"] - merged_df["psnr_m2"]
    # merged_df["_lpips"] = merged_df["lpips_m1"] - merged_df["lpips_m2"]

    glo, percat, full = process_results_from_df(merged_df)
    print(percat.to_string())
    print(glo.to_string())
    print(percat.groupby('category').mean().to_string())

    # print(
    #     "Worst category has rot error of"
    #     f" +{percat['r_accuracy'].groupby('category').mean().max()}"
    #     " and trans of "
    #     f"+{percat['cc_accuracy'].groupby('category').mean().max()}"
    # )

    # percat_sort_by_ccacc = percat.sort_values(by="cc_accuracy", ascending=False)
    # print()
    # print()
    # print("-----------------------------")
    # print("Worst cc acc")
    # print(percat_sort_by_ccacc[:30].to_string())

    # percat_sort_by_racc = percat.sort_values(by="r_accuracy", ascending=False)
    # print("Worst r acc")
    # print(percat_sort_by_racc[:30].to_string())

    bowl = merged_df.copy()
    bowl = bowl[bowl["category"] == "keyboard"]
    # bowl = bowl[bowl["category"] != "remote"]
    # bowl = bowl[bowl["category"] != "frisbee"]
    # bowl = bowl[bowl["category"] != "sandwich"]
    # bowl = bowl[bowl["category"] != "skateboard"]
    # bowl = bowl[bowl["category"] != "hotdog"]
    # bowl = bowl[bowl["category"] != "ball"]
    # bowl = bowl[bowl["category"] != "kite"]
    # bowl = bowl[bowl["category"] != "couch"]
    # bowl = bowl[bowl["_psnr"] < 3]
    # bowl = bowl[bowl["_lpips"] < -0.1]
    bowl = bowl.drop(['timestep', 'split'], axis=1)
    bowl = bowl[bowl["sample_num"] == 1]
    bowl = bowl[bowl["num_images"] == 4]
    # bowl = bowl[bowl['scene'] == '574_84238_166324']
    bowl = bowl.sort_values("psnr", ascending=False)
    # bowl = bowl.sort_values("_psnr", ascending=True)
    # bowl = bowl.sort_values("cd", ascending=True)
    # bowl = bowl.sort_values(["_psnr", "r_accuracy_m1", "r_accuracy_m2"], ascending=[False, True, False])
    print(bowl[:50].to_string())
    print(len(bowl))
