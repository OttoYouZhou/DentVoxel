import os
import re
import warnings

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm



TEST_ROOT = "DentVoxelStatistics/Test"

GT_FOLDER = os.path.join(TEST_ROOT, "GroundTruth")

MODEL_CONFIG = {
    "nnUNet": {
        "pred_folder": os.path.join(TEST_ROOT, "Test_DentVoxel_nnUNet"),
        "suffix": "NN",
    },
    "SwinUNETR": {
        "pred_folder": os.path.join(TEST_ROOT, "Test_DentVoxel_SwinUNETR"),
        "suffix": "SW",
    },
    "UNETR": {
        "pred_folder": os.path.join(TEST_ROOT, "Test_DentVoxel_UNETR"),
        "suffix": "UR",
    },
}

OUTPUT_DIR = os.path.join(TEST_ROOT, "Evaluation_Results")

CASE_METRICS_CSV = os.path.join(
    OUTPUT_DIR, "Table1_Model_Case_Metrics_and_Summary.csv"
)

STATUS_SUMMARY_CSV = os.path.join(
    OUTPUT_DIR, "Table2_Model_UnSeg_ErrorDetect_Summary.csv"
)

LABEL_METRICS_CSV = os.path.join(
    OUTPUT_DIR, "Table3_Model_Label_Dice_HD95_Summary.csv"
)

NUM_LABELS = 39
FOREGROUND_IDS = list(range(1, NUM_LABELS))
METRIC_COLUMNS = ["dice", "iou", "precision", "recall", "assd", "hd95"]

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _get_binary_voxel_count(binary_mask):
    stats = sitk.LabelStatisticsImageFilter()
    stats.Execute(binary_mask, binary_mask)

    if stats.HasLabel(1):
        return int(stats.GetCount(1))
    return 0


def calculate_metrics_sitk(pred_img, gt_img, label_id):
    p_mask = sitk.BinaryThreshold(pred_img, label_id, label_id, 1, 0)
    g_mask = sitk.BinaryThreshold(gt_img, label_id, label_id, 1, 0)

    p_sum = _get_binary_voxel_count(p_mask)
    g_sum = _get_binary_voxel_count(g_mask)

    res = {
        "dice": 0.0,
        "iou": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "assd": np.nan,
        "hd95": np.nan,
        "status": "",
    }

    if g_sum == 0 and p_sum == 0:
        res["status"] = "NA"
        res.update(
            {
                key: np.nan
                for key in [
                    "dice",
                    "iou",
                    "precision",
                    "recall",
                    "assd",
                    "hd95",
                ]
            }
        )
        return res

    if g_sum > 0 and p_sum == 0:
        res["status"] = "UnSeg"
        return res

    if g_sum == 0 and p_sum > 0:
        res["status"] = "ErrorDetect"
        return res

    res["status"] = "Success"

    overlap_filter = sitk.LabelOverlapMeasuresImageFilter()
    overlap_filter.Execute(g_mask, p_mask)

    res["dice"] = overlap_filter.GetDiceCoefficient()
    res["iou"] = overlap_filter.GetJaccardCoefficient()
    res["precision"] = 1.0 - overlap_filter.GetFalseDiscoveryRate()
    res["recall"] = 1.0 - overlap_filter.GetFalseNegativeError()


    try:
        ref_dist_map = sitk.Abs(
            sitk.SignedMaurerDistanceMap(
                g_mask,
                squaredDistance=False,
                useImageSpacing=True,
            )
        )
        seg_dist_map = sitk.Abs(
            sitk.SignedMaurerDistanceMap(
                p_mask,
                squaredDistance=False,
                useImageSpacing=True,
            )
        )

        ref_surface = sitk.LabelContour(g_mask)
        seg_surface = sitk.LabelContour(p_mask)

        ref_dist_array = sitk.GetArrayViewFromImage(ref_dist_map)
        seg_dist_array = sitk.GetArrayViewFromImage(seg_dist_map)
        ref_surface_array = sitk.GetArrayViewFromImage(ref_surface)
        seg_surface_array = sitk.GetArrayViewFromImage(seg_surface)

        seg2ref_distances = ref_dist_array[seg_surface_array == 1]
        ref2seg_distances = seg_dist_array[ref_surface_array == 1]

        if seg2ref_distances.size > 0 and ref2seg_distances.size > 0:
            all_distances = np.concatenate(
                [seg2ref_distances, ref2seg_distances]
            ).astype(np.float64)

            res["assd"] = float(np.mean(all_distances))
            res["hd95"] = float(np.percentile(all_distances, 95))

    except Exception:
        res["assd"] = np.nan
        res["hd95"] = np.nan

    return res


def get_ground_truth_cases():
    if not os.path.isdir(GT_FOLDER):
        raise FileNotFoundError(f"GroundTruth does not exist: {GT_FOLDER}")

    gt_pattern = re.compile(r"^(?P<case_id>.+)_GT\.nii\.gz$")
    gt_cases = {}

    for filename in sorted(os.listdir(GT_FOLDER)):
        match = gt_pattern.match(filename)
        if match is None:
            continue

        case_id = match.group("case_id")
        gt_cases[case_id] = os.path.join(GT_FOLDER, filename)

    if not gt_cases:
        raise RuntimeError(
            f"Cannot find '*_GT.nii.gz' in {GT_FOLDER}."
        )

    return gt_cases


def check_image_compatibility(pred_img, gt_img, model_name, case_id):
    if pred_img.GetSize() != gt_img.GetSize():
        print(
            f"❌ [{model_name}] case {case_id} size mismatch:"
            f"GT={gt_img.GetSize()}, Pred={pred_img.GetSize()}, skipped."
        )
        return False

    return True



def evaluate_all_models(gt_cases):
    all_results = []

    for model_name, config in MODEL_CONFIG.items():
        pred_folder = config["pred_folder"]
        pred_suffix = config["suffix"]

        if not os.path.isdir(pred_folder):
            print(f"❌ folder does not exist, skip {model_name}: {pred_folder}")
            continue

        print("\n" + "=" * 70)
        print(f"🚀 start evaluating model: {model_name}")
        print(f"📂 folder: {pred_folder}")
        print(f"📊 Ground Truth cases: {len(gt_cases)}")
        print("=" * 70)

        for case_id, gt_path in tqdm(
            gt_cases.items(),
            desc=f"{model_name} processing",
        ):
            pred_filename = f"{case_id}_{pred_suffix}.nii.gz"
            pred_path = os.path.join(pred_folder, pred_filename)

            if not os.path.exists(pred_path):
                print(
                    f"⚠️ [{model_name}] lacks prediction file: {pred_filename}, skipped."
                )
                continue

            try:
                pred_img = sitk.ReadImage(pred_path)
                gt_img = sitk.ReadImage(gt_path)

                if not check_image_compatibility(
                    pred_img,
                    gt_img,
                    model_name,
                    case_id,
                ):
                    continue

                for label_id in FOREGROUND_IDS:
                    metrics = calculate_metrics_sitk(
                        pred_img=pred_img,
                        gt_img=gt_img,
                        label_id=label_id,
                    )

                    row = {
                        "model": model_name,
                        "case_id": case_id,
                        "label_id": label_id,
                        "gt_file": os.path.basename(gt_path),
                        "pred_file": pred_filename,
                    }
                    row.update(metrics)
                    all_results.append(row)

            except Exception as exc:
                print(
                    f"❌ [{model_name}] case {case_id} processing error: {exc}"
                )

    if not all_results:
        raise RuntimeError("Evaluation results are empty. Please check the folder paths and file naming.")

    return pd.DataFrame(all_results)



def build_case_metrics_table(label_level_df):
    eligible_df = label_level_df[
        label_level_df["status"].isin(["Success", "UnSeg"])
    ].copy()

    case_metrics = (
        eligible_df.groupby(["model", "case_id"], as_index=False)[METRIC_COLUMNS]
        .mean()
    )

    status_counts = (
        label_level_df.groupby(["model", "case_id", "status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for status_name in ["Success", "UnSeg", "ErrorDetect", "NA"]:
        if status_name not in status_counts.columns:
            status_counts[status_name] = 0

    status_counts = status_counts.rename(
        columns={
            "Success": "n_success",
            "UnSeg": "n_unseg",
            "ErrorDetect": "n_error_detect",
            "NA": "n_na",
        }
    )

    status_counts["n_total_labels"] = (
        status_counts["n_success"]
        + status_counts["n_unseg"]
        + status_counts["n_error_detect"]
        + status_counts["n_na"]
    )

    case_table = case_metrics.merge(
        status_counts,
        on=["model", "case_id"],
        how="left",
    )
    case_table.insert(0, "row_type", "case")
    case_table.insert(3, "summary_statistic", "")

    summary_rows = []
    for model_name, model_case_df in case_table.groupby("model", sort=False):
        mean_row = {
            "row_type": "model_summary",
            "model": model_name,
            "case_id": "ALL_CASES",
            "summary_statistic": "Mean",
        }
        sd_row = {
            "row_type": "model_summary",
            "model": model_name,
            "case_id": "ALL_CASES",
            "summary_statistic": "SD",
        }

        for metric_name in METRIC_COLUMNS:
            mean_row[metric_name] = model_case_df[metric_name].mean()
            sd_row[metric_name] = model_case_df[metric_name].std(ddof=1)

        mean_row["n_cases"] = int(model_case_df["case_id"].nunique())
        sd_row["n_cases"] = int(model_case_df["case_id"].nunique())

        for count_column in [
            "n_success",
            "n_unseg",
            "n_error_detect",
            "n_na",
            "n_total_labels",
        ]:
            mean_row[count_column] = model_case_df[count_column].sum()
            sd_row[count_column] = np.nan

        summary_rows.extend([mean_row, sd_row])

    summary_df = pd.DataFrame(summary_rows)
    combined_table = pd.concat([case_table, summary_df], ignore_index=True, sort=False)

    column_order = [
        "row_type",
        "model",
        "case_id",
        "summary_statistic",
        "dice",
        "iou",
        "precision",
        "recall",
        "assd",
        "hd95",
        "n_cases",
        "n_success",
        "n_unseg",
        "n_error_detect",
        "n_na",
        "n_total_labels",
    ]

    return combined_table.reindex(columns=column_order)



def build_status_summary_table(label_level_df):
    rows = []

    for model_name, model_df in label_level_df.groupby("model", sort=False):
        status_counts = model_df["status"].value_counts()

        n_success = int(status_counts.get("Success", 0))
        n_unseg = int(status_counts.get("UnSeg", 0))
        n_error_detect = int(status_counts.get("ErrorDetect", 0))
        n_na = int(status_counts.get("NA", 0))

        gt_present_opportunities = n_success + n_unseg
        gt_absent_opportunities = n_na + n_error_detect

        unseg_case_count = int(
            model_df.loc[model_df["status"] == "UnSeg", "case_id"].nunique()
        )
        error_detect_case_count = int(
            model_df.loc[
                model_df["status"] == "ErrorDetect", "case_id"
            ].nunique()
        )

        rows.append(
            {
                "model": model_name,
                "n_cases_evaluated": int(model_df["case_id"].nunique()),
                "n_total_label_comparisons": int(len(model_df)),
                "n_success": n_success,
                "n_na": n_na,
                "n_unseg": n_unseg,
                "n_cases_with_unseg": unseg_case_count,
                "n_gt_present_labels": gt_present_opportunities,
                "unseg_rate_percent": (
                    100.0 * n_unseg / gt_present_opportunities
                    if gt_present_opportunities > 0
                    else np.nan
                ),
                "n_error_detect": n_error_detect,
                "n_cases_with_error_detect": error_detect_case_count,
                "n_gt_absent_labels": gt_absent_opportunities,
                "error_detect_rate_percent": (
                    100.0 * n_error_detect / gt_absent_opportunities
                    if gt_absent_opportunities > 0
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(rows)



def build_label_metrics_table(label_level_df):
    rows = []

    grouped = label_level_df.groupby(["model", "label_id"], sort=False)

    for (model_name, label_id), group_df in grouped:
        eligible_df = group_df[
            group_df["status"].isin(["Success", "UnSeg"])
        ]

        status_counts = group_df["status"].value_counts()

        rows.append(
            {
                "model": model_name,
                "label_id": int(label_id),
                "dice_mean": eligible_df["dice"].mean(),
                "dice_sd": eligible_df["dice"].std(ddof=1),
                "hd95_mean": eligible_df["hd95"].mean(),
                "hd95_sd": eligible_df["hd95"].std(ddof=1),
                "n_cases_total": int(group_df["case_id"].nunique()),
                "n_gt_present": int(
                    status_counts.get("Success", 0)
                    + status_counts.get("UnSeg", 0)
                ),
                "n_hd95_available": int(eligible_df["hd95"].notna().sum()),
                "n_success": int(status_counts.get("Success", 0)),
                "n_unseg": int(status_counts.get("UnSeg", 0)),
                "n_error_detect": int(status_counts.get("ErrorDetect", 0)),
                "n_na": int(status_counts.get("NA", 0)),
            }
        )

    return pd.DataFrame(rows)



def save_csv_tables(
    case_metrics_table,
    status_summary_table,
    label_metrics_table,
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    case_metrics_table.to_csv(
        CASE_METRICS_CSV,
        index=False,
        na_rep="NaN",
        encoding="utf-8-sig",
    )
    status_summary_table.to_csv(
        STATUS_SUMMARY_CSV,
        index=False,
        na_rep="NaN",
        encoding="utf-8-sig",
    )
    label_metrics_table.to_csv(
        LABEL_METRICS_CSV,
        index=False,
        na_rep="NaN",
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 70)
    print("✅ Three CSV tables are saved:")
    print(f"1. {CASE_METRICS_CSV}")
    print(f"2. {STATUS_SUMMARY_CSV}")
    print(f"3. {LABEL_METRICS_CSV}")
    print("=" * 70)



def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    gt_cases = get_ground_truth_cases()
    print(f"📂 GroundTruth found {len(gt_cases)} cases.")

    label_level_df = evaluate_all_models(gt_cases)

    case_metrics_table = build_case_metrics_table(label_level_df)
    status_summary_table = build_status_summary_table(label_level_df)
    label_metrics_table = build_label_metrics_table(label_level_df)

    save_csv_tables(
        case_metrics_table=case_metrics_table,
        status_summary_table=status_summary_table,
        label_metrics_table=label_metrics_table,
    )


if __name__ == "__main__":
    main()
