import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
import SimpleITK as sitk

GT_FOLDER = './Test/GroundTruth'
MODEL_NAME = "nnUNet"

PATH_CONFIG = {
    "nnUNet": {
        "pred": './Test/Infer',
        "output": './Test'
    },
}

PRED_FOLDER = PATH_CONFIG[MODEL_NAME]["pred"]
OUTPUT_DIR = PATH_CONFIG[MODEL_NAME]["output"]
OUTPUT_CSV = os.path.join(OUTPUT_DIR, f"{MODEL_NAME}_Full_Metrics_Report.csv")

NUM_LABELS = 39
FOREGROUND_IDS = list(range(1, NUM_LABELS))
EPSILON = 1e-8


def calculate_metrics_sitk(pred_img, gt_img, label_id):
    p_mask = sitk.BinaryThreshold(pred_img, label_id, label_id, 1, 0)
    g_mask = sitk.BinaryThreshold(gt_img, label_id, label_id, 1, 0)

    stats = sitk.LabelStatisticsImageFilter()
    stats.Execute(p_mask, p_mask)
    p_sum = stats.GetCount(1)
    stats.Execute(g_mask, g_mask)
    g_sum = stats.GetCount(1)

    res = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "hd95": np.nan, "status": ""}

    if g_sum == 0 and p_sum == 0:
        res["status"] = "NA"
        res.update({k: np.nan for k in ["dice", "iou", "precision", "recall"]})
        return res
    elif g_sum > 0 and p_sum == 0:
        res["status"] = "UnSeg"
        return res
    elif g_sum == 0 and p_sum > 0:
        res["status"] = "ErrorDetect"
        return res

    res["status"] = "Success"


    overlap_filter = sitk.LabelOverlapMeasuresImageFilter()
    overlap_filter.Execute(g_mask, p_mask)

    res["dice"] = overlap_filter.GetDiceCoefficient()
    res["iou"] = overlap_filter.GetJaccardCoefficient()
    res["precision"] = 1.0 - overlap_filter.GetFalseDiscoveryRate()
    res["recall"] = 1.0 - overlap_filter.GetFalseNegativeError()

    if p_sum > 0 and g_sum > 0:
        try:
            ref_dist_map = sitk.Abs(sitk.SignedMaurerDistanceMap(g_mask, squaredDistance=False, useImageSpacing=True))
            seg_dist_map = sitk.Abs(sitk.SignedMaurerDistanceMap(p_mask, squaredDistance=False, useImageSpacing=True))

            ref_surface = sitk.LabelContour(g_mask)
            seg_surface = sitk.LabelContour(p_mask)

            seg2ref_distances = sitk.GetArrayViewFromImage(ref_dist_map)[sitk.GetArrayViewFromImage(seg_surface) == 1]
            ref2seg_distances = sitk.GetArrayViewFromImage(seg_dist_map)[sitk.GetArrayViewFromImage(ref_surface) == 1]

            if seg2ref_distances.size > 0 and ref2seg_distances.size > 0:
                all_distances = np.concatenate([seg2ref_distances, ref2seg_distances])
                res["hd95"] = np.percentile(all_distances, 95)
        except Exception:
            res["hd95"] = np.nan

    return res


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_results = []

    if not os.path.exists(PRED_FOLDER):
        print(f"The predicting folder does not exist: {PRED_FOLDER}")
        return

    pred_files = sorted([f for f in os.listdir(PRED_FOLDER) if f.endswith('.nii.gz')])
    print(f"Start evaluating [Model: {MODEL_NAME}]")
    print(f"Find predicting files : {len(pred_files)} 个")

    for pf in tqdm(pred_files, desc="Processing"):
        numbers = re.findall(r'\d+', pf)
        if not numbers: continue

        case_id = numbers[0]
        gt_path = os.path.join(GT_FOLDER, f"dv_{case_id}.nii.gz")
        pred_path = os.path.join(PRED_FOLDER, pf)

        if not os.path.exists(gt_path): continue

        try:
            p_img = sitk.ReadImage(pred_path)
            g_img = sitk.ReadImage(gt_path)

            if p_img.GetSize() != g_img.GetSize():
                print(f"Case {case_id} don't match the size，skipping。")
                continue

            for lid in FOREGROUND_IDS:
                metrics = calculate_metrics_sitk(p_img, g_img, lid)
                res = {"case_id": case_id, "label_id": lid, "model": MODEL_NAME}
                res.update(metrics)
                all_results.append(res)

        except Exception as e:
            print(f"Processing {pf} error: {e}")

    if not all_results:
        print("\n Evaluation is empty.")
        return

    df = pd.DataFrame(all_results)
    df.to_csv(OUTPUT_CSV, index=False, na_rep='NaN')

    print(f"\n Report is saved as: {OUTPUT_CSV}")
    print(f"\n{'=' * 50}\nSummary (Mean ± STD)\n{'=' * 50}")

    eval_subset = df[df['status'].isin(['Success', 'UnSeg'])]
    metrics_cols = ["dice", "iou", "precision", "recall", "hd95"]

    summary = eval_subset[metrics_cols].agg(['mean', 'std']).T
    summary['Result'] = summary.apply(lambda x: f"{x['mean']:.4f} ± {x['std']:.4f}", axis=1)

    print(summary[['Result']])
    print(
        f"{'=' * 50}\n UnSeg: {len(df[df['status'] == 'UnSeg'])} | ErrorDetect: {len(df[df['status'] == 'ErrorDetect'])}")


if __name__ == "__main__":
    main()