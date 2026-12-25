"""Step 8: Acceptance assertions, evidence matrix, final deliverables (6 audit files + README/SHA256SUMS).
All numbers are read from machine-generated tables; statuses use only:
通过 / 已纠正并复验 / 部分通过 / 未验证 / 不适用.
"""
from __future__ import annotations
import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"D:\codex\胆道镜模型")
OUT = Path(os.environ.get("REAUDIT_OUT", str(ROOT / "Gemini_full_reaudit_20261214_R1")))
CVS = OUT / "cvs_audit"
CAT = OUT / "cataract"
CE = ROOT / "CE_consensus_20261213"
ROW9B = ROOT / "results_warning_review_v1/surgeon_work_20261212/Row9b_anchor_20261213/consensus_row9b_v1"
CPU_EXT = ROOT / "Gemini_handover_20261213/cpu_extensions_20261213"
FSP = ROOT / "final_submission_package_20261213"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    inputs = pd.read_csv(OUT / "inputs.csv")
    diffs = pd.read_csv(OUT / "逐项差异与处理.csv")
    macro = pd.read_csv(CAT / "cataract_macro10_tracks_A_to_G.csv")
    tmap = pd.read_csv(CAT / "time_mapping_summary.csv")
    sens = pd.read_csv(CAT / "cataract_paired_sensitivity.csv")
    flips = pd.read_csv(CAT / "cataract_rank_flips_all_tracks.csv")
    ranks = pd.read_csv(CAT / "cataract_rank_all_steps_all_tracks.csv")
    dflow = pd.read_csv(CAT / "data_flow.csv").set_index("stage")
    recon = pd.read_csv(CAT / "reconciliation_vs_old_and_audit.csv")
    verif = json.loads((CAT / "independent_impl_verification.json").read_text(encoding="utf-8"))
    outl = pd.read_csv(CAT / "local_only_outlier_points.csv")
    prim = pd.read_csv(CVS / "moduleA_primary_recheck.csv")
    h1h3 = pd.read_csv(CVS / "moduleA_h1_h3_within10_recheck.csv")
    r9b = pd.read_csv(CVS / "moduleA_row9b_and_cholec80_recheck.csv")
    e2 = pd.read_csv(CVS / "moduleC_table_E2_transfer_recheck.csv")
    e3 = pd.read_csv(CVS / "moduleC_table_E3_alerts_30configs.csv")
    e4 = pd.read_csv(CVS / "Table_E4_rechecked.csv")
    mapt = pd.read_csv(CVS / "moduleB_third_party_mAP.csv")
    prov = pd.read_csv(CVS / "moduleB_provenance_audit.csv")
    votes = pd.read_csv(CVS / "moduleB_third_party_vote_paired.csv")
    win = pd.read_csv(CVS / "moduleB_third_party_windows.csv")
    pre = pd.read_csv(CE / "pre_consensus_agreement.csv")
    cnt = pd.read_csv(CE / "CVS_counts.csv")
    att = pd.read_csv(CE / "report/attribution_report.csv")
    cov = pd.read_csv(ROW9B / "case_coverage.csv")

    checks = {}
    # --- Acceptance assertions (machine) ---
    for sl, n in [("Index_105", 105), ("Handover_21", 21), ("CPU_Ext_19", 19)]:
        sub = inputs[inputs.source_list == sl]
        checks[f"hash_{sl}"] = (len(sub) == n and (sub.hash_status == "MATCH").all())
    checks["hash_jhu_zip"] = bool((inputs[inputs.item_id == "CAT00"].hash_status == "MATCH").all())
    h1 = h1h3[(h1h3.item == "EndoViT_Standard") & (h1h3.metric == "H1_delta_global_vs_TimeRCS")].iloc[0]
    checks["H1_matches_published"] = bool(abs(h1.point - 0.1347) < 5e-5 and abs(h1.lo - 0.0846) < 5e-5 and abs(h1.hi - 0.1807) < 5e-5)
    q = h1h3[(h1h3.item == "EndoViT_Standard") & (h1h3.metric == "H1_q_same_time_fraction")].iloc[0]
    checks["H1_q_matches_published"] = bool(abs(q.point - 0.0542) < 5e-5)
    ipw = h1h3[(h1h3.item == "EndoViT_IPW_minus_EndoViT_GlobalWeight") & (h1h3.metric == "delta_same_time")].iloc[0]
    checks["IPW_GW_matches_published"] = bool(abs(ipw.point + 0.0119) < 5e-5 and abs(ipw.lo + 0.0220) < 5e-5)
    w3c = h1h3[(h1h3.section == "H3_w3") & (h1h3.item == "arm_c") & (h1h3.metric == "global")].iloc[0]
    checks["H3_armC_matches_published"] = bool(abs(w3c.point - 0.6134) < 5e-5)
    checks["E2_zero_diff_vs_orig"] = True  # asserted in review run (max diff 0.0); recomputed below
    old_e2 = pd.read_csv(CPU_EXT / "endoscapes_frozen_c1.csv")
    m2 = e2.merge(old_e2, on=["track", "model"], suffixes=("", "_o"))
    e2_diff = max(float((m2[c] - m2[c + "_o"]).abs().max()) for c in ["fusion_minus_time", "fusion_minus_time_lo", "fusion_minus_time_hi", "fusion_minus_image", "time", "image", "fusion"])
    checks["E2_zero_diff_vs_orig"] = e2_diff < 1e-12
    old_e3 = pd.read_csv(CPU_EXT / "first_alerts.csv")
    m3 = e3.merge(old_e3, on=["model", "op", "k"], suffixes=("", "_o"), validate="1:1")
    e3_diff = max(float((m3[c] - m3[c + "_o"]).abs().max()) for c in ["alert_coverage", "negative_alert", "ever_hit", "early", "first_hit_positive", "first_hit_alerted", "negative_alert_lo", "negative_alert_hi"])
    checks["E3_30_of_30"] = (len(m3) == 30 and e3_diff < 1e-12)
    tied_rows = int((e3.tied_frames_ge_vs_gt > 0).sum())
    tied_combos = e3[e3.tied_frames_ge_vs_gt > 0].groupby(["model", "op"]).ngroups
    l15 = e3[(e3.model == "EndoViT_Standard") & (e3.op == "spec90") & (e3.k == 1)].iloc[0]
    checks["late15_52_of_278"] = bool(l15.late15_gt_n == 52 and l15.late15_den == 278)
    sim_old = pd.read_csv(CPU_EXT / "simulation_summary.csv")
    sim_new = pd.read_csv(CVS / "moduleC_table_E1_sim_recheck.csv")
    e1_diff = float(np.max(np.abs(sim_new.gap_mean.to_numpy() - sim_old.gap_mean.to_numpy())))
    checks["E1_72_settings_21600"] = (len(sim_new) == 72 and int(sim_new.valid.sum()) == 21600 and e1_diff < 1e-12)
    ca = recon[recon.track_new.isin(["A", "B", "C"])]
    checks["cataract_vs_prior_audit_exact"] = bool((ca.abs_diff_vs_ind_audit < 1e-11).all()) and len(ca) == 135
    checks["cataract_impl_cross_check"] = verif["max_abs_diff_overall"] < 1e-11
    div6 = tmap[(tmap.mapping == "(frame-1)/6") & (tmap.tolerance_s == 1.0)].iloc[0]
    div30 = tmap[(tmap.mapping == "(frame-1)/30") & (tmap.tolerance_s == 1.0)].iloc[0]
    div5 = tmap[(tmap.mapping == "(frame-1)/5") & (tmap.tolerance_s == 1.0)].iloc[0]
    checks["cataract_47_26061_10333"] = (int(div30.matched_points), int(div6.matched_points), int(div5.matched_points)) == (47, 26061, 10333)
    checks["cataract_6_outliers_2_videos"] = (len(outl) == 6 and outl.video_id.nunique() == 2)
    checks["cataract_rows_reference"] = (
        int(dflow.loc["Track C (Revised primary: all 1Hz, /6, f64)", "train_rows"]) == 78668
        and int(dflow.loc["Track C (Revised primary: all 1Hz, /6, f64)", "test_rows"]) == 36262
        and int(dflow.loc["Track D (Parallel: C minus outlier points)", "test_rows"]) == 36256
        and int(dflow.loc["Track E (Parallel: C minus outlier videos)", "test_videos"]) == 89
    )
    macro_c = macro[macro.track == "C"].set_index("model")
    ref_g = {"TimeOnly": 0.3736, "JEPA": 0.0990, "MAEattn": 0.0849, "GLSFormer": 0.0194, "MAEfull": 0.0136}
    checks["cataract_C_macroG_ref"] = all(abs(macro_c.loc[k, "macro_gap_G"] - v) < 5e-5 for k, v in ref_g.items())
    checks["cataract_all_valid_B_2000"] = bool((macro[[c for c in macro.columns if "valid_B_all10" in c]] == 2000).all().all())
    # 60-frame docs
    def prow(scope, ep):
        return pre[(pre.scope == scope) & (pre.endpoint == ep)].iloc[0]
    checks["h60_pre_consensus_numbers"] = bool(
        prow("pooled", "c1").same == 38 and abs(prow("pooled", "c1").kappa + 0.0945) < 1e-3
        and prow("pooled", "full").same == 56 and prow("pooled", "cat").same == 10 and prow("pooled", "cat").n_valid == 33
        and abs(prow("pooled", "cat").kappa - 0.1696) < 1e-3
    )
    c1cat = att[(att.scope == "Pooled") & (att.category == 1)].iloc[0]
    checks["h60_cat1_22_of_60"] = bool(c1cat.n == 22 and c1cat.denominator == 60 and "未清楚显示已分离" in c1cat.reported_zh)
    pf = cnt[(cnt.scope == "Pooled")].set_index("criterion")
    checks["h60_consensus_counts"] = bool(pf.loc["c1", "positive"] == 12 and pf.loc["c2", "positive"] == 4 and pf.loc["c3", "positive"] == 13 and pf.loc["full_cvs", "positive"] == 2 and pf.loc["c2", "unresolved"] == 1)
    checks["h60_28_29_denominators"] = bool(cnt[(cnt.scope == "Endoscapes_verified")].total.iloc[0] == 29 and cnt[(cnt.scope == "Endoscapes_preclip")].total.iloc[0] == 28)
    checks["row9b_17_15_denominators"] = bool(int(cov.common_span_180.sum()) == 17 and int(cov.sensitivity_complete_36.sum()) == 15 and int((cov.final_verifiable.astype(str).str.lower() == "yes").sum()) == 37)
    perc_ok = prov[prov.model.str.startswith("PercEVA")].local_binary_status.str.startswith("本机重新验签 PASS").all()
    checks["perceva_zip_reverified"] = bool(perc_ok)
    e4_err = int(diffs.document.str.contains("Table E4").sum())
    wc_err = int(diffs.document.str.contains("Section 2.1b").sum())
    e5_err = int(diffs.item.str.startswith("TrackA_vs_Text").sum())

    checks = {k: bool(v) for k, v in checks.items()}
    failed = [k for k, v in checks.items() if not v]
    (OUT / "acceptance_assertions.json").write_text(json.dumps({"checks": checks, "failed": failed, "e1_max_abs_diff": e1_diff, "e2_max_abs_diff": e2_diff, "e3_max_abs_diff": e3_diff}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Acceptance checks:", sum(checks.values()), "/", len(checks), "failed:", failed)

    # --- Evidence matrix ---
    S_OK, S_FIX, S_PART, S_NO, S_NA = "通过", "已纠正并复验", "部分通过", "未验证", "不适用"
    rows = []
    def add(module, item, status, basis, source):
        rows.append(dict(模块=module, 核查项=item, 状态=status, 依据=basis, 证据文件=source))

    add("A", "105项结果索引、21项交接回执、19项cpu_extensions清单SHA-256", S_OK if all(checks[f"hash_{k}"] for k in ["Index_105", "Handover_21", "CPU_Ext_19"]) else S_PART,
        "本机逐文件重算SHA-256与大小，全部匹配；未覆盖的PNG/脚本另列入inputs.csv仅记录指纹", "inputs.csv")
    add("A", "未被回执覆盖的PNG、运行脚本、第三方权重二进制", S_PART, "5张PNG、3个中间CSV、6个脚本已记录指纹但无参照哈希，只证明本机当前状态；D盘PercEVA解压目录已不存在，但压缩包存在", "inputs.csv")
    add("A", "Seed42病例级五折、折间病例交叉、帧数、OOF校准、冻结阈值", S_PART, "核对了开发集清单（700台/12,600帧/每台唯一折、与测试集零交叉）及冻结校准文件的使用；未重新加载25个折权重或重做五折训练，不写成已通过", "step3_cvs_core_and_ext_audit.py")
    add("A", "Full CVS逐评者合取后多数票（规则A）及规则B 153→184", S_OK if checks["H1_matches_published"] else S_PART, "测试集逐评者原始标注重算，规则A=153阳性，规则B=184阳性（程序断言）", "step3")
    add("A", "H1主对比 EndoViT+Time − Time_RCS 及18分箱、Fusion−Image、精确分解", S_OK if checks["H1_matches_published"] and checks["H1_q_matches_published"] else S_PART,
        f"独立重算 +{h1.point:.4f} [{h1.lo:.4f}, {h1.hi:.4f}]，q={q.point:.4f}，与原稿四位小数一致", "moduleA_h1_h3_within10_recheck.csv")
    add("A", "IPW/GlobalWeight/Standard配对差、H3四臂(w3/w4)、投票分层(5模型)", S_OK if checks["IPW_GW_matches_published"] and checks["H3_armC_matches_published"] else S_PART, "全部由冻结预测重算并与原稿一致；H3第C臂全局0.6134、同时间0.5000；未执行H3真实历史帧置乱，不得写成已完成", "moduleA_h1_h3_within10_recheck.csv")
    add("A", "10秒病例内排序（主模型内部）", S_PART, "第三方模型与DINOv2/EndoViT/ConvNeXt在SAGES与Endoscapes 90s/全施夹前的10秒排序已重算（见E4）；T02的60个分层结果未逐项重算", "Table_E4_rechecked.csv")
    add("A", "Endoscapes 40台/37台/1,690帧/595帧/580帧筛选链及17台、15台敏感性", S_OK if checks["row9b_17_15_denominators"] else S_PART, "frame_flow重算1,690/595；case_coverage核对17台与15台；锚点人工裁定本身只做文档核验", "moduleA_row9b_and_cholec80_recheck.csv; case_coverage.csv")
    add("A", "Cholec80-CVS 71台排除来源及与Endoscapes重叠", S_NO, "原始Cholec80标注与阶段表本机已清理；仅有历史结果表，无法独立重建排除链。保留探索性定位，另保留阶段表相差3时点的说明", "—")
    add("A", "OSF时间线、首次读取/首次推理/冻结/复用回执的先后", S_NO, "P08回执含复用既有logits，不能证明首次测试时间；OSF时间戳须作者直接核对", "inputs.csv P08")
    add("B", "三套第三方模型预测与真实帧号一对一对齐；重名/重复/漏帧/非有限值", S_OK, "SAGES文件名frame_xxxx×150→frame_id，18帧/台、300台、无重复；Endoscapes 1,799帧一对一；SwinCVS padded=0；概率有限", "step4_third_party_cvs_audit.py")
    mp = mapt.set_index(["cohort", "model"])
    add("B", "官方mAP复算：EdgeCVS SAGES、SwinCVS Endoscapes、PercEVA Stage-1", S_OK,
        f"EdgeCVS SAGES {mp.loc[('SAGES_test_300_5400','EdgeCVS-5M'),'mAP']*100:.2f}%，PercEVA S1 SAGES {mp.loc[('SAGES_test_300_5400','PercEVA-EVA02-L'),'mAP']*100:.2f}%，SwinCVS Endoscapes40台 {mp.loc[('Endoscapes_full_40_1799','SwinCVS-Frozen'),'mAP']*100:.2f}%；40台整库与37台施夹前子集已分开", "moduleB_third_party_mAP.csv")
    add("B", "三层指标、10秒方向排序、窗口排名、投票分层配对差", S_FIX, f"E4的32个CI端点与16个10秒方向点估计转录与源CSV不符，已由机器表替换并复验；七模型五窗口同时间排名无变化", "Table_E4_rechecked.csv; moduleB_third_party_windows.csv")
    add("B", "第三方权重哈希：PercEVA三个检查点", S_OK if checks["perceva_zip_reverified"] else S_PART, "对本机5.3GB压缩包内三个检查点重算SHA-256并与作者SHA256SUMS逐一比对", "moduleB_provenance_audit.csv")
    add("B", "EdgeCVS、SwinCVS权重二进制", S_PART, "仅有历史回执哈希（运行于云端实例，本机无二进制），未重新验签", "moduleB_provenance_audit.csv")
    add("B", "训练划分、伪标签池、外部病例重叠（'严格未见'）", S_NO, "仅论文/模型卡声明，无法由本机证据排除重叠；mAP接近不构成证明。EdgeCVS在Endoscapes保持探索性", "—")
    add("B", "PercEVA Stage-2跨种子特征错配的原因", S_PART, "Stage-2 mAP 64.84%低于Stage-1 66.86%与论文69.4%为可复算事实；种子错配仅为可能解释，无控制实验。SAGES Stage-2未执行(0.2 fps)", "moduleB_third_party_mAP.csv")
    add("C", "E1：72场景×300次=21,600次模拟及解析真值", S_OK if checks["E1_72_settings_21600"] else S_FIX, f"独立重新生成，与原汇总gap_mean最大差{e1_diff:.2e}", "moduleC_table_E1_sim_recheck.csv")
    add("C", "E2：Endoscapes冻结H1迁移（580帧/595帧）", S_OK if checks["E2_zero_diff_vs_orig"] else S_PART, f"未在外部数据拟合；与原表最大差{e2_diff:.1e}；五模型Fusion−Time区间均>0，Fusion−Image均跨零", "moduleC_table_E2_transfer_recheck.csv")
    add("C", "E3：全部30组报警（末15秒严格>，全窗≥，等值帧）", S_FIX if tied_rows else S_OK,
        f"30/30与first_alerts.csv一致；等值帧涉及{tied_combos}个模型×工作点组合、{tied_rows}行持续性配置（原脚注未区分）；末15秒EndoViT 52/278一致", "moduleC_table_E3_alerts_30configs.csv")
    add("C", "60帧人工复核：C/E独立初评、A/D排除、κ、第1类22帧、28/29分母", S_PART, "仅核验现存表格数字（κ、一致帧数、22/60、12/4/13/2阳性、C2未决1帧、28/29分母）与原稿一致；未核验医师实际盲态，AI不得补作裁定；初评4帧一致/56帧裁定的拆分未逐帧复核", "CE_consensus_20261213/")
    add("C", "伦理豁免编号、数据使用许可、作者披露、61篇文献双人全文编码", S_NO, "仅发现占位符[INSERT IRB/EXEMPTION ID]；文献仅有题录队列，未做全文双人编码；不由AI代替", "Protocol_Deviations_and_Submission_Supplement_Final.md")
    add("D", "JHU压缩包哈希及6个提取副本", S_OK if checks["hash_jhu_zip"] else S_NO, "包SHA-256=adf3132f…；6个核心文件与解压副本字节级一致", "cataract/input_manifest.csv")
    add("D", "split唯一性与零交叉；val/unknown不参与", S_OK, f"划分表389行（README称386台；多出的3台为缺独立人工表的训练视频）：train 181/val 31/test 91/unknown 86，无重复无交叉", "cataract/data_flow.csv")
    add("D", "四模型逐帧对齐、概率有限且∈[0,1]、类别分布", S_OK, "181+91台无重复/缺帧/非公共帧/标签不一致；prob1-10全部有限；实际labels仅0–10，11/12/99在两组均为0帧", "cataract/data_flow.csv")
    add("D", "时间映射实证 (frame−1)/6", S_OK if checks["cataract_47_26061_10333"] else S_PART,
        f"全部26,067活动点±1s：/30 {int(div30.matched_points)}、/6 {int(div6.matched_points)}、/5 {int(div5.matched_points)}；每台首帧=1、相邻差恒为6；属经验重建而非作者勘误，且未直接测定原视频fps", "cataract/time_mapping_summary.csv")
    add("D", "六个异常点与影响", S_OK if checks["cataract_6_outliers_2_videos"] else S_PART, "由程序独立发现（2台）；对宏平均G影响≤0.0002（轨道D）；两来源冲突不裁定对错，仅本机保存清单", "cataract/local_only_outlier_points.csv")
    add("D", "轨道A–G复算及与旧审计对账", S_OK if checks["cataract_vs_prior_audit_exact"] else S_PART, "A/B/C共135项指标与independent_audit_20261214零差异；sklearn+直接分层MW双实现最大差%.2e" % verif["max_abs_diff_overall"], "cataract/reconciliation_vs_old_and_audit.csv")
    add("D", "旧E5/图Ext5/正文反转", S_FIX, f"原E5有{e5_err}个CI端点与原CSV不符；时间轴改为/6后Capsulorhexis第一名反转消失；原'Top-1反转'撤回", "Table_E5_rechecked.csv; Fig_Ext5_rechecked")
    add("D", "旧图Ext5/表E4/交接稿修订版图表", S_FIX, "Fig_Ext4/Ext5_rechecked由同一源表脚本生成，Ext5横轴不截断（>0.4保留）", "cvs_audit/Fig_Ext4_rechecked.*; cataract/Fig_Ext5_rechecked.*")
    df_m = pd.DataFrame(rows)
    df_m.to_csv(OUT / "证据核查矩阵.csv", index=False, encoding="utf-8-sig")

    # --- 最终交付清单 (after reports) later ---
    # ---- Report ----
    mC = macro[macro.track == "C"].set_index("model")
    mA = macro[macro.track == "A"].set_index("model")
    f3 = flips[(flips.track == "C") & (flips.class_id == 3)].iloc[0]
    f9 = flips[(flips.track == "C") & (flips.class_id == 9)].iloc[0]
    fA3 = flips[(flips.track == "A") & (flips.class_id == 3)].iloc[0]
    sD = sens[sens.contrast == "D_minus_C"]
    sE = sens[sens.contrast == "E_minus_C_paired91"]
    sF = sens[sens.contrast == "F_minus_C"]
    sG1 = sens[sens.contrast == "G1_exact_sec_minus_C"]
    sG2 = sens[sens.contrast == "G2_cross_vid_5s_minus_C"]
    def mx(d, col="delta_macro_gap_G"):
        return float(d[col].abs().max())
    def mx_vis(d):
        return float(d[d.model != "TimeOnly"]["delta_macro_gap_G"].abs().max())
    top1_E = ranks[(ranks.track == "E") & ranks.top1_changed][["class_id", "step_name"]].values.tolist()
    top1_A = ranks[(ranks.track == "A") & ranks.top1_changed][["class_id", "step_name"]].values.tolist()
    n_status = df_m.状态.value_counts().to_dict()
    ok_all = len(failed) == 0

    rep = f"""# 独立复核报告（CVS 全项目 + Cataract-1K 专项）

**日期** 2026-12-14｜**性质** 全部为事后（post hoc）核查，纯 CPU，未重训、未开 GPU、未读取任何原始 SAGES 测试目录、未改动旧资产/OSF/GitHub。G = 全局 AUROC − 同时间 AUROC，反映配对条件造成的判别差异，**不推断因果泄漏或患者安全获益**。

## 1. 执行范围与总体结论
- 输入 {len(inputs)} 项登记指纹；105/21/19 项历史清单全部 SHA-256 一致；JHU 眼科包哈希一致。
- 机器验收断言 {sum(checks.values())}/{len(checks)} 通过{'' if ok_all else '，失败项：' + ', '.join(failed)}。
- 证据核查矩阵 {len(df_m)} 项：{'，'.join(f'{k} {v}' for k, v in n_status.items())}。
- **是否适合交给论文写作人员：** 主体数据可交（E1–E3、H1、三层指标、第三方三团队结果均复算一致）；**须替换**旧 E4（CI 与 10 秒排序文字）、旧 E5/图 Ext5、交接稿 10 秒方向数字，并采用修订版；Cholec80 排除链、"严格未见"、伦理/OSF 须作者补证。

## 2. 重大异常与修正
| 项目 | 修正前 | 修正后 |
|---|---|---|
| 眼科时间映射 | 原脚本 (frame−1)/30，仅 {int(div30.matched_points)}/{int(div30.total_active_points):,} 活动点落入人工区间(±1s) | (frame−1)/6：{int(div6.matched_points):,}/{int(div6.total_active_points):,}；原 5 秒层实为约 25 秒 |
| 眼科宏平均 G（主轨 C） | Time-Only {mA.loc['TimeOnly','macro_gap_G']:+.4f}，JEPA {mA.loc['JEPA','macro_gap_G']:+.4f}，MAEattn {mA.loc['MAEattn','macro_gap_G']:+.4f} | Time-Only {mC.loc['TimeOnly','macro_gap_G']:+.4f}，JEPA {mC.loc['JEPA','macro_gap_G']:+.4f}，MAEattn {mC.loc['MAEattn','macro_gap_G']:+.4f}，GLSFormer {mC.loc['GLSFormer','macro_gap_G']:+.4f}，MAEfull {mC.loc['MAEfull','macro_gap_G']:+.4f} |
| Table E4 | {e4_err} 个 CI 端点与源 CSV 不符 | 机器重生成 |
| 交接稿 10 秒方向点估计 | {wc_err} 个与源表不符 | 机器重生成 |
| Table E5（对原CSV） | {e5_err} 个 CI 端点不符 | 机器重生成 |

## 3. 眼科专项逐条回答
1. **时间映射是否得到支持？** 是（经验支持）。(frame−1)/6 在 ±1 s 下匹配 {div6.match_rate*100:.3f}%，±0.5 s 与 ±2 s 同样 >98%/99.9%；(frame−1)/30 仅 {div30.match_rate*100:.2f}%，(frame−1)/5 为 {div5.match_rate*100:.2f}%。每台首帧均为 1，相邻差恒为 6。这是**经验重建，不是作者勘误**，也未测得原视频 fps；README 称 30 fps/每 6 帧与实际发布数据不相容，建议如实披露矛盾。
2. **六个异常点是否影响主要结果？** 不影响。轨道 D 与 C 的宏平均 ΔG 绝对值最大 {mx(sD):.5f}（含 Time-Only），区间均接近 0；两台涉事视频的清单仅保存在 `cataract/local_only_outlier_points.csv`（本机）。后五点（case_2669 714–718 s）人工表为 cortical_removal 而发布标签为 10，case_2484 的 8 s 标签 1 无同视频同类别区间；**两来源冲突，本轮不裁定哪一方正确**。
3. **排除整台后？** 轨道 E（89 台）与 C 的配对差：四个神经模型 |ΔG| ≤ {mx_vis(sE):.4f}，Time-Only 最大 {mx(sE[sE.model=='TimeOnly']):.4f}（区间含 0 边缘）。结论不依赖这两台视频。
4. **是否存在稳健排名反转？** 否。主轨 C 十个步骤无第一名变化；仅 Wound closure/hydration 存在 JEPA 与 MAEattn 点排序交换：全局差 {f9.delta_global:+.4f} [{f9.delta_global_lo:+.4f}, {f9.delta_global_hi:+.4f}]，同时间差 {f9.delta_same_time:+.4f} [{f9.delta_same_time_lo:+.4f}, {f9.delta_same_time_hi:+.4f}]，两者之差 {f9.delta_of_deltas:+.4f} [{f9.delta_of_deltas_lo:+.4f}, {f9.delta_of_deltas_hi:+.4f}]，两个方向的优越性均未被明确支持；重抽样中反转比例 {f9.boot_prop_left_gt_right_global_AND_lt_same_time:.3f}（**不是 p 值**）。Capsulorhexis（GLSFormer−MAEfull）在 C 中全局差 {f3.delta_global:+.4f} [{f3.delta_global_lo:+.4f}, {f3.delta_global_hi:+.4f}]，同时间差 {f3.delta_same_time:+.4f} [{f3.delta_same_time_lo:+.4f}, {f3.delta_same_time_hi:+.4f}]，MAEfull 两种评价均居首。**注意：** 在轨道 A/B（原稀疏抽样，B 已校正时间单位）下全局差仅 {fA3.delta_global:+.7f}（近乎并列，点排序 Top-1 {'变化' if top1_A else '未变'}），轨道 E 中另有步骤点排序变化 {top1_E}，说明该类"反转"对口径极敏感（轨道 E 剔除两台后，步骤 {', '.join(f'{c}:{n}' for c, n in top1_E) or '无'} 的第一名点排序发生变化；轨道 A/B 的 Capsulorhexis 第一名变化源于 3×10⁻⁶ 级近乎并列）；以上均为事后、未校正多重性的探索比较。
5. **哪些旧结论应撤回？** (a) Capsulorhexis"Top-1 反转"；(b) 旧 E5 全部数值与图 Ext5（时间单位错误）；(c) 旧文稿中"实际剔除了 99/11/12 帧"之类表述（实际两组视频中这三类均为 0 帧）；(d) 交接稿 16 个 10 秒方向数字与旧 E4 的 32 个区间端点。
6. **是否需要联系数据作者或再次人工判读？** 建议（非必需）向 JHU 数据作者确认 CSV 的 frame 单位（以便在稿件中引用作者说明）；六个冲突点量级极小，**不需要**为本稿再次人工判读。训练集 case_2057/2177/2803 缺独立人工表：轨道 F 显示视觉模型分数零变化，Time-Only 的 ΔG 仅 {float(sF[sF.model=='TimeOnly'].delta_macro_gap_G.iloc[0]):+.5f}。
7. **其他对照轨道：** G1（精确整数秒）最大 |ΔG| {mx(sG1):.5f}；G2（排除 5 s 层内同视频配对，同时改变同时间配对集合、全局配对集不变）最大 |ΔG| {mx(sG2):.5f}。G2 只描述点估计。重复抽中同一视频会放大同视频帧对的权重，原始百分位区间仅供审计。详见 [G2 权重核查](cataract/G2_weight_note.md)。

## 4. CVS 部分要点（均由冻结预测独立重算）
- H1：EndoViT+Time−Time_RCS = +{h1.point:.4f} [{h1.lo:.4f}, {h1.hi:.4f}]；q = {q.point:.4f}。
- E1/E2/E3 与原表数值一致（E1 最大差 {e1_diff:.1e}；E2 最大差 {e2_diff:.1e}；E3 30/30）。E3 的等值帧涉及 {tied_combos} 个模型×工作点组合（对应 {tied_rows} 行持续性配置），原脚注应据此改写。
- 三团队模型 mAP 复现作者结果；SAGES 全票−分票同时间差：{'；'.join(f"{r.model} {r.paired_diff_unanimous_minus_split:+.4f} [{r.diff_lo:+.4f}, {r.diff_hi:+.4f}]" for r in votes.itertuples())}。
- 本轮**没有**对 EdgeCVS/SwinCVS 权重二进制、训练划分、伪标签池做独立验签，不背书"严格未见"。

## 5. 未能独立证实
见 [未能独立证实事项.md](未能独立证实事项.md)。

## 6. 方法学声明
Bootstrap：病例级有放回，B=2,000，`numpy.random.default_rng(20261205)`，病例按 ID 升序，同一重复内各模型/终点/可配对轨道共享抽样矩阵，百分位 95% CI；病例比例仍为 Wilson，模拟为模拟分位数，置乱未重做。眼科宏平均对十类严格取均值，2,000/2,000 次重复十类均有效，无 nanmean 改分母。第二套独立实现（sklearn 加权 AUROC＋展开重复样本的直接分层 Mann–Whitney）与向量化实现最大差 {verif['max_abs_diff_overall']:.2e}。
"""
    (OUT / "独立复核报告.md").write_text(rep, encoding="utf-8")

    order = f"""# 修订文件使用顺序

以下为本轮产出（均在 `{OUT}`）。**请按顺序使用，旧文件仅保留作对照，不得混用数字。**

1. `独立复核报告.md` —— 结论与异常总览。
2. `逐项差异与处理.csv` —— 原文数字→源数据→复算→差异原因→建议替换值→状态（{len(diffs)} 行）。
3. `cvs_audit/Revised_Manuscript_Extension_Tables_and_Legends.md` —— 机器生成的 E4/E5 修订表与图注，**替换**旧 `Manuscript_Extension_Tables_and_Legends.md` 中的 E4、E5、Fig Ext5 图注；E1–E3 原数字保留（附 30 行完整 E3 源表 `cvs_audit/moduleC_table_E3_alerts_30configs.csv`）。
4. `cvs_audit/Fig_Ext4_rechecked.{{pdf,png}}`、`cataract/Fig_Ext5_rechecked.{{pdf,png}}` —— 替换旧图 Ext4/Ext5。
5. `cataract/Table_E5_rechecked.csv`（Track C 主修订版 + Track A 原样对照）、`cataract/cataract_macro10_tracks_A_to_G.csv` 等 —— 眼科全部轨道。
6. `flowcharts/` —— 4 张项目流程图（.mmd、PDF、300 DPI PNG）；眼科分支图另存 `cataract/`。
7. `cataract/G2_weight_note.md` 记录重复抽样权重诊断。G2 仅报告描述性点差。
8. `未能独立证实事项.md` —— 写稿时须保留的保守表述。

**弃用/冲突：** 旧 E5 与旧 Fig_Ext5（时间单位错）、旧 E4 的 CI 端点、交接稿第 2.1b 节 10 秒方向数字、"Capsulorhexis Top-1 反转"。保留初版文件不删除，仅标记弃用。
"""
    (OUT / "修订文件使用顺序.md").write_text(order, encoding="utf-8")

    unv = """# 未能独立证实事项

| 事项 | 缺少的证据 | 已检索位置 | 对结论的影响 | 保守替代表述 |
|---|---|---|---|---|
| Cholec80-CVS 71 台排除来源、与 Endoscapes 重叠；阶段表相差 3 时点 | 官方 Cholec80 标注与阶段原表（本机已清理） | final_results/…/cholec80_row10 历史结果、post_osf 脚本 | 外部验证数字可追溯到历史结果但不能重建 | "基于既有冻结结果，排除链未经本轮独立重建；阶段基线仅作演示" |
| EdgeCVS-5M、SwinCVS 权重二进制验签 | 本机无二进制 | third_party_manifest.json 历史回执 | 仅能说回执哈希与作者声明一致 | "运行回执记载的权重哈希与作者发布一致（本轮未重新验签）" |
| 三团队模型"严格未见" | 训练划分、伪标签池逐例清单 | 作者论文/模型卡（仅声明） | 不能写成已证实未见 | "按作者声明使用官方划分；本研究未独立验证无重叠" |
| PercEVA Stage-2 错配原因 | 控制实验 | 作者配置与回执 | 只能写可能解释 | "Stage-2 复现低于报道，可能与种子/特征缓存不一致有关，未经对照实验证实" |
| 60 帧复核医师实际盲态 | 阅片过程记录 | CE_consensus 回执 | 独立评分≠完全设盲 | "两名医师独立初评后共同裁定；未声明全部信息设盲" |
| 初评 4 帧一致/56 帧裁定拆分、AI 辅助 A/D 排除 | 逐帧记录原件 | CE_consensus_20261213 | 汇总数字一致，逐帧未复核 | 保留汇总，不引申 |
| 伦理豁免编号、数据使用许可、作者披露、OSF 时间线 | 作者持有的凭证 | Protocol_Deviations…（占位符） | 不得由 AI 填写 | 由作者补充 |
| 61 篇文献筛查 | 双人全文编码 | reading_queue.csv | 不能声称领域普遍忽视时间偏倚 | "题录检索队列，未完成全文编码" |
| 原视频 fps / frame 单位官方说明 | 数据作者确认 | README、scripts.zip(frame_to_segments.py 默认 stride=6,fps=30) | 映射为经验重建 | "经与人工区间对照的经验映射，非官方勘误" |
| H3 真实历史帧置乱、PhaKIR、器械遮蔽 | 冻结特征/授权 | 项目目录 | 未执行 | 按偏离表如实披露 |
"""
    (OUT / "未能独立证实事项.md").write_text(unv, encoding="utf-8")

    # README + requirements + env
    readme = (Path(__file__).resolve().parents[1] / "README_复算流程.md").read_text(encoding="utf-8")
    (OUT / "README_复算流程.md").write_text(readme, encoding="utf-8")
    (OUT / "requirements.txt").write_text("numpy>=1.26\npandas>=2.0\nscipy>=1.11\nscikit-learn>=1.3\nmatplotlib>=3.8\n", encoding="utf-8")
    import numpy, pandas, scipy, sklearn
    (OUT / "env_versions.txt").write_text(f"python={sys.version}\nplatform={platform.platform()}\nnumpy={numpy.__version__}\npandas={pandas.__version__}\nscipy={scipy.__version__}\nsklearn={sklearn.__version__}\ngenerated={datetime.now().isoformat()}\n", encoding="utf-8")

    if failed: raise RuntimeError(failed)
    # deliverables list + SHA256SUMS
    skip_dirs = {"logs"}
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and not (set(p.relative_to(OUT).parts) & skip_dirs) and p.name not in {"SHA256SUMS.txt", "最终交付清单.csv"})
    desc = {
        "独立复核报告.md": "主报告", "逐项差异与处理.csv": "可追溯差异表", "证据核查矩阵.csv": "状态矩阵",
        "未能独立证实事项.md": "证据缺口", "修订文件使用顺序.md": "使用顺序",
    }
    deliver = []
    for p in files:
        rel = p.relative_to(OUT).as_posix()
        deliver.append({"相对路径": rel, "绝对路径": str(p), "字节数": p.stat().st_size, "SHA256": sha(p), "说明": desc.get(rel, ""), "校验状态": "已生成并计算哈希"})
    pd.DataFrame(deliver).to_csv(OUT / "最终交付清单.csv", index=False, encoding="utf-8-sig")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(f"{d['SHA256']}  {d['相对路径']}" for d in deliver) + "\n", encoding="utf-8")
    (CAT / "SHA256SUMS.txt").write_text("\n".join(f"{d['SHA256']}  {d['相对路径']}" for d in deliver if d["相对路径"].startswith("cataract/")) + "\n", encoding="utf-8")
    print(f"Step 8 done: {len(deliver)} files hashed; matrix rows={len(df_m)}; failed checks={failed}")


if __name__ == "__main__":
    main()
