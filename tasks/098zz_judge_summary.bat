@echo off
REM 23.11 judges for H24 (Muon) and H25 (distillation) -> one summary log
set PYTHONIOENCODING=utf-8
echo ==== H24 Muon vs far_imlp_e6 ==== >> runs_judge_summary_2311.log
if exist runs\far_muon_e6\val2_pred_v3.parquet (
  echo --- far_muon_e6 >> runs_judge_summary_2311.log
  %PY% D:\avitoTech\tmp\j_far_trim.py far_muon_e6 far_imlp_e6 >> runs_judge_summary_2311.log 2>&1
  %PY% paired_v2.py far_muon_e6:far_imlp_e6 >> runs_judge_summary_2311.log 2>&1
)
if exist runs\far_muon_lr1_e6\val2_pred_v3.parquet (
  echo --- far_muon_lr1_e6 >> runs_judge_summary_2311.log
  %PY% D:\avitoTech\tmp\j_far_trim.py far_muon_lr1_e6 far_imlp_e6 >> runs_judge_summary_2311.log 2>&1
  %PY% paired_v2.py far_muon_lr1_e6:far_imlp_e6 >> runs_judge_summary_2311.log 2>&1
)
echo ==== H25 students vs references (K, R, val) ==== >> runs_judge_summary_2311.log
if exist runs\nn_pair12_imlp_kd_s76\submission.parquet (
  echo --- nn_pair12_imlp_kd_s76 >> runs_judge_summary_2311.log
  %PY% D:\avitoTech\tmp\fable\i_judge.py nn_pair12_imlp_kd_s76 nn_pair12_imlp_s45 >> runs_judge_summary_2311.log 2>&1
  %PY% paired_v2.py nn_pair12_imlp_kd_s76:nn_pair12_imlp_s45 >> runs_judge_summary_2311.log 2>&1
  %PY% D:\avitoTech\tmp\fable\i_judge.py nn_pair12_imlp_kd_s76 nn_pair12_imlp_s47 >> runs_judge_summary_2311.log 2>&1
  %PY% paired_v2.py nn_pair12_imlp_kd_s76:nn_pair12_imlp_s47 >> runs_judge_summary_2311.log 2>&1
)
if exist runs\nn_cv_imlp_kd_s77\submission.parquet (
  echo --- nn_cv_imlp_kd_s77 >> runs_judge_summary_2311.log
  %PY% D:\avitoTech\tmp\fable\i_judge.py nn_cv_imlp_kd_s77 nn_cv_imlp_s46 >> runs_judge_summary_2311.log 2>&1
  %PY% paired_v2.py nn_cv_imlp_kd_s77:nn_cv_imlp_s46 >> runs_judge_summary_2311.log 2>&1
  %PY% D:\avitoTech\tmp\fable\i_judge.py nn_cv_imlp_kd_s77 nn_cv_imlp_s48 >> runs_judge_summary_2311.log 2>&1
  %PY% paired_v2.py nn_cv_imlp_kd_s77:nn_cv_imlp_s48 >> runs_judge_summary_2311.log 2>&1
)
if exist runs\nn_pair12_lead_kd_e12_s78\submission.parquet (
  echo --- nn_pair12_lead_kd_e12_s78 >> runs_judge_summary_2311.log
  %PY% D:\avitoTech\tmp\fable\i_judge.py nn_pair12_lead_kd_e12_s78 nn_pair12_lead_e12_s55 >> runs_judge_summary_2311.log 2>&1
  %PY% paired_v2.py nn_pair12_lead_kd_e12_s78:nn_pair12_lead_e12_s55 >> runs_judge_summary_2311.log 2>&1
  %PY% D:\avitoTech\tmp\fable\i_judge.py nn_pair12_lead_kd_e12_s78 nn_pair12_lead_e12_s57 >> runs_judge_summary_2311.log 2>&1
  %PY% paired_v2.py nn_pair12_lead_kd_e12_s78:nn_pair12_lead_e12_s57 >> runs_judge_summary_2311.log 2>&1
)
echo ==== end >> runs_judge_summary_2311.log
echo done > tasks\098zz_judge_summary.done
