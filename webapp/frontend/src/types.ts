export type Role = "viewer" | "operator" | "admin";
export type UnitStatus = "normal" | "warning" | "critical" | "unknown";
export type Severity = "info" | "warning" | "critical";
export type AlertStatus = "open" | "acknowledged" | "investigating" | "resolved";

export interface User { username: string; role: Role; expires_utc?: string }

export interface Health {
  status: string; version: string; notice: string; demo_notice: string;
  auth_configured: boolean; auth_problems: string[]; model_state: string; time_utc: string;
}

export interface Reading {
  id: number; unit_id: number; temperature_c: number | null; door_open: 0 | 1 | null;
  sensor_status: "ok" | "error"; error_code: string; source: "manual" | "csv" | "simulator" | "sensor";
  recorded_utc: string; ingested_utc: string; entered_by: string; import_batch: string; note: string; is_demo: 0 | 1;
}

export interface Unit {
  id: number; unit_code: string; name: string; category: string; location: string; storage_type: string;
  lower_limit_c: number | null; upper_limit_c: number | null; warn_low_c: number | null; warn_high_c: number | null;
  excursion_minutes: number | null; expected_interval_min: number; protocol_ref: string; limits_note: string;
  door_monitoring: 0 | 1; simulator_enabled: 0 | 1; is_demo: 0 | 1; active: 0 | 1; notes: string;
  created_utc: string; updated_utc: string; sensor_key_configured: boolean;
  status: UnitStatus; reason: string; limits_configured: boolean; limits_text: string; stale?: boolean;
  stale_after_min: number; latest_reading: Reading | null;
  last_valid_reading: { recorded_utc: string; temperature_c: number; source: string } | null;
  active_alerts: number; reading_sources: string[]; inventory_count: number;
}

export interface Alert {
  id: number; dedup_key: string; rule: string; scope_type: "storage_unit" | "inventory_item";
  unit_id: number | null; item_id: number | null; severity: Severity; title: string; message: string;
  threshold_text: string; current_value: string; previous_value: string; reading_id: number | null; event_utc: string; last_triggered_utc: string;
  occurrences: number; suppressed_repeats: number; condition_active: 0 | 1; recovered_utc: string | null;
  status: AlertStatus; acknowledged_by: string; acknowledged_utc: string | null; assigned_to: string;
  resolution: string; resolved_by: string; resolved_utc: string | null; is_demo: 0 | 1;
  unit_code?: string | null; item_code?: string | null;
}

export interface AlertEvent { id: number; alert_id: number; utc: string; actor: string; event: string; detail: string }
export interface Notification {
  id: number; alert_id: number; channel: string; recipient: string; status: "pending" | "sent" | "failed" | "skipped";
  attempts: number; last_error: string; created_utc: string; last_attempt_utc: string | null; sent_utc: string | null;
  is_demo: 0 | 1; title?: string;
}
export interface AlertDetail extends Alert {
  events: AlertEvent[]; notifications: Notification[]; readings: Reading[];
  unit: Partial<Unit> | null; item: Item | null;
}

export interface Item {
  id: number; item_code: string; category: string; marker_study: string; unit_id: number | null; position: string;
  registered_utc: string; stored_utc: string | null; status: string; deadline_utc: string | null;
  review_due_utc: string | null; protocol_ref: string; notes: string; is_demo: 0 | 1; created_utc: string;
  updated_utc: string; updated_by: string; unit_code?: string | null; unit_name?: string | null;
  deadline_state?: "" | "approaching" | "missed"; review_overdue?: boolean;
}

export interface AuditEntry { id: number; utc: string; actor: string; action: string; entity: string; entity_id: string; details: string; is_demo: 0 | 1 }

export interface Dashboard {
  counts: {
    units: number; units_demo: number; corneas: number; other_items: number; active_alerts: number;
    critical_alerts: number; overdue_checks: number; status: Record<UnitStatus, number>;
  };
  last_reading_utc: string | null; units: Unit[];
  trends: Record<string, { recorded_utc: string; temperature_c: number; source: string }[]>;
  recent_alerts: Alert[]; recent_actions: AuditEntry[]; demo_visible: boolean; demo_present: boolean;
  simulator_enabled: boolean; scheduler: { last_run_utc: string | null; last_error: string; runs: number };
}

export interface ModelStatus {
  state: "not_loaded" | "loading" | "ready" | "error"; error: string; load_seconds: number | null; notice: string;
  classes: string[]; probability_note: string; device: string; model_id?: string; selected_model?: string; task?: string;
  not_for?: string; model_sha256?: string; training_rows?: number; class_counts?: Record<string, number>; backbone?: string;
  bundle_origin?: string; bundle_created_utc?: string; versions_at_export?: Record<string, string>;
  metrics?: { outer_fold_macro_f1_mean: number; outer_fold_macro_f1_sd: number; oof_macro_f1: number; oof_balanced_accuracy: number; source: string };
  preprocessing?: { handcrafted: number[]; dinov2: string; input: string };
}

export interface PredictionRow {
  input_file: string; sha256: string; predicted_source_group: string; probabilities: Record<string, number>;
  runtime_ms_per_image: number; image?: { format: string; width: number; height: number; frames: number; bytes: number };
}
export interface PredictionBatch {
  batch_id: string; predicted_utc: string; model_id: string; prediction_target: string; notice: string;
  probability_note: string; runtime_ms_total: number; images: number; predictions: PredictionRow[];
  folder?: string; folder_total_images?: number; truncated?: boolean;
}
export interface Sample { name: string; recorded_source_group: string; note: string }

export interface BenchmarkModel {
  model: string; label: string; family: string; group: string; status: string; selected: boolean;
  rank_by_mean_outer_macro_f1: number; outer_fold_macro_f1_mean: number; outer_fold_macro_f1_sd: number;
  oof_macro_f1: number; oof_balanced_accuracy: number; oof_accuracy: number; oof_mcc: number;
  oof_macro_ovr_roc_auc: number; oof_log_loss: number; oof_brier: number; fold_scores: number[];
  per_class: { model: string; class: string; precision: string; recall: string; f1: string; specificity: string; support: string }[];
  confusion: { labels: string[]; matrix: number[][] } | null;
  folds_better: number; folds_worse: number;
}
export interface Results {
  available: boolean; reason?: string; source: string; task: string; classes: string[];
  selection: { rule: string; tie_margin: number; tied_candidates: string[]; selected_model: string; best_mean_outer_macro_f1: number };
  selected: string; models: BenchmarkModel[]; availability: { model: string; status: string; note: string }[];
  experiment_config: Record<string, unknown> | null; files: { name: string; description: string; size: number }[];
  erratum_present: boolean; erratum_summary: string;
  selected_vs_rbf: { selected_mean: number; selected_sd: number; rbf_mean: number | null; rbf_sd: number | null; tie_margin: number };
}

export interface SevImage {
  ref: string; source: "archive" | "workspace"; image_id: string; relative_path: string; filename: string;
  recorded_marker: string; source_folder_group: string; duplicate_group: string; sha256: string;
  also_in_archive?: boolean; annotation_count: number; width: string; height: string;
}
export interface Annotation {
  id: number; image_ref: string; image_sha256: string; relative_path: string; recorded_marker: string;
  source_folder_group: string; duplicate_group: string; sample_id: string; marker: "PAMR" | "ZO-1";
  severity_label: "Control" | "Mild" | "Moderate" | "Severe"; animal_donor_id: string; specimen_id: string;
  field_of_view_id: string; annotator: string; notes: string; entered_by: string; created_utc: string;
  updated_utc: string; revision: number;
}
export interface Readiness {
  marker: string; eligible_images: number; annotations: number; labelled_images: number; missing_labels: number;
  class_counts: Record<string, number>; independent_groups: Record<string, number>;
  checks: { requirement: string; status: "pass" | "fail" | "warn" | "info"; detail: string }[];
  ready_for_training: boolean;
}
export interface SeverityGate {
  available: boolean; message: string; classes: string[]; search_patterns: string[];
  candidates_checked: { directory: string; valid: boolean; reasons: string[] }[];
}

export type Settings = {
  monitoring: { stale_factor: number; default_interval_min: number };
  alerts: { deadline_warning_hours: number; auto_resolve_on_recovery: boolean; rules_enabled: Record<string, boolean> };
  notifications: { browser_enabled: boolean; email_enabled: boolean; email_recipients: string[]; email_min_severity: Severity; max_attempts: number };
  demo: { show_demo_data: boolean; simulator_enabled: boolean; simulator_interval_min: number;
    thresholds: { label: string; lower_limit_c: number; warn_low_c: number; warn_high_c: number; upper_limit_c: number; excursion_minutes: number } };
  sensor: { ingest_enabled: boolean; max_future_skew_min: number };
  inventory: { categories: string[]; statuses: string[]; terminal_statuses: string[] };
};

export interface SystemInfo {
  version: string; notice: string; smtp_configured: boolean;
  scheduler: { last_run_utc: string | null; last_error: string; runs: number; interval_s: number; enabled: boolean };
  model_state: string; users: { username: string; role: Role; source: string; active: number }[];
  auth_problems: string[]; channels: Record<string, string>; sensor_contract: Record<string, unknown>;
}

// ------------------------------------------------------------------ Nucleus module
export interface NucImage {
  image_id: string; filename: string; relative_path: string; scope: string; condition: string; condition_detail: string;
  magnification: string; is_mip: string; width: string; height: string; format: string; mode: string; file_size_bytes: string;
  sha256: string; duplicate_role: string; parent_image_id: string; relation: string; exact_duplicate_group: string;
  near_duplicate_group: string; leakage_group: string; acquisition_group: string; model_eligible: string; exclusion_reason: string;
  quality_issues: string; source_file: string;
}
export interface NucCheck { check: string; value: number; passed: boolean }
export interface NucReadiness { unique_images: number; annotated: number; by_class: Record<string, number>; groups_by_class: Record<string, number>; checks: NucCheck[]; ready_for_training: boolean; next_step: string }
export interface NucModelStatus {
  state: string; error: string; load_seconds: number | null; bundle_present: boolean; model_version?: string; task?: string; notice?: string;
  classes?: string[]; feature_set?: string; estimator?: string; params?: Record<string, unknown>; model_sha256?: string; training_rows?: number;
  class_counts?: Record<string, number>; cv_macro_f1_mean?: number; cv_macro_f1_sd?: number; cv_balanced_accuracy?: number;
  severity_available: boolean; severity_notice: string; probability_note: string; task_id?: string | null; model_kind?: string | null;
}
export interface NucPipelineStep { step: string; state: "done" | "blocked" | "pending" | "partial" | "ready_to_load"; detail?: string }
export interface NucPipeline {
  steps: NucPipelineStep[]; verified_labels: number; verified_by_class: Record<string, number>; unique_images: number; blocker_problems: string[];
  hpc_stages: Record<string, string>; hpc_selection: { candidate: string; family: string; outer_macro_f1_mean: number; outer_macro_f1_sd: number } | null;
  bundle_task: string | null; app_annotations: NucReadiness;
}
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface NucOverview { available: boolean; summary: Record<string, any>; augmentation: Record<string, any>; severity_blocker: { notice: string } | null; severity_readiness: NucReadiness; model: NucModelStatus; pamr_isolation: string }
export interface NucDuplicate { image_a: string; image_b: string; relation: string; sha256_equal: string; phash_hamming: string; max_dihedral_corr_64px: string }
export interface NucView { index: number; transform: string; description: string; seed: string; realised: string; file: string }
export interface NucAugParent { parent_image_id: string; parent_filename: string; parent_group_id: string; label_kind: string; verified_class: string; views: NucView[] }
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface NucAugmentation { summary: Record<string, any>; parents: NucAugParent[]; total_files: number; rules: string[] }
export interface NucPerClass { precision: number; recall: number; f1: number; specificity: number; support: number }
export interface NucPooled {
  macro_f1: number; balanced_accuracy: number; mcc: number; confusion_matrix: number[][]; confusion_matrix_labels: string[];
  per_class: Record<string, NucPerClass>; per_class_roc_auc?: Record<string, number>; per_class_pr_auc?: Record<string, number>; ordinal_metrics_note?: string; quadratic_weighted_kappa?: number | null; mean_absolute_ordinal_error?: number | null;
}
export interface NucMetrics {
  notice: string; classes: string[]; n_images: number; task_id?: string;
  validation: { scheme: string; grouping: string; augmentation: string; independent_test_note: string };
  selected: { feature_set: string; model: string; final_params: Record<string, unknown>; selection_rule: string; tied_candidates: string[]; model_sha256: string };
  training_performance?: { macro_f1?: number; balanced_accuracy?: number; accuracy?: number; note?: string };
  cross_validation: { outer_macro_f1_mean: number; outer_macro_f1_sd: number; outer_balanced_accuracy_mean: number; pooled_oof_mcc_mean_over_repeats: number; pooled_oof_macro_f1_mean_over_repeats: number; pooled_oof_first_repeat: NucPooled };
  baselines?: Record<string, { outer_macro_f1_mean: number; outer_macro_f1_sd: number }>;
  augmentation_ablation?: { feature_set: string; model: string; policy: string; views_per_image: number; outer_macro_f1_mean: number; outer_macro_f1_sd: number }[];
  oof_by_magnification?: Record<string, { n_predictions: number; accuracy: number; true_class_counts_per_repeat: Record<string, number> }>;
}
export interface NucResults { available: boolean; reason?: string; metrics: NucMetrics; comparison: Record<string, string>[]; files: { name: string; bytes: number }[] }
export interface NucPrediction {
  input: string; sha256: string; predicted_class: string; probabilities: Record<string, number>; confidence: number; margin: number;
  normalised_entropy: number; uncertainty: string; warnings: string[]; model_version: string; task: string; evaluation_note?: string; recorded_condition?: string; recorded_severity?: string;
}
export type SeverityGrade = "CONTROL" | "MILD" | "MODERATE" | "SEVERE";
export interface NucProvisionalPrediction {
  task: "corneal_endothelial_severity"; filename: string; sha256: string;
  prediction: SeverityGrade | "INSUFFICIENT_EVIDENCE"; candidate_grade: SeverityGrade | null;
  class_probabilities: Record<SeverityGrade, number> | null; probability_note: string; confidence: number;
  measured_features: Record<string, number | string>; robust_z: Record<string, number>; grading_rationale: string;
  evidence_status: "PROVISIONAL" | "INSUFFICIENT_EVIDENCE"; rubric_version: string; overlay: string;
}
export interface NucProvisionalBatch {
  task: "corneal_endothelial_severity"; evidence_status: "PROVISIONAL"; validated: false; notice: string;
  classes: SeverityGrade[]; rubric_version: string; reference_n: number; images: number; predictions: NucProvisionalPrediction[];
}
export interface NucBatch { batch_id: string; predicted_utc: string; model_version: string; task: string; notice: string; probability_note: string; severity_notice: string; images: number; predictions: NucPrediction[] }
export interface NucAnnotation { id: number; image_id: string; severity_label: string; confidence: string; specimen_id: string; notes: string; annotator: string; revision: number; updated_utc: string }

export type SevClass = "Control" | "Mild" | "Moderate" | "Severe";
export interface NucAiPrediction {
  filename: string; sha256: string; predicted_class: SevClass; probabilities: Record<SevClass, number>; confidence: number;
  margin: number; expected_grade: number; measured_features: Record<string, number>; warnings: string[]; overlay: string; model_version: string;
}
export interface NucAiBatch {
  batch_id: string; predicted_utc: string; task: string; model_version: string; evidence_status: string; notice: string;
  classes: SevClass[]; probability_note: string; images: number; predictions: NucAiPrediction[];
}
export interface NucAiCv { fold_mean: Record<string, [number, number]>; pooled: { accuracy: number; macro_f1: number; balanced_accuracy: number; qwk: number; mae_grades: number; per_class_f1: Record<string, number> };
  macro_f1_ci95: [number, number]; qwk_ci95: [number, number]; confusion?: number[][] }
export interface NucAiModel {
  available: boolean; loaded: boolean; notice?: string; comparison_md?: string;
  manifest?: { model_version: string; model_kind: string; backbone: string; feature_set: string; input_size: number; tta: string; training_images: number;
    training_parents: number; cv_protocol: string; cv_results: NucAiCv; evidence_status: string; notice: string; exported: string;
    real_image_check: { real_pred_counts: number[]; real_control_rate: number; meaning: string };
    synthesis: Record<string, unknown>; levels: Record<string, Record<string, [number, number]>>; selection?: string };
}
