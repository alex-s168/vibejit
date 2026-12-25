use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Default, Deserialize)]
pub struct BudgetInfo {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub budget_limit_usd: f64,
    #[serde(default)]
    pub spent_usd: f64,
    #[serde(default)]
    pub calls: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
}

impl BudgetInfo {
    pub fn short_model(&self) -> String {
        if self.model.contains("deepseek-v4.1-flash-1214") {
            "dsv4.1-flash-1214".to_string()
        } else if let Some((_, tail)) = self.model.rsplit_once('/') {
            tail.to_string()
        } else if self.model.is_empty() {
            "unknown".to_string()
        } else {
            self.model.clone()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeKind {
    Baseline,
    Auto,
    Agent,
    Megakernel,
}

#[derive(Debug, Clone)]
pub struct OptNode {
    pub id: usize,
    pub kind: NodeKind,
    pub label: String,
    pub short_label: String,
    pub stage: String,
    pub idx_or_round: usize,
    pub ok: bool,
    pub verified: bool,
    pub is_best_auto: bool,
    pub is_best_overall: bool,
    pub time_us: Option<f64>,
    pub gb_s: Option<f64>,
    pub gflops: Option<f64>,
    pub sol_pct: Option<f64>,
    pub max_abs_err: Option<f64>,
    pub grid: Option<Vec<u64>>,
    pub rationale: String,
    pub hypothesis: String,
    pub error: String,
    pub cost_usd: Option<f64>,
    pub elapsed_s: Option<f64>,
    pub schedule: Option<Value>,
    pub glsl: Option<String>,
    pub glsl_source: String,
    pub parent_id: Option<usize>,
    pub min_us: Option<f64>,
    pub p95_us: Option<f64>,
    pub compile_ms: Option<f64>,
}

impl OptNode {
    pub fn is_failed(&self) -> bool {
        !self.ok || !self.verified
    }

    pub fn status_label(&self) -> &'static str {
        if !self.ok {
            "ERR"
        } else if !self.verified {
            "MISMATCH"
        } else {
            "PASS"
        }
    }
}

#[derive(Debug, Clone)]
pub struct KernelData {
    pub name: String,
    pub file_name: String,
    pub category: String,
    pub is_megakernel: bool,
    pub params: BTreeMap<String, Value>,
    pub flops: f64,
    pub bytes_moved: f64,
    pub base_us: f64,
    pub auto_us: f64,
    pub best_us: f64,
    pub best_gb_s: f64,
    pub best_gflops: f64,
    pub best_sol_pct: f64,
    pub winner_stage: String,
    pub speedup: f64,
    pub speedup_vs_auto: f64,
    pub total_agent_cost_usd: f64,
    pub best_node_id: usize,
    pub best_auto_node_id: Option<usize>,
    pub nodes: Vec<OptNode>,
}

#[derive(Debug, Clone)]
pub struct LoadedData {
    pub root_dir: PathBuf,
    pub kernels: Vec<KernelData>,
    pub budget: BudgetInfo,
    pub last_loaded: Instant,
    pub last_error: Option<String>,
    pub total_base_us: f64,
    pub total_best_us: f64,
    pub total_speedup: f64,
    pub geomean_speedup: f64,
    pub peak_sol_pct: f64,
    pub total_trials: usize,
    pub passed_trials: usize,
}

impl LoadedData {
    pub fn load(root_dir: &Path) -> Self {
        let mut errors = Vec::new();

        let budget_path = {
            let p1 = root_dir.join("state").join("budget.json");
            let p2 = root_dir.join("budget.json");
            if p1.exists() { p1 } else { p2 }
        };
        let budget = match fs::read_to_string(&budget_path) {
            Ok(txt) => serde_json::from_str::<BudgetInfo>(&txt).unwrap_or_else(|e| {
                errors.push(format!("budget.json parse error: {e}"));
                BudgetInfo::default()
            }),
            Err(e) => {
                errors.push(format!("budget.json read error: {e}"));
                BudgetInfo::default()
            }
        };

        let results_dir = root_dir.join("results");
        let shaders_dir = root_dir.join("shaders");
        let mut kernels = Vec::new();

        match fs::read_dir(&results_dir) {
            Ok(entries) => {
                let mut paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
                    .collect();
                paths.sort();

                for path in paths {
                    let file_name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown.json")
                        .to_string();
                    match fs::read_to_string(&path) {
                        Ok(txt) => match serde_json::from_str::<Value>(&txt) {
                            Ok(val) => {
                                if file_name.starts_with("megakernel") {
                                    if let Some(k) =
                                        parse_megakernel(&file_name, &val, &shaders_dir)
                                    {
                                        kernels.push(k);
                                    } else {
                                        errors.push(format!("Could not parse {file_name}"));
                                    }
                                } else if let Some(k) =
                                    parse_standard_kernel(&file_name, &val, &shaders_dir)
                                {
                                    kernels.push(k);
                                } else {
                                    errors.push(format!("Could not parse {file_name}"));
                                }
                            }
                            Err(e) => errors.push(format!("{file_name}: {e}")),
                        },
                        Err(e) => errors.push(format!("{file_name}: {e}")),
                    }
                }
            }
            Err(e) => errors.push(format!("results/ read error: {e}")),
        }

        // Compute aggregate metrics (exclude megakernel from standard base->best sum if base==best)
        let mut total_base_us = 0.0;
        let mut total_best_us = 0.0;
        let mut log_sum = 0.0;
        let mut gm_count = 0usize;
        let mut peak_sol_pct = 0.0;
        let mut total_trials = 0usize;
        let mut passed_trials = 0usize;

        for k in &kernels {
            if !k.is_megakernel && k.base_us > 0.0 && k.best_us > 0.0 {
                total_base_us += k.base_us;
                total_best_us += k.best_us;
                log_sum += k.speedup.max(1e-6).ln();
                gm_count += 1;
            }
            if k.best_sol_pct > peak_sol_pct {
                peak_sol_pct = k.best_sol_pct;
            }
            for n in &k.nodes {
                if n.kind != NodeKind::Baseline {
                    total_trials += 1;
                    if !n.is_failed() {
                        passed_trials += 1;
                    }
                }
            }
        }

        let total_speedup = if total_best_us > 0.0 {
            total_base_us / total_best_us
        } else {
            1.0
        };
        let geomean_speedup = if gm_count > 0 {
            (log_sum / gm_count as f64).exp()
        } else {
            1.0
        };

        Self {
            root_dir: root_dir.to_path_buf(),
            kernels,
            budget,
            last_loaded: Instant::now(),
            last_error: if errors.is_empty() {
                None
            } else {
                Some(errors.join(" | "))
            },
            total_base_us,
            total_best_us,
            total_speedup,
            geomean_speedup,
            peak_sol_pct,
            total_trials,
            passed_trials,
        }
    }
}

fn read_shader_file(shaders_dir: &Path, filename: &str) -> Option<(String, String)> {
    let p = shaders_dir.join(filename);
    fs::read_to_string(&p)
        .ok()
        .map(|s| (s, format!("shaders/{filename}")))
}

fn val_f64(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_f64())
}

fn val_bool(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(default)
}

fn val_str(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string()
}

fn val_grid(v: &Value) -> Option<Vec<u64>> {
    v.get("grid")
        .and_then(|g| g.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_u64()).collect())
}

fn parse_standard_kernel(file_name: &str, v: &Value, shaders_dir: &Path) -> Option<KernelData> {
    let name = v
        .get("kernel")
        .and_then(|x| x.as_str())
        .unwrap_or_else(|| file_name.trim_end_matches(".json"))
        .to_string();
    let category = v
        .get("category")
        .and_then(|x| x.as_str())
        .unwrap_or("kernel")
        .to_string();
    let params = v
        .get("params")
        .and_then(|p| p.as_object())
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    let flops = val_f64(v, "flops").unwrap_or(0.0);
    let bytes_moved = val_f64(v, "bytes_moved").unwrap_or(0.0);

    let baseline = v.get("baseline").unwrap_or(&Value::Null);
    let best_auto = v.get("best_auto").unwrap_or(&Value::Null);
    let best = v.get("best").unwrap_or(&Value::Null);

    let base_us = val_f64(baseline, "time_us").unwrap_or(0.0);
    let auto_us = val_f64(best_auto, "time_us").unwrap_or(base_us);
    let best_us = val_f64(best, "time_us").unwrap_or(auto_us);
    let best_gb_s = val_f64(best, "gb_s").unwrap_or(0.0);
    let best_gflops = val_f64(best, "gflops").unwrap_or(0.0);
    let best_sol_pct = val_f64(best, "sol_pct").unwrap_or(0.0);
    let winner_stage = {
        let s = val_str(best, "stage");
        if s.is_empty() {
            "auto".to_string()
        } else {
            s
        }
    };

    let mut nodes = Vec::new();

    // Node 0: Baseline
    let (base_glsl, base_src) = read_shader_file(shaders_dir, &format!("{name}_base.comp"))
        .map(|(g, s)| (Some(g), s))
        .unwrap_or((None, String::new()));

    nodes.push(OptNode {
        id: 0,
        kind: NodeKind::Baseline,
        label: "Baseline".to_string(),
        short_label: "BASE".to_string(),
        stage: "base".to_string(),
        idx_or_round: 0,
        ok: true,
        verified: val_bool(baseline, "verified", true),
        is_best_auto: false,
        is_best_overall: false,
        time_us: Some(base_us),
        gb_s: val_f64(baseline, "gb_s"),
        gflops: val_f64(baseline, "gflops"),
        sol_pct: val_f64(baseline, "sol_pct"),
        max_abs_err: val_f64(baseline, "max_abs_err"),
        grid: None,
        rationale: "Reference unoptimized baseline kernel".to_string(),
        hypothesis: String::new(),
        error: String::new(),
        cost_usd: None,
        elapsed_s: None,
        schedule: None,
        glsl: base_glsl,
        glsl_source: base_src,
        parent_id: None,
        min_us: None,
        p95_us: None,
        compile_ms: None,
    });

    // Auto trials
    let mut best_auto_id: Option<usize> = None;
    let best_auto_rationale = best_auto
        .get("schedule")
        .and_then(|s| s.get("rationale"))
        .and_then(|r| r.as_str())
        .unwrap_or("");
    let best_auto_glsl = best_auto
        .get("glsl")
        .and_then(|x| x.as_str())
        .map(|s| s.to_string());
    let best_auto_sched = best_auto.get("schedule").cloned();
    let best_auto_grid = val_grid(best_auto);
    let best_auto_err = val_f64(best_auto, "max_abs_err");

    if let Some(trials) = v.get("trials").and_then(|t| t.as_array()) {
        for (pos, t) in trials.iter().enumerate() {
            let idx = t.get("idx").and_then(|x| x.as_u64()).unwrap_or(pos as u64) as usize;
            let ok = val_bool(t, "ok", true);
            let verified = val_bool(t, "verified", ok);
            let time_us = val_f64(t, "time_us");
            let rationale = val_str(t, "rationale");
            let error = val_str(t, "error");

            let (glsl, glsl_source) =
                read_shader_file(shaders_dir, &format!("{name}_auto_{idx}.comp"))
                    .map(|(g, s)| (Some(g), s))
                    .unwrap_or((None, String::new()));

            let is_match = ok
                && verified
                && time_us
                    .map(|tu| (tu - auto_us).abs() < 1e-4)
                    .unwrap_or(false)
                && (best_auto_rationale.is_empty() || rationale == best_auto_rationale);

            let id = nodes.len();
            nodes.push(OptNode {
                id,
                kind: NodeKind::Auto,
                label: format!("Auto #{idx}"),
                short_label: format!("a{idx}"),
                stage: format!("auto-{idx}"),
                idx_or_round: idx,
                ok,
                verified,
                is_best_auto: false,
                is_best_overall: false,
                time_us,
                gb_s: val_f64(t, "gb_s"),
                gflops: val_f64(t, "gflops"),
                sol_pct: val_f64(t, "sol_pct"),
                max_abs_err: None,
                grid: None,
                rationale,
                hypothesis: String::new(),
                error,
                cost_usd: None,
                elapsed_s: None,
                schedule: None,
                glsl,
                glsl_source,
                parent_id: Some(0),
                min_us: None,
                p95_us: None,
                compile_ms: None,
            });

            if is_match && best_auto_id.is_none() {
                best_auto_id = Some(id);
            }
        }
    }

    // Fallback match for best_auto by closest time_us
    if best_auto_id.is_none() {
        let mut best_diff = f64::INFINITY;
        for n in &nodes {
            if n.kind == NodeKind::Auto && !n.is_failed() {
                if let Some(tu) = n.time_us {
                    let d = (tu - auto_us).abs();
                    if d < best_diff && d < 0.05 {
                        best_diff = d;
                        best_auto_id = Some(n.id);
                    }
                }
            }
        }
    }

    if let Some(ba_id) = best_auto_id {
        let n = &mut nodes[ba_id];
        n.is_best_auto = true;
        n.schedule = best_auto_sched.clone();
        n.grid = best_auto_grid.clone();
        n.max_abs_err = best_auto_err;
        if best_auto_glsl.is_some() {
            n.glsl = best_auto_glsl.clone();
            n.glsl_source = "results JSON (best_auto)".to_string();
        }
    }

    // Agent history
    let mut total_agent_cost_usd = 0.0;
    let mut prev_agent_id: Option<usize> = best_auto_id.or(Some(0));
    let mut winner_node_id = best_auto_id.unwrap_or(0);

    if let Some(hist) = v.get("agent_history").and_then(|h| h.as_array()) {
        for (pos, h) in hist.iter().enumerate() {
            let round = h
                .get("round")
                .and_then(|x| x.as_u64())
                .unwrap_or((pos + 1) as u64) as usize;
            let ok = val_bool(h, "ok", false);
            let verified = val_bool(h, "verified", false);
            let time_us = val_f64(h, "time_us");
            let hypothesis = val_str(h, "hypothesis");
            let error = val_str(h, "error");
            let cost_usd = val_f64(h, "cost_usd");
            let elapsed_s = val_f64(h, "elapsed_s");
            if let Some(c) = cost_usd {
                total_agent_cost_usd += c;
            }

            let (glsl, glsl_source) =
                read_shader_file(shaders_dir, &format!("{name}_agent_r{round}.comp"))
                    .map(|(g, s)| (Some(g), s))
                    .unwrap_or((None, String::new()));

            let id = nodes.len();
            let stage = format!("agent-r{round}");
            nodes.push(OptNode {
                id,
                kind: NodeKind::Agent,
                label: format!("Agent r{round}"),
                short_label: format!("r{round}"),
                stage: stage.clone(),
                idx_or_round: round,
                ok,
                verified,
                is_best_auto: false,
                is_best_overall: false,
                time_us,
                gb_s: val_f64(h, "gb_s"),
                gflops: val_f64(h, "gflops"),
                sol_pct: val_f64(h, "sol_pct"),
                max_abs_err: None,
                grid: None,
                rationale: hypothesis.clone(),
                hypothesis,
                error,
                cost_usd,
                elapsed_s,
                schedule: None,
                glsl,
                glsl_source,
                parent_id: prev_agent_id,
                min_us: None,
                p95_us: None,
                compile_ms: None,
            });

            if stage == winner_stage {
                winner_node_id = id;
            }
            // Chain from previous valid node if available, otherwise keep chaining linearly for visual flow
            prev_agent_id = Some(id);
        }
    }

    // Attach best metadata to winner node
    if winner_node_id < nodes.len() {
        let n = &mut nodes[winner_node_id];
        n.is_best_overall = true;
        if n.schedule.is_none() {
            n.schedule = best.get("schedule").cloned();
        }
        if n.grid.is_none() {
            n.grid = val_grid(best);
        }
        if n.max_abs_err.is_none() {
            n.max_abs_err = val_f64(best, "max_abs_err");
        }
        if let Some(g) = best.get("glsl").and_then(|x| x.as_str()) {
            n.glsl = Some(g.to_string());
            n.glsl_source = "results JSON (best)".to_string();
        }
        let hyp = val_str(best, "hypothesis");
        if n.hypothesis.is_empty() && !hyp.is_empty() {
            n.hypothesis = hyp;
        }
    }

    let speedup = if best_us > 0.0 {
        base_us / best_us
    } else {
        1.0
    };
    let speedup_vs_auto = if best_us > 0.0 && auto_us > 0.0 {
        auto_us / best_us
    } else {
        1.0
    };

    Some(KernelData {
        name,
        file_name: file_name.to_string(),
        category,
        is_megakernel: false,
        params,
        flops,
        bytes_moved,
        base_us,
        auto_us,
        best_us,
        best_gb_s,
        best_gflops,
        best_sol_pct,
        winner_stage,
        speedup,
        speedup_vs_auto,
        total_agent_cost_usd,
        best_node_id: winner_node_id,
        best_auto_node_id: best_auto_id,
        nodes,
    })
}

fn parse_megakernel(file_name: &str, v: &Value, _shaders_dir: &Path) -> Option<KernelData> {
    let best = v.get("best")?;
    let runs = v.get("runs").and_then(|r| r.as_array());

    let name = file_name.trim_end_matches(".json").to_string();
    let best_us = val_f64(best, "median_us").or_else(|| val_f64(best, "time_us"))?;
    let best_gb_s = val_f64(best, "gb_s").unwrap_or(0.0);
    let best_sol_pct = val_f64(best, "sol_pct").unwrap_or(0.0);
    let bytes_moved = val_f64(best, "bytes_total").unwrap_or(0.0);

    let params = best
        .get("config")
        .and_then(|p| p.as_object())
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();

    let mut nodes = Vec::new();
    let mut worst_valid_us = best_us;
    let mut winner_node_id = 0usize;

    if let Some(runs_arr) = runs {
        for (i, r) in runs_arr.iter().enumerate() {
            let ok = val_bool(r, "ok", false);
            let verified = val_bool(r, "verified", false);
            let time_us = val_f64(r, "median_us").or_else(|| val_f64(r, "time_us"));
            if ok && verified {
                if let Some(tu) = time_us {
                    if tu > worst_valid_us {
                        worst_valid_us = tu;
                    }
                }
            }
            let num_wgs = r.get("num_wgs").and_then(|x| x.as_u64()).unwrap_or(0);
            let wg_size = r.get("wg_size").and_then(|x| x.as_u64()).unwrap_or(0);
            let sg = r.get("subgroup_size").and_then(|x| x.as_u64()).unwrap_or(0);
            let is_best = ok
                && verified
                && time_us.map(|t| (t - best_us).abs() < 1e-3).unwrap_or(false)
                && winner_node_id == 0;

            let id = nodes.len();
            if is_best {
                winner_node_id = id;
            }
            nodes.push(OptNode {
                id,
                kind: NodeKind::Megakernel,
                label: format!("wgs={num_wgs} wg={wg_size} sg={sg}"),
                short_label: format!("m{i}"),
                stage: format!("mega-{num_wgs}x{wg_size}-sg{sg}"),
                idx_or_round: i,
                ok,
                verified,
                is_best_auto: false,
                is_best_overall: is_best,
                time_us,
                gb_s: val_f64(r, "gb_s"),
                gflops: None,
                sol_pct: val_f64(r, "sol_pct"),
                max_abs_err: val_f64(r, "max_abs_err"),
                grid: Some(vec![num_wgs, 1, 1]),
                rationale: format!(
                    "Persistent decode megakernel: {num_wgs} WGs x {wg_size} threads, subgroup_size={sg}"
                ),
                hypothesis: String::new(),
                error: val_str(r, "error"),
                cost_usd: None,
                elapsed_s: None,
                schedule: Some(serde_json::json!({
                    "num_wgs": num_wgs,
                    "wg_size": wg_size,
                    "subgroup_size": sg,
                    "compile_ms": val_f64(r, "compile_ms"),
                    "min_us": val_f64(r, "min_us"),
                    "p95_us": val_f64(r, "p95_us"),
                })),
                glsl: r.get("glsl").and_then(|x| x.as_str()).map(|s| s.to_string()),
                glsl_source: format!("results/{file_name}"),
                parent_id: if id == 0 { None } else { Some(0) },
                min_us: val_f64(r, "min_us"),
                p95_us: val_f64(r, "p95_us"),
                compile_ms: val_f64(r, "compile_ms"),
            });
        }
    }

    if nodes.is_empty() {
        let num_wgs = best.get("num_wgs").and_then(|x| x.as_u64()).unwrap_or(0);
        let wg_size = best.get("wg_size").and_then(|x| x.as_u64()).unwrap_or(0);
        let sg = best
            .get("subgroup_size")
            .and_then(|x| x.as_u64())
            .unwrap_or(0);
        nodes.push(OptNode {
            id: 0,
            kind: NodeKind::Megakernel,
            label: format!("wgs={num_wgs} wg={wg_size} sg={sg}"),
            short_label: "MEGA".to_string(),
            stage: "megakernel".to_string(),
            idx_or_round: 0,
            ok: true,
            verified: val_bool(best, "verified", true),
            is_best_auto: false,
            is_best_overall: true,
            time_us: Some(best_us),
            gb_s: Some(best_gb_s),
            gflops: None,
            sol_pct: Some(best_sol_pct),
            max_abs_err: val_f64(best, "max_abs_err"),
            grid: Some(vec![num_wgs, 1, 1]),
            rationale: format!("Best persistent megakernel ({num_wgs} WGs, wg={wg_size}, sg={sg})"),
            hypothesis: String::new(),
            error: String::new(),
            cost_usd: None,
            elapsed_s: None,
            schedule: Some(best.clone()),
            glsl: best
                .get("glsl")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string()),
            glsl_source: format!("results/{file_name}"),
            parent_id: None,
            min_us: val_f64(best, "min_us"),
            p95_us: val_f64(best, "p95_us"),
            compile_ms: val_f64(best, "compile_ms"),
        });
    }

    let base_us = worst_valid_us;
    let speedup = if best_us > 0.0 {
        base_us / best_us
    } else {
        1.0
    };

    Some(KernelData {
        name,
        file_name: file_name.to_string(),
        category: "megakernel".to_string(),
        is_megakernel: true,
        params,
        flops: 0.0,
        bytes_moved,
        base_us,
        auto_us: best_us,
        best_us,
        best_gb_s,
        best_gflops: 0.0,
        best_sol_pct,
        winner_stage: "megakernel".to_string(),
        speedup,
        speedup_vs_auto: 1.0,
        total_agent_cost_usd: 0.0,
        best_node_id: winner_node_id,
        best_auto_node_id: None,
        nodes,
    })
}

pub fn fmt_us(v: f64) -> String {
    if v >= 1000.0 {
        format!("{v:.1}")
    } else if v >= 100.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.2}")
    }
}

pub fn fmt_ms_from_us(v: f64) -> String {
    format!("{:.2} ms", v / 1000.0)
}
