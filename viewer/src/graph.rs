use crate::data::{fmt_us, KernelData, NodeKind, OptNode};
use crate::theme;
use egui::epaint::CubicBezierShape;
use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2,
};
use std::collections::{HashMap, HashSet};

pub struct GraphOutput {
    pub clicked_node: Option<usize>,
}

/// Interactive optimization DAG / timeline canvas:
/// Baseline -> Auto candidates (column grid) -> Agent r1..rN chain
/// Highlights the *BEST* path in vivid emerald/cyan and failed nodes in muted red.
pub fn show_optimization_graph(
    ui: &mut Ui,
    kernel: &KernelData,
    selected_node_id: usize,
) -> GraphOutput {
    let mut clicked_node = None;

    let base_nodes: Vec<&OptNode> = kernel
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Baseline)
        .collect();
    let auto_nodes: Vec<&OptNode> = kernel
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Auto || n.kind == NodeKind::Megakernel)
        .collect();
    let agent_nodes: Vec<&OptNode> = kernel
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Agent)
        .collect();

    // Layout geometry
    let node_w = 132.0;
    let node_h = 58.0;
    let pad_x = 26.0;
    let pad_y = 26.0;
    let col_gap = 64.0;
    let row_gap = 14.0;

    // For auto candidates, wrap neatly into columns of at most 6 rows so huge sweeps (e.g. 36) stay compact
    let max_rows_per_col = if auto_nodes.len() > 18 {
        6
    } else if auto_nodes.len() > 10 {
        5
    } else {
        4
    };
    let auto_cols = if auto_nodes.is_empty() {
        0
    } else {
        (auto_nodes.len() + max_rows_per_col - 1) / max_rows_per_col
    };
    let auto_rows = auto_nodes.len().min(max_rows_per_col).max(1);

    let mut positions: HashMap<usize, Pos2> = HashMap::new(); // top-left in local canvas space

    let mut cur_x = pad_x;
    let content_h = (auto_rows as f32) * (node_h + row_gap) - row_gap;
    let total_rows_h = content_h.max(node_h + 24.0);
    let mid_y = pad_y + total_rows_h * 0.5 - node_h * 0.5;

    // Baseline column
    if !base_nodes.is_empty() {
        for (i, n) in base_nodes.iter().enumerate() {
            let y = mid_y + (i as f32) * (node_h + row_gap);
            positions.insert(n.id, Pos2::new(cur_x, y));
        }
        cur_x += node_w + col_gap;
    }

    // Auto / Megakernel grid
    if !auto_nodes.is_empty() {
        let small_gap_x = 18.0;
        let auto_start_y = pad_y + (total_rows_h - content_h).max(0.0) * 0.5;
        for (idx, n) in auto_nodes.iter().enumerate() {
            let col = idx / max_rows_per_col;
            let row = idx % max_rows_per_col;
            let x = cur_x + (col as f32) * (node_w + small_gap_x);
            let y = auto_start_y + (row as f32) * (node_h + row_gap);
            positions.insert(n.id, Pos2::new(x, y));
        }
        cur_x += (auto_cols as f32) * node_w + ((auto_cols.saturating_sub(1)) as f32) * small_gap_x + col_gap;
    }

    // Agent revision chain (horizontal timeline!)
    let agent_gap_x = 38.0;
    for (i, n) in agent_nodes.iter().enumerate() {
        let x = cur_x + (i as f32) * (node_w + agent_gap_x);
        // Subtle vertical wave based on whether it improved over baseline or failed
        let y = if n.is_best_overall {
            mid_y - 10.0
        } else if n.is_failed() {
            mid_y + 18.0
        } else {
            mid_y
        };
        positions.insert(n.id, Pos2::new(x, y));
    }
    if !agent_nodes.is_empty() {
        cur_x += (agent_nodes.len() as f32) * node_w
            + ((agent_nodes.len().saturating_sub(1)) as f32) * agent_gap_x
            + pad_x;
    } else {
        cur_x += pad_x;
    }

    let canvas_w = cur_x.max(ui.available_width());
    let canvas_h = (total_rows_h + pad_y * 2.0 + 48.0).max(460.0);

    // Compute BEST path node set (trace parent pointers from best_node_id back to root)
    let mut best_path_nodes: HashSet<usize> = HashSet::new();
    let mut best_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut cursor = Some(kernel.best_node_id);
    let mut guard = 0;
    while let Some(nid) = cursor {
        if guard > kernel.nodes.len() + 2 {
            break;
        }
        guard += 1;
        best_path_nodes.insert(nid);
        if let Some(node) = kernel.nodes.get(nid) {
            if let Some(pid) = node.parent_id {
                best_edges.insert((pid, nid));
                cursor = Some(pid);
            } else {
                cursor = None;
            }
        } else {
            break;
        }
    }

    // Legend strip
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("OPTIMIZATION GRAPH")
                .size(11.0)
                .strong()
                .color(theme::TEXT_MUTED),
        );
        ui.add_space(10.0);
        legend_dot(ui, theme::ACCENT_BASE, "Base");
        legend_dot(ui, theme::ACCENT_AUTO, "Auto");
        legend_dot(ui, theme::ACCENT_AGENT, "Agent");
        legend_dot(ui, theme::ACCENT_BEST, "*BEST* Path");
        legend_dot(ui, theme::ACCENT_FAIL, "Failed / Mismatch");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new("Click any node to inspect · scroll to pan")
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
        });
    });

    egui::Frame::NONE
        .fill(theme::BG_VOID)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .show(ui, |ui| {
            egui::ScrollArea::both()
                .id_salt(format!("opt_graph_scroll_{}", kernel.name))
                .auto_shrink([false, false])
                .min_scrolled_height(480.0)
                .max_height(640.0)
                .show(ui, |ui| {
                    let (resp, painter) = ui.allocate_painter(
                        Vec2::new(canvas_w, canvas_h),
                        Sense::hover(),
                    );
                    let origin = resp.rect.min;

                    // Subtle dot-grid background
                    let grid_step = 24.0;
                    let gx_start = (origin.x / grid_step).floor() as i32;
                    let gy_start = (origin.y / grid_step).floor() as i32;
                    let gx_end = (resp.rect.max.x / grid_step).ceil() as i32;
                    let gy_end = (resp.rect.max.y / grid_step).ceil() as i32;
                    let dot_color = Color32::from_rgba_unmultiplied(120, 134, 160, 22);
                    for gx in gx_start..=gx_end {
                        for gy in gy_start..=gy_end {
                            painter.circle_filled(
                                Pos2::new(gx as f32 * grid_step, gy as f32 * grid_step),
                                1.0,
                                dot_color,
                            );
                        }
                    }

                    // Column headers
                    let header_y = origin.y + 12.0;
                    if let Some(first_b) = base_nodes.first().and_then(|n| positions.get(&n.id)) {
                        painter.text(
                            Pos2::new(origin.x + first_b.x + node_w * 0.5, header_y),
                            Align2::CENTER_CENTER,
                            "BASELINE",
                            FontId::proportional(10.0),
                            theme::TEXT_MUTED,
                        );
                    }
                    if let Some(first_a) = auto_nodes.first().and_then(|n| positions.get(&n.id)) {
                        let lbl = if kernel.is_megakernel {
                            format!("MEGAKERNEL SWEEP ({})", auto_nodes.len())
                        } else {
                            format!("AUTO SWEEP ({})", auto_nodes.len())
                        };
                        painter.text(
                            Pos2::new(origin.x + first_a.x + node_w * 0.5, header_y),
                            Align2::CENTER_CENTER,
                            lbl,
                            FontId::proportional(10.0),
                            theme::ACCENT_AUTO,
                        );
                    }
                    if let Some(first_ag) = agent_nodes.first().and_then(|n| positions.get(&n.id)) {
                        painter.text(
                            Pos2::new(origin.x + first_ag.x + node_w * 0.5, header_y),
                            Align2::CENTER_CENTER,
                            format!("AGENT REVISIONS ({})", agent_nodes.len()),
                            FontId::proportional(10.0),
                            theme::ACCENT_AGENT,
                        );
                    }

                    // Draw edges (non-best first, then best on top for crisp glow)
                    for pass in 0..2 {
                        for node in &kernel.nodes {
                            let Some(pid) = node.parent_id else {
                                continue;
                            };
                            let is_best_edge = best_edges.contains(&(pid, node.id));
                            if (pass == 0 && is_best_edge) || (pass == 1 && !is_best_edge) {
                                continue;
                            }
                            let (Some(p_pos), Some(c_pos)) =
                                (positions.get(&pid), positions.get(&node.id))
                            else {
                                continue;
                            };
                            let p0 = Pos2::new(origin.x + p_pos.x + node_w, origin.y + p_pos.y + node_h * 0.5);
                            let p3 = Pos2::new(origin.x + c_pos.x, origin.y + c_pos.y + node_h * 0.5);
                            let dx = ((p3.x - p0.x).abs() * 0.45).clamp(24.0, 90.0);
                            let p1 = Pos2::new(p0.x + dx, p0.y);
                            let p2 = Pos2::new(p3.x - dx, p3.y);

                            if is_best_edge {
                                // Outer glow
                                let glow = CubicBezierShape::from_points_stroke(
                                    [p0, p1, p2, p3],
                                    false,
                                    Color32::TRANSPARENT,
                                    Stroke::new(6.0, Color32::from_rgba_unmultiplied(52, 211, 153, 45)),
                                );
                                painter.add(glow);
                                let line = CubicBezierShape::from_points_stroke(
                                    [p0, p1, p2, p3],
                                    false,
                                    Color32::TRANSPARENT,
                                    Stroke::new(2.4, theme::ACCENT_BEST),
                                );
                                painter.add(line);
                            } else {
                                let col = if node.is_failed() {
                                    Color32::from_rgba_unmultiplied(214, 92, 96, 80)
                                } else {
                                    Color32::from_rgba_unmultiplied(104, 115, 136, 75)
                                };
                                let line = CubicBezierShape::from_points_stroke(
                                    [p0, p1, p2, p3],
                                    false,
                                    Color32::TRANSPARENT,
                                    Stroke::new(1.2, col),
                                );
                                painter.add(line);
                            }
                        }
                    }

                    // Draw interactive nodes
                    for node in &kernel.nodes {
                        let Some(local_pos) = positions.get(&node.id) else {
                            continue;
                        };
                        let rect = Rect::from_min_size(
                            Pos2::new(origin.x + local_pos.x, origin.y + local_pos.y),
                            Vec2::new(node_w, node_h),
                        );
                        let node_resp = ui.interact(
                            rect,
                            ui.id().with(("graph_node", &kernel.name, node.id)),
                            Sense::click(),
                        );
                        if node_resp.clicked() {
                            clicked_node = Some(node.id);
                        }

                        let hovered = node_resp.hovered();
                        let selected = node.id == selected_node_id;
                        let on_best_path = best_path_nodes.contains(&node.id);

                        let base_accent = if node.is_failed() {
                            theme::ACCENT_FAIL
                        } else if node.is_best_overall {
                            theme::ACCENT_BEST
                        } else {
                            match node.kind {
                                NodeKind::Baseline => theme::ACCENT_BASE,
                                NodeKind::Auto => theme::ACCENT_AUTO,
                                NodeKind::Agent => theme::ACCENT_AGENT,
                                NodeKind::Megakernel => theme::ACCENT_BEST_CYAN,
                            }
                        };

                        let fill = if node.is_failed() {
                            if hovered {
                                Color32::from_rgb(70, 32, 36)
                            } else {
                                theme::ACCENT_FAIL_BG
                            }
                        } else if node.is_best_overall {
                            if hovered {
                                Color32::from_rgb(22, 62, 52)
                            } else {
                                Color32::from_rgb(18, 48, 42)
                            }
                        } else if hovered {
                            theme::BG_HOVER
                        } else if on_best_path {
                            Color32::from_rgb(26, 39, 44)
                        } else {
                            theme::BG_PANEL
                        };

                        // Best overall outer glow ring
                        if node.is_best_overall {
                            painter.rect_stroke(
                                rect.expand(3.0),
                                CornerRadius::same(9),
                                Stroke::new(
                                    2.0,
                                    Color32::from_rgba_unmultiplied(34, 211, 238, 95),
                                ),
                                StrokeKind::Outside,
                            );
                        }

                        let stroke = if selected {
                            Stroke::new(2.2, Color32::WHITE)
                        } else if node.is_best_overall {
                            Stroke::new(2.0, theme::ACCENT_BEST)
                        } else if hovered {
                            Stroke::new(1.6, base_accent)
                        } else if on_best_path {
                            Stroke::new(1.4, Color32::from_rgba_unmultiplied(52, 211, 153, 180))
                        } else {
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(base_accent.r(), base_accent.g(), base_accent.b(), 95))
                        };

                        painter.rect(rect, CornerRadius::same(7), fill, stroke, StrokeKind::Inside);

                        // Left accent stripe
                        let stripe = Rect::from_min_size(
                            rect.min + Vec2::new(0.0, 6.0),
                            Vec2::new(3.5, node_h - 12.0),
                        );
                        painter.rect_filled(stripe, CornerRadius::same(2), base_accent);

                        // Title row
                        let title_color = if node.is_failed() {
                            Color32::from_rgb(248, 165, 168)
                        } else {
                            theme::TEXT_PRIMARY
                        };
                        painter.text(
                            rect.min + Vec2::new(10.0, 14.0),
                            Align2::LEFT_CENTER,
                            &node.label,
                            FontId::proportional(11.5),
                            title_color,
                        );

                        // Top-right tag (*BEST* / AUTO* / FAIL)
                        if node.is_best_overall {
                            painter.text(
                                Pos2::new(rect.max.x - 6.0, rect.min.y + 14.0),
                                Align2::RIGHT_CENTER,
                                "★BEST",
                                FontId::proportional(9.5),
                                theme::ACCENT_BEST,
                            );
                        } else if node.is_best_auto {
                            painter.text(
                                Pos2::new(rect.max.x - 6.0, rect.min.y + 14.0),
                                Align2::RIGHT_CENTER,
                                "TOP",
                                FontId::proportional(9.5),
                                theme::ACCENT_AUTO,
                            );
                        } else if node.is_failed() {
                            painter.text(
                                Pos2::new(rect.max.x - 6.0, rect.min.y + 14.0),
                                Align2::RIGHT_CENTER,
                                node.status_label(),
                                FontId::proportional(9.0),
                                theme::ACCENT_FAIL,
                            );
                        }

                        // Latency metric line
                        let lat_text = match node.time_us {
                            Some(us) => format!("{} us", fmt_us(us)),
                            None => "— (failed)".to_string(),
                        };
                        painter.text(
                            rect.min + Vec2::new(10.0, 32.0),
                            Align2::LEFT_CENTER,
                            lat_text,
                            FontId::monospace(12.0),
                            if node.is_best_overall {
                                theme::ACCENT_BEST_CYAN
                            } else if node.is_failed() {
                                theme::TEXT_MUTED
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        );

                        // Bottom metric line: speedup or SOL %
                        let sub = match (node.sol_pct, node.time_us) {
                            (Some(sol), Some(us)) if node.kind != NodeKind::Baseline && kernel.base_us > 0.0 && us > 0.0 => {
                                let sp = kernel.base_us / us;
                                format!("{sp:.2}x · {sol:.1}% SOL")
                            }
                            (Some(sol), _) => format!("{sol:.1}% SOL"),
                            _ => "no timing".to_string(),
                        };
                        painter.text(
                            rect.min + Vec2::new(10.0, 47.0),
                            Align2::LEFT_CENTER,
                            sub,
                            FontId::proportional(10.0),
                            theme::TEXT_SECONDARY,
                        );

                        // Hover tooltip
                        node_resp.on_hover_ui(|ui| {
                            ui.set_max_width(320.0);
                            ui.horizontal(|ui| {
                                ui.strong(&node.label);
                                if node.is_best_overall {
                                    theme::badge(ui, "★ BEST", theme::ACCENT_BEST, 40);
                                } else if node.is_failed() {
                                    theme::badge(ui, node.status_label(), theme::ACCENT_FAIL, 40);
                                }
                            });
                            if let Some(us) = node.time_us {
                                ui.label(format!(
                                    "Latency: {} us   |   SOL: {:.1}%",
                                    fmt_us(us),
                                    node.sol_pct.unwrap_or(0.0)
                                ));
                            }
                            if let Some(gb) = node.gb_s {
                                ui.label(format!(
                                    "BW: {:.1} GB/s   |   Compute: {:.1} GFLOP/s",
                                    gb,
                                    node.gflops.unwrap_or(0.0)
                                ));
                            }
                            if !node.error.is_empty() {
                                ui.colored_label(theme::ACCENT_FAIL, &node.error);
                            } else if !node.rationale.is_empty() {
                                let r = if node.rationale.len() > 180 {
                                    format!("{}…", &node.rationale[..180])
                                } else {
                                    node.rationale.clone()
                                };
                                ui.label(egui::RichText::new(r).size(11.0).color(theme::TEXT_SECONDARY));
                            }
                        });
                    }
                });
        });

    GraphOutput { clicked_node }
}

fn legend_dot(ui: &mut Ui, color: Color32, label: &str) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.8, color);
    ui.label(
        egui::RichText::new(label)
            .size(11.0)
            .color(theme::TEXT_SECONDARY),
    );
    ui.add_space(6.0);
}
