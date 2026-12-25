use crate::data::{fmt_ms_from_us, fmt_us, KernelData, LoadedData, NodeKind, OptNode};
use crate::graph;
use crate::theme;
use egui::{
    Align, Color32, CornerRadius, Layout, Margin, RichText, ScrollArea, Stroke, TextStyle, Ui,
};
use egui_plot::{Bar, BarChart, Legend, Line, Plot, PlotPoints, Points};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq)]
enum ActiveView {
    Overview,
    Kernel(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InspectorTab {
    OverviewHypothesis,
    ScheduleIr,
    GlslCodegen,
    AllTrials,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SortCol {
    Kernel,
    Base,
    Auto,
    Best,
    Speedup,
    GbS,
    Gflops,
    Sol,
    Winner,
}

pub struct ViewerApp {
    root_dir: PathBuf,
    data: LoadedData,
    view: ActiveView,
    selected_node_id: usize,
    inspector_tab: InspectorTab,
    auto_refresh: bool,
    last_refresh_tick: Instant,
    overview_log_scale: bool,
    traj_log_scale: bool,
    sort_col: SortCol,
    sort_asc: bool,
    toast: Option<(String, Instant)>,
}

impl ViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, root_dir: PathBuf) -> Self {
        theme::apply_dark_theme(&cc.egui_ctx);
        let data = LoadedData::load(&root_dir);
        Self {
            root_dir,
            data,
            view: ActiveView::Overview,
            selected_node_id: 0,
            inspector_tab: InspectorTab::OverviewHypothesis,
            auto_refresh: false,
            last_refresh_tick: Instant::now(),
            overview_log_scale: true,
            traj_log_scale: false,
            sort_col: SortCol::Speedup,
            sort_asc: false,
            toast: None,
        }
    }

    fn reload(&mut self) {
        let prev_name = match &self.view {
            ActiveView::Kernel(idx) => self.data.kernels.get(*idx).map(|k| k.name.clone()),
            ActiveView::Overview => None,
        };
        self.data = LoadedData::load(&self.root_dir);
        self.last_refresh_tick = Instant::now();

        if let Some(name) = prev_name {
            if let Some(new_idx) = self.data.kernels.iter().position(|k| k.name == name) {
                self.view = ActiveView::Kernel(new_idx);
                let max_id = self.data.kernels[new_idx].nodes.len().saturating_sub(1);
                if self.selected_node_id > max_id {
                    self.selected_node_id = self.data.kernels[new_idx].best_node_id;
                }
            } else {
                self.view = ActiveView::Overview;
            }
        }
    }

    fn select_kernel(&mut self, idx: usize) {
        if let Some(k) = self.data.kernels.get(idx) {
            self.view = ActiveView::Kernel(idx);
            self.selected_node_id = k.best_node_id;
        }
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }
}

impl eframe::App for ViewerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.auto_refresh {
            let elapsed = self.last_refresh_tick.elapsed();
            if elapsed >= Duration::from_secs(3) {
                self.reload();
            }
            ctx.request_repaint_after(Duration::from_millis(400));
        }

        // Clear stale toast
        if let Some((_, ts)) = &self.toast {
            if ts.elapsed() > Duration::from_secs(3) {
                self.toast = None;
            }
        }

        self.render_top_bar(ctx);
        self.render_sidebar(ctx);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(theme::BG_VOID)
                    .inner_margin(Margin::same(14)),
            )
            .show(ctx, |ui| match self.view.clone() {
                ActiveView::Overview => self.render_overview(ui),
                ActiveView::Kernel(idx) => {
                    if idx < self.data.kernels.len() {
                        self.render_kernel_detail(ui, idx);
                    } else {
                        self.view = ActiveView::Overview;
                    }
                }
            });
    }
}

impl ViewerApp {
    fn render_top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_bar")
            .exact_height(50.0)
            .frame(
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 0)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // Title
                    ui.label(
                        RichText::new("LoopNest-Xe2 Optimization Viewer")
                            .size(16.0)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.add_space(6.0);

                    // GPU Badge
                    theme::badge(ui, "Intel Arc B580 · Xe2 · Mesa ANV", theme::ACCENT_AUTO, 28);
                    ui.add_space(4.0);

                    // Total speedup summary pill
                    let total_txt = format!(
                        "Base {} -> Best {} ({:.2}x)",
                        fmt_ms_from_us(self.data.total_base_us),
                        fmt_ms_from_us(self.data.total_best_us),
                        self.data.total_speedup
                    );
                    theme::badge(ui, &total_txt, theme::ACCENT_BEST, 28);

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // Reload button
                        if ui.button("↻ Reload").clicked() {
                            self.reload();
                            self.show_toast("Reloaded results & budget");
                        }

                        // Auto-refresh toggle
                        let auto_lbl = if self.auto_refresh {
                            "● Auto 3s"
                        } else {
                            "○ Auto 3s"
                        };
                        let btn = egui::Button::new(
                            RichText::new(auto_lbl)
                                .size(12.0)
                                .color(if self.auto_refresh {
                                    theme::ACCENT_BEST
                                } else {
                                    theme::TEXT_SECONDARY
                                }),
                        )
                        .fill(if self.auto_refresh {
                            Color32::from_rgba_unmultiplied(52, 211, 153, 30)
                        } else {
                            theme::BG_ELEVATED
                        });
                        if ui.add(btn).clicked() {
                            self.auto_refresh = !self.auto_refresh;
                            self.last_refresh_tick = Instant::now();
                        }

                        ui.add_space(4.0);

                        // OpenRouter spend pill
                        let limit = if self.data.budget.budget_limit_usd > 0.0 {
                            self.data.budget.budget_limit_usd
                        } else {
                            3.0
                        };
                        let spend_txt = format!(
                            "${:.4} / ${:.2} · {}",
                            self.data.budget.spent_usd,
                            limit,
                            self.data.budget.short_model()
                        );
                        let spend_color = if self.data.budget.spent_usd / limit > 0.8 {
                            theme::ACCENT_WARN
                        } else {
                            theme::ACCENT_AGENT
                        };
                        theme::badge(ui, &spend_txt, spend_color, 30);

                        if let Some((msg, _)) = &self.toast {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(msg)
                                    .size(11.0)
                                    .color(theme::ACCENT_BEST_CYAN),
                            );
                        }
                    });
                });
            });
    }

    fn render_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("kernel_sidebar")
            .resizable(true)
            .default_width(250.0)
            .min_width(210.0)
            .max_width(360.0)
            .frame(
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .inner_margin(Margin::same(10)),
            )
            .show(ctx, |ui| {
                // Overview item
                let ov_selected = self.view == ActiveView::Overview;
                let ov_fill = if ov_selected {
                    Color32::from_rgba_unmultiplied(56, 189, 248, 36)
                } else {
                    theme::BG_PANEL
                };
                let ov_stroke = if ov_selected {
                    Stroke::new(1.2, theme::ACCENT_AUTO)
                } else {
                    Stroke::new(1.0, theme::BORDER_SUBTLE)
                };
                let ov_resp = egui::Frame::NONE
                    .fill(ov_fill)
                    .stroke(ov_stroke)
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("▦  Overview")
                                    .size(13.5)
                                    .strong()
                                    .color(if ov_selected {
                                        theme::TEXT_PRIMARY
                                    } else {
                                        theme::TEXT_SECONDARY
                                    }),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                theme::badge(
                                    ui,
                                    &format!("{} kernels", self.data.kernels.len()),
                                    theme::TEXT_SECONDARY,
                                    25,
                                );
                            });
                        });
                    })
                    .response
                    .interact(egui::Sense::click());
                if ov_resp.clicked() {
                    self.view = ActiveView::Overview;
                }

                ui.add_space(10.0);
                ui.label(
                    RichText::new("KERNELS")
                        .size(10.5)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                ui.add_space(2.0);

                let mut clicked_kernel = None;
                ScrollArea::vertical()
                    .id_salt("sidebar_kernels_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for (idx, k) in self.data.kernels.iter().enumerate() {
                            let selected = self.view == ActiveView::Kernel(idx);
                            let fill = if selected {
                                Color32::from_rgba_unmultiplied(167, 139, 250, 32)
                            } else {
                                theme::BG_PANEL
                            };
                            let stroke = if selected {
                                Stroke::new(1.2, theme::ACCENT_AGENT)
                            } else {
                                Stroke::new(1.0, theme::BORDER_SUBTLE)
                            };

                            let card = egui::Frame::NONE
                                .fill(fill)
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(7))
                                .inner_margin(Margin::symmetric(9, 7))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(&k.name)
                                                .size(12.5)
                                                .strong()
                                                .color(theme::TEXT_PRIMARY),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            theme::badge(
                                                ui,
                                                &format!("{:.2}x", k.speedup),
                                                theme::speedup_color(k.speedup),
                                                30,
                                            );
                                        });
                                    });
                                    ui.add_space(3.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "{} → {} us",
                                                fmt_us(k.base_us),
                                                fmt_us(k.best_us)
                                            ))
                                            .size(11.0)
                                            .monospace()
                                            .color(theme::TEXT_SECONDARY),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            let w_col = theme::stage_color(&k.winner_stage);
                                            theme::badge(ui, &k.winner_stage, w_col, 24);
                                        });
                                    });
                                })
                                .response
                                .interact(egui::Sense::click());

                            if card.clicked() {
                                clicked_kernel = Some(idx);
                            }
                            if card.hovered() {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            ui.add_space(4.0);
                        }
                    });

                if let Some(idx) = clicked_kernel {
                    self.select_kernel(idx);
                }

                // Bottom error indicator if any
                if let Some(err) = &self.data.last_error {
                    ui.add_space(4.0);
                    ui.colored_label(
                        theme::ACCENT_WARN,
                        RichText::new(format!("⚠ {err}")).size(10.0),
                    );
                }
            });
    }

    fn render_overview(&mut self, ui: &mut Ui) {
        ScrollArea::vertical()
            .id_salt("overview_main_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // KPI cards strip
                ui.columns(5, |cols| {
                    kpi_card(
                        &mut cols[0],
                        "TOTAL BASE LATENCY",
                        &fmt_ms_from_us(self.data.total_base_us),
                        &format!("{} kernels", self.data.kernels.len()),
                        theme::ACCENT_BASE,
                    );
                    kpi_card(
                        &mut cols[1],
                        "TOTAL BEST LATENCY",
                        &fmt_ms_from_us(self.data.total_best_us),
                        &format!("saved {:.2} ms", (self.data.total_base_us - self.data.total_best_us).max(0.0) / 1000.0),
                        theme::ACCENT_BEST,
                    );
                    kpi_card(
                        &mut cols[2],
                        "GEOMEAN SPEEDUP",
                        &format!("{:.2}x", self.data.geomean_speedup),
                        &format!("agg {:.2}x", self.data.total_speedup),
                        theme::ACCENT_BEST_CYAN,
                    );
                    kpi_card(
                        &mut cols[3],
                        "PEAK SOL %",
                        &format!("{:.1}%", self.data.peak_sol_pct),
                        "456 GB/s · 12.6 TF",
                        theme::ACCENT_AUTO,
                    );
                    kpi_card(
                        &mut cols[4],
                        "TRIALS VERIFIED",
                        &format!("{} / {}", self.data.passed_trials, self.data.total_trials),
                        &format!("{} LLM calls", self.data.budget.calls),
                        theme::ACCENT_AGENT,
                    );
                });

                ui.add_space(12.0);

                // Grouped Bar Chart card
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Latency Comparison: Baseline vs Auto vs Best")
                                    .size(14.0)
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.selectable_value(&mut self.overview_log_scale, false, "Linear");
                                ui.selectable_value(&mut self.overview_log_scale, true, "Log10");
                                ui.label(
                                    RichText::new("Y-Axis:")
                                        .size(11.5)
                                        .color(theme::TEXT_MUTED),
                                );
                            });
                        });
                        ui.add_space(6.0);

                        let kernel_names: Vec<String> =
                            self.data.kernels.iter().map(|k| k.name.clone()).collect();
                        let log_scale = self.overview_log_scale;

                        let map_y = |us: f64| -> f64 {
                            if log_scale {
                                us.max(0.1).log10()
                            } else {
                                us
                            }
                        };

                        let mut base_bars = Vec::new();
                        let mut auto_bars = Vec::new();
                        let mut best_bars = Vec::new();
                        for (i, k) in self.data.kernels.iter().enumerate() {
                            let x = i as f64;
                            base_bars.push(
                                Bar::new(x - 0.26, map_y(k.base_us))
                                    .width(0.24)
                                    .name(format!("{} Base ({} us)", k.name, fmt_us(k.base_us))),
                            );
                            auto_bars.push(
                                Bar::new(x, map_y(k.auto_us))
                                    .width(0.24)
                                    .name(format!("{} Auto ({} us)", k.name, fmt_us(k.auto_us))),
                            );
                            best_bars.push(
                                Bar::new(x + 0.26, map_y(k.best_us))
                                    .width(0.24)
                                    .name(format!(
                                        "{} Best ({} us, {:.2}x)",
                                        k.name,
                                        fmt_us(k.best_us),
                                        k.speedup
                                    )),
                            );
                        }

                        let c_base = BarChart::new(base_bars)
                            .name("Baseline")
                            .color(Color32::from_rgba_unmultiplied(148, 163, 184, 210));
                        let c_auto = BarChart::new(auto_bars)
                            .name("Best Auto")
                            .color(Color32::from_rgba_unmultiplied(56, 189, 248, 220));
                        let c_best = BarChart::new(best_bars)
                            .name("Winner (Best)")
                            .color(Color32::from_rgba_unmultiplied(52, 211, 153, 235));

                        Plot::new("overview_latency_bars")
                            .height(175.0)
                            .legend(Legend::default())
                            .allow_drag(false)
                            .allow_zoom(false)
                            .allow_scroll(false)
                            .x_axis_formatter(move |mark, _range| {
                                let i = mark.value.round() as isize;
                                if (mark.value - i as f64).abs() < 0.05
                                    && i >= 0
                                    && (i as usize) < kernel_names.len()
                                {
                                    kernel_names[i as usize].clone()
                                } else {
                                    String::new()
                                }
                            })
                            .y_axis_formatter(move |mark, _range| {
                                if log_scale {
                                    let val = 10f64.powf(mark.value);
                                    if val >= 100.0 {
                                        format!("{val:.0} us")
                                    } else {
                                        format!("{val:.1} us")
                                    }
                                } else {
                                    format!("{:.0} us", mark.value)
                                }
                            })
                            .label_formatter(move |name, val| {
                                let us = if log_scale {
                                    10f64.powf(val.y)
                                } else {
                                    val.y
                                };
                                format!("{name}\n{} us", fmt_us(us))
                            })
                            .show(ui, |plot_ui| {
                                plot_ui.bar_chart(c_base);
                                plot_ui.bar_chart(c_auto);
                                plot_ui.bar_chart(c_best);
                            });
                    });

                ui.add_space(12.0);

                // Sortable Summary Table
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Kernel Summary Table")
                                    .size(14.0)
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new("Click header to sort · click row to open graph")
                                        .size(11.0)
                                        .color(theme::TEXT_MUTED),
                                );
                            });
                        });
                        ui.add_space(6.0);

                        let mut order: Vec<usize> = (0..self.data.kernels.len()).collect();
                        let ks = &self.data.kernels;
                        let col = self.sort_col;
                        let asc = self.sort_asc;
                        order.sort_by(|&a, &b| {
                            let ka = &ks[a];
                            let kb = &ks[b];
                            let ord = match col {
                                SortCol::Kernel => ka.name.cmp(&kb.name),
                                SortCol::Base => ka.base_us.partial_cmp(&kb.base_us).unwrap_or(std::cmp::Ordering::Equal),
                                SortCol::Auto => ka.auto_us.partial_cmp(&kb.auto_us).unwrap_or(std::cmp::Ordering::Equal),
                                SortCol::Best => ka.best_us.partial_cmp(&kb.best_us).unwrap_or(std::cmp::Ordering::Equal),
                                SortCol::Speedup => ka.speedup.partial_cmp(&kb.speedup).unwrap_or(std::cmp::Ordering::Equal),
                                SortCol::GbS => ka.best_gb_s.partial_cmp(&kb.best_gb_s).unwrap_or(std::cmp::Ordering::Equal),
                                SortCol::Gflops => ka.best_gflops.partial_cmp(&kb.best_gflops).unwrap_or(std::cmp::Ordering::Equal),
                                SortCol::Sol => ka.best_sol_pct.partial_cmp(&kb.best_sol_pct).unwrap_or(std::cmp::Ordering::Equal),
                                SortCol::Winner => ka.winner_stage.cmp(&kb.winner_stage),
                            };
                            if asc { ord } else { ord.reverse() }
                        });

                        let mut clicked_row = None;
                        egui::Grid::new("overview_summary_table")
                            .striped(true)
                            .num_columns(9)
                            .spacing([18.0, 7.0])
                            .min_col_width(64.0)
                            .show(ui, |ui| {
                                self.sort_header(ui, "Kernel", SortCol::Kernel);
                                self.sort_header(ui, "Base (us)", SortCol::Base);
                                self.sort_header(ui, "Auto (us)", SortCol::Auto);
                                self.sort_header(ui, "Best (us)", SortCol::Best);
                                self.sort_header(ui, "Speedup", SortCol::Speedup);
                                self.sort_header(ui, "GB/s", SortCol::GbS);
                                self.sort_header(ui, "GFLOP/s", SortCol::Gflops);
                                self.sort_header(ui, "SOL %", SortCol::Sol);
                                self.sort_header(ui, "Winner", SortCol::Winner);
                                ui.end_row();

                                for idx in order {
                                    let k = &self.data.kernels[idx];
                                    let name_resp = ui.selectable_label(
                                        false,
                                        RichText::new(&k.name)
                                            .strong()
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    if name_resp.clicked() {
                                        clicked_row = Some(idx);
                                    }
                                    ui.label(RichText::new(fmt_us(k.base_us)).monospace().color(theme::TEXT_SECONDARY));
                                    ui.label(RichText::new(fmt_us(k.auto_us)).monospace().color(theme::ACCENT_AUTO));
                                    ui.label(RichText::new(fmt_us(k.best_us)).monospace().strong().color(theme::ACCENT_BEST));
                                    theme::badge(
                                        ui,
                                        &format!("{:.2}x", k.speedup),
                                        theme::speedup_color(k.speedup),
                                        28,
                                    );
                                    ui.label(RichText::new(format!("{:.1}", k.best_gb_s)).monospace());
                                    ui.label(RichText::new(format!("{:.1}", k.best_gflops)).monospace());
                                    let sol_col = if k.best_sol_pct >= 50.0 {
                                        theme::ACCENT_BEST
                                    } else if k.best_sol_pct >= 15.0 {
                                        theme::ACCENT_AUTO
                                    } else {
                                        theme::TEXT_SECONDARY
                                    };
                                    ui.label(RichText::new(format!("{:.1}%", k.best_sol_pct)).monospace().color(sol_col));
                                    theme::badge(
                                        ui,
                                        &k.winner_stage,
                                        theme::stage_color(&k.winner_stage),
                                        26,
                                    );
                                    ui.end_row();
                                }
                            });

                        if let Some(idx) = clicked_row {
                            self.select_kernel(idx);
                        }
                    });
            });
    }

    fn sort_header(&mut self, ui: &mut Ui, label: &str, col: SortCol) {
        let arrow = if self.sort_col == col {
            if self.sort_asc { " ▲" } else { " ▼" }
        } else {
            ""
        };
        let txt = RichText::new(format!("{label}{arrow}"))
            .size(11.5)
            .strong()
            .color(if self.sort_col == col {
                theme::ACCENT_AUTO
            } else {
                theme::TEXT_MUTED
            });
        if ui.add(egui::Label::new(txt).sense(egui::Sense::click())).clicked() {
            if self.sort_col == col {
                self.sort_asc = !self.sort_asc;
            } else {
                self.sort_col = col;
                self.sort_asc = matches!(col, SortCol::Kernel | SortCol::Winner);
            }
        }
    }

    fn render_kernel_detail(&mut self, ui: &mut Ui, kernel_idx: usize) {
        let kernel = self.data.kernels[kernel_idx].clone();

        ScrollArea::vertical()
            .id_salt(format!("detail_scroll_{}", kernel.name))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // Header strip
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 9))
                    .show(ui, |ui| {
                        ui.horizontal_centered(|ui| {
                            if ui.button("← Overview").clicked() {
                                self.view = ActiveView::Overview;
                            }
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(&kernel.name)
                                    .size(18.0)
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            theme::badge(ui, &kernel.category, theme::ACCENT_AUTO, 26);
                            if !kernel.params.is_empty() {
                                let p_str = kernel
                                    .params
                                    .iter()
                                    .map(|(k, v)| format!("{k}={v}"))
                                    .collect::<Vec<_>>()
                                    .join("  ");
                                ui.label(
                                    RichText::new(p_str)
                                        .size(11.5)
                                        .monospace()
                                        .color(theme::TEXT_MUTED),
                                );
                            }

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                theme::badge(
                                    ui,
                                    &format!("{:.2}x speedup", kernel.speedup),
                                    theme::speedup_color(kernel.speedup),
                                    34,
                                );
                                theme::badge(
                                    ui,
                                    &format!("{} us → {} us", fmt_us(kernel.base_us), fmt_us(kernel.best_us)),
                                    theme::ACCENT_BEST_CYAN,
                                    24,
                                );
                                theme::badge(
                                    ui,
                                    &format!("Winner: {}", kernel.winner_stage),
                                    theme::stage_color(&kernel.winner_stage),
                                    26,
                                );
                            });
                        });
                    });

                ui.add_space(10.0);

                // Optimization Graph Canvas
                let g_out = graph::show_optimization_graph(ui, &kernel, self.selected_node_id);
                if let Some(nid) = g_out.clicked_node {
                    self.selected_node_id = nid;
                }

                ui.add_space(10.0);

                // Performance Trajectory Plot (side-by-side Latency & SOL %)
                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Performance Trajectory Across Auto & Agent Steps")
                                    .size(13.5)
                                    .strong()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.selectable_value(&mut self.traj_log_scale, false, "Linear");
                                ui.selectable_value(&mut self.traj_log_scale, true, "Log10");
                                ui.label(RichText::new("Latency axis:").size(11.0).color(theme::TEXT_MUTED));
                            });
                        });
                        ui.add_space(6.0);

                        let step_labels: Vec<String> =
                            kernel.nodes.iter().map(|n| n.short_label.clone()).collect();
                        let step_meta: Vec<String> = kernel
                            .nodes
                            .iter()
                            .map(|n| {
                                format!(
                                    "{} ({})\nLat: {} us | SOL: {:.1}% | BW: {:.1} GB/s",
                                    n.label,
                                    n.status_label(),
                                    n.time_us.map(fmt_us).unwrap_or_else(|| "—".into()),
                                    n.sol_pct.unwrap_or(0.0),
                                    n.gb_s.unwrap_or(0.0),
                                )
                            })
                            .collect();
                        let log_s = self.traj_log_scale;

                        ui.columns(2, |cols| {
                            // Left: Latency (us)
                            let mut auto_pts = Vec::new();
                            let mut agent_pts = Vec::new();
                            let mut fail_pts = Vec::new();
                            let mut best_pts = Vec::new();
                            let mut all_valid_line = Vec::new();

                            for (i, n) in kernel.nodes.iter().enumerate() {
                                if let Some(us) = n.time_us {
                                    let y = if log_s { us.max(0.1).log10() } else { us };
                                    if !n.is_failed() {
                                        all_valid_line.push([i as f64, y]);
                                    }
                                    if n.is_best_overall {
                                        best_pts.push([i as f64, y]);
                                    } else if n.is_failed() {
                                        fail_pts.push([i as f64, y]);
                                    } else if n.kind == NodeKind::Agent {
                                        agent_pts.push([i as f64, y]);
                                    } else {
                                        auto_pts.push([i as f64, y]);
                                    }
                                }
                            }

                            let sl1 = step_labels.clone();
                            let sm1 = step_meta.clone();
                            cols[0].label(RichText::new("Latency (us) — lower is better").size(11.0).color(theme::TEXT_MUTED));
                            Plot::new(format!("traj_lat_{}", kernel.name))
                                .height(190.0)
                                .legend(Legend::default())
                                .x_axis_formatter(move |mark, _| {
                                    let i = mark.value.round() as isize;
                                    if (mark.value - i as f64).abs() < 0.05 && i >= 0 && (i as usize) < sl1.len() {
                                        sl1[i as usize].clone()
                                    } else {
                                        String::new()
                                    }
                                })
                                .y_axis_formatter(move |mark, _| {
                                    if log_s {
                                        format!("{:.1}", 10f64.powf(mark.value))
                                    } else {
                                        format!("{:.0}", mark.value)
                                    }
                                })
                                .label_formatter(move |_name, val| {
                                    let idx = val.x.round() as isize;
                                    if idx >= 0 && (idx as usize) < sm1.len() {
                                        sm1[idx as usize].clone()
                                    } else {
                                        format!("{:.2}", val.y)
                                    }
                                })
                                .show(&mut cols[0], |pui| {
                                    pui.line(
                                        Line::new(PlotPoints::new(all_valid_line))
                                            .color(Color32::from_rgba_unmultiplied(100, 116, 139, 130))
                                            .width(1.6)
                                            .name("Valid path"),
                                    );
                                    pui.points(Points::new(auto_pts).radius(4.0).color(theme::ACCENT_AUTO).name("Auto"));
                                    pui.points(Points::new(agent_pts).radius(5.0).color(theme::ACCENT_AGENT).name("Agent"));
                                    pui.points(Points::new(fail_pts).radius(4.5).color(theme::ACCENT_FAIL).name("Failed"));
                                    pui.points(Points::new(best_pts).radius(6.5).color(theme::ACCENT_BEST).name("Best"));
                                });

                            // Right: SOL %
                            let mut sol_line = Vec::new();
                            let mut sol_auto = Vec::new();
                            let mut sol_agent = Vec::new();
                            let mut sol_best = Vec::new();
                            let mut sol_fail = Vec::new();

                            for (i, n) in kernel.nodes.iter().enumerate() {
                                if let Some(sol) = n.sol_pct {
                                    if !n.is_failed() {
                                        sol_line.push([i as f64, sol]);
                                    }
                                    if n.is_best_overall {
                                        sol_best.push([i as f64, sol]);
                                    } else if n.is_failed() {
                                        sol_fail.push([i as f64, sol]);
                                    } else if n.kind == NodeKind::Agent {
                                        sol_agent.push([i as f64, sol]);
                                    } else {
                                        sol_auto.push([i as f64, sol]);
                                    }
                                }
                            }

                            let sl2 = step_labels.clone();
                            let sm2 = step_meta.clone();
                            cols[1].label(RichText::new("Roofline SOL % — higher is better").size(11.0).color(theme::TEXT_MUTED));
                            Plot::new(format!("traj_sol_{}", kernel.name))
                                .height(190.0)
                                .legend(Legend::default())
                                .x_axis_formatter(move |mark, _| {
                                    let i = mark.value.round() as isize;
                                    if (mark.value - i as f64).abs() < 0.05 && i >= 0 && (i as usize) < sl2.len() {
                                        sl2[i as usize].clone()
                                    } else {
                                        String::new()
                                    }
                                })
                                .y_axis_formatter(|mark, _| format!("{:.0}%", mark.value))
                                .label_formatter(move |_name, val| {
                                    let idx = val.x.round() as isize;
                                    if idx >= 0 && (idx as usize) < sm2.len() {
                                        sm2[idx as usize].clone()
                                    } else {
                                        format!("{:.1}%", val.y)
                                    }
                                })
                                .show(&mut cols[1], |pui| {
                                    pui.line(
                                        Line::new(PlotPoints::new(sol_line))
                                            .color(Color32::from_rgba_unmultiplied(34, 211, 238, 150))
                                            .width(1.6)
                                            .name("SOL %"),
                                    );
                                    pui.points(Points::new(sol_auto).radius(4.0).color(theme::ACCENT_AUTO).name("Auto"));
                                    pui.points(Points::new(sol_agent).radius(5.0).color(theme::ACCENT_AGENT).name("Agent"));
                                    pui.points(Points::new(sol_fail).radius(4.5).color(theme::ACCENT_FAIL).name("Failed"));
                                    pui.points(Points::new(sol_best).radius(6.5).color(theme::ACCENT_BEST).name("Best"));
                                });
                        });
                    });

                ui.add_space(10.0);

                // Inspector Tabs Panel
                let selected_node = kernel
                    .nodes
                    .iter()
                    .find(|n| n.id == self.selected_node_id)
                    .unwrap_or(&kernel.nodes[kernel.best_node_id]);

                egui::Frame::NONE
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        // Tab bar
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.inspector_tab,
                                InspectorTab::OverviewHypothesis,
                                "Overview & Hypothesis",
                            );
                            ui.selectable_value(
                                &mut self.inspector_tab,
                                InspectorTab::ScheduleIr,
                                "LoopStack IR & Schedule",
                            );
                            ui.selectable_value(
                                &mut self.inspector_tab,
                                InspectorTab::GlslCodegen,
                                "GLSL Codegen",
                            );
                            ui.selectable_value(
                                &mut self.inspector_tab,
                                InspectorTab::AllTrials,
                                format!("All Trials Table ({})", kernel.nodes.len()),
                            );

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                theme::badge(
                                    ui,
                                    selected_node.status_label(),
                                    if selected_node.is_failed() {
                                        theme::ACCENT_FAIL
                                    } else {
                                        theme::ACCENT_BEST
                                    },
                                    30,
                                );
                                ui.label(
                                    RichText::new(format!("Selected: {}", selected_node.label))
                                        .size(12.0)
                                        .strong()
                                        .color(theme::TEXT_SECONDARY),
                                );
                            });
                        });
                        ui.separator();

                        match self.inspector_tab {
                            InspectorTab::OverviewHypothesis => {
                                self.render_tab_overview(ui, &kernel, selected_node);
                            }
                            InspectorTab::ScheduleIr => {
                                self.render_tab_schedule(ui, &kernel, selected_node);
                            }
                            InspectorTab::GlslCodegen => {
                                self.render_tab_glsl(ui, selected_node);
                            }
                            InspectorTab::AllTrials => {
                                if let Some(nid) =
                                    self.render_tab_trials(ui, &kernel, self.selected_node_id)
                                {
                                    self.selected_node_id = nid;
                                }
                            }
                        }
                    });
            });
    }

    fn render_tab_overview(&self, ui: &mut Ui, kernel: &KernelData, node: &OptNode) {
        ui.columns(4, |cols| {
            let lat_txt = node
                .time_us
                .map(|u| format!("{} us", fmt_us(u)))
                .unwrap_or_else(|| "—".into());
            let sp_base = match node.time_us {
                Some(u) if u > 0.0 && kernel.base_us > 0.0 => format!("{:.2}x vs base", kernel.base_us / u),
                _ => "n/a".into(),
            };
            kpi_card(&mut cols[0], "LATENCY", &lat_txt, &sp_base, theme::ACCENT_BEST_CYAN);

            kpi_card(
                &mut cols[1],
                "BANDWIDTH",
                &node.gb_s.map(|v| format!("{v:.1} GB/s")).unwrap_or_else(|| "—".into()),
                &node.sol_pct.map(|v| format!("{v:.1}% SOL")).unwrap_or_else(|| "—".into()),
                theme::ACCENT_AUTO,
            );

            kpi_card(
                &mut cols[2],
                "COMPUTE / ERR",
                &node.gflops.map(|v| format!("{v:.1} GF/s")).unwrap_or_else(|| "—".into()),
                &node.max_abs_err.map(|e| format!("max_err={e:.2e}")).unwrap_or_else(|| "verified".into()),
                if node.is_failed() { theme::ACCENT_FAIL } else { theme::ACCENT_BEST },
            );

            let cost_str = node
                .cost_usd
                .map(|c| format!("${c:.5}"))
                .unwrap_or_else(|| "free (auto)".into());
            let time_str = node
                .elapsed_s
                .map(|t| format!("round {t:.2}s"))
                .unwrap_or_else(|| {
                    node.compile_ms
                        .map(|c| format!("compile {c:.1}ms"))
                        .unwrap_or_else(|| "local sweep".into())
                });
            kpi_card(&mut cols[3], "OPENROUTER COST", &cost_str, &time_str, theme::ACCENT_AGENT);
        });

        ui.add_space(10.0);

        if !node.error.is_empty() {
            egui::Frame::NONE
                .fill(theme::ACCENT_FAIL_BG)
                .stroke(Stroke::new(1.0, theme::ACCENT_FAIL))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("ERROR / FAILURE REASON").size(10.5).strong().color(theme::ACCENT_FAIL));
                    ui.add_space(2.0);
                    ui.label(RichText::new(&node.error).monospace().color(Color32::from_rgb(252, 185, 188)));
                });
            ui.add_space(8.0);
        }

        let hyp = if !node.hypothesis.is_empty() {
            &node.hypothesis
        } else {
            &node.rationale
        };
        if !hyp.is_empty() {
            egui::Frame::NONE
                .fill(theme::BG_PANEL)
                .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new("HYPOTHESIS / RATIONALE")
                            .size(10.5)
                            .strong()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add_space(4.0);
                    ui.label(RichText::new(hyp).size(13.0).color(theme::TEXT_PRIMARY));
                });
        }

        if let Some(grid) = &node.grid {
            ui.add_space(8.0);
            ui.label(
                RichText::new(format!(
                    "Dispatch grid: {:?}   |   Bytes moved: {:.0}   |   FLOPs: {:.0}   |   Agent total cost: ${:.5}",
                    grid, kernel.bytes_moved, kernel.flops, kernel.total_agent_cost_usd
                ))
                .size(11.5)
                .monospace()
                .color(theme::TEXT_SECONDARY),
            );
        }
    }

    fn render_tab_schedule(&self, ui: &mut Ui, kernel: &KernelData, node: &OptNode) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!(
                    "Kernel: {} ({})  ·  FLOPs: {:.0}  ·  Bytes: {:.0}",
                    kernel.name, kernel.category, kernel.flops, kernel.bytes_moved
                ))
                .size(12.0)
                .color(theme::TEXT_SECONDARY),
            );
        });
        ui.add_space(6.0);

        let sched_json = match &node.schedule {
            Some(s) => serde_json::to_string_pretty(s).unwrap_or_else(|_| s.to_string()),
            None => {
                // Fall back to winner schedule if the selected auto/agent node didn't embed its own
                let fallback = kernel.nodes[kernel.best_node_id].schedule.as_ref();
                if let Some(s) = fallback {
                    format!(
                        "// Note: {} did not embed its own schedule JSON; showing winner ({}) schedule:\n{}",
                        node.label,
                        kernel.winner_stage,
                        serde_json::to_string_pretty(s).unwrap_or_else(|_| s.to_string())
                    )
                } else {
                    "// No LoopNest schedule JSON recorded for this revision.".to_string()
                }
            }
        };

        // Trim giant inline custom_glsl string inside schedule JSON display so IR params stay readable
        let cleaned = if let Some(s) = &node.schedule {
            let mut copy = s.clone();
            if let Some(obj) = copy.as_object_mut() {
                if obj.get("custom_glsl").and_then(|x| x.as_str()).is_some() {
                    obj.insert(
                        "custom_glsl".to_string(),
                        serde_json::Value::String("<see GLSL Codegen tab>".to_string()),
                    );
                }
            }
            serde_json::to_string_pretty(&copy).unwrap_or(sched_json)
        } else {
            sched_json
        };

        egui::Frame::NONE
            .fill(Color32::from_rgb(16, 19, 26))
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ScrollArea::both()
                    .id_salt(format!("sched_scroll_{}_{}", kernel.name, node.id))
                    .max_height(360.0)
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(cleaned)
                                    .font(TextStyle::Monospace.resolve(ui.style()))
                                    .color(Color32::from_rgb(203, 213, 225)),
                            )
                            .selectable(true),
                        );
                    });
            });
    }

    fn render_tab_glsl(&mut self, ui: &mut Ui, node: &OptNode) {
        let code = node.glsl.as_deref().unwrap_or("");
        ui.horizontal(|ui| {
            let src = if node.glsl_source.is_empty() {
                "unavailable"
            } else {
                &node.glsl_source
            };
            ui.label(
                RichText::new(format!("Source: {src}  ·  {} lines", code.lines().count()))
                    .size(11.5)
                    .color(theme::TEXT_MUTED),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !code.is_empty() && ui.button("Copy GLSL").clicked() {
                    ui.ctx().copy_text(code.to_string());
                    self.show_toast("Copied GLSL to clipboard");
                }
            });
        });
        ui.add_space(6.0);

        if code.is_empty() {
            ui.colored_label(
                theme::TEXT_MUTED,
                "No GLSL source available for this revision (failed before codegen or missing .comp file).",
            );
            return;
        }

        let numbered = code
            .lines()
            .enumerate()
            .map(|(i, line)| format!("{:>4} │ {line}", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        egui::Frame::NONE
            .fill(Color32::from_rgb(16, 19, 26))
            .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ScrollArea::both()
                    .id_salt(format!("glsl_scroll_{}", node.id))
                    .max_height(420.0)
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(numbered)
                                    .font(TextStyle::Monospace.resolve(ui.style()))
                                    .color(Color32::from_rgb(186, 230, 253)),
                            )
                            .selectable(true),
                        );
                    });
            });
    }

    fn render_tab_trials(
        &self,
        ui: &mut Ui,
        kernel: &KernelData,
        selected_node_id: usize,
    ) -> Option<usize> {
        let mut clicked = None;
        ScrollArea::horizontal()
            .id_salt(format!("trials_table_scroll_{}", kernel.name))
            .show(ui, |ui| {
                egui::Grid::new(format!("all_trials_grid_{}", kernel.name))
                    .striped(true)
                    .num_columns(7)
                    .spacing([16.0, 6.0])
                    .show(ui, |ui| {
                        for h in ["Stage", "Status", "Latency (us)", "GB/s", "GFLOP/s", "SOL %", "Error / Rationale"] {
                            ui.label(RichText::new(h).size(11.0).strong().color(theme::TEXT_MUTED));
                        }
                        ui.end_row();

                        for n in &kernel.nodes {
                            let is_sel = n.id == selected_node_id;
                            let lbl = if n.is_best_overall {
                                format!("★ {}", n.label)
                            } else {
                                n.label.clone()
                            };
                            let resp = ui.selectable_label(
                                is_sel,
                                RichText::new(lbl)
                                    .strong()
                                    .color(if n.is_best_overall {
                                        theme::ACCENT_BEST
                                    } else {
                                        theme::stage_color(&n.stage)
                                    }),
                            );
                            if resp.clicked() {
                                clicked = Some(n.id);
                            }

                            theme::badge(
                                ui,
                                n.status_label(),
                                if n.is_failed() {
                                    theme::ACCENT_FAIL
                                } else {
                                    theme::ACCENT_BEST
                                },
                                28,
                            );

                            ui.label(
                                RichText::new(n.time_us.map(fmt_us).unwrap_or_else(|| "—".into()))
                                    .monospace()
                                    .color(if n.is_best_overall {
                                        theme::ACCENT_BEST
                                    } else {
                                        theme::TEXT_PRIMARY
                                    }),
                            );
                            ui.label(
                                RichText::new(n.gb_s.map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into()))
                                    .monospace(),
                            );
                            ui.label(
                                RichText::new(n.gflops.map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".into()))
                                    .monospace(),
                            );
                            ui.label(
                                RichText::new(n.sol_pct.map(|v| format!("{v:.1}%")).unwrap_or_else(|| "—".into()))
                                    .monospace(),
                            );

                            let note = if !n.error.is_empty() {
                                RichText::new(&n.error).size(11.0).color(theme::ACCENT_FAIL)
                            } else {
                                let txt = if n.rationale.len() > 110 {
                                    format!("{}…", &n.rationale[..110])
                                } else {
                                    n.rationale.clone()
                                };
                                RichText::new(txt).size(11.0).color(theme::TEXT_SECONDARY)
                            };
                            ui.label(note);
                            ui.end_row();
                        }
                    });
            });
        clicked
    }
}

fn kpi_card(ui: &mut Ui, title: &str, value: &str, sub: &str, accent: Color32) {
    egui::Frame::NONE
        .fill(theme::BG_SURFACE)
        .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(title).size(10.0).strong().color(theme::TEXT_MUTED));
            ui.add_space(3.0);
            ui.label(RichText::new(value).size(20.0).strong().monospace().color(accent));
            ui.add_space(2.0);
            ui.label(RichText::new(sub).size(11.0).color(theme::TEXT_SECONDARY));
        });
}
