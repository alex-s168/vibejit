mod app;
mod data;
mod graph;
mod theme;

use app::ViewerApp;
use std::path::PathBuf;

const DEFAULT_ROOT: &str = "/home/alex/.gemini/antigravity/scratch/loopnest-xe2";

fn main() -> eframe::Result<()> {
    let mut root_dir = PathBuf::from(DEFAULT_ROOT);
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--root" && i + 1 < args.len() {
            root_dir = PathBuf::from(&args[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LoopNest-Xe2 Optimization Viewer")
            .with_inner_size([1480.0, 900.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "LoopNest-Xe2 Optimization Viewer",
        options,
        Box::new(move |cc| Ok(Box::new(ViewerApp::new(cc, root_dir)))),
    )
}
