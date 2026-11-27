use dear_app::{imgui::Condition, run_ui, AppConfig, RunError};

fn main() -> Result<(), RunError> {
    let config = AppConfig {
        window_title: "Hyperfractal".to_owned(),
        window_size: (800.0, 600.0),
        clear_color: [0.1, 0.1, 0.1, 1.0],
        ..Default::default()
    };

    run_ui(config, |ui| {
        ui.window("Hello")
            .size([300.0, 120.0], Condition::FirstUseEver)
            .build(|| {
                ui.text("Hello, world!");
                if ui.button("Click me") {
                    println!("clicked");
                }
            });
    })
}
