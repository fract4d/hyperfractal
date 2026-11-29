//! Interactive viewer UI, image navigation, and render lifecycle.

use std::{
    io::{self, BufWriter},
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use dear_app::{
    imgui::{Condition, Key, MouseButton, NumericFormat, Ui, WindowFlags},
    wgpu, AppWakeHandle, Application, ApplicationStage, ExternalTextureHandle, FrameContext,
    GpuApi, GpuContext, InitializedContext, RunError, ShutdownContext,
};

use crate::{
    fractal::{RenderSpec, TileRect, TILE_SIDE},
    render::{CpuImage, RenderEngine, RenderMessage, RenderSession},
};
use hyperfractal::compiler::typed::{Constant, GuiItem};

const UPDATE_BYTES: usize = 1024 * 1024;
const UPDATE_TIME: Duration = Duration::from_millis(2);
const TILE_BYTES: usize = (TILE_SIDE * TILE_SIDE * 4) as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileAction {
    Open,
    Save,
    SaveAs,
    SaveImage,
    Exit,
}

/// Tracks time and pixel bytes spent updating the image in one GUI frame.
struct UpdateBudget {
    started: Instant,
    bytes: usize,
}

// Checks and accounts for per-frame image update budgets.
impl UpdateBudget {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            bytes: 0,
        }
    }

    fn allows(&self, bytes: usize, now: Instant) -> bool {
        bytes <= UPDATE_BYTES - self.bytes && now.duration_since(self.started) < UPDATE_TIME
    }

    fn charge(&mut self, bytes: usize) {
        self.bytes += bytes;
    }
}

/// Owns the GPU image texture, its view, and renderer registration.
struct ImageTexture {
    texture: wgpu::Texture,
    _view: wgpu::TextureView,
    handle: ExternalTextureHandle,
}

/// Tracks a left-button gesture until it becomes a click or an aspect-locked selection.
#[derive(Default)]
struct ImageInteraction {
    anchor: Option<[f64; 2]>,
    dragging: bool,
}

/// Handles image gestures and draws the active selection without changing the current view.
/// Left click sets the center and zooms in 2x. Right click sets the enter and zooms out 2x.
/// Left click and drag creates an aspect-locked selection.
impl ImageInteraction {
    fn update(&mut self, ui: &Ui) -> Option<([f64; 2], f64)> {
        if !ui.is_mouse_pos_valid() || ui.is_key_pressed_with_repeat(Key::Escape, false) {
            *self = Self::default();
            return None;
        }
        let mouse = ui.mouse_pos();
        let min = ui.item_rect_min();
        let max = ui.item_rect_max();
        let position = [
            (f64::from(mouse[0]) - f64::from(min[0])) / f64::from(max[0] - min[0]),
            (f64::from(mouse[1]) - f64::from(min[1])) / f64::from(max[1] - min[1]),
        ];
        if ui.is_item_clicked_with_button(MouseButton::Right) {
            *self = Self::default();
            return Some((position, 2.0));
        }
        if ui.is_item_clicked_with_button(MouseButton::Left) {
            self.anchor = Some(position);
            self.dragging = false;
        }
        let anchor = self.anchor?;
        self.dragging |= ui.mouse_drag_delta(MouseButton::Left) != [0.0, 0.0];
        let (low, high) = selection_bounds(anchor, position);
        let scale = high[0] - low[0];
        if !ui.is_mouse_down(MouseButton::Left) {
            let dragging = self.dragging;
            *self = Self::default();
            if !ui.is_mouse_released(MouseButton::Left) {
                return None;
            }
            if dragging {
                return (scale > 0.0)
                    .then_some(([(low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0], scale));
            }
            return ui.is_item_hovered().then_some((anchor, 0.5));
        }
        if self.dragging && scale > 0.0 {
            let screen = |point: [f64; 2]| {
                [
                    min[0] + point[0] as f32 * (max[0] - min[0]),
                    min[1] + point[1] as f32 * (max[1] - min[1]),
                ]
            };
            ui.get_window_draw_list()
                .add_rect(screen(low), screen(high), [1.0, 1.0, 0.0, 1.0])
                .thickness(2.0)
                .build();
        }
        None
    }
}

/// Persistent GUI state coordinating background computation and incremental image display.
pub struct FractalApp {
    spec: RenderSpec,
    file_dialog: rfd::FileDialog,
    params_dialog: rfd::FileDialog,
    image_dialog: rfd::FileDialog,
    params_path: Option<PathBuf>,
    search_path: crate::formula::SearchPath,
    file_error: Option<io::Error>,
    exit_requested: bool,
    formula_library: Option<Arc<crate::formula::Library>>,
    last_formula: Option<crate::formula::Selection>,
    #[cfg(test)]
    control_rects: Vec<([f32; 2], [f32; 2])>,
    debug: bool,
    // Defer view changes so the current frame can still draw its registered texture.
    pending_spec: Option<RenderSpec>,
    navigation_error: Option<io::Error>,
    interaction: ImageInteraction,
    workers: usize,
    engine: Option<RenderEngine>,
    session: Option<RenderSession>,
    image: Option<CpuImage>,
    texture: Option<ImageTexture>,
    restoring: Option<usize>,
    wake: Option<AppWakeHandle>,
    error: Option<RunError>,
    started: Instant,
    completed_after: Option<Duration>,
    update_ms: f64,
    update_bytes: usize,
    max_update_ms: f64,
}

// Manages render requests, texture uploads, and render failure state.
impl FractalApp {
    pub fn new(spec: RenderSpec, debug: bool) -> Self {
        let last_formula = Some(spec.formula().clone());
        let formula_library = last_formula.as_ref().map(|s| Arc::clone(&s.library));
        Self {
            spec,
            file_dialog: rfd::FileDialog::new()
                .set_title("Choose an orbit formula library")
                .add_filter("Formula libraries", &["frm", "ufm"])
                .add_filter("All files", &["*"]),
            params_dialog: rfd::FileDialog::new().add_filter("Parameters", &["hf", "params"]),
            image_dialog: rfd::FileDialog::new().add_filter("PNG images", &["png"]),
            params_path: None,
            search_path: crate::formula::SearchPath::default(),
            file_error: None,
            exit_requested: false,
            formula_library,
            last_formula,
            #[cfg(test)]
            control_rects: Vec::new(),
            debug,
            pending_spec: None,
            navigation_error: None,
            interaction: ImageInteraction::default(),
            workers: 0,
            engine: None,
            session: None,
            image: None,
            texture: None,
            restoring: None,
            wake: None,
            error: None,
            started: Instant::now(),
            completed_after: None,
            update_ms: 0.0,
            update_bytes: 0,
            max_update_ms: 0.0,
        }
    }

    pub fn with_params_file(
        mut self,
        path: Option<PathBuf>,
        search_path: crate::formula::SearchPath,
    ) -> Self {
        self.params_path = path;
        self.search_path = search_path;
        self
    }

    fn can_save_image(&self) -> bool {
        self.pending_spec.is_none()
            && self.error.is_none()
            && self
                .image
                .as_ref()
                .is_some_and(|image| image.accepted() == image.spec.tile_count())
    }

    fn file_menu(&self, ui: &Ui) -> Option<FileAction> {
        let mut action = None;
        ui.menu_bar(|| {
            ui.menu("File", || {
                for (label, choice) in [
                    ("Open...", FileAction::Open),
                    ("Save", FileAction::Save),
                    ("Save As...", FileAction::SaveAs),
                    ("Save Image...", FileAction::SaveImage),
                    ("Exit", FileAction::Exit),
                ] {
                    if ui.menu_item_enabled_selected_no_shortcut(
                        label,
                        false,
                        choice != FileAction::SaveImage || self.can_save_image(),
                    ) {
                        action = Some(choice);
                    }
                }
            });
        });
        action
    }

    fn handle_file_action(
        &mut self,
        action: FileAction,
        choose_path: impl FnOnce(FileAction, Option<&Path>) -> Option<PathBuf>,
    ) -> bool {
        if action == FileAction::Exit {
            self.exit_requested = true;
            return false;
        }
        if action == FileAction::SaveImage && !self.can_save_image() {
            let error = io::Error::other("Cannot save an incomplete render");
            eprintln!("File operation failed: {error}");
            self.file_error = Some(error);
            return false;
        }
        let path = if action == FileAction::Save && self.params_path.is_some() {
            self.params_path.clone()
        } else {
            choose_path(action, self.params_path.as_deref())
        };
        let Some(mut path) = path else {
            return false;
        };
        if action != FileAction::Open && path.extension().is_none() {
            path.set_extension(if action == FileAction::SaveImage {
                "png"
            } else {
                "hf"
            });
        }
        let result = match action {
            FileAction::Open => {
                crate::persistence::load_params(&path, &self.search_path).map(|spec| {
                    self.queue_spec(Ok(spec));
                    self.params_path = Some(path.clone());
                    true
                })
            }
            FileAction::Save | FileAction::SaveAs => {
                let spec = self.pending_spec.as_ref().unwrap_or(&self.spec);
                crate::persistence::save_params(&path, spec).map(|_| {
                    self.params_path = Some(path.clone());
                    false
                })
            }
            FileAction::SaveImage => {
                let image = self.image.as_ref().expect("completed image");
                crate::persistence::write_atomic(&path, |file| {
                    image.write_png(BufWriter::new(file))
                })
                .map(|_| false)
            }
            FileAction::Exit => unreachable!("exit handled above"),
        };
        match result {
            Ok(changed) => {
                self.file_error = None;
                changed
            }
            Err(error) => {
                eprintln!("File operation failed: {error}");
                self.file_error = Some(error);
                false
            }
        }
    }

    fn choose_fractal(&mut self, ui: &Ui) -> bool {
        let Some(library) = self.formula_library.clone() else {
            return false;
        };
        let names = library.entries();
        let mut selected = self
            .last_formula
            .as_ref()
            .and_then(|s| names.iter().position(|name| *name == s.definition.name()))
            .unwrap_or(0);
        ui.text("Fractal");
        ui.set_next_item_width(-1.0);
        if !ui.combo_simple_string("##Fractal", &mut selected, &names) {
            return false;
        }
        self.queue_formula_defaults(library.select(
            names[selected],
            &Default::default(),
            &Default::default(),
        ))
    }

    fn control_error(&mut self, error: io::Error) {
        eprintln!("Cannot change formula/view: {error}");
        self.navigation_error = Some(error);
    }

    fn queue_formula(&mut self, selection: io::Result<crate::formula::Selection>) -> bool {
        self.queue_spec(selection.map(|selection| self.spec.clone().with_formula(selection)))
    }

    fn queue_formula_defaults(&mut self, selection: io::Result<crate::formula::Selection>) -> bool {
        self.queue_spec(selection.and_then(|selection| self.spec.reset_for_formula(selection)))
    }

    fn reset_on_home(&mut self, ui: &Ui) -> bool {
        if !ui.is_key_pressed_with_repeat(Key::Home, false) {
            return false;
        }
        let selection = self
            .last_formula
            .as_ref()
            .unwrap_or(self.spec.formula())
            .clone();
        self.queue_formula_defaults(Ok(selection))
    }

    fn queue_spec(&mut self, spec: io::Result<RenderSpec>) -> bool {
        match spec {
            Ok(spec) => {
                self.last_formula = Some(spec.formula().clone());
                self.formula_library = self
                    .last_formula
                    .as_ref()
                    .map(|selection| Arc::clone(&selection.library));
                self.pending_spec = Some(spec);
                self.navigation_error = None;
                self.interaction = ImageInteraction::default();
                true
            }
            Err(error) => {
                self.control_error(error);
                false
            }
        }
    }

    fn file_selected(&mut self, path: Option<PathBuf>) -> bool {
        let Some(path) = path else {
            return false;
        };
        match crate::formula::Library::load(&path) {
            Ok(library) => {
                let entry = library.entries()[0].to_owned();
                let selection = library.select(&entry, &Default::default(), &Default::default());
                self.formula_library = Some(library);
                self.queue_formula_defaults(selection)
            }
            Err(error) => {
                self.control_error(error);
                false
            }
        }
    }

    fn formula_controls(
        &mut self,
        ui: &Ui,
        pick_file: impl FnOnce(Option<&Path>) -> Option<PathBuf>,
    ) -> bool {
        let mut changed = false;
        #[cfg(test)]
        self.control_rects.clear();
        let float_format = NumericFormat::<f64>::new("%.17g").expect("valid f64 format");
        ui.text("Formula controls");
        if ui.button_with_size(
            "Choose formula file...",
            [ui.content_region_avail()[0], 0.0],
        ) {
            let directory = self
                .formula_library
                .as_ref()
                .and_then(|library| library.path.parent());
            let selected = pick_file(directory);
            changed |= self.file_selected(selected);
        }
        if let Some(library) = self.formula_library.clone() {
            ui.text_wrapped(library.path.to_string_lossy());
            let entries = library.entries();
            changed |= self.choose_fractal(ui);
            let selected = self
                .last_formula
                .as_ref()
                .and_then(|s| entries.iter().position(|name| *name == s.definition.name()))
                .unwrap_or(0);
            let use_entry = ui.button("Use entry");
            if use_entry {
                changed |= self.queue_formula_defaults(library.select(
                    entries[selected],
                    &Default::default(),
                    &Default::default(),
                ));
            }
        }
        if let Some(mut selection) = self.last_formula.clone() {
            let definition = Arc::clone(&selection.definition);
            ui.separator();
            ui.text(format!("Parameters: {}", definition.name()));
            let mut order = definition.metadata().gui_order.clone();
            for parameter in definition.parameters() {
                if !order.contains(&GuiItem::Parameter(parameter.id)) {
                    order.push(GuiItem::Parameter(parameter.id));
                }
            }
            for parameter in definition.function_parameters() {
                if !order.contains(&GuiItem::Function(parameter.id)) {
                    order.push(GuiItem::Function(parameter.id));
                }
            }
            let mut edited = false;
            for item in order {
                let edit = match item {
                    GuiItem::Heading(_) => {
                        ui.separator();
                        None
                    }
                    GuiItem::Parameter(id) => {
                        let parameter = &definition.parameters()[id.0];
                        let mut value = selection.value(parameter).clone();
                        ui.text(
                            caption(parameter.caption.as_ref())
                                .unwrap_or_else(|| parameter.name.clone()),
                        );
                        ui.set_next_item_width(-1.0);
                        let label = format!("##{}-param-{}", definition.name(), id.0);
                        let changed = match &mut value {
                            Constant::Bool(value) => ui.checkbox(&label, value),
                            Constant::Int(value) if !parameter.enumeration.is_empty() => {
                                if let Ok(mut selected) = usize::try_from(*value) {
                                    if ui.combo_simple_string(
                                        &label,
                                        &mut selected,
                                        &parameter.enumeration,
                                    ) {
                                        *value =
                                            i32::try_from(selected).expect("bounded enum size");
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    ui.text(format!(
                                        "{}: invalid enumeration default {value}",
                                        parameter.name
                                    ));
                                    false
                                }
                            }
                            Constant::Int(value) => ui.input_int(&label, value),
                            Constant::Float(value) => ui
                                .input_scalar(&label, value)
                                .display_format(float_format.borrowed())
                                .build(),
                            Constant::Complex(value) => ui
                                .input_scalar_n(&label, value)
                                .display_format(float_format.borrowed())
                                .build(),
                            _ => {
                                ui.text(format!(
                                    "{}: resource parameter (not editable)",
                                    parameter.name
                                ));
                                false
                            }
                        };
                        #[cfg(test)]
                        if parameter.datatype.is_core() {
                            self.control_rects
                                .push((ui.item_rect_min(), ui.item_rect_max()));
                        }
                        if ui.is_item_hovered() {
                            ui.tooltip_text(format!(
                                "{}\nType: {} | Min: {:?} | Max: {:?}",
                                caption(parameter.hint.as_ref()).unwrap_or_default(),
                                parameter.datatype.name(),
                                parameter.min,
                                parameter.max
                            ));
                        }
                        changed.then(|| selection.with_value(id, value))
                    }
                    GuiItem::Function(id) => {
                        let parameter = &definition.function_parameters()[id.0];
                        let mut choices = parameter.choices.clone();
                        if !choices.contains(&parameter.default) {
                            choices.insert(0, parameter.default.clone());
                        }
                        let mut selected = choices
                            .iter()
                            .position(|name| name == selection.function(id))
                            .expect("validated function choice");
                        ui.text(
                            caption(parameter.metadata.get("caption"))
                                .unwrap_or_else(|| parameter.name.clone()),
                        );
                        ui.set_next_item_width(-1.0);
                        let label = format!("##{}-func-{}", definition.name(), id.0);
                        let changed = ui.combo_simple_string(&label, &mut selected, &choices);
                        #[cfg(test)]
                        self.control_rects
                            .push((ui.item_rect_min(), ui.item_rect_max()));
                        if ui.is_item_hovered() {
                            if let Some(hint) = caption(parameter.metadata.get("hint")) {
                                ui.tooltip_text(hint);
                            }
                        }
                        changed.then(|| selection.with_function(id, &choices[selected]))
                    }
                };
                if let Some(edit) = edit {
                    match edit {
                        Ok(next) => {
                            selection = next;
                            edited = true;
                        }
                        Err(error) => self.control_error(error),
                    }
                }
            }
            if edited {
                changed |= self.queue_formula(Ok(selection));
            }
        }
        changed
    }

    fn draw_panels(
        &mut self,
        ui: &Ui,
        draw_image: impl FnOnce([f32; 2]),
        pick_file: impl FnOnce(Option<&Path>) -> Option<PathBuf>,
    ) -> (Option<([f64; 2], f64)>, bool) {
        let available = ui.content_region_avail();
        let spacing = ui.clone_style().item_spacing()[0];
        if available[0] <= spacing || available[1] <= 0.0 {
            self.interaction = ImageInteraction::default();
            return (None, false);
        }
        let panel_width = 320.0f32.min((available[0] - spacing) * 0.5);
        let image_width = available[0] - spacing - panel_width;
        let mut navigation = None;
        let mut changed = false;
        ui.child_window("Fractal image")
            .size([image_width, 0.0])
            .flags(WindowFlags::NO_SCROLLBAR | WindowFlags::NO_SCROLL_WITH_MOUSE)
            .build(ui, || {
                let available = ui.content_region_avail();
                if available[0] > 0.0 && available[1] > 0.0 {
                    draw_image(fit_image(
                        [self.spec.width(), self.spec.height()],
                        available,
                    ));
                    if self.error.is_none() {
                        navigation = self.interaction.update(ui);
                    }
                }
            });
        ui.same_line();
        ui.child_window("Formula sidebar")
            .size([panel_width, 0.0])
            .build(ui, || {
                if let Some(error) = &self.file_error {
                    ui.text_colored([1.0, 0.3, 0.3, 1.0], "File operation failed");
                    ui.text_wrapped(error.to_string());
                }
                if let Some(error) = &self.error {
                    ui.text_colored([1.0, 0.3, 0.3, 1.0], "Render failed");
                    ui.text_wrapped(error.to_string());
                } else {
                    changed = self.formula_controls(ui, pick_file);
                    changed |= self.reset_on_home(ui);
                    ui.separator();
                    ui.text_wrapped(self.params_path.as_ref().map_or_else(
                        || "Unsaved parameters".to_owned(),
                        |path| format!("Parameters: {}", path.display()),
                    ));
                    let accepted = self.image.as_ref().map_or(0, CpuImage::accepted);
                    let total = self.spec.tile_count();
                    let status = if self.restoring.is_some() { "Restoring GPU image" }
                        else if self.completed_after.is_some() { "Complete" }
                        else if self.image.is_none() { "Preparing" } else { "Rendering" };
                    ui.text_wrapped(format!("{status}: {accepted}/{total} tiles | {} x {} | {} scalar formula JIT workers | R: restart | Home: defaults",
                        self.spec.width(), self.spec.height(), self.workers));
                    ui.text_wrapped(format!("Image update {} KiB / {:.2} ms (max {:.2} ms)",
                        self.update_bytes / 1024, self.update_ms, self.max_update_ms));
                    ui.text_wrapped("Left: click to zoom in 2x, drag to select | Right: zoom out 2x | Esc: cancel");
                    if let Some(error) = &self.navigation_error {
                        ui.text_colored([1.0, 0.3, 0.3, 1.0], "Cannot change formula/view");
                        ui.text_wrapped(error.to_string());
                    }
                }
            });
        if changed {
            navigation = None;
        }
        (navigation, changed)
    }

    fn validate_gpu(&self, gpu: &GpuApi<'_>, stage: ApplicationStage) -> Result<(), RunError> {
        let limit = gpu.device().limits().max_texture_dimension_2d;
        if self.spec.width() > limit || self.spec.height() > limit {
            return Err(RunError::application(
                stage,
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Image dimensions exceed this GPU's {limit}-pixel texture limit"),
                ),
            ));
        }
        Ok(())
    }

    fn create_texture(
        &mut self,
        gpu: &mut GpuApi<'_>,
        stage: ApplicationStage,
    ) -> Result<(), RunError> {
        self.validate_gpu(gpu, stage)?;
        let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("Fractal image"),
            size: wgpu::Extent3d {
                width: self.spec.width(),
                height: self.spec.height(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let handle = gpu
            .register_external_texture(&view)
            .map_err(|error| RunError::application(stage, error))?;
        self.texture = Some(ImageTexture {
            texture,
            _view: view,
            handle,
        });
        Ok(())
    }

    fn release_texture(
        &mut self,
        gpu: &mut GpuApi<'_>,
        stage: ApplicationStage,
    ) -> Result<(), RunError> {
        if let Some(texture) = &self.texture {
            gpu.unregister_external_texture(texture.handle)
                .map_err(|error| RunError::application(stage, error))?;
        }
        self.texture = None;
        Ok(())
    }

    fn request_render(
        &mut self,
        gpu: &mut GpuApi<'_>,
        stage: ApplicationStage,
    ) -> Result<(), RunError> {
        self.validate_gpu(gpu, stage)?;
        self.interaction = ImageInteraction::default();
        self.release_texture(gpu, stage)?;
        self.session = None;
        self.image = None;
        self.restoring = None;
        self.started = Instant::now();
        self.completed_after = None;
        self.max_update_ms = 0.0;
        let engine = self.engine.as_mut().ok_or_else(|| {
            RunError::application(
                stage,
                io::Error::other("Render engine has not been initialized"),
            )
        })?;
        self.session = Some(
            engine
                .request(self.spec.clone())
                .map_err(|error| RunError::application(stage, error))?,
        );
        Ok(())
    }

    fn upload(
        gpu: &GpuApi<'_>,
        texture: &ImageTexture,
        rect: TileRect,
        pixels: &[u8],
        stride: u32,
    ) {
        gpu.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: rect.x(),
                    y: rect.y(),
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(rect.height()),
            },
            wgpu::Extent3d {
                width: rect.width(),
                height: rect.height(),
                depth_or_array_layers: 1,
            },
        );
    }

    fn update_image(&mut self, gpu: &mut GpuApi<'_>) -> Result<(), RunError> {
        let mut budget = UpdateBudget::new();
        while budget.allows(TILE_BYTES, Instant::now()) {
            if let Some(index) = self.restoring {
                let image = self.image.as_ref().ok_or_else(|| {
                    RunError::application(
                        ApplicationStage::Frame,
                        io::Error::other("Recovery image is missing"),
                    )
                })?;
                if let Some(rect) = image.spec.tile(index) {
                    let texture = self.texture.as_ref().ok_or_else(|| {
                        RunError::application(
                            ApplicationStage::Frame,
                            io::Error::other("Recovery texture is missing"),
                        )
                    })?;
                    let (pixels, stride) = image.tile_pixels(rect);
                    Self::upload(gpu, texture, rect, pixels, stride);
                    budget.charge((rect.width() * rect.height() * 4) as usize);
                    self.restoring = Some(index + 1);
                    continue;
                }
                self.restoring = None;
            }
            let Some(session) = &self.session else {
                break;
            };
            let Some(message) = session
                .try_recv()
                .map_err(|error| RunError::application(ApplicationStage::Frame, error))?
            else {
                break;
            };
            match message {
                RenderMessage::Failed(error) => {
                    return Err(RunError::application(ApplicationStage::Frame, error))
                }
                RenderMessage::Ready(image) => {
                    if image.id != session.id {
                        continue;
                    }
                    if self.image.is_some() {
                        return Err(RunError::application(
                            ApplicationStage::Frame,
                            io::Error::other("Duplicate image preparation"),
                        ));
                    }
                    self.create_texture(gpu, ApplicationStage::Frame)?;
                    let id = image.id;
                    self.image = Some(image);
                    self.engine
                        .as_ref()
                        .ok_or_else(|| {
                            RunError::application(
                                ApplicationStage::Frame,
                                io::Error::other("Render engine is missing"),
                            )
                        })?
                        .activate(id)
                        .map_err(|error| RunError::application(ApplicationStage::Frame, error))?;
                }
                RenderMessage::Tile(tile) => {
                    if tile.id != session.id {
                        continue;
                    }
                    let image = self.image.as_mut().ok_or_else(|| {
                        RunError::application(
                            ApplicationStage::Frame,
                            io::Error::other("Tile arrived before image preparation"),
                        )
                    })?;
                    if image
                        .accept(&tile)
                        .map_err(|error| RunError::application(ApplicationStage::Frame, error))?
                    {
                        let texture = self.texture.as_ref().ok_or_else(|| {
                            RunError::application(
                                ApplicationStage::Frame,
                                io::Error::other("Image texture is missing"),
                            )
                        })?;
                        Self::upload(gpu, texture, tile.rect, &tile.pixels, tile.rect.width() * 4);
                        budget.charge(tile.pixels.len());
                        if image.accepted() == image.spec.tile_count()
                            && self.completed_after.is_none()
                        {
                            self.completed_after = Some(self.started.elapsed());
                            if self.debug {
                                eprintln!(
                                    "Render {} complete in {:.3}s",
                                    image.id,
                                    self.started.elapsed().as_secs_f64()
                                );
                            }
                        }
                    }
                }
            }
        }
        self.update_ms = budget.started.elapsed().as_secs_f64() * 1000.0;
        self.update_bytes = budget.bytes;
        self.max_update_ms = self.max_update_ms.max(self.update_ms);
        if self.restoring.is_some()
            || self
                .session
                .as_ref()
                .is_some_and(RenderSession::has_pending)
        {
            if let Some(wake) = &self.wake {
                wake.request_redraw_at(Instant::now() + Duration::from_millis(16))
                    .map_err(|error| RunError::application(ApplicationStage::Frame, error))?;
            }
        }
        Ok(())
    }

    fn fail_render(&mut self, error: RunError) -> Result<(), RunError> {
        eprintln!("{error}");
        self.interaction = ImageInteraction::default();
        self.error = Some(error);
        self.session = None;
        if let Some(engine) = &mut self.engine {
            engine
                .stop()
                .map_err(|error| RunError::application(ApplicationStage::Frame, error))?;
        }
        Ok(())
    }

    fn start_engine(
        &mut self,
        wake: AppWakeHandle,
        stage: ApplicationStage,
    ) -> Result<(), RunError> {
        if let Some(mut engine) = self.engine.take() {
            engine
                .shutdown()
                .map_err(|error| RunError::application(stage, error))?;
        }
        let worker_wake = wake.clone();
        self.engine = Some(
            RenderEngine::new(self.workers, move || {
                if let Err(error) = worker_wake.request_redraw() {
                    eprintln!("Background redraw stopped: {error}");
                }
            })
            .map_err(|error| RunError::application(stage, error))?,
        );
        self.wake = Some(wake);
        Ok(())
    }
}

// Connects background rendering to dear-app's GUI, GPU recovery, and shutdown lifecycle.
impl Application for FractalApp {
    fn initialized(
        &mut self,
        context: &mut InitializedContext<'_>,
        gpu: &mut GpuContext<'_>,
    ) -> Result<(), RunError> {
        self.validate_gpu(gpu.gpu(), ApplicationStage::Initialized)?;
        self.file_dialog = self.file_dialog.clone().set_parent(context.window());
        self.params_dialog = self.params_dialog.clone().set_parent(context.window());
        self.image_dialog = self.image_dialog.clone().set_parent(context.window());
        self.workers = thread::available_parallelism()
            .map_err(|error| RunError::application(ApplicationStage::Initialized, error))?
            .get()
            .saturating_sub(1)
            .max(1);
        self.start_engine(context.wake_handle(), ApplicationStage::Initialized)?;
        self.request_render(gpu.gpu(), ApplicationStage::Initialized)
    }

    fn frame(&mut self, context: &mut FrameContext<'_>) -> Result<(), RunError> {
        let ui = context.ui();
        if self.error.is_some() && self.pending_spec.is_some() {
            self.start_engine(context.wake_handle(), ApplicationStage::Frame)?;
            self.error = None;
        }
        if self.error.is_none() {
            if let Some(engine) = &mut self.engine {
                if let Err(error) = engine.poll_health() {
                    self.fail_render(RunError::application(ApplicationStage::Frame, error))?;
                }
            }
        }
        if self.error.is_none() {
            let next_spec = self.pending_spec.take();
            if next_spec.is_some() || ui.is_key_pressed_with_repeat(Key::R, false) {
                if let Some(spec) = next_spec {
                    self.spec = spec;
                }
                self.navigation_error = None;
                if let Err(error) = self.request_render(context.gpu(), ApplicationStage::Frame) {
                    self.fail_render(error)?;
                }
            }
            if self.error.is_none() {
                if let Err(error) = self.update_image(context.gpu()) {
                    self.fail_render(error)?;
                }
            }
        }
        let texture_id = self
            .texture
            .as_ref()
            .map(|texture| context.gpu().resolve_external_texture(texture.handle))
            .transpose()
            .map_err(|error| RunError::application(ApplicationStage::Frame, error))?;
        let display = ui.io().display_size();
        let file_dialog = self.file_dialog.clone();
        let mut navigation = None;
        let mut fractal_changed = false;
        let mut file_action = None;
        ui.window("Fractal")
            .position([0.0, 0.0], Condition::Always)
            .size(display, Condition::Always)
            .flags(
                WindowFlags::NO_TITLE_BAR
                    | WindowFlags::NO_MOVE
                    | WindowFlags::NO_RESIZE
                    | WindowFlags::NO_COLLAPSE
                    | WindowFlags::NO_SAVED_SETTINGS
                    | WindowFlags::NO_SCROLLBAR
                    | WindowFlags::NO_SCROLL_WITH_MOUSE
                    | WindowFlags::MENU_BAR,
            )
            .build(|| {
                file_action = self.file_menu(ui);
                if let Some(action) = file_action {
                    let params_dialog = self.params_dialog.clone();
                    let image_dialog = self.image_dialog.clone();
                    fractal_changed = self.handle_file_action(action, |action, current| {
                        let mut dialog = if action == FileAction::SaveImage {
                            image_dialog
                        } else {
                            params_dialog
                        };
                        if let Some(directory) =
                            current.and_then(Path::parent).filter(|path| path.is_dir())
                        {
                            dialog = dialog.set_directory(directory);
                        }
                        if action == FileAction::Open {
                            dialog.set_title("Open parameters").pick_file()
                        } else {
                            let name = current.and_then(Path::file_name).map(|name| {
                                Path::new(name)
                                    .with_extension("hf")
                                    .to_string_lossy()
                                    .into_owned()
                            });
                            dialog
                                .set_title(if action == FileAction::SaveImage {
                                    "Save image"
                                } else {
                                    "Save parameters"
                                })
                                .set_file_name(if action == FileAction::SaveImage {
                                    "fractal.png"
                                } else {
                                    name.as_deref().unwrap_or("untitled.hf")
                                })
                                .save_file()
                        }
                    });
                }
                let menu_changed = fractal_changed;
                (navigation, fractal_changed) = self.draw_panels(
                    ui,
                    |size| {
                        if let Some(texture_id) = texture_id {
                            ui.image(texture_id, size);
                        } else {
                            ui.dummy(size);
                        }
                    },
                    |directory| {
                        let mut dialog = file_dialog;
                        if let Some(directory) = directory.filter(|path| path.is_dir()) {
                            dialog = dialog.set_directory(directory);
                        }
                        dialog.pick_file()
                    },
                );
                fractal_changed |= menu_changed;
                if menu_changed {
                    navigation = None;
                }
            });
        if let Some((position, scale)) = navigation {
            match self.spec.zoom_at(position, scale) {
                Ok(spec) => {
                    self.pending_spec = Some(spec);
                    self.navigation_error = None;
                }
                Err(error) => {
                    eprintln!("Cannot zoom: {error}");
                    self.navigation_error = Some(error);
                }
            }
        }
        if self.exit_requested {
            context.request_exit();
            return Ok(());
        }
        if fractal_changed || navigation.is_some() || file_action.is_some() {
            context
                .wake_handle()
                .request_redraw()
                .map_err(|error| RunError::application(ApplicationStage::Frame, error))?;
        }
        Ok(())
    }

    fn gpu_lost(&mut self, context: &mut GpuContext<'_>) -> Result<(), RunError> {
        self.release_texture(context.gpu(), ApplicationStage::GpuLost)
    }

    fn gpu_recreated(&mut self, context: &mut GpuContext<'_>) -> Result<(), RunError> {
        if self.image.is_some() {
            self.create_texture(context.gpu(), ApplicationStage::GpuRecreated)?;
            self.restoring = Some(0);
        }
        Ok(())
    }

    fn shutdown(&mut self, _context: &mut ShutdownContext<'_>) -> Result<(), RunError> {
        self.session = None;
        if let Some(mut engine) = self.engine.take() {
            engine
                .shutdown()
                .map_err(|error| RunError::application(ApplicationStage::Shutdown, error))?;
        }
        self.texture = None;
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        Ok(())
    }
}

fn caption(value: Option<&Constant>) -> Option<String> {
    match value {
        Some(Constant::Strings(parts)) => Some(parts.join("")),
        _ => None,
    }
}

fn selection_bounds(anchor: [f64; 2], position: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    let direction = [
        if position[0] >= anchor[0] { 1.0 } else { -1.0 },
        if position[1] >= anchor[1] { 1.0 } else { -1.0 },
    ];
    // A square in normalized coordinates has the image's aspect ratio on screen.
    let scale = (position[0] - anchor[0])
        .abs()
        .max((position[1] - anchor[1]).abs())
        .min(if direction[0] > 0.0 {
            1.0 - anchor[0]
        } else {
            anchor[0]
        })
        .min(if direction[1] > 0.0 {
            1.0 - anchor[1]
        } else {
            anchor[1]
        });
    let opposite = [
        anchor[0] + direction[0] * scale,
        anchor[1] + direction[1] * scale,
    ];
    (
        [anchor[0].min(opposite[0]), anchor[1].min(opposite[1])],
        [anchor[0].max(opposite[0]), anchor[1].max(opposite[1])],
    )
}

fn fit_image(image: [u32; 2], available: [f32; 2]) -> [f32; 2] {
    let scale = (available[0] / image[0] as f32).min(available[1] / image[1] as f32);
    [image[0] as f32 * scale, image[1] as f32 * scale]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::test_spec;

    static IMGUI_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn file_menu_open_save_and_save_as_track_successful_paths_and_preserve_cancelled_or_failed_actions(
    ) {
        let first = crate::persistence::TestFile::new("hf");
        let second = crate::persistence::TestFile::new("hf");
        let mut app = FractalApp::new(test_spec(19, 11, [1.25, -0.5], 0.75, 77).unwrap(), false);
        assert!(
            !app.handle_file_action(FileAction::Save, |action, current| {
                assert_eq!(action, FileAction::Save);
                assert!(current.is_none());
                Some(first.0.with_extension(""))
            })
        );
        assert_eq!(app.params_path.as_ref(), Some(&first.0));
        app.pending_spec = Some(app.spec.zoom_at([0.75, 0.25], 0.5).unwrap());
        let expected = app.pending_spec.as_ref().unwrap().center();
        assert!(!app.handle_file_action(FileAction::Save, |_, _| panic!(
            "Save should reuse the current path"
        )));
        assert_eq!(
            crate::persistence::load_params(&first.0, &app.search_path)
                .unwrap()
                .center(),
            expected
        );
        assert!(
            !app.handle_file_action(FileAction::SaveAs, |_, _| Some(second.0.with_extension("")))
        );
        assert_eq!(app.params_path.as_ref(), Some(&second.0));
        for action in [FileAction::Open, FileAction::SaveAs] {
            assert!(!app.handle_file_action(action, |_, _| None));
            assert_eq!(app.params_path.as_ref(), Some(&second.0));
        }
        assert!(!app.handle_file_action(FileAction::Open, |_, _| Some(first.0.join("missing.hf"))));
        assert!(app.file_error.is_some());
        assert_eq!(app.params_path.as_ref(), Some(&second.0));
        assert!(!app.handle_file_action(FileAction::SaveAs, |_, _| Some(
            first.0.join("unwritable.hf")
        )));
        assert!(app.file_error.is_some());
        assert_eq!(app.params_path.as_ref(), Some(&second.0));
        assert!(app.handle_file_action(FileAction::Open, |_, _| Some(first.0.clone())));
        assert!(app.file_error.is_none());
        assert_eq!(app.params_path.as_ref(), Some(&first.0));
        let loaded = app.pending_spec.as_ref().unwrap();
        assert_eq!(
            (loaded.center(), loaded.span(), loaded.iterations()),
            (expected, 0.375, 77)
        );
    }

    #[test]
    fn save_image_exports_only_complete_current_pixels_and_exit_does_not_open_a_dialog() {
        let file = crate::persistence::TestFile::new("png");
        let spec = test_spec(3, 1, [3.0, 0.0], 0.1, 2).unwrap();
        let mut app = FractalApp::new(spec.clone(), false);
        assert!(!app.can_save_image());
        assert!(
            !app.handle_file_action(FileAction::SaveImage, |_, _| panic!(
                "incomplete images must not prompt"
            ))
        );
        assert!(!file.0.exists());
        let mut engine = RenderEngine::new(1, || {}).unwrap();
        let image = engine.render_complete(spec).unwrap();
        engine.shutdown().unwrap();
        let mut expected = Vec::new();
        image.write_png(&mut expected).unwrap();
        app.image = Some(image);
        assert!(app.can_save_image());
        assert!(!app.handle_file_action(FileAction::SaveImage, |_, _| Some(file.0.clone())));
        assert!(app.file_error.is_none());
        assert_eq!(std::fs::read(&file.0).unwrap(), expected);
        app.pending_spec = Some(app.spec.zoom_at([0.5, 0.5], 0.5).unwrap());
        assert!(!app.can_save_image());
        app.handle_file_action(FileAction::Exit, |_, _| panic!("Exit must not prompt"));
        assert!(app.exit_requested);
    }

    #[test]
    fn startup_controls_are_visible_and_stacked_to_the_right_of_the_image() {
        let _guard = IMGUI_TEST_LOCK.lock().unwrap();
        for name in ["Mandelbrot", "Burning Ship"] {
            for display in [[800.0, 600.0], [360.0, 600.0]] {
                let selection = crate::formula::standard_library()
                    .select(name, &Default::default(), &Default::default())
                    .unwrap();
                let mut app = FractalApp::new(RenderSpec::default_view(selection).unwrap(), false);
                assert_eq!(app.spec.formula().definition.name(), name);
                assert_eq!(app.last_formula.as_ref().unwrap().definition.name(), name);
                let mut context = dear_app::imgui::Context::create();
                context.set_ini_filename::<PathBuf>(None).unwrap();
                context.io_mut().set_display_size(display);
                context.io_mut().set_delta_time(1.0 / 60.0);
                context
                    .font_atlas()
                    .try_claim_legacy_renderer()
                    .unwrap()
                    .build();
                for _ in 0..2 {
                    let ui = context.frame();
                    ui.window("Layout test")
                        .position([0.0, 0.0], Condition::Always)
                        .size(display, Condition::Always)
                        .flags(
                            WindowFlags::NO_TITLE_BAR
                                | WindowFlags::NO_RESIZE
                                | WindowFlags::MENU_BAR,
                        )
                        .build(|| {
                            assert!(app.file_menu(ui).is_none());
                            let menu_bottom = ui.item_rect_max()[1];
                            let mut image = ([0.0; 2], [0.0; 2]);
                            let (navigation, changed) = app.draw_panels(
                                ui,
                                |size| {
                                    ui.dummy(size);
                                    image = (ui.item_rect_min(), ui.item_rect_max());
                                },
                                |_| panic!("startup must not open a picker"),
                            );
                            let sidebar = (ui.item_rect_min(), ui.item_rect_max());
                            assert!(navigation.is_none() && !changed);
                            assert!(image.1[0] > image.0[0] && image.1[1] > image.0[1]);
                            assert!(image.0[1] > menu_bottom, "image must be below the menu bar");
                            assert!(
                                sidebar.0[0] > image.1[0],
                                "sidebar must be to the right, not above/below"
                            );
                            assert!(sidebar.1[0] <= display[0] && sidebar.1[1] <= display[1]);
                            assert_eq!(
                                app.control_rects.len(),
                                2,
                                "bailout value and function must be drawn without selecting a file"
                            );
                            for rect in &app.control_rects {
                                assert!(rect.0[0] >= sidebar.0[0] && rect.1[0] <= sidebar.1[0]);
                                assert!(rect.0[1] >= sidebar.0[1] && rect.1[1] <= sidebar.1[1]);
                            }
                            assert!(
                                app.control_rects[0].1[1] < app.control_rects[1].0[1],
                                "controls must form a vertical stack"
                            );
                        });
                    let _ = context.render_legacy();
                }
            }
        }
    }

    #[test]
    fn file_picker_selection_loads_a_library_and_cancel_keeps_the_current_view() {
        let mut app = FractalApp::new(test_spec(1024, 768, [-0.5, 0.0], 3.5, 1000).unwrap(), false);
        let original = Arc::clone(&app.last_formula.as_ref().unwrap().definition);
        assert!(!app.file_selected(None));
        assert!(app.pending_spec.is_none());
        assert!(Arc::ptr_eq(
            &original,
            &app.last_formula.as_ref().unwrap().definition
        ));
        let path = crate::formula::fixture_library().path.clone();
        assert!(app.file_selected(Some(path.clone())));
        assert_eq!(
            app.last_formula.as_ref().unwrap().definition.name(),
            "Dynamic"
        );
        assert_eq!(
            app.spec.formula().definition.name(),
            "Mandelbrot",
            "selection changes are deferred until the next frame"
        );
        assert_eq!(
            app.pending_spec
                .as_ref()
                .unwrap()
                .formula()
                .definition
                .name(),
            "Dynamic"
        );
        let selected = Arc::clone(&app.last_formula.as_ref().unwrap().definition);
        assert!(!app.file_selected(None));
        assert!(Arc::ptr_eq(
            &selected,
            &app.last_formula.as_ref().unwrap().definition
        ));
        assert!(!app.file_selected(Some(path.with_file_name("missing-formula-library.frm"))));
        assert!(app.navigation_error.is_some());
        assert!(Arc::ptr_eq(
            &selected,
            &app.last_formula.as_ref().unwrap().definition
        ));
    }

    #[test]
    fn formula_schema_controls_draw_and_queue_validated_shared_snapshots() {
        let _guard = IMGUI_TEST_LOCK.lock().unwrap();
        let library = crate::formula::fixture_library();
        let selection = library
            .select("Dynamic", &Default::default(), &Default::default())
            .unwrap();
        let definition = Arc::clone(&selection.definition);
        let spec = test_spec(137, 79, [-1.5, -0.5], 1.25, 200)
            .unwrap()
            .with_formula(selection.clone());
        let mut app = FractalApp::new(spec, false);
        let mut context = dear_app::imgui::Context::create();
        context
            .set_ini_filename::<std::path::PathBuf>(None)
            .unwrap();
        context.io_mut().set_display_size([640.0, 480.0]);
        context.io_mut().set_delta_time(1.0 / 60.0);
        context
            .font_atlas()
            .try_claim_legacy_renderer()
            .unwrap()
            .build();
        let ui = context.frame();
        ui.window("Formula test")
            .size([600.0, 450.0], Condition::Always)
            .build(|| {
                assert!(!app.formula_controls(ui, |_| None));
            });
        let _ = context.render_legacy();
        assert!(app.pending_spec.is_none());
        let scale = definition
            .parameters()
            .iter()
            .find(|p| p.name == "@scale")
            .unwrap()
            .id;
        let warp = definition.function_parameters()[0].id;
        assert!(!app.queue_formula(selection.with_value(scale, Constant::Float(0.0))));
        assert!(app.navigation_error.is_some());
        assert!(app.pending_spec.is_none());
        let changed = selection
            .with_value(scale, Constant::Float(2.0))
            .unwrap()
            .with_function(warp, "cos");
        assert!(app.queue_formula(changed));
        assert_eq!(app.spec.formula().function(warp), "sin");
        let pending = app.pending_spec.take().unwrap();
        assert_eq!(pending.formula().function(warp), "cos");
        assert_eq!(
            pending.formula_context().center,
            app.spec.formula_context().center
        );
        assert_eq!(
            pending.formula_context().magnification,
            app.spec.formula_context().magnification
        );
        assert_eq!(pending.formula_context().maxiter, 200);
        assert!(Arc::ptr_eq(&definition, &pending.formula().definition));
        let zoomed = pending.zoom_at([0.25, 0.75], 0.5).unwrap();
        assert!(Arc::ptr_eq(&definition, &zoomed.formula().definition));
        assert_eq!(zoomed.formula().function(warp), "cos");
        assert_eq!(
            zoomed.formula().value(&definition.parameters()[scale.0]),
            &Constant::Float(2.0)
        );
        assert!(test_spec(1, 1, [0.0, 0.0], 1.0, u32::MAX).is_err());
    }

    #[test]
    fn fractal_dropdown_queues_switches_without_changing_the_current_view() {
        let _guard = IMGUI_TEST_LOCK.lock().unwrap();
        let mut context = dear_app::imgui::Context::create();
        context
            .set_ini_filename::<std::path::PathBuf>(None)
            .unwrap();
        context.io_mut().set_display_size([640.0, 480.0]);
        context.io_mut().set_delta_time(1.0 / 60.0);
        context.io_mut().set_config_input_trickle_event_queue(false);
        context
            .font_atlas()
            .try_claim_legacy_renderer()
            .unwrap()
            .build();
        let mut app = FractalApp::new(
            test_spec(137, 79, [-1.5, -0.5], 1.25, 200)
                .unwrap()
                .with_formula(
                    crate::formula::fixture_library()
                        .select("Dynamic", &Default::default(), &Default::default())
                        .unwrap(),
                ),
            false,
        );
        let padding = context.style().window_padding()[1];
        fn draw(ui: &Ui, app: &mut FractalApp) -> (bool, [f32; 2], [f32; 2], f32, f32) {
            let mut changed = false;
            let mut center = [0.0; 2];
            let mut bottom = [0.0; 2];
            ui.window("Selector test")
                .position([10.0, 20.0], Condition::Always)
                .size([400.0, 240.0], Condition::Always)
                .flags(WindowFlags::NO_TITLE_BAR | WindowFlags::NO_MOVE | WindowFlags::NO_RESIZE)
                .build(|| {
                    changed = app.choose_fractal(ui);
                    let low = ui.item_rect_min();
                    let high = ui.item_rect_max();
                    center = [(low[0] + high[0]) * 0.5, (low[1] + high[1]) * 0.5];
                    bottom = [low[0], high[1]];
                });
            (
                changed,
                center,
                bottom,
                ui.text_line_height(),
                ui.text_line_height_with_spacing(),
            )
        }
        for (expected, expected_center, magnification, maxiter) in [
            ("Spin", [-1.25, 0.5], 2.0, 31),
            ("Dynamic", [1.5, -0.25], 1.75, 73),
        ] {
            let index = app
                .formula_library
                .as_ref()
                .unwrap()
                .entries()
                .iter()
                .position(|&name| name == expected)
                .unwrap();
            let (changed, center, bottom, height, spacing) = draw(context.frame(), &mut app);
            assert!(!changed);
            let _ = context.render_legacy();
            context.io_mut().add_mouse_pos_event(center);
            assert!(!draw(context.frame(), &mut app).0);
            let _ = context.render_legacy();
            context
                .io_mut()
                .add_mouse_button_event(MouseButton::Left, true);
            assert!(!draw(context.frame(), &mut app).0);
            let _ = context.render_legacy();
            context
                .io_mut()
                .add_mouse_button_event(MouseButton::Left, false);
            assert!(!draw(context.frame(), &mut app).0);
            let _ = context.render_legacy();
            context.io_mut().add_mouse_pos_event([
                bottom[0] + 10.0,
                bottom[1] + padding + height * 0.5 + index as f32 * spacing,
            ]);
            assert!(!draw(context.frame(), &mut app).0);
            let _ = context.render_legacy();
            context
                .io_mut()
                .add_mouse_button_event(MouseButton::Left, true);
            assert!(!draw(context.frame(), &mut app).0);
            let _ = context.render_legacy();
            let previous = app.spec.formula().definition.name().to_owned();
            context
                .io_mut()
                .add_mouse_button_event(MouseButton::Left, false);
            assert!(draw(context.frame(), &mut app).0);
            let _ = context.render_legacy();
            assert_eq!(app.spec.formula().definition.name(), previous);
            let pending = app.pending_spec.take().unwrap();
            assert_eq!(pending.formula().definition.name(), expected);
            assert_eq!(pending.width(), 137);
            assert_eq!(pending.height(), 79);
            assert_eq!(pending.formula_context().center, expected_center);
            assert_eq!(pending.formula_context().magnification, magnification);
            assert_eq!(pending.formula_context().maxiter, maxiter);
            app.spec = pending;
            assert!(!draw(context.frame(), &mut app).0);
            let _ = context.render_legacy();
        }
    }

    #[test]
    fn home_restores_current_formula_defaults_and_does_not_repeat_while_held() {
        let _guard = IMGUI_TEST_LOCK.lock().unwrap();
        let selection = crate::formula::fixture_library()
            .select("Dynamic", &Default::default(), &Default::default())
            .unwrap();
        let definition = Arc::clone(&selection.definition);
        let scale = definition
            .parameters()
            .iter()
            .find(|p| p.name == "@scale")
            .unwrap()
            .id;
        let warp = definition.function_parameters()[0].id;
        let changed = selection
            .with_value(scale, Constant::Float(2.0))
            .unwrap()
            .with_function(warp, "cos")
            .unwrap();
        let mut app = FractalApp::new(
            test_spec(137, 79, [3.0, -2.0], 0.1, 200)
                .unwrap()
                .with_formula(changed),
            false,
        );
        let mut context = dear_app::imgui::Context::create();
        context.set_ini_filename::<PathBuf>(None).unwrap();
        context.io_mut().set_display_size([800.0, 600.0]);
        context.io_mut().set_delta_time(1.0 / 60.0);
        context.io_mut().set_config_input_trickle_event_queue(false);
        context
            .font_atlas()
            .try_claim_legacy_renderer()
            .unwrap()
            .build();
        context.io_mut().add_key_event(Key::Home, true);
        for expected_changed in [true, false] {
            let ui = context.frame();
            ui.window("Home test")
                .position([0.0, 0.0], Condition::Always)
                .size([800.0, 600.0], Condition::Always)
                .build(|| {
                    let (navigation, changed) =
                        app.draw_panels(ui, |size| ui.dummy(size), |_| None);
                    assert_eq!(changed, expected_changed);
                    assert!(navigation.is_none());
                });
            let _ = context.render_legacy();
            if expected_changed {
                assert_eq!(app.spec.formula_context().center, [3.0, -2.0]);
                let reset = app.pending_spec.take().unwrap();
                assert_eq!((reset.width(), reset.height()), (137, 79));
                assert_eq!(reset.formula_context().center, [1.5, -0.25]);
                assert_eq!(reset.formula_context().magnification, 1.75);
                assert_eq!(reset.formula_context().maxiter, 73);
                assert_eq!(
                    reset.formula().value(&definition.parameters()[scale.0]),
                    &Constant::Float(1.0)
                );
                assert_eq!(reset.formula().function(warp), "sin");
                assert!(Arc::ptr_eq(&definition, &reset.formula().definition));
                app.spec = reset;
            } else {
                assert!(app.pending_spec.is_none());
            }
        }
    }

    #[test]
    fn image_clicks_use_displayed_bounds_and_ignore_holds_and_outside_clicks() {
        let _guard = IMGUI_TEST_LOCK.lock().unwrap();
        let mut context = dear_app::imgui::Context::create();
        context
            .set_ini_filename::<std::path::PathBuf>(None)
            .unwrap();
        context.io_mut().set_display_size([640.0, 480.0]);
        context.io_mut().set_delta_time(1.0 / 60.0);
        context.io_mut().set_config_input_trickle_event_queue(false);
        context
            .font_atlas()
            .try_claim_legacy_renderer()
            .unwrap()
            .build();
        for size in [[400.0, 200.0], [200.0, 100.0]] {
            let mut interaction = ImageInteraction::default();
            let mut draw = |ui: &Ui| {
                let mut click = None;
                ui.window("Click test")
                    .position([10.0, 20.0], Condition::Always)
                    .size([600.0, 440.0], Condition::Always)
                    .flags(
                        WindowFlags::NO_TITLE_BAR | WindowFlags::NO_MOVE | WindowFlags::NO_RESIZE,
                    )
                    .build(|| {
                        ui.set_cursor_screen_pos([40.0, 80.0]);
                        ui.image(dear_app::imgui::TextureId::new(1), size);
                        click = interaction.update(ui);
                    });
                click
            };
            assert_eq!(draw(context.frame()), None);
            let _ = context.render_legacy();
            for (position, button, expected) in [
                ([0.75, 0.25], MouseButton::Left, Some(([0.75, 0.25], 0.5))),
                ([0.75, 0.25], MouseButton::Right, Some(([0.75, 0.25], 2.0))),
                ([0.75, 0.25], MouseButton::Middle, None),
                ([1.1, 0.25], MouseButton::Left, None),
                ([0.75, -0.1], MouseButton::Right, None),
            ] {
                context.io_mut().add_mouse_pos_event([
                    40.0 + position[0] * size[0],
                    80.0 + position[1] * size[1],
                ]);
                context.io_mut().add_mouse_button_event(button, true);
                assert_eq!(
                    draw(context.frame()),
                    if button == MouseButton::Right {
                        expected
                    } else {
                        None
                    }
                );
                let _ = context.render_legacy();
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
                context.io_mut().add_mouse_button_event(button, false);
                assert_eq!(
                    draw(context.frame()),
                    if button == MouseButton::Left {
                        expected
                    } else {
                        None
                    }
                );
                let _ = context.render_legacy();
            }

            for end in [
                [0.75, 0.6],
                [0.25, 0.6],
                [0.6, 0.25],
                [0.25, 0.4],
                [1.5, 1.0],
            ] {
                context
                    .io_mut()
                    .add_mouse_pos_event([40.0 + size[0] / 2.0, 80.0 + size[1] / 2.0]);
                context
                    .io_mut()
                    .add_mouse_button_event(MouseButton::Left, true);
                assert_eq!(draw(context.frame()), None);
                let baseline_vertices = context.render_legacy().total_vtx_count();
                context
                    .io_mut()
                    .add_mouse_pos_event([40.0 + end[0] * size[0], 80.0 + end[1] * size[1]]);
                assert_eq!(draw(context.frame()), None);
                assert!(context.render_legacy().total_vtx_count() > baseline_vertices);
                context
                    .io_mut()
                    .add_mouse_button_event(MouseButton::Left, false);
                let (low, high) = selection_bounds([0.5, 0.5], end.map(f64::from));
                let expected = (
                    [(low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0],
                    high[0] - low[0],
                );
                let actual = draw(context.frame()).unwrap();
                for (actual, expected) in actual.0.into_iter().zip(expected.0) {
                    assert!((actual - expected).abs() < 1e-6);
                }
                assert!((actual.1 - expected.1).abs() < 1e-6);
                let _ = context.render_legacy();
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
            }

            for (anchor, end) in [([0.5, 0.5], [0.5, 0.5]), ([0.0, 0.5], [-0.1, 0.9])] {
                context
                    .io_mut()
                    .add_mouse_pos_event([40.0 + anchor[0] * size[0], 80.0 + anchor[1] * size[1]]);
                context
                    .io_mut()
                    .add_mouse_button_event(MouseButton::Left, true);
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
                context
                    .io_mut()
                    .add_mouse_pos_event([40.0 + size[0] * 0.75, 80.0 + size[1] * 0.75]);
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
                context
                    .io_mut()
                    .add_mouse_pos_event([40.0 + end[0] * size[0], 80.0 + end[1] * size[1]]);
                context
                    .io_mut()
                    .add_mouse_button_event(MouseButton::Left, false);
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
            }

            for lose_focus in [false, true] {
                context
                    .io_mut()
                    .add_mouse_pos_event([40.0 + size[0] / 2.0, 80.0 + size[1] / 2.0]);
                context
                    .io_mut()
                    .add_mouse_button_event(MouseButton::Left, true);
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
                context
                    .io_mut()
                    .add_mouse_pos_event([40.0 + size[0] * 0.75, 80.0 + size[1] * 0.75]);
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
                if lose_focus {
                    context.io_mut().add_focus_event(false);
                } else {
                    context.io_mut().add_key_event(Key::Escape, true);
                }
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
                context.io_mut().add_key_event(Key::Escape, false);
                context
                    .io_mut()
                    .add_mouse_button_event(MouseButton::Left, false);
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
                context.io_mut().add_focus_event(true);
                assert_eq!(draw(context.frame()), None);
                let _ = context.render_legacy();
            }
        }
    }

    #[test]
    fn selection_keeps_anchor_and_aspect_ratio_in_all_directions_and_at_edges() {
        for (anchor, position, low, high) in [
            ([0.5, 0.5], [0.75, 0.6], [0.5, 0.5], [0.75, 0.75]),
            ([0.5, 0.5], [0.25, 0.6], [0.25, 0.5], [0.5, 0.75]),
            ([0.5, 0.5], [0.6, 0.25], [0.5, 0.25], [0.75, 0.5]),
            ([0.5, 0.5], [0.25, 0.4], [0.25, 0.25], [0.5, 0.5]),
            ([0.75, 0.75], [1.5, 1.0], [0.75, 0.75], [1.0, 1.0]),
            ([0.25, 0.75], [-1.0, 2.0], [0.0, 0.75], [0.25, 1.0]),
            ([0.0, 0.5], [-0.1, 0.9], [0.0, 0.5], [0.0, 0.5]),
        ] {
            assert_eq!(selection_bounds(anchor, position), (low, high));
            assert_eq!(high[0] - low[0], high[1] - low[1]);
        }
    }

    #[test]
    fn image_fits_without_changing_aspect_ratio() {
        assert_eq!(
            fit_image([1024, 768], [800.0, 400.0]),
            [1600.0 / 3.0, 400.0]
        );
        assert_eq!(fit_image([1024, 768], [400.0, 800.0]), [400.0, 300.0]);
    }

    #[test]
    fn update_budget_bounds_work_and_stops_after_deadline() {
        let mut budget = UpdateBudget::new();
        let mut uploads = 0;
        while budget.bytes + TILE_BYTES <= UPDATE_BYTES {
            assert!(budget.allows(TILE_BYTES, budget.started));
            budget.charge(TILE_BYTES);
            uploads += 1;
        }
        assert_eq!(uploads, UPDATE_BYTES / TILE_BYTES);
        assert!(!budget.allows(TILE_BYTES, budget.started));
        budget.bytes = 0;
        assert!(!budget.allows(TILE_BYTES, budget.started + UPDATE_TIME));
    }
}
