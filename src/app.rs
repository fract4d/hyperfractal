use std::{
    io, thread,
    time::{Duration, Instant},
};

use dear_app::{
    imgui::{Condition, Key, WindowFlags},
    wgpu, AppWakeHandle, Application, ApplicationStage, ExternalTextureHandle, FrameContext,
    GpuApi, GpuContext, InitializedContext, RunError, ShutdownContext,
};

use crate::{
    fractal::{RenderSpec, TileRect, TILE_SIDE},
    render::{CpuImage, RenderEngine, RenderMessage, RenderSession},
};

const UPDATE_BYTES: usize = 1024 * 1024;
const UPDATE_TIME: Duration = Duration::from_millis(2);
const TILE_BYTES: usize = (TILE_SIDE * TILE_SIDE * 4) as usize;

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

/// Persistent GUI state coordinating background computation and incremental image display.
pub struct FractalApp {
    spec: RenderSpec,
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
    pub fn new(spec: RenderSpec) -> Self {
        Self {
            spec,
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
                    x: rect.x,
                    y: rect.y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(rect.height),
            },
            wgpu::Extent3d {
                width: rect.width,
                height: rect.height,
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
                    budget.charge((rect.width * rect.height * 4) as usize);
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
                        Self::upload(gpu, texture, tile.rect, &tile.pixels, tile.rect.width * 4);
                        budget.charge(tile.pixels.len());
                        if image.accepted() == image.spec.tile_count()
                            && self.completed_after.is_none()
                        {
                            self.completed_after = Some(self.started.elapsed());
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
        self.error = Some(error);
        self.session = None;
        if let Some(engine) = &mut self.engine {
            engine
                .stop()
                .map_err(|error| RunError::application(ApplicationStage::Frame, error))?;
        }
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
        self.workers = thread::available_parallelism()
            .map_err(|error| RunError::application(ApplicationStage::Initialized, error))?
            .get()
            .saturating_sub(1)
            .max(1);
        let wake = context.wake_handle();
        let worker_wake = wake.clone();
        self.engine = Some(
            RenderEngine::new(self.workers, move || {
                if let Err(error) = worker_wake.request_redraw() {
                    eprintln!("Background redraw stopped: {error}");
                }
            })
            .map_err(|error| RunError::application(ApplicationStage::Initialized, error))?,
        );
        self.wake = Some(wake);
        self.request_render(gpu.gpu(), ApplicationStage::Initialized)
    }

    fn frame(&mut self, context: &mut FrameContext<'_>) -> Result<(), RunError> {
        let ui = context.ui();
        if self.error.is_none() {
            if let Some(engine) = &mut self.engine {
                if let Err(error) = engine.poll_health() {
                    self.fail_render(RunError::application(ApplicationStage::Frame, error))?;
                }
            }
        }
        if self.error.is_none() {
            if ui.is_key_pressed_with_repeat(Key::R, false) {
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
        ui.window("Mandelbrot")
            .position([0.0, 0.0], Condition::Always)
            .size(display, Condition::Always)
            .flags(
                WindowFlags::NO_TITLE_BAR
                    | WindowFlags::NO_MOVE
                    | WindowFlags::NO_RESIZE
                    | WindowFlags::NO_COLLAPSE
                    | WindowFlags::NO_SAVED_SETTINGS
                    | WindowFlags::NO_SCROLLBAR
                    | WindowFlags::NO_SCROLL_WITH_MOUSE,
            )
            .build(|| {
                if let Some(error) = &self.error {
                    ui.text_colored([1.0, 0.3, 0.3, 1.0], format!("Render failed: {error}"));
                } else {
                    let accepted = self.image.as_ref().map_or(0, CpuImage::accepted);
                    let total = self.spec.tile_count();
                    let status = if self.restoring.is_some() {
                        "Restoring GPU image"
                    } else if self.completed_after.is_some() {
                        "Complete"
                    } else if self.image.is_none() {
                        "Preparing"
                    } else {
                        "Rendering"
                    };
                    ui.text(format!(
                        "{status}: {accepted}/{total} tiles | {} x {} | {} workers | R: restart",
                        self.spec.width(),
                        self.spec.height(),
                        self.workers
                    ));
                    ui.text(format!(
                        "Image update {} KiB / {:.2} ms (max {:.2} ms)",
                        self.update_bytes / 1024,
                        self.update_ms,
                        self.max_update_ms
                    ));
                }
                let available = ui.content_region_avail();
                if available[0] > 0.0 && available[1] > 0.0 {
                    let size = fit_image([self.spec.width(), self.spec.height()], available);
                    if let Some(texture_id) = texture_id {
                        ui.image(texture_id, size);
                    } else {
                        ui.dummy(size);
                    }
                }
            });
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

fn fit_image(image: [u32; 2], available: [f32; 2]) -> [f32; 2] {
    let scale = (available[0] / image[0] as f32).min(available[1] / image[1] as f32);
    [image[0] as f32 * scale, image[1] as f32 * scale]
}

#[cfg(test)]
mod tests {
    use super::*;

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
