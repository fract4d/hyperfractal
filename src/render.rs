use std::{
    io::{self, Write},
    sync::{
        atomic::{AtomicU32, AtomicUsize, Ordering},
        Arc, Condvar, Mutex, MutexGuard,
    },
    thread::{self, JoinHandle},
};

use crossbeam_channel::{bounded, select, Receiver, Sender, TryRecvError};
use hyperfractal::compiler::{
    bindings::FunctionBinding,
    scalar::{Context, Kernel, ParameterBlock, Status, FATE_INSIDE},
    typed::Definition,
};

use crate::{
    fractal::{RenderSpec, TileRect},
    jit4::JitEscape4,
};

pub type RenderId = u64;
type Wake = Arc<dyn Fn() + Send + Sync>;

/// Owned pixels and placement metadata for a completed render tile.
pub struct CompletedTile {
    pub id: RenderId,
    pub index: usize,
    pub rect: TileRect,
    pub pixels: Vec<u8>,
}

/// GUI-owned pixel buffer and completion bookkeeping for one render generation.
pub struct CpuImage {
    pub id: RenderId,
    pub spec: Arc<RenderSpec>,
    pixels: Vec<u8>,
    completed: Vec<bool>,
    accepted: usize,
}

// Allocates image storage, validates incoming tiles, and exposes pixel regions.
impl CpuImage {
    fn new(id: RenderId, spec: Arc<RenderSpec>) -> Self {
        let pixels = vec![0; spec.byte_len()];
        let completed = vec![false; spec.tile_count()];
        Self {
            id,
            spec,
            pixels,
            completed,
            accepted: 0,
        }
    }

    pub fn accept(&mut self, tile: &CompletedTile) -> io::Result<bool> {
        if tile.id != self.id {
            return Ok(false);
        }
        if self.spec.tile(tile.index) != Some(tile.rect)
            || tile.pixels.len() != (tile.rect.width() * tile.rect.height() * 4) as usize
        {
            return Err(io::Error::other("Malformed completed tile"));
        }
        if self.completed[tile.index] {
            return Err(io::Error::other("A tile was completed twice"));
        }
        let stride = self.spec.width() as usize * 4;
        let row_bytes = tile.rect.width() as usize * 4;
        for row in 0..tile.rect.height() as usize {
            let destination = (tile.rect.y() as usize + row) * stride + tile.rect.x() as usize * 4;
            let source = row * row_bytes;
            self.pixels[destination..destination + row_bytes]
                .copy_from_slice(&tile.pixels[source..source + row_bytes]);
        }
        self.completed[tile.index] = true;
        self.accepted += 1;
        Ok(true)
    }

    pub fn accepted(&self) -> usize {
        self.accepted
    }

    pub fn write_png(&self, mut output: impl Write) -> io::Result<()> {
        if self.accepted != self.spec.tile_count() {
            return Err(io::Error::other("Cannot save an incomplete render"));
        }
        let mut encoder = png::Encoder::new(&mut output, self.spec.width(), self.spec.height());
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(io::Error::other)?;
        writer
            .write_image_data(&self.pixels)
            .map_err(io::Error::other)?;
        writer.finish().map_err(io::Error::other)?;
        output.flush()
    }

    pub fn tile_pixels(&self, rect: TileRect) -> (&[u8], u32) {
        let stride = self.spec.width() * 4;
        let start = (rect.y() * stride + rect.x() * 4) as usize;
        let length = ((rect.height() - 1) * stride + rect.width() * 4) as usize;
        (&self.pixels[start..start + length], stride)
    }
}

pub enum RenderMessage {
    Ready(CpuImage),
    Tile(CompletedTile),
    Failed(io::Error),
}

/// Receives image preparation and tile results for a single render request.
pub struct RenderSession {
    pub id: RenderId,
    receiver: Receiver<RenderMessage>,
}

// Retrieves render results and checks pending work without blocking the GUI.
impl RenderSession {
    pub fn try_recv(&self) -> io::Result<Option<RenderMessage>> {
        match self.receiver.try_recv() {
            Ok(message) => Ok(Some(message)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(io::Error::other("Render results disconnected")),
        }
    }

    pub fn has_pending(&self) -> bool {
        !self.receiver.is_empty()
    }
}

/// Immutable render settings, tile allocation, and cancellation shared by workers.
struct RenderJob {
    id: RenderId,
    spec: Arc<RenderSpec>,
    next_tile: AtomicUsize,
    cancel_flag: Arc<AtomicU32>,
    cancelled: Receiver<()>,
    results: Sender<RenderMessage>,
}

// Checks cancellation and publishes results with interruptible backpressure.
impl RenderJob {
    fn fail(&self, error: io::Error, wake: &Wake) {
        if self
            .cancel_flag
            .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        select! {
            recv(self.cancelled) -> _ => {},
            send(self.results, RenderMessage::Failed(error)) -> result => {
                if result.is_ok() { wake(); }
            }
        }
    }
    fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(Ordering::Relaxed) != 0
    }

    fn publish(&self, message: RenderMessage, wake: &Wake) -> bool {
        if self.is_cancelled() {
            return false;
        }
        select! {
            recv(self.cancelled) -> _ => false,
            send(self.results, message) -> result => {
                if result.is_ok() {
                    wake();
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// Keeps atomic polling and channel wakeups tied to the same render-generation lifetime.
struct Cancellation {
    flag: Arc<AtomicU32>,
    _sender: Sender<()>,
}

// Signals running kernels before disconnecting the channel that wakes blocked publishers.
impl Drop for Cancellation {
    fn drop(&mut self) {
        self.flag.store(1, Ordering::Relaxed);
    }
}

/// Tracks the latest request and its preparation and activation stages.
#[derive(Default)]
struct Scheduler {
    latest: RenderId,
    pending: Option<Arc<RenderJob>>,
    prepared: Option<Arc<RenderJob>>,
    active: Option<Arc<RenderJob>>,
    stopped: bool,
}

/// Synchronizes scheduler state and wakes threads when jobs change.
#[derive(Default)]
struct Shared {
    state: Mutex<Scheduler>,
    changed: Condvar,
}

// Provides checked locking and condition-variable waits for scheduler access.
impl Shared {
    fn lock(&self) -> io::Result<MutexGuard<'_, Scheduler>> {
        self.state
            .lock()
            .map_err(|_| io::Error::other("Render scheduler mutex poisoned"))
    }

    fn wait<'a>(&self, state: MutexGuard<'a, Scheduler>) -> io::Result<MutexGuard<'a, Scheduler>> {
        self.changed
            .wait(state)
            .map_err(|_| io::Error::other("Render scheduler mutex poisoned"))
    }
}

/// Notifies the GUI when a background thread terminates unexpectedly.
struct WakeOnExit {
    name: String,
    exited: Sender<String>,
    wake: Wake,
    shared: Arc<Shared>,
}

// Reports unexpected thread exits, including exits caused by panic unwinding.
impl Drop for WakeOnExit {
    fn drop(&mut self) {
        match self.shared.lock() {
            Ok(state) if state.stopped => return,
            Ok(_) => {}
            Err(error) => eprintln!("Background thread exit: {error}"),
        }
        if let Err(crossbeam_channel::TrySendError::Full(_)) =
            self.exited.try_send(self.name.clone())
        {
            eprintln!("Background thread completion queue unexpectedly filled");
        }
        (self.wake)();
    }
}

/// Owns the persistent worker pool, image coordinator, and render cancellation.
pub struct RenderEngine {
    shared: Arc<Shared>,
    threads: Vec<(String, JoinHandle<io::Result<()>>)>,
    exited: Receiver<String>,
    cancellation: Option<Cancellation>,
    workers: usize,
    next_id: RenderId,
    stopped: bool,
}

// Starts and activates render generations, monitors thread health, and shuts down workers.
impl RenderEngine {
    pub fn new(workers: usize, wake: impl Fn() + Send + Sync + 'static) -> io::Result<Self> {
        if workers == 0 || workers.checked_mul(2).is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid worker count",
            ));
        }
        let (exit_sender, exited) = bounded(workers + 1);
        let mut engine = Self {
            shared: Arc::new(Shared::default()),
            threads: Vec::new(),
            exited,
            cancellation: None,
            workers,
            next_id: 0,
            stopped: false,
        };
        let wake: Wake = Arc::new(wake);
        for index in 0..=workers {
            let name = if index == workers {
                "image-coordinator".to_owned()
            } else {
                format!("fractal-worker-{index}")
            };
            let shared = Arc::clone(&engine.shared);
            let wake = Arc::clone(&wake);
            let exit_sender = exit_sender.clone();
            let thread_name = name.clone();
            let handle = thread::Builder::new().name(name.clone()).spawn(move || {
                let _notify_exit = WakeOnExit {
                    name: thread_name,
                    exited: exit_sender,
                    wake: Arc::clone(&wake),
                    shared: Arc::clone(&shared),
                };
                if index == workers {
                    coordinate(&shared, &wake)
                } else {
                    compute(&shared, &wake)
                }
            })?;
            engine.threads.push((name, handle));
        }
        Ok(engine)
    }

    pub fn request(&mut self, spec: RenderSpec) -> io::Result<RenderSession> {
        if self.stopped {
            return Err(io::Error::other("Render engine is stopped"));
        }
        let id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| io::Error::other("Render generation exhausted"))?;
        let spec = Arc::new(spec);
        let (sender, receiver) = bounded(self.workers * 2);
        let (cancel, cancelled) = bounded(0);
        let cancel_flag = Arc::new(AtomicU32::new(0));
        let job = Arc::new(RenderJob {
            id,
            spec: Arc::clone(&spec),
            next_tile: AtomicUsize::new(0),
            cancel_flag: Arc::clone(&cancel_flag),
            cancelled,
            results: sender,
        });
        let mut state = self.shared.lock()?;
        self.cancellation.take();
        state.latest = id;
        state.active = None;
        state.prepared = None;
        state.pending = Some(job);
        self.cancellation = Some(Cancellation {
            flag: cancel_flag,
            _sender: cancel,
        });
        self.next_id = id;
        self.shared.changed.notify_all();
        Ok(RenderSession { id, receiver })
    }

    pub fn activate(&self, id: RenderId) -> io::Result<()> {
        let mut state = self.shared.lock()?;
        if state.latest != id || state.stopped {
            return Err(io::Error::other("Cannot activate an obsolete render"));
        }
        let job = state
            .prepared
            .take()
            .filter(|job| job.id == id)
            .ok_or_else(|| io::Error::other("Render image has not been prepared"))?;
        state.active = Some(job);
        self.shared.changed.notify_all();
        Ok(())
    }

    pub fn render_complete(&mut self, spec: RenderSpec) -> io::Result<CpuImage> {
        let session = self.request(spec)?;
        let RenderMessage::Ready(mut image) = self.receive(&session)? else {
            return Err(io::Error::other("Received pixels before image preparation"));
        };
        self.activate(session.id)?;
        while image.accepted() < image.spec.tile_count() {
            let RenderMessage::Tile(tile) = self.receive(&session)? else {
                return Err(io::Error::other("Render image was prepared twice"));
            };
            if !image.accept(&tile)? {
                return Err(io::Error::other("Received an obsolete render tile"));
            }
        }
        self.poll_health()?;
        Ok(image)
    }

    fn receive(&mut self, session: &RenderSession) -> io::Result<RenderMessage> {
        self.poll_health()?;
        select! {
            recv(session.receiver) -> message => match message.map_err(|_| io::Error::other("Render results disconnected"))? {
                RenderMessage::Failed(error) => Err(error),
                message => Ok(message),
            },
            recv(self.exited) -> name => {
                let name = name.map_err(|_| io::Error::other("Background thread notifications disconnected"))?;
                self.stop()?;
                Err(io::Error::other(format!("{name} terminated unexpectedly")))
            }
        }
    }

    pub fn poll_health(&mut self) -> io::Result<()> {
        if self.stopped {
            return Ok(());
        }
        if let Some(index) = self
            .threads
            .iter()
            .position(|(_, handle)| handle.is_finished())
        {
            let (name, handle) = self.threads.swap_remove(index);
            let message = match handle.join() {
                Ok(Ok(())) => format!("{name} stopped unexpectedly"),
                Ok(Err(error)) => format!("{name} failed: {error}"),
                Err(payload) => format!("{name} panicked: {}", panic_message(&payload)),
            };
            self.stop()?;
            return Err(io::Error::other(message));
        }
        if let Ok(name) = self.exited.try_recv() {
            self.stop()?;
            return Err(io::Error::other(format!("{name} terminated unexpectedly")));
        }
        Ok(())
    }

    pub fn stop(&mut self) -> io::Result<()> {
        self.stopped = true;
        self.cancellation.take();
        let mut state = self.shared.lock()?;
        state.stopped = true;
        state.pending = None;
        state.prepared = None;
        state.active = None;
        self.shared.changed.notify_all();
        Ok(())
    }

    pub fn shutdown(&mut self) -> io::Result<()> {
        let mut errors = Vec::new();
        if let Err(error) = self.stop() {
            errors.push(error.to_string());
            // Shutdown must wake and release waiters even after a poisoned scheduler.
            if let Err(poisoned) = self.shared.state.lock() {
                let mut state = poisoned.into_inner();
                state.stopped = true;
                state.pending = None;
                state.prepared = None;
                state.active = None;
                self.shared.changed.notify_all();
            }
        }
        for (name, handle) in self.threads.drain(..) {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => errors.push(format!("{name}: {error}")),
                Err(payload) => {
                    errors.push(format!("{name} panicked: {}", panic_message(&payload)))
                }
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(io::Error::other(errors.join("; ")))
        }
    }
}

// Cancels and joins remaining threads as fallback cleanup.
impl Drop for RenderEngine {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            eprintln!("Render engine shutdown failed: {error}");
        }
    }
}

fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> &str {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("non-string panic payload")
}

fn coordinate(shared: &Shared, wake: &Wake) -> io::Result<()> {
    loop {
        let job = {
            let mut state = shared.lock()?;
            loop {
                if state.stopped {
                    return Ok(());
                }
                if let Some(job) = state.pending.take() {
                    break job;
                }
                state = shared.wait(state)?;
            }
        };
        if job.is_cancelled() {
            continue;
        }
        let image = CpuImage::new(job.id, Arc::clone(&job.spec));
        {
            let mut state = shared.lock()?;
            if state.stopped || state.latest != job.id {
                continue;
            }
            state.prepared = Some(Arc::clone(&job));
        }
        job.publish(RenderMessage::Ready(image), wake);
    }
}

fn compute(shared: &Shared, wake: &Wake) -> io::Result<()> {
    let mandelbrot =
        JitEscape4::new(crate::escape::Fractal::Mandelbrot, "none").map_err(io::Error::other)?;
    let burning_ship =
        JitEscape4::new(crate::escape::Fractal::BurningShip, "none").map_err(io::Error::other)?;
    let mut last_id = 0;
    let mut formula_cache = FormulaCache::default();
    loop {
        let job = {
            let mut state = shared.lock()?;
            loop {
                if state.stopped {
                    return Ok(());
                }
                if let Some(job) = &state.active {
                    if job.id != last_id {
                        break Arc::clone(job);
                    }
                }
                state = shared.wait(state)?;
            }
        };
        last_id = job.id;
        let result = if let Some(selection) = job.spec.formula() {
            formula_cache
                .prepare(selection)
                .and_then(|(kernel, parameters)| {
                    let context = job.spec.formula_context();
                    render_tiles(&job, wake, |points, _, flag| {
                        formula_escape4(
                            kernel,
                            &parameters,
                            context,
                            points,
                            flag,
                            selection.definition.name(),
                        )
                    })
                })
        } else {
            let kernel = match job.spec.fractal() {
                crate::escape::Fractal::Mandelbrot => &mandelbrot,
                crate::escape::Fractal::BurningShip => &burning_ship,
            };
            let escape4 = kernel.evaluator(true);
            render_tiles(&job, wake, |points, limit, flag| {
                Ok(escape4(points, limit, flag))
            })
        };
        if let Err(error) = result {
            job.fail(error, wake);
        }
    }
}

fn render_tiles(
    job: &RenderJob,
    wake: &Wake,
    escape4: impl Fn(&crate::escape::Points, u32, &AtomicU32) -> io::Result<crate::escape::Counts>,
) -> io::Result<()> {
    while !job.is_cancelled() {
        let index = job.next_tile.fetch_add(1, Ordering::Relaxed);
        let Some(rect) = job.spec.tile(index) else {
            break;
        };
        let Some(pixels) = job
            .spec
            .compute_tile_checked(rect, &job.cancel_flag, &escape4)?
        else {
            break;
        };
        if !job.publish(
            RenderMessage::Tile(CompletedTile {
                id: job.id,
                index,
                rect,
                pixels,
            }),
            wake,
        ) {
            break;
        }
    }
    Ok(())
}

#[derive(Default)]
struct FormulaCache {
    compiled: Option<CompiledFormula>,
    #[cfg(test)]
    compilations: usize,
}

struct CompiledFormula {
    definition: Arc<Definition>,
    functions: Vec<FunctionBinding>,
    kernel: Kernel,
}

impl FormulaCache {
    fn prepare(
        &mut self,
        selection: &crate::formula::Selection,
    ) -> io::Result<(&Kernel, ParameterBlock)> {
        let bindings = selection.bindings()?;
        let matches = self.compiled.as_ref().is_some_and(|compiled| {
            Arc::ptr_eq(&compiled.definition, &selection.definition)
                && compiled.functions == bindings.functions()
        });
        if !matches {
            let kernel = Kernel::compile(&bindings).map_err(io::Error::other)?;
            self.compiled = Some(CompiledFormula {
                definition: Arc::clone(&selection.definition),
                functions: bindings.functions().to_vec(),
                kernel,
            });
            #[cfg(test)]
            {
                self.compilations += 1;
            }
        }
        let kernel = &self.compiled.as_ref().expect("prepared kernel").kernel;
        Ok((
            kernel,
            kernel
                .parameter_block(&bindings)
                .map_err(io::Error::other)?,
        ))
    }
}

fn formula_escape4(
    kernel: &Kernel,
    parameters: &ParameterBlock,
    context: Context,
    points: &crate::escape::Points,
    flag: &AtomicU32,
    name: &str,
) -> io::Result<crate::escape::Counts> {
    let mut counts = [0; 4];
    for (lane, pixel) in points.iter().enumerate() {
        let result = kernel
            .call(
                &Context {
                    pixel: *pixel,
                    ..context
                },
                parameters,
                flag,
            )
            .map_err(io::Error::other)?;
        match result.status {
            Status::Cancelled => return Ok(None),
            Status::ArithmeticError => {
                return Err(io::Error::other(format!(
                    "Formula '{name}' arithmetic error at {pixel:?}"
                )))
            }
            Status::Escaped | Status::Interior => {
                if result.fate & FATE_INSIDE == 0 && !result.solid {
                    counts[lane] = u32::try_from(i64::from(result.numiter) + 1)
                        .ok()
                        .filter(|count| *count > 0)
                        .ok_or_else(|| {
                            io::Error::other(format!(
                                "Formula '{name}' returned an invalid escape counter {}",
                                result.numiter
                            ))
                        })?;
                }
            }
        }
    }
    Ok(Some(counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::escape::{burning_ship_escape4, Fractal};
    use hyperfractal::compiler::typed::Constant;
    use std::time::{Duration, Instant};

    #[test]
    fn formula_cache_reuses_code_for_numeric_changes_and_specializes_function_changes() {
        let library = crate::formula::fixture_library();
        let selection = library
            .select("Dynamic", &Default::default(), &Default::default())
            .unwrap();
        let scale = selection
            .definition
            .parameters()
            .iter()
            .find(|p| p.name == "@scale")
            .unwrap()
            .id;
        let warp = selection.definition.function_parameters()[0].id;
        let numeric = selection.with_value(scale, Constant::Float(2.0)).unwrap();
        let cosine = selection.with_function(warp, "cos").unwrap();
        let enabled = selection
            .definition
            .parameters()
            .iter()
            .find(|p| p.name == "@enabled")
            .unwrap()
            .id;
        let mode = selection
            .definition
            .parameters()
            .iter()
            .find(|p| p.name == "@mode")
            .unwrap()
            .id;
        let disabled = selection
            .with_value(enabled, Constant::Bool(false))
            .unwrap();
        let solid = selection.with_value(mode, Constant::Int(1)).unwrap();
        let mut cache = FormulaCache::default();
        let flag = AtomicU32::new(0);
        for (selection, expected, compilations) in [
            (&selection, 3, 1),
            (&numeric, 2, 1),
            (&disabled, 1, 1),
            (&solid, 0, 1),
            (&cosine, 4, 2),
            (&cosine, 4, 2),
        ] {
            let (kernel, values) = cache.prepare(selection).unwrap();
            let result = formula_escape4(
                kernel,
                &values,
                Context {
                    maxiter: 12,
                    ..Context::default()
                },
                &[[2.0, 0.0]; 4],
                &flag,
                "Dynamic",
            )
            .unwrap()
            .unwrap();
            assert_eq!(result, [expected; 4]);
            assert_eq!(cache.compilations, compilations);
        }
        let reloaded = crate::formula::fixture_library()
            .select("Dynamic", &Default::default(), &Default::default())
            .unwrap();
        cache.prepare(&reloaded).unwrap();
        assert_eq!(cache.compilations, 3);
    }

    #[test]
    fn formula_pixels_match_independent_legacy_orbits_including_equality_at_four() {
        let library = crate::formula::Library::load(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("formulas")
                .join("gf4d.frm"),
        )
        .unwrap();
        let mut engine = RenderEngine::new(3, || {}).unwrap();
        for (name, ship) in [("Mandelbrot", false), ("Burning Ship", true)] {
            let selection = library
                .select(name, &Default::default(), &Default::default())
                .unwrap();
            let spec = RenderSpec::new(67, 65, [-1.0, -0.5], 3.0, 40)
                .unwrap()
                .with_formula(selection.clone())
                .unwrap();
            let image = engine.render_complete(spec.clone()).unwrap();
            for y in 0..65 {
                for x in 0..67 {
                    let c = [
                        -1.0 + (f64::from(x) + 0.5 - 67.0 / 2.0) * 3.0 / 67.0,
                        -0.5 - (f64::from(y) + 0.5 - 65.0 / 2.0) * 3.0 / 67.0,
                    ];
                    let (mut re, mut im) = (0.0f64, 0.0f64);
                    let mut count = 0;
                    for iteration in 0..40 {
                        if ship {
                            re = re.abs();
                            im = im.abs();
                        }
                        (re, im) = (re * re - im * im + c[0], 2.0 * (re * im) + c[1]);
                        let continues = re * re + im * im < 4.0;
                        if !continues {
                            count = iteration + 1;
                            break;
                        }
                    }
                    let shade = count as u8;
                    let expected = if count == 0 {
                        [0, 0, 0, 255]
                    } else {
                        [
                            shade.wrapping_mul(9),
                            shade.wrapping_mul(5),
                            80u8.wrapping_add(shade.wrapping_mul(13)),
                            255,
                        ]
                    };
                    let start = ((y * 67 + x) * 4) as usize;
                    assert_eq!(&image.pixels[start..start + 4], expected);
                }
            }
            let boundary = engine
                .render_complete(
                    RenderSpec::new(1, 1, [2.0, 0.0], 0.1, 3)
                        .unwrap()
                        .with_formula(selection)
                        .unwrap(),
                )
                .unwrap();
            assert_eq!(boundary.pixels, [9, 5, 93, 255]);
        }
        engine.shutdown().unwrap();
    }

    #[test]
    fn formula_changes_cancel_active_user_loops_and_shutdown_joins_workers() {
        let library = crate::formula::fixture_library();
        let spinning = library
            .select("Spin", &Default::default(), &Default::default())
            .unwrap();
        let spin = spinning
            .definition
            .parameters()
            .iter()
            .find(|p| p.name == "@spin")
            .unwrap()
            .id;
        let warp = spinning.definition.function_parameters()[0].id;
        let spec = RenderSpec::new(512, 512, [0.0, 0.0], 1.0, 2)
            .unwrap()
            .with_formula(spinning.clone())
            .unwrap();
        let mut engine = RenderEngine::new(3, || {}).unwrap();
        let session = engine.request(spec.clone()).unwrap();
        let old_image = ready(&engine, &session);
        wait_for_formula_workers(&engine);
        let changed = spinning
            .with_value(spin, Constant::Bool(false))
            .unwrap()
            .with_function(warp, "cos")
            .unwrap();
        let result = engine
            .render_complete(spec.clone().with_formula(changed).unwrap())
            .unwrap();
        assert_eq!(old_image.accepted(), 0);
        assert!(result
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| *pixel == [9, 5, 93, 255]));
        let session = engine.request(spec).unwrap();
        ready(&engine, &session);
        wait_for_formula_workers(&engine);
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = thread::spawn(move || sender.send(engine.shutdown()).unwrap());
        receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("formula shutdown ignored cancellation")
            .unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn formula_runtime_errors_are_explicit_and_do_not_kill_the_pool() {
        let library = crate::formula::fixture_library();
        let mut engine = RenderEngine::new(2, || {}).unwrap();
        for (entry, message) in [
            ("BadInteger", "arithmetic error"),
            ("BadCounter", "invalid escape counter"),
        ] {
            let selection = library
                .select(entry, &Default::default(), &Default::default())
                .unwrap();
            let spec = RenderSpec::new(3, 1, [0.0, 0.0], 1.0, 2)
                .unwrap()
                .with_formula(selection)
                .unwrap();
            let error = engine
                .render_complete(spec)
                .err()
                .expect("invalid formula rendered successfully");
            assert!(error.to_string().contains(message), "{error}");
            engine.poll_health().unwrap();
        }
        engine
            .render_complete(RenderSpec::new(1, 1, [3.0, 0.0], 1.0, 2).unwrap())
            .unwrap();
        engine.shutdown().unwrap();
    }

    fn wait_for_formula_workers(engine: &RenderEngine) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if engine
                .shared
                .lock()
                .unwrap()
                .active
                .as_ref()
                .unwrap()
                .next_tile
                .load(Ordering::Relaxed)
                >= engine.workers
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "workers did not enter formula tiles"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn ready(engine: &RenderEngine, session: &RenderSession) -> CpuImage {
        match session
            .receiver
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
        {
            RenderMessage::Ready(image) => {
                assert_eq!(image.id, session.id);
                engine.activate(session.id).unwrap();
                image
            }
            RenderMessage::Tile(_) => panic!("workers ran before image preparation"),
            RenderMessage::Failed(error) => panic!("{error}"),
        }
    }

    #[test]
    fn headless_png_matches_native_pixels_for_both_fractals() {
        let mut engine = RenderEngine::new(2, || {}).unwrap();
        for fractal in Fractal::ALL {
            let spec = RenderSpec::new(67, 65, [-1.0, -0.5], 3.0, 100)
                .unwrap()
                .with_fractal(fractal);
            let image = engine.render_complete(spec.clone()).unwrap();
            let mut encoded = Vec::new();
            image.write_png(&mut encoded).unwrap();
            let mut reader = png::Decoder::new(std::io::Cursor::new(encoded))
                .read_info()
                .unwrap();
            let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut pixels).unwrap();
            assert_eq!(
                (info.width, info.height, info.color_type, info.bit_depth),
                (67, 65, png::ColorType::Rgba, png::BitDepth::Eight)
            );
            assert_eq!(info.buffer_size(), spec.byte_len());
            let flag = AtomicU32::new(0);
            let escape4 = fractal.escape4();
            let mut expected = Vec::new();
            for y in 0..spec.height() {
                for x in 0..spec.width() {
                    expected.extend(
                        spec.compute_tile(TileRect::new(x, y, 1, 1), &flag, escape4)
                            .unwrap(),
                    );
                }
            }
            assert_eq!(&pixels[..info.buffer_size()], expected);
        }
        engine.shutdown().unwrap();
    }

    #[test]
    fn png_export_rejects_incomplete_images_and_reports_write_failures() {
        let spec = RenderSpec::new(1, 1, [0.0, 0.0], 1.0, 10).unwrap();
        let incomplete = CpuImage::new(1, Arc::new(spec.clone()));
        assert!(incomplete.write_png(Vec::new()).is_err());
        let mut engine = RenderEngine::new(1, || {}).unwrap();
        let image = engine.render_complete(spec).unwrap();
        struct FailingWriter;
        impl Write for FailingWriter {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("test write failure"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        assert!(image.write_png(FailingWriter).is_err());
        engine.shutdown().unwrap();
    }

    #[test]
    fn odd_sized_tiled_output_matches_sequential_reference() {
        let mut engine = RenderEngine::new(3, || {}).unwrap();
        for fractal in crate::escape::Fractal::ALL {
            let escape4 = fractal.escape4();
            for (width, height) in [
                (137, 79),
                (138, 3),
                (139, 5),
                (1, 3),
                (2, 2),
                (3, 1),
                (4, 1),
            ] {
                let spec = RenderSpec::new(width, height, [-0.5, 0.0], 3.5, 100)
                    .unwrap()
                    .with_fractal(fractal);
                let session = engine.request(spec.clone()).unwrap();
                let mut image = ready(&engine, &session);
                while image.accepted() < spec.tile_count() {
                    let RenderMessage::Tile(tile) = session
                        .receiver
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap()
                    else {
                        panic!("duplicate image preparation");
                    };
                    assert!(image.accept(&tile).unwrap());
                }
                let cancel_flag = AtomicU32::new(0);
                for y in 0..spec.height() {
                    for x in 0..spec.width() {
                        let rect = TileRect::new(x, y, 1, 1);
                        let expected = spec.compute_tile(rect, &cancel_flag, escape4).unwrap();
                        let start = ((y * spec.width() + x) * 4) as usize;
                        assert_eq!(&image.pixels[start..start + 4], expected);
                    }
                }
            }
        }
        engine.shutdown().unwrap();
    }

    #[test]
    fn restart_unblocks_full_queue_and_rejects_stale_pixels() {
        let mut engine = RenderEngine::new(1, || {}).unwrap();
        let old = engine
            .request(RenderSpec::new(512, 512, [3.0, 0.0], 1.0, 10).unwrap())
            .unwrap();
        let old_image = ready(&engine, &old);
        let old_flag = Arc::clone(
            &engine
                .shared
                .lock()
                .unwrap()
                .active
                .as_ref()
                .unwrap()
                .cancel_flag,
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while !old.receiver.is_full() {
            assert!(Instant::now() < deadline, "results did not fill");
            thread::sleep(Duration::from_millis(1));
        }
        let new = engine
            .request(
                RenderSpec::new(9, 7, [-1.0, -1.0], 0.01, 10)
                    .unwrap()
                    .with_fractal(Fractal::BurningShip),
            )
            .unwrap();
        let mut image = ready(&engine, &new);
        assert_ne!(old_flag.load(Ordering::Relaxed), 0);
        assert!(!engine
            .shared
            .lock()
            .unwrap()
            .active
            .as_ref()
            .unwrap()
            .is_cancelled());
        let RenderMessage::Tile(stale) = old.receiver.try_recv().unwrap() else {
            panic!("expected old tile");
        };
        assert!(!image.accept(&stale).unwrap());
        assert_eq!(image.accepted(), 0);
        assert_eq!(old_image.accepted(), 0);
        let RenderMessage::Tile(tile) = new.receiver.recv_timeout(Duration::from_secs(5)).unwrap()
        else {
            panic!("expected new tile");
        };
        assert_eq!(image.spec.fractal(), Fractal::BurningShip);
        let expected = image
            .spec
            .compute_tile(tile.rect, &AtomicU32::new(0), burning_ship_escape4)
            .unwrap();
        assert_eq!(tile.pixels, expected);
        assert!(image.accept(&tile).unwrap());
        assert!(engine.activate(old.id).is_err());
        engine.shutdown().unwrap();
    }

    #[test]
    fn shutdown_cancels_full_queue_and_idle_workers() {
        for render in [false, true] {
            let mut engine = RenderEngine::new(2, || {}).unwrap();
            let session = if render {
                let session = engine
                    .request(RenderSpec::new(1024, 1024, [3.0, 0.0], 1.0, 10).unwrap())
                    .unwrap();
                ready(&engine, &session);
                let deadline = Instant::now() + Duration::from_secs(5);
                while !session.receiver.is_full() {
                    assert!(Instant::now() < deadline, "results did not fill");
                    thread::sleep(Duration::from_millis(1));
                }
                Some(session)
            } else {
                None
            };
            let start = Instant::now();
            engine.shutdown().unwrap();
            assert!(start.elapsed() < Duration::from_secs(2));
            drop(session);
        }
    }

    #[test]
    fn malformed_and_duplicate_tiles_fail_without_corrupting_progress() {
        let spec = Arc::new(RenderSpec::new(2, 2, [0.0, 0.0], 1.0, 10).unwrap());
        let mut image = CpuImage::new(1, spec);
        let mut tile = CompletedTile {
            id: 1,
            index: 0,
            rect: TileRect::new(0, 0, 2, 2),
            pixels: vec![1; 15],
        };
        assert!(image.accept(&tile).is_err());
        assert_eq!(image.accepted(), 0);
        tile.pixels.push(1);
        assert!(image.accept(&tile).unwrap());
        assert!(image.accept(&tile).is_err());
        assert_eq!(image.accepted(), 1);
    }

    #[test]
    fn rapid_requests_install_only_the_latest_prepared_job() {
        let mut engine = RenderEngine::new(2, || {}).unwrap();
        let mut latest = None;
        for width in 1..=20 {
            latest = Some(
                engine
                    .request(RenderSpec::new(width, 7, [0.0, 0.0], 1.0, 10).unwrap())
                    .unwrap(),
            );
        }
        let session = latest.unwrap();
        let image = ready(&engine, &session);
        assert_eq!(image.spec.width(), 20);
        assert_eq!(session.id, 20);
        engine.shutdown().unwrap();
    }

    #[test]
    fn shutdown_interrupts_a_long_running_non_escaping_tile() {
        let mut engine = RenderEngine::new(1, || {}).unwrap();
        let session = engine
            .request(RenderSpec::new(64, 64, [0.0, 0.0], 0.001, u32::MAX).unwrap())
            .unwrap();
        ready(&engine, &session);
        thread::sleep(Duration::from_millis(10));
        let start = Instant::now();
        engine.shutdown().unwrap();
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn blocking_receive_wakes_on_background_failure() {
        let mut engine = RenderEngine::new(1, || {}).unwrap();
        let (sender, receiver) = bounded(1);
        engine.exited = receiver;
        let (_results, receiver) = bounded(1);
        let session = RenderSession { id: 1, receiver };
        let failing = thread::spawn(move || {
            thread::sleep(Duration::from_millis(10));
            sender.send("failed-worker".to_owned()).unwrap();
        });
        let error = engine
            .receive(&session)
            .err()
            .expect("Expected worker failure");
        assert!(error.to_string().contains("failed-worker"));
        assert!(engine.stopped);
        failing.join().unwrap();
        engine.shutdown().unwrap();
    }

    #[test]
    fn termination_notification_reports_failure_before_thread_finishes() {
        let mut engine = RenderEngine::new(1, || {}).unwrap();
        let (sender, receiver) = bounded(1);
        engine.exited = receiver;
        sender.send("failed-worker".to_owned()).unwrap();
        let error = engine.poll_health().unwrap_err();
        assert!(error.to_string().contains("failed-worker"));
        assert!(engine.stopped);
        engine.shutdown().unwrap();
    }
}
