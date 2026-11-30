//! Text-based editing commands (`transcript.*`): the Text panel ▸ Transcript tab.
//!
//! Transcripts belong to media items (`Project::transcripts`, media time); the sequence transcript
//! is derived from them ([`filmcraft_edit::transcript::sequence_words`]). Words of the sequence
//! transcript are addressed by index (`from`, `to`, inclusive), as `transcript.inspect` lists them.
//!
//! Speech recognition goes through a [`Transcriber`]: [`Session::transcriber`] when a host or a
//! test installed one, else the Whisper model named by `model` from `<data dir>/models` (needs the
//! engine feature `whisper`; without it `transcript.generate` fails with a clear error, and agents
//! can still bring their own transcript with `transcript.set`).

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use serde_json::{Value, json};

use filmcraft_edit as edit;
use filmcraft_edit::transcript::{self as tx, CaptionRules, SeqWord};
use filmcraft_project::{CaptionFormat, CaptionTrack, ClipId, ItemId, ItemKind, MediaRef, Project, TrackId, Transcript};
use filmcraft_speech::{Options, SpeechError, Transcriber};
use filmcraft_time::{TICKS_PER_SECOND, Tick, TimeRange};

use crate::commands::{CommandSpec, always, bad, bool_p, f64_p, has_seq, str_p, u64_p};
use crate::{EngineError, Result, Session};

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run, journal: bool) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal, named: crate::commands::NamedKeys::NONE }
}

/// Where downloaded speech models live (`<data dir>/models`).
pub fn models_dir() -> Option<std::path::PathBuf> {
    crate::autosave::default_data_dir().map(|d| d.join("models"))
}

/// Whether this build can transcribe with Whisper (feature `whisper`).
pub fn speech_available() -> bool {
    filmcraft_speech::available()
}

/// The words of the active sequence's transcript.
pub fn sequence_words(s: &Session) -> Vec<SeqWord> {
    match s.active_sequence() {
        Some(q) => tx::sequence_words(q, &s.project.transcripts),
        None => Vec::new(),
    }
}

fn has_transcript(s: &Session) -> std::result::Result<(), String> {
    has_seq(s)?;
    if sequence_words(s).is_empty() { Err("the sequence has no transcript (Transcribe first)".into()) } else { Ok(()) }
}

fn has_transcripts(s: &Session) -> std::result::Result<(), String> {
    if s.project.transcripts.is_empty() { Err("there are no transcripts".into()) } else { Ok(()) }
}

/// Why speech-to-text can't run in this build (no installed transcriber, built without `whisper`).
pub(crate) const NO_SPEECH: &str =
    "speech-to-text is not available in this build (built without the `whisper` feature); import a transcript with transcript.set instead";

/// `transcript.generate` can run: a host installed a transcriber or the build has speech-to-text
/// (#97: it reported enabled and then always failed).
pub(crate) fn can_transcribe(s: &Session) -> std::result::Result<(), String> {
    if s.transcriber.is_some() || speech_available() { Ok(()) } else { Err(NO_SPEECH.into()) }
}

/// `transcript.downloadModel` can run: built with `speech-download` (#98).
fn can_download(_: &Session) -> std::result::Result<(), String> {
    if cfg!(feature = "speech-download") {
        Ok(())
    } else {
        Err("model downloads are not available in this build (built without the `speech-download` feature)".into())
    }
}

/// The media item behind a project item (subclips resolve to their parent).
fn media_item(s: &Session, item: ItemId) -> Option<ItemId> {
    s.project.resolve_media(item).map(|(root, _, _)| root)
}

fn ids_p(p: &Value, k: &str) -> Option<Vec<ItemId>> {
    p.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(ItemId).collect())
}

/// Items to transcribe: `items` / `item`, else the Project panel selection, else the media of the
/// active sequence's enabled audio clips. Subclips resolve to their media; duplicates are removed.
fn targets(s: &Session, p: &Value) -> Vec<ItemId> {
    let mut raw = ids_p(p, "items").or_else(|| u64_p(p, "item").map(|i| vec![ItemId(i)])).unwrap_or_default();
    if raw.is_empty() {
        raw = s.state.project_selection.clone();
    }
    if raw.is_empty()
        && let Some(q) = s.active_sequence()
    {
        raw = q.audio_tracks.iter().flat_map(|t| t.items.iter()).filter(|it| it.enabled).map(|it| it.item).collect();
    }
    let mut out = Vec::new();
    for i in raw {
        if let Some(m) = media_item(s, i)
            && !out.contains(&m)
        {
            out.push(m);
        }
    }
    out
}

/// The longest media item `transcript.generate` reads: 6 hours of mono 16 kHz audio is about 1.4 GB.
const MAX_TRANSCRIBE_SECONDS: i64 = 6 * 3600;
/// How much audio is decoded at a time. The whole of a long recording in one read is over the
/// media layer's per-buffer limit (`MAX_AUDIO_BUFFER_BYTES`: a 70-minute stereo file at 16 kHz
/// already is), so it is read in pieces and downmixed as it goes.
const AUDIO_CHUNK_SECONDS: i64 = 300;
const MAX_AUDIO_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

fn audio_chunk_frames(rate: i64, channels: u32) -> Option<i64> {
    let bytes_per_frame = u64::from(channels.max(1)).saturating_mul(std::mem::size_of::<f32>() as u64);
    let max_frames = MAX_AUDIO_CHUNK_BYTES / bytes_per_frame.max(1);
    if max_frames == 0 {
        return None;
    }
    let max_frames = i64::try_from(max_frames).unwrap_or(i64::MAX).max(1);
    Some(AUDIO_CHUNK_SECONDS.saturating_mul(rate).min(max_frames).max(1))
}

/// One clip's audio to transcribe: checked on the editor's thread, decoded where the work runs.
struct TranscribeWork {
    item: ItemId,
    name: String,
    src: filmcraft_media::SharedSource,
    /// Samples at the speech rate.
    len: i64,
    /// Samples decoded per read (see [`audio_chunk_frames`]).
    chunk: i64,
}

/// What to transcribe for `item`: `Ok(None)` when it has no audio, `Err` when its audio cannot be
/// read (offline, still loading, longer than [`MAX_TRANSCRIBE_SECONDS`], an impossible channel count).
fn item_source(s: &Session, item: ItemId) -> std::result::Result<Option<TranscribeWork>, String> {
    let Some(project_item) = s.project.item(item) else { return Ok(None) };
    let dur = match &project_item.kind {
        ItemKind::Media(m) => m.duration(),
        _ => return Ok(None),
    };
    if project_item.as_media().is_some_and(|media| media.offline) {
        return Err(format!("{}: media is offline", project_item.name));
    }
    let name = project_item.name.clone();
    // The pending flag is thread-local and may have been left by another media request.
    let _ = filmcraft_media::pending::take();
    let Some(mut src) = s.source(item) else {
        if filmcraft_media::pending::take() {
            return Err(format!("{name}: media is still loading"));
        }
        return Ok(None);
    };
    if filmcraft_media::pending::take() {
        return Err(format!("{name}: media is still loading"));
    }
    if let Some(offline) = s.media.offline_status(item) {
        if offline.reason != filmcraft_render::offline::OfflineReason::Unreadable {
            return Err(format!("{name}: media is offline: {}", offline.error));
        }
        // Unreadable is also recorded when a readable file's video decoder fails. Re-open the
        // original to distinguish that wrapper (which forwards audio) from a silent SlateSource.
        let Some(MediaRef::File { path }) = project_item.as_media().map(|media| &media.media) else {
            return Err(format!("{name}: media is offline: {}", offline.error));
        };
        let path = s.media.follow(path).map_err(|e| format!("{name}: media is offline: {e}"))?;
        let _ = filmcraft_media::pending::take();
        let reopened = s.media.open_file(&path, &*s.services);
        if filmcraft_media::pending::take() {
            return Err(format!("{name}: media is still loading"));
        }
        src = reopened.map_err(|e| format!("{name}: cannot read its audio source: {e}"))?;
    }
    if !src.info().has_audio() {
        return Ok(None);
    }
    let rate = i64::from(filmcraft_speech::SAMPLE_RATE);
    let len = dur.to_units_floor(rate).max(0);
    if len > MAX_TRANSCRIBE_SECONDS.saturating_mul(rate) {
        return Err(format!("{name}: longer than {} hours, too long to transcribe in one go", MAX_TRANSCRIBE_SECONDS / 3600));
    }
    let channels = src.info().audio().map_or(1, |audio| audio.channels);
    let chunk = audio_chunk_frames(rate, channels).ok_or_else(|| format!("{name}: invalid audio channel count ({channels})"))?;
    Ok(Some(TranscribeWork { item, name, src, len, chunk }))
}

/// The mono speech-rate samples of `w`, read piece by piece; `on_piece` gets the fraction read so
/// far and returns false to stop (Cancel).
fn decode_audio(w: &TranscribeWork, on_piece: &mut dyn FnMut(f32) -> bool) -> std::result::Result<Vec<f32>, String> {
    let name = &w.name;
    let sr = filmcraft_speech::SAMPLE_RATE;
    let mut out: Vec<f32> = Vec::new();
    out.try_reserve_exact(usize::try_from(w.len).unwrap_or(0)).map_err(|e| format!("{name}: not enough memory for its audio ({e})"))?;
    let mut start = 0i64;
    while start < w.len {
        let frames = usize::try_from(w.chunk.min(w.len - start)).unwrap_or(0);
        if frames == 0 {
            break;
        }
        let buf = w.src.audio(start, frames, sr).map_err(|e| format!("{name}: cannot read its audio: {e}"))?;
        out.extend(filmcraft_speech::downmix(&buf.channels));
        start = start.saturating_add(w.chunk);
        let f = if w.len > 0 { (start.min(w.len) as f64 / w.len as f64) as f32 } else { 1.0 };
        if !on_piece(f) {
            return Err(STOPPED.into());
        }
    }
    Ok(out)
}

fn speech_err(e: SpeechError) -> EngineError {
    EngineError::Other(e.to_string())
}

/// Where the recogniser comes from: a host's, installed in the session, or a catalogue model that
/// is loaded where the work runs (the job's thread for a background transcription: loading
/// Whisper takes a while and must not hold up the editor).
enum TranscriberSource {
    Installed(Arc<dyn Transcriber>),
    Model { dir: std::path::PathBuf, id: String },
}

impl TranscriberSource {
    fn load(self) -> std::result::Result<Arc<dyn Transcriber>, String> {
        match self {
            TranscriberSource::Installed(t) => Ok(t),
            TranscriberSource::Model { dir, id } => filmcraft_speech::load(&dir, &id).map_err(|e| e.to_string()),
        }
    }
}

/// The recogniser to use: the installed one, else the named catalogue model, checked here (an
/// unknown model or a build without speech-to-text fails at once) but not loaded yet.
fn transcriber(s: &Session, p: &Value) -> Result<TranscriberSource> {
    if let Some(t) = &s.transcriber {
        return Ok(TranscriberSource::Installed(t.clone()));
    }
    // Settings ▸ Media Analysis & Transcription ▸ Speech model
    let model = str_p(p, "model").unwrap_or(&s.prefs.media_analysis.whisper_model);
    if filmcraft_speech::models::find(model).is_none() {
        return Err(speech_err(SpeechError::UnknownModel(model.into())));
    }
    if !filmcraft_speech::available() {
        return Err(EngineError::Other(NO_SPEECH.into()));
    }
    let dir = models_dir().ok_or_else(|| EngineError::Other("no data directory for speech models".into()))?;
    Ok(TranscriberSource::Model { dir, id: model.to_string() })
}

/// What a stopped (cancelled) transcription reports.
const STOPPED: &str = "stopped: nothing was changed";
/// Progress steps per clip: reading its audio is the first tenth, recognising it the rest.
const PROGRESS_STEPS: u64 = 1000;
const DECODE_STEPS: u64 = PROGRESS_STEPS / 10;

type Transcribed = Vec<(ItemId, Transcript)>;
type PendingResults = Arc<std::sync::Mutex<Option<Transcribed>>>;

/// A background transcription whose transcripts are stored when it finishes ([`poll`]).
pub struct PendingTranscribe {
    pub job: u64,
    /// `Session::document_epoch` when it started: ids mean something else in another project.
    epoch: u64,
    results: PendingResults,
}

fn generate(s: &mut Session, p: &Value) -> Result<Value> {
    let items = targets(s, p);
    if items.is_empty() {
        return Err(bad("transcript.generate", "nothing to transcribe (pass `items`, select clips, or open a sequence with audio)"));
    }
    if let Some(job) = running_job(s) {
        return Err(EngineError::Other(format!("a transcription is already running (job {job}): wait for it or cancel it")));
    }
    let t = transcriber(s, p)?;
    // Settings ▸ Media Analysis & Transcription: language (or auto-detect) and speaker labelling
    let ma = &s.prefs.media_analysis;
    let default_language = if ma.language_auto_detect { None } else { Some(ma.default_language.clone()) };
    let opts = Options {
        language: match str_p(p, "language") {
            Some(l) => Some(l).filter(|l| !l.is_empty() && *l != "auto").map(str::to_string),
            None => default_language,
        },
        diarize: bool_p(p, "diarize").unwrap_or(ma.speaker_labeling != "off"),
        max_speakers: u64_p(p, "maxSpeakers").map(|n| n.clamp(1, 32) as usize).unwrap_or(Options::default().max_speakers),
    };
    let mut work = Vec::new();
    let mut skipped = Vec::new();
    let mut unreadable: Vec<String> = Vec::new();
    for item in items {
        match item_source(s, item) {
            Ok(Some(w)) => work.push(w),
            Ok(None) => skipped.push(item.0),
            Err(e) => {
                log::warn!("transcript.generate: {e}");
                skipped.push(item.0);
                unreadable.push(e);
            }
        }
    }
    if work.is_empty() {
        // say why a clip with audio could not be read, not that there was no audio
        if let Some(e) = unreadable.first() {
            return Err(EngineError::Other(e.clone()));
        }
        return Err(EngineError::Other("none of the clips has audio to transcribe".into()));
    }
    // in the background (the app), or here until done (agents and the CLI, as before)
    let wait = bool_p(p, "wait").unwrap_or(true);
    let label = format!("Transcribe ({} clip{})", work.len(), if work.len() == 1 { "" } else { "s" });
    let job = crate::narration::new_job(s, label);
    job.progress.total.store((work.len() as u64).saturating_mul(PROGRESS_STEPS), std::sync::atomic::Ordering::Relaxed);
    let results: PendingResults = Arc::default();
    let (prog, res, out) = (job.progress.clone(), job.result.clone(), results.clone());
    let id = job.id;
    s.transcribe_jobs.push(PendingTranscribe { job: id, epoch: s.document_epoch, results: results.clone() });
    crate::narration::spawn(s, job, wait, "filmcraft-transcribe", move || {
        let t0 = web_time::Instant::now();
        // the model loads here, in the job: a failure ends the job with its reason
        set_status(&prog, "Loading the speech model".into());
        let r = t.load().and_then(|t| run_transcription(&work, t.as_ref(), &opts, &prog)).map(|done| {
            let words: usize = done.iter().map(|(_, t)| t.words.len()).sum();
            *out.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(done);
            format!("Transcribed {words} word(s)")
        });
        crate::narration::finish(&prog, &res, r, t0);
    })?;
    if !wait {
        return Ok(json!({"job": id, "skipped": skipped, "errors": unreadable}));
    }
    // the job ran here: apply it now and report as before
    let failed = s.jobs.iter().find(|j| j.id == id).and_then(|j| j.progress.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone());
    let done = results.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
    s.transcribe_jobs.retain(|j| j.job != id);
    let Some(done) = done else { return Err(EngineError::Other(failed.unwrap_or_else(|| "transcription failed".into()))) };
    let report: Vec<Value> = done
        .iter()
        .map(|(i, t)| json!({"item": i.0, "words": t.words.len(), "speakers": t.speakers.len(), "language": t.language, "source": t.source}))
        .collect();
    apply_transcripts(s, done)?;
    Ok(json!({"items": report, "skipped": skipped, "errors": unreadable}))
}

fn set_status(prog: &filmcraft_export::Progress, status: String) {
    *prog.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = status;
}

/// Transcribe every clip of `work` in turn, reporting progress and stopping on cancel. A clip whose
/// audio cannot be read is left out; the job fails only when no clip could be transcribed.
fn run_transcription(
    work: &[TranscribeWork],
    t: &dyn Transcriber,
    opts: &Options,
    prog: &filmcraft_export::Progress,
) -> std::result::Result<Transcribed, String> {
    use std::sync::atomic::Ordering;
    let mut done = Vec::new();
    let mut first_error = None;
    for (k, w) in work.iter().enumerate() {
        if prog.cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        let base = (k as u64).saturating_mul(PROGRESS_STEPS);
        let step = |f: f32, span: u64| (f64::from(if f.is_finite() { f.clamp(0.0, 1.0) } else { 0.0 }) * span as f64) as u64;
        let mut reading = |f: f32| {
            prog.done.store(base + step(f, DECODE_STEPS), Ordering::Relaxed);
            set_status(prog, format!("Reading the audio of {}: {:.0}%", w.name, f * 100.0));
            !prog.cancel.load(Ordering::Relaxed)
        };
        let audio = match decode_audio(w, &mut reading) {
            Ok(audio) => audio,
            Err(e) if e == STOPPED => return Err(e),
            Err(e) => {
                log::warn!("transcript.generate: {e}");
                first_error.get_or_insert(e);
                continue;
            }
        };
        let mut recognising = |f: f32, what: &str| {
            prog.done.store(base + DECODE_STEPS + step(f, PROGRESS_STEPS - DECODE_STEPS), Ordering::Relaxed);
            set_status(prog, format!("{}: {what}", w.name));
            !prog.cancel.load(Ordering::Relaxed)
        };
        let mut tr = t.transcribe(&audio, opts, &mut recognising).map_err(|e| e.to_string())?;
        if prog.cancel.load(Ordering::Relaxed) {
            return Err(STOPPED.into());
        }
        tr.normalize();
        done.push((w.item, tr));
        prog.done.store(base + PROGRESS_STEPS, Ordering::Relaxed);
    }
    if done.is_empty() {
        return Err(first_error.unwrap_or_else(|| "none of the clips has audio to transcribe".into()));
    }
    Ok(done)
}

/// Store transcripts as one undo step (items no longer in the project are left out).
fn apply_transcripts(s: &mut Session, done: Transcribed) -> Result<()> {
    s.edit("Transcribe", move |pr, _| {
        for (i, t) in done {
            if pr.item(i).is_some() {
                pr.transcripts.insert(i, Arc::new(t));
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// Store the transcripts of finished background transcriptions (one undo step each) and drop
/// finished or cancelled ones. Called once per UI frame from [`Session::poll_persistence`].
pub fn poll(s: &mut Session) {
    use std::sync::atomic::Ordering;
    let mut i = 0;
    while i < s.transcribe_jobs.len() {
        let job = s.jobs.iter().find(|j| j.id == s.transcribe_jobs[i].job);
        let finished = job.is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        let cancelled = job.is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        if !finished {
            i += 1;
            continue;
        }
        let pj = s.transcribe_jobs.remove(i);
        let done = pj.results.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        if pj.epoch != s.document_epoch {
            if done.is_some() {
                s.error_toast("transcript.generate", "Transcribe: the project was replaced; nothing was changed");
            }
            continue;
        }
        let Some(done) = done.filter(|_| !cancelled) else { continue };
        if let Err(e) = apply_transcripts(s, done) {
            s.error_toast("transcript.generate", format!("Transcribe: {e}"));
        }
    }
}

/// Whether a transcription is running in the background (its job id).
pub fn running_job(s: &Session) -> Option<u64> {
    s.transcribe_jobs.first().map(|j| j.job)
}

/// Enabled audio placements, including media inside nested sequences, without recursive walks.
fn audio_placements(project: &Project) -> impl Iterator<Item = (ItemId, ClipId, ItemId)> + '_ {
    project.sequences().filter_map(|item| item.as_sequence().map(|q| (item.id, q))).flat_map(|(sequence, q)| {
        q.audio_tracks.iter().flat_map(|track| &track.items).filter(|clip| clip.enabled).map(move |clip| (sequence, clip.id, clip.item))
    })
}

/// Transcribe newly placed audio once per underlying media item. This runs after the outermost
/// editing command so every placement route shares the same scope, including paste and expansion.
pub(crate) fn auto_transcribe_sequence_clips(s: &mut Session, before: &Project) -> Result<()> {
    let old: HashSet<_> = audio_placements(before).collect();
    let items: BTreeSet<_> = audio_placements(&s.project)
        .filter(|placement| !old.contains(placement))
        .filter_map(|(_, _, item)| s.project.resolve_media(item))
        .filter(|(root, media, _)| media.info.has_audio() && !s.project.transcripts.contains_key(root))
        .map(|(root, _, _)| root.0)
        .collect();
    if items.is_empty() {
        return Ok(());
    }
    // Fold the transcript into the placement's undo step. Preserve the whole history, including
    // its bounded oldest entry and merge key; generate's own edit must not consume another slot.
    let history = s.history.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| generate(s, &json!({"items": items}))))
        .unwrap_or_else(|_| Err(EngineError::Other("internal error during automatic transcription (see the crash log); the clips were placed".into())));
    s.history = history;
    result.map(|_| ())
}

fn set(s: &mut Session, p: &Value) -> Result<Value> {
    let item = u64_p(p, "item").map(ItemId).ok_or_else(|| bad("transcript.set", "`item` is required"))?;
    let item = media_item(s, item).ok_or_else(|| bad("transcript.set", "no such media item"))?;
    let v = p.get("transcript").cloned().ok_or_else(|| bad("transcript.set", "`transcript` is required"))?;
    let mut t: Transcript = serde_json::from_value(v).map_err(|e| bad("transcript.set", e.to_string()))?;
    if t.source.is_empty() {
        t.source = "imported".into();
    }
    t.normalize();
    t.check().map_err(|e| bad("transcript.set", e))?;
    let n = t.words.len();
    s.edit("Set Transcript", move |pr, _| {
        pr.transcripts.insert(item, Arc::new(t));
        Ok(())
    })?;
    Ok(json!({"item": item.0, "words": n}))
}

fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    let items: Vec<ItemId> = match ids_p(p, "items").or_else(|| u64_p(p, "item").map(|i| vec![ItemId(i)])) {
        Some(v) => v.into_iter().filter_map(|i| media_item(s, i)).collect(),
        None => s.project.transcripts.keys().copied().collect(),
    };
    let n = items.iter().filter(|i| s.project.transcripts.contains_key(i)).count();
    if n == 0 {
        return Err(EngineError::Other("no transcript to delete".into()));
    }
    s.edit("Delete Transcript", move |pr, _| {
        for i in items {
            pr.transcripts.remove(&i);
        }
        Ok(())
    })?;
    Ok(json!({"deleted": n}))
}

fn word_json(i: usize, w: &SeqWord) -> Value {
    json!({"i": i, "text": w.text, "start": w.start.0, "end": w.end.0, "speaker": w.speaker, "clip": w.clip.0, "item": w.item.0, "confidence": w.confidence})
}

fn inspect(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let gap = Tick::from_seconds_f64(f64_p(p, "paragraphGapSeconds").unwrap_or(1.5));
    let paras: Vec<Value> = tx::paragraphs(&words, gap)
        .into_iter()
        .map(|r| {
            let text = words[r.clone()].iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
            json!({"from": r.start, "to": r.end - 1, "speaker": words[r.start].speaker, "start": words[r.start].start.0, "end": words[r.end - 1].end.0, "text": text})
        })
        .collect();
    let speakers: Vec<String> = {
        let mut v: Vec<String> = Vec::new();
        for w in &words {
            if let Some(n) = &w.speaker
                && !v.contains(n)
            {
                v.push(n.clone());
            }
        }
        v
    };
    let current = tx::word_at(&words, s.playhead());
    Ok(json!({
        "words": words.iter().enumerate().map(|(i, w)| word_json(i, w)).collect::<Vec<_>>(),
        "paragraphs": paras,
        "speakers": speakers,
        "current": current,
        "items": s.project.transcripts.iter().map(|(i, t)| json!({"item": i.0, "words": t.words.len(), "language": t.language, "source": t.source, "speakers": t.speakers.iter().map(|k| &k.name).collect::<Vec<_>>()})).collect::<Vec<_>>(),
    }))
}

fn search(s: &mut Session, p: &Value) -> Result<Value> {
    let q = str_p(p, "query").ok_or_else(|| bad("transcript.search", "`query` is required"))?;
    let words = sequence_words(s);
    let hits: Vec<Value> = tx::search(&words, q)
        .into_iter()
        .map(|r| json!({"from": r.start, "to": r.end - 1, "start": words[r.start].start.0, "end": words[r.end - 1].end.0}))
        .collect();
    Ok(json!({"matches": hits}))
}

/// Timeline range of the words `from..=to` (frame-snapped outward).
fn range_p(s: &Session, p: &Value, cmd: &str) -> Result<TimeRange> {
    let words = sequence_words(s);
    let from = u64_p(p, "from").ok_or_else(|| bad(cmd, "`from` (word index) is required"))? as usize;
    let to = u64_p(p, "to").map(|n| n as usize).unwrap_or(from);
    tx::word_range(&words, from, to, s.sequence_rate()).ok_or_else(|| bad(cmd, format!("word index out of range (the transcript has {} words)", words.len())))
}

fn range_json(r: TimeRange) -> Value {
    json!({"start": r.start.0, "end": r.end().0})
}

fn select(s: &mut Session, p: &Value) -> Result<Value> {
    let r = range_p(s, p, "transcript.select")?;
    let fd = s.sequence_rate().frame_duration();
    s.edit_sequence("Mark Transcript Selection", |q, _, _| {
        q.mark_in = Some(r.start);
        q.mark_out = Some(r.end() - fd);
        Ok(())
    })?;
    s.set_playhead(r.start);
    Ok(range_json(r))
}

fn extract_or_lift(s: &mut Session, p: &Value, extract: bool) -> Result<Value> {
    let cmd = if extract { "transcript.extract" } else { "transcript.lift" };
    let r = range_p(s, p, cmd)?;
    let tg = s.targeting().targeted;
    s.edit_sequence(if extract { "Extract Text" } else { "Lift Text" }, |q, ctx, _| {
        if extract {
            edit::extract(q, &tg, r, ctx);
        } else {
            edit::lift(q, &tg, r, ctx);
        }
        q.mark_in = None;
        q.mark_out = None;
        Ok(())
    })?;
    s.set_playhead(r.start);
    Ok(range_json(r))
}

fn rename_speaker(s: &mut Session, p: &Value) -> Result<Value> {
    let name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad("transcript.renameSpeaker", "`name` is required"))?.to_string();
    let item = u64_p(p, "item").map(ItemId).and_then(|i| media_item(s, i));
    // `speaker`: the current name (every transcript), or an index (needs `item`)
    let (old_name, index) = match p.get("speaker") {
        Some(Value::String(n)) => (Some(n.clone()), None),
        Some(v) if v.is_u64() => (None, v.as_u64().map(|n| n as usize)),
        _ => return Err(bad("transcript.renameSpeaker", "`speaker` (name, or index with `item`) is required")),
    };
    if index.is_some() && item.is_none() {
        return Err(bad("transcript.renameSpeaker", "a speaker index needs `item`"));
    }
    let mut n = 0;
    let mut next = s.project.transcripts.clone();
    for (i, t) in next.iter_mut() {
        if item.is_some_and(|x| x != *i) {
            continue;
        }
        let tt = Arc::make_mut(t);
        for (k, sp) in tt.speakers.iter_mut().enumerate() {
            if old_name.as_ref().is_some_and(|o| *o == sp.name) || index == Some(k) {
                sp.name = name.clone();
                n += 1;
            }
        }
    }
    if n == 0 {
        return Err(EngineError::Other("no such speaker".into()));
    }
    s.edit("Rename Speaker", move |pr, _| {
        pr.transcripts = next;
        Ok(())
    })?;
    Ok(json!({"renamed": n}))
}

fn remove_ranges(s: &mut Session, label: &str, ranges: Vec<TimeRange>) -> Result<Value> {
    let n = ranges.len();
    if n == 0 {
        return Ok(json!({"removed": 0, "ticks": 0}));
    }
    let total = s.edit_sequence(label, |q, ctx, _| Ok(tx::ripple_delete_ranges(q, ranges, ctx)))?;
    Ok(json!({"removed": n, "ticks": total.0, "seconds": total.0 as f64 / TICKS_PER_SECOND as f64}))
}

fn remove_pauses(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let min = Tick::from_seconds_f64(f64_p(p, "minSeconds").unwrap_or(1.0));
    let keep = Tick::from_seconds_f64(f64_p(p, "keepSeconds").unwrap_or(0.15));
    let ranges = tx::find_pauses(&words, min, keep, s.sequence_rate());
    remove_ranges(s, "Remove Pauses", ranges)
}

fn remove_fillers(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let fillers: Vec<String> = match p.get("fillers").and_then(Value::as_array) {
        Some(a) => a.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        None => tx::DEFAULT_FILLERS.iter().map(|f| f.to_string()).collect(),
    };
    let hits = tx::find_fillers(&words, &fillers);
    let ranges = tx::filler_ranges(&words, &hits, s.sequence_rate());
    remove_ranges(s, "Remove Filler Words", ranges)
}

fn create_captions(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let d = CaptionRules::default();
    let rules = CaptionRules {
        max_chars: u64_p(p, "maxChars").map(|n| n as usize).unwrap_or(d.max_chars),
        lines: u64_p(p, "lines").map(|n| n as usize).unwrap_or(d.lines),
        min_duration: f64_p(p, "minSeconds").map(Tick::from_seconds_f64).unwrap_or(d.min_duration),
        max_duration: f64_p(p, "maxSeconds").map(Tick::from_seconds_f64).unwrap_or(d.max_duration),
        gap_frames: p.get("gapFrames").and_then(Value::as_i64).unwrap_or(d.gap_frames),
        break_pause: d.break_pause,
    };
    let blocks = tx::caption_blocks(&words, &rules, s.sequence_rate());
    let format = str_p(p, "format").and_then(CaptionFormat::from_name).unwrap_or_default();
    let name = str_p(p, "name").unwrap_or("Transcript").to_string();
    let n = blocks.len();
    let tid = s.edit_sequence("Create Captions", |q, ctx, st| {
        let tid = TrackId(ctx.alloc());
        let mut t = CaptionTrack::new(tid, name, format);
        t.captions = tx::blocks_to_captions(&blocks, ctx);
        q.caption_tracks.insert(0, t);
        st.caption_selection.clear();
        Ok(tid)
    })?;
    Ok(json!({"track": tid.0, "captions": n}))
}

fn models(_: &mut Session, _: &Value) -> Result<Value> {
    let dir = models_dir();
    Ok(json!({
        "available": filmcraft_speech::available(),
        "default": filmcraft_speech::models::DEFAULT_MODEL,
        "dir": dir.as_ref().map(|d| d.to_string_lossy().to_string()),
        "models": filmcraft_speech::models::catalogue().iter().map(|m| json!({
            "id": m.id, "name": m.name, "multilingual": m.multilingual, "description": m.description,
            "license": m.license, "source": m.source, "size": m.size(),
            "installed": dir.as_ref().is_some_and(|d| filmcraft_speech::models::installed(d, m)),
        })).collect::<Vec<_>>(),
    }))
}

/// Download a catalogue model into `<data dir>/models` (feature `speech-download`). Hosts show
/// the size, source and licence (`transcript.models`) and ask before running this.
fn download_model(_: &mut Session, p: &Value) -> Result<Value> {
    let id = str_p(p, "model").unwrap_or(filmcraft_speech::models::DEFAULT_MODEL);
    let m = filmcraft_speech::models::find(id).ok_or_else(|| speech_err(SpeechError::UnknownModel(id.into())))?;
    let dir = models_dir().ok_or_else(|| EngineError::Other("no data directory for speech models".into()))?;
    #[cfg(feature = "speech-download")]
    {
        filmcraft_speech::models::download(&dir, m, &mut |_, _, _| true).map_err(speech_err)?;
        Ok(json!({"model": m.id, "dir": filmcraft_speech::models::model_dir(&dir, m).to_string_lossy()}))
    }
    #[cfg(not(feature = "speech-download"))]
    {
        let _ = (m, dir);
        Err(EngineError::Other("model downloads are not available in this build (built without the `speech-download` feature)".into()))
    }
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        spec(
            "transcript.generate",
            "Transcribe…",
            &["Sequence", "Transcript"],
            r#"{"items":[id]?,"model":"whisper-base"?,"language":"en|auto"?,"diarize":bool?,"maxSpeakers":n?,"wait":bool=true}"#,
            can_transcribe,
            generate,
            true,
        ),
        spec(
            "transcript.set",
            "Import Transcript",
            &[],
            r#"{"item":id,"transcript":{"language":str,"speakers":[{"name":str}],"words":[{"text":str,"start":tick,"end":tick,"speaker":n?}]}}"#,
            always,
            set,
            true,
        ),
        spec("transcript.delete", "Delete Transcript", &["Sequence", "Transcript"], r#"{"items":[id]?}"#, has_transcripts, delete, true),
        spec("transcript.inspect", "Inspect Transcript", &[], r#"{"paragraphGapSeconds":f?}"#, always, inspect, false),
        spec("transcript.search", "Search Transcript", &[], r#"{"query":str}"#, always, search, false),
        spec("transcript.models", "List Speech Models", &[], "{}", always, models, false),
        spec("transcript.downloadModel", "Download Speech Model", &[], r#"{"model":"whisper-base"?}"#, can_download, download_model, true),
        spec("transcript.select", "Mark Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, select, true),
        spec("transcript.extract", "Extract Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, |s, p| extract_or_lift(s, p, true), true),
        spec("transcript.lift", "Lift Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, |s, p| extract_or_lift(s, p, false), true),
        spec(
            "transcript.renameSpeaker",
            "Rename Speaker…",
            &[],
            r#"{"speaker":"Speaker 1"|index,"name":str,"item":id?}"#,
            has_transcripts,
            rename_speaker,
            true,
        ),
        spec(
            "transcript.removePauses",
            "Remove Pauses",
            &["Sequence", "Transcript"],
            r#"{"minSeconds":f?,"keepSeconds":f?}"#,
            has_transcript,
            remove_pauses,
            true,
        ),
        spec(
            "transcript.export",
            "Transcript…",
            &["File", "Export"],
            r#"{"path":str,"format":"txt|docx|hwpx"? (default: from the extension, else txt),"timecodes":bool=false,"speakers":bool=true,"paragraphGapSeconds":f=1.5}"#,
            has_transcript,
            crate::transcript_export::export,
            true,
        ),
        spec("transcript.removeFillers", "Remove Filler Words", &["Sequence", "Transcript"], r#"{"fillers":[str]?}"#, has_transcript, remove_fillers, true),
        spec(
            "transcript.createCaptions",
            "Create Captions from Transcript…",
            &["Sequence", "Transcript"],
            r#"{"maxChars":n?,"lines":1|2?,"minSeconds":f?,"maxSeconds":f?,"gapFrames":n?,"format":str?,"name":str?}"#,
            has_transcript,
            create_captions,
            true,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::{MAX_AUDIO_CHUNK_BYTES, audio_chunk_frames};

    #[test]
    fn audio_chunks_fit_the_buffer_budget_for_wide_sources() {
        for channels in [0, 32, filmcraft_media::MAX_AUDIO_CHANNELS] {
            let frames = audio_chunk_frames(16_000, channels).unwrap();
            let bytes_per_frame = u64::from(channels.max(1)) * std::mem::size_of::<f32>() as u64;
            let bytes = u64::try_from(frames).unwrap().saturating_mul(bytes_per_frame);
            assert!(frames > 0, "channels={channels}");
            assert!(bytes <= MAX_AUDIO_CHUNK_BYTES, "channels={channels}, bytes={bytes}");
        }
        assert!(audio_chunk_frames(16_000, u32::MAX).is_none(), "unrepresentable channel counts are refused safely");
    }
}
