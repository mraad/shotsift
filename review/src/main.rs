//! Review screenshots found by ../screenshots_to_json.py: list, image preview, OCR text.
//! Usage: shotsift <screenshots.json>   (launch.sh opens it in a frosted-glass Ghostty window)
//! `/` searches by meaning through ../search.py (an embedding model on this Mac).

mod photos;

use std::{
    collections::BTreeSet,
    error::Error,
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
    time::Duration,
};

use base64::Engine;
use image::ImageReader;
use ratatui::{
    Frame,
    crossterm::event::{self, Event, KeyCode, KeyEventKind},
    layout::{Constraint, Layout, Margin, Size},
    style::{Color, Style, Stylize},
    text::{Line, Span},
    widgets::{Block, BorderType, List, ListState, Padding, Paragraph, Scrollbar, ScrollbarState, Wrap},
};
use ratatui_image::{Resize, StatefulImage, picker::Picker, protocol::StatefulProtocol};
use serde::Deserialize;

// Catppuccin Mocha, matching the Ghostty theme. Every background is painted explicitly so that
// Ghostty's `background-opacity-cells` turns the window and each card into translucent glass layers.
const BASE: Color = Color::Rgb(0x11, 0x11, 0x1b); // window glass (darkest, so cards read as lighter panes)
const CARD: Color = Color::Rgb(0x31, 0x32, 0x44); // lighter frosted panel
const RAISED: Color = Color::Rgb(0x58, 0x5b, 0x70); // selection pill, keycaps
const RIM: Color = Color::Rgb(0x6c, 0x70, 0x86); // soft glass edge
const MUTED: Color = Color::Rgb(0x9c, 0xa0, 0xb0);
const TEXT: Color = Color::Rgb(0xcd, 0xd6, 0xf4);
const ACCENT: Color = Color::Rgb(0xcb, 0xa6, 0xf7); // mauve
const INFO: Color = Color::Rgb(0x89, 0xdc, 0xeb); // sky
const GOOD: Color = Color::Rgb(0xa6, 0xe3, 0xa1); // green
const DANGER: Color = Color::Rgb(0xf3, 0x8b, 0xa8); // red

#[derive(Deserialize)]
struct Report {
    #[serde(default)]
    ocr: String,
    screenshots: Vec<Shot>,
}

#[derive(Deserialize)]
struct Shot {
    file: String,
    #[serde(default)]
    detected_by: String,
    #[serde(default)]
    text: String,
    fields: Option<serde_json::Value>, // only present with --clairic
    /// PhotoKit id, written by `--photos`; `file` is empty when the original is only in iCloud.
    photos_id: Option<String>,
    /// Small base64 JPEG, written by `--photos`: the preview when the original is not on this Mac.
    thumb: Option<String>,
    /// Some(true) in Photos, Some(false) deleted, None not a Photos-library file. Filled at startup.
    #[serde(skip)]
    in_photos: Option<bool>,
}

/// List label: first OCR line with 3+ letters, skipping clocks ("3:02") and icon debris ("<", "·DUU").
impl Shot {
    /// What PhotoKit is asked with: the stored id, else the file path (photos::local_id derives the id).
    fn key(&self) -> &str {
        self.photos_id.as_deref().unwrap_or(&self.file)
    }
}

fn label(s: &Shot) -> String {
    let wordy = |l: &&str| l.chars().filter(|c| c.is_alphabetic()).count() >= 3 && !l.starts_with('·');
    let line = s.text.lines().map(str::trim).find(wordy).unwrap_or("(no text)");
    line.chars().take(60).collect()
}

/// Frosted card: tinted glass, soft rounded rim (in `accent` when given), roomy padding.
fn card(title: &str, accent: Option<Color>) -> Block<'_> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(accent.unwrap_or(RIM)).bg(CARD))
        .style(Style::new().bg(CARD).fg(TEXT))
        .title(Line::from(format!(" {title} ")).fg(accent.unwrap_or(MUTED)).bold())
        .padding(Padding::new(2, 2, 1, 0))
}

fn chip(text: String, fg: Color) -> Span<'static> {
    Span::styled(format!(" {text} "), Style::new().fg(fg).bg(RAISED))
}

/// ../search.py --serve, started on the first search; the model then stays loaded.
struct Search {
    child: Child,
    out: BufReader<ChildStdout>,
}

impl Search {
    fn start(json: &str) -> Result<Self, String> {
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../search.py"); // the repo this binary was built from
        let mut child = Command::new(script)
            .args([json, "--serve"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null()) // model-loading noise would draw over the TUI
            .spawn()
            .map_err(|e| format!("cannot start {script}: {e}"))?;
        let out = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        Ok(Self { child, out })
    }

    /// Best matches first, as (index into shots, score).
    fn query(&mut self, q: &str) -> Result<Vec<(usize, f32)>, String> {
        let stdin = self.child.stdin.as_mut().ok_or("no stdin")?;
        writeln!(stdin, "{}", q.replace('\n', " ")).map_err(|e| format!("search helper stopped: {e}"))?;
        let mut line = String::new();
        self.out.read_line(&mut line).map_err(|e| e.to_string())?;
        serde_json::from_str(&line).map_err(|_| "search helper stopped (is uv installed?)".into())
    }
}

impl Drop for Search {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

struct App {
    shots: Vec<Shot>,
    json: String,
    search: Option<Search>,
    /// Some while the search prompt is open.
    typing: Option<String>,
    /// Last search: its query and hits; the list then shows only these.
    hits: Option<(String, Vec<(usize, f32)>)>,
    engine: String,
    list: ListState,
    scroll: u16,
    picker: Picker,
    image: Result<StatefulProtocol, String>,
    /// Index the decoded `image` belongs to; decoding is deferred until input goes idle.
    image_for: Option<usize>,
    /// Shots marked with Space; `d` deletes them together (one macOS dialog).
    marked: BTreeSet<usize>,
    status: Option<(String, Color)>,
}

impl App {
    /// Shot indices the list shows: search hits, or all.
    fn visible(&self) -> Vec<usize> {
        match &self.hits {
            Some((_, h)) => h.iter().map(|&(i, _)| i).collect(),
            None => (0..self.shots.len()).collect(),
        }
    }

    fn run_search(&mut self, q: String) {
        if self.search.is_none() {
            match Search::start(&self.json) {
                Ok(s) => self.search = Some(s),
                Err(e) => return self.status = Some((e, DANGER)),
            }
        }
        // shortcut: blocks the UI while it runs (~10 s for the first search, which loads the model)
        match self.search.as_mut().map(|s| s.query(&q)) {
            Some(Ok(h)) if !h.is_empty() => {
                self.hits = Some((q, h));
                self.select(0);
            }
            Some(Ok(_)) => self.status = Some(("No screenshot with text to search.".into(), MUTED)),
            Some(Err(e)) => {
                self.search = None; // start it again next time
                self.status = Some((e, DANGER));
            }
            None => {}
        }
    }

    fn select(&mut self, i: usize) {
        self.list.select(Some(i));
        self.scroll = 0;
    }

    fn load_image(&mut self) {
        let i = self.current();
        if self.image_for == Some(i) {
            return;
        }
        self.image_for = Some(i);
        let shot = &self.shots[i];
        let full = ImageReader::open(&shot.file)
            .map_err(|e| e.to_string())
            .and_then(|r| r.with_guessed_format().map_err(|e| e.to_string()))
            .and_then(|r| r.decode().map_err(|e| e.to_string()));
        // Original deleted or only in iCloud: show the scanner's thumbnail instead.
        let img = full.or_else(|e| match &shot.thumb {
            Some(t) => base64::engine::general_purpose::STANDARD
                .decode(t)
                .map_err(|e| e.to_string())
                .and_then(|b| image::load_from_memory(&b).map_err(|e| e.to_string())),
            None => Err(if shot.file.is_empty() { "Only in iCloud, and no thumbnail".into() } else { e }),
        });
        self.image = img.map(|img| self.picker.new_resize_protocol(img));
    }

    /// Index into `shots` of the selected list row.
    fn current(&self) -> usize {
        let row = self.list.selected().unwrap_or(0);
        self.hits.as_ref().map_or(row, |(_, h)| h[row].0)
    }

    /// Move the photos to Recently Deleted. The JSON file is never written by this app,
    /// so the OCR text for a deleted photo stays available.
    fn delete(&mut self, which: &[usize]) {
        let files: Vec<&str> = which.iter().map(|&i| self.shots[i].key()).collect();
        // One PhotoKit change: all photos go, or none (cancelled, no access). On failure keep state and marks.
        self.status = Some(match photos::delete(&files) {
            Ok(moved) => {
                for &i in which {
                    self.shots[i].in_photos = Some(false);
                    self.marked.remove(&i);
                }
                (format!("Moved {moved} to Recently Deleted in Photos. The OCR text stays in the JSON."), GOOD)
            }
            Err(e) => (format!("Not deleted: {e}"), DANGER),
        });
    }

    fn draw(&mut self, f: &mut Frame) {
        f.render_widget(Block::new().bg(BASE), f.area());
        let i = self.current();
        let [header, body, footer] =
            Layout::vertical([Constraint::Length(1), Constraint::Fill(1), Constraint::Length(1)])
                .spacing(1)
                .areas(f.area().inner(Margin::new(2, 1)));
        let [left, mid, right] =
            Layout::horizontal([Constraint::Percentage(28), Constraint::Percentage(36), Constraint::Percentage(36)])
                .spacing(2)
                .areas(body);
        let shot = &self.shots[i];

        // Header: brand left, context chips right.
        f.render_widget(Line::from(vec!["◆ ".fg(ACCENT), "Shotsift".fg(TEXT).bold()]), header);
        let name = Path::new(&shot.file).file_name().map_or(shot.key().to_string(), |n| n.to_string_lossy().into());
        let chips = [
            self.hits.as_ref().map(|(q, h)| chip(format!("search · {q} · {} hits", h.len()), GOOD)),
            (!self.marked.is_empty()).then(|| chip(format!("{} marked", self.marked.len()), DANGER)),
            Some(chip(format!("{} / {}", i + 1, self.shots.len()), TEXT)),
            Some(chip(shot.detected_by.clone(), INFO)),
            (!self.engine.is_empty()).then(|| chip(format!("ocr · {}", self.engine), ACCENT)),
            match shot.in_photos {
                Some(true) => Some(chip("in Photos".into(), GOOD)),
                Some(false) => Some(chip("deleted from Photos".into(), DANGER)),
                None => None,
            },
        ];
        let spans: Vec<Span> = std::iter::once(Span::raw(name).fg(MUTED))
            .chain(chips.into_iter().flatten().flat_map(|c| [" ".into(), c]))
            .collect();
        f.render_widget(Line::from(spans).right_aligned(), header);

        // List: dim index, label; selection is a raised pill with an accent bar.
        let items: Vec<Line> = self
            .visible()
            .into_iter()
            .map(|n| {
                let s = &self.shots[n];
                let text = Span::raw(label(s));
                let text = if s.in_photos == Some(false) { text.fg(MUTED).crossed_out() } else { text };
                let mark = if self.marked.contains(&n) { "● ".fg(DANGER) } else { "  ".into() };
                Line::from(vec![mark, format!("{:>2}  ", n + 1).fg(MUTED), text])
            })
            .collect();
        let title = if self.hits.is_some() { "Search results" } else { "Screenshots" };
        let list = List::new(items)
            .block(card(title, Some(ACCENT)).padding(Padding::new(0, 1, 1, 0)))
            .highlight_symbol(Line::from(" ▍").fg(ACCENT))
            .repeat_highlight_symbol(false)
            .highlight_style(Style::new().bg(RAISED).fg(TEXT).bold());
        f.render_stateful_widget(list, left, &mut self.list);

        // Preview: image centred in its card.
        let block = card("Preview", None);
        let inner = block.inner(mid);
        f.render_widget(block, mid);
        match &mut self.image {
            Ok(proto) => {
                let size = proto.size_for(Resize::Fit(None), Size::new(inner.width, inner.height));
                let area = inner.centered(Constraint::Length(size.width), Constraint::Length(size.height));
                f.render_stateful_widget(StatefulImage::default(), area, proto)
            }
            Err(e) => f.render_widget(
                Paragraph::new(format!("Cannot load image\n\n{e}")).fg(DANGER).wrap(Wrap { trim: false }),
                inner,
            ),
        }

        // Text: optional Cloudflare Clairic fields, then OCR text; scrollable with a slim accent scrollbar.
        let mut lines = Vec::new();
        if let Some(fields) = shot.fields.as_ref().and_then(|v| v.as_object()) {
            for (k, v) in fields {
                lines.push(Line::from(vec![format!("{k}  ").fg(INFO).bold(), Span::raw(v.to_string())]));
            }
            lines.push(Line::from(""));
        }
        if shot.text.is_empty() {
            lines.push("No text found".fg(MUTED).italic().into());
        }
        lines.extend(shot.text.lines().map(Line::from));
        let total = lines.len() as u16;
        self.scroll = self.scroll.min(total.saturating_sub(1));
        let text_card = card("Text", None).title(Line::from(format!(" {total} lines ")).fg(MUTED).right_aligned());
        f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }).scroll((self.scroll, 0)).block(text_card), right);
        let mut sb = ScrollbarState::new(total as usize).position(self.scroll as usize);
        let bar = Scrollbar::default().begin_symbol(None).end_symbol(None).thumb_style(ACCENT).track_style(Style::new().fg(RIM));
        f.render_stateful_widget(bar, right.inner(Margin::new(0, 2)), &mut sb);

        // Footer: search prompt, else last action's result, else keycaps.
        if let Some(q) = &self.typing {
            let prompt = vec![chip("/".into(), ACCENT), " Search by meaning: ".fg(MUTED), q.as_str().fg(TEXT).bold(), "▏".fg(ACCENT),
                "    Enter search · Esc cancel".fg(MUTED)];
            f.render_widget(Line::from(prompt).centered(), footer);
        } else if let Some((msg, color)) = &self.status {
            f.render_widget(Line::from(msg.as_str()).fg(*color).bold().centered(), footer);
        } else {
            let hints = [
                ("↑↓", "move"),
                ("g G", "first · last"),
                ("PgUp PgDn", "scroll"),
                ("/", "search"),
                ("o", "open in Preview"),
                ("Space", "mark"),
                ("d", if self.marked.is_empty() { "delete from Photos" } else { "delete marked" }),
                ("q", "quit"),
            ];
            // Same order as the Esc key: leave a search first, then clear marks.
            let esc = if self.hits.is_some() { Some(("Esc", "all screenshots")) } else { (!self.marked.is_empty()).then_some(("Esc", "clear marks")) };
            let hints = [&hints[..], esc.as_slice()].concat();
            let spans: Vec<Span> =
                hints.iter().flat_map(|(k, d)| [chip(k.to_string(), TEXT), format!(" {d}    ").fg(MUTED)]).collect();
            f.render_widget(Line::from(spans).centered(), footer);
        }

    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).ok_or("usage: shotsift <screenshots.json>")?;
    let report: Report = serde_json::from_str(&fs::read_to_string(&path)?)?;
    if report.screenshots.is_empty() {
        return Err(format!("{path}: no screenshots").into());
    }

    let mut terminal = ratatui::init();
    // Must run after entering the alternate screen, before reading events.
    let picker = Picker::from_query_stdio().unwrap_or_else(|_| Picker::halfblocks());
    let mut shots = report.screenshots;
    let states = photos::library_state(&shots.iter().map(|s| s.key()).collect::<Vec<_>>());
    for (shot, state) in shots.iter_mut().zip(states) {
        shot.in_photos = state;
    }
    let mut app = App {
        json: path,
        search: None,
        typing: None,
        hits: None,
        image_for: None,
        marked: BTreeSet::new(),
        status: None,
        shots,
        engine: report.ocr,
        list: ListState::default(),
        scroll: 0,
        picker,
        image: Err(String::new()),
    };
    app.select(0);

    let result = (|| -> Result<(), Box<dyn Error>> {
        loop {
            // Render only when no input is queued: holding j/k decodes just the image you stop on.
            if !event::poll(Duration::ZERO)? {
                app.load_image();
                terminal.draw(|f| app.draw(f))?;
            }
            let Event::Key(key) = event::read()? else { continue };
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let (row, last, i) = (app.list.selected().unwrap_or(0), app.visible().len() - 1, app.current());
            app.status = None;
            if let Some(q) = app.typing.as_mut() {
                match key.code {
                    KeyCode::Enter if !q.trim().is_empty() => {
                        let q = app.typing.take().unwrap_or_default();
                        app.status = Some(("Searching… the first search loads the model (about 10 s)".into(), INFO));
                        terminal.draw(|f| app.draw(f))?;
                        app.status = None;
                        app.run_search(q.trim().to_string());
                    }
                    KeyCode::Esc => app.typing = None,
                    KeyCode::Backspace => _ = q.pop(),
                    KeyCode::Char(c) => q.push(c),
                    _ => {}
                }
                continue;
            }
            match key.code {
                KeyCode::Esc if app.hits.is_some() => {
                    app.hits = None;
                    app.select(i); // back to the full list, on the same screenshot; marks stay
                }
                KeyCode::Esc if !app.marked.is_empty() => app.marked.clear(),
                KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                KeyCode::Char('/') => app.typing = Some(String::new()),
                KeyCode::Down | KeyCode::Char('j') if row < last => app.select(row + 1),
                KeyCode::Up | KeyCode::Char('k') if row > 0 => app.select(row - 1),
                KeyCode::Home | KeyCode::Char('g') => app.select(0),
                KeyCode::End | KeyCode::Char('G') => app.select(last),
                KeyCode::Char(' ') => match app.shots[i].in_photos {
                    Some(true) => {
                        if !app.marked.remove(&i) {
                            app.marked.insert(i);
                        }
                        if row < last {
                            app.select(row + 1); // mark a run of screenshots with repeated Space
                        }
                    }
                    // Stay on the row so the refusal is not missed (crossed-out rows are already gone).
                    Some(false) => app.status = Some(("Cannot mark: this photo is already deleted from Photos (crossed out).".into(), DANGER)),
                    None => app.status = Some(("Cannot mark: only photos inside the Photos library can be deleted.".into(), DANGER)),
                },
                KeyCode::PageDown => app.scroll = app.scroll.saturating_add(10),
                KeyCode::PageUp => app.scroll = app.scroll.saturating_sub(10),
                KeyCode::Char('o') if !Path::new(&app.shots[i].file).is_file() => {
                    app.status = Some(("The original is not on this Mac (only in iCloud, or deleted). Open it in Photos.".into(), MUTED));
                }
                KeyCode::Char('o') => {
                    // macOS `open` shows the full-size image in Preview; a failure is not worth crashing for.
                    let _ = Command::new("open").arg(&app.shots[i].file).spawn();
                }
                KeyCode::Char('d') => match delete_targets(&app.shots, &app.marked, i) {
                    Ok(which) => {
                        // No dialog of our own: the macOS dialog that follows is the confirmation.
                        let what = if app.marked.is_empty() { "the selected photo".into() } else { format!("{} marked photos", which.len()) };
                        app.status = Some((format!("Delete {what} from Photos? Confirm in the macOS dialog."), INFO));
                        app.load_image(); // queued keys skipped the idle render: show the photo being deleted
                        terminal.draw(|f| app.draw(f))?;
                        app.delete(&which);
                        // Keys typed while the macOS dialog was open must not act now: a second `d` would delete the selection.
                        while event::poll(Duration::ZERO)? {
                            event::read()?;
                        }
                    }
                    Err(msg) => app.status = Some((msg.into(), MUTED)),
                },
                _ => {}
            }
        }
    })();
    ratatui::restore();
    result
}

/// What `d` deletes: the marked shots, else the current one. Only photos still in the library.
fn delete_targets(shots: &[Shot], marked: &BTreeSet<usize>, current: usize) -> Result<Vec<usize>, &'static str> {
    if !marked.is_empty() {
        let which: Vec<usize> = marked.iter().copied().filter(|&i| shots[i].in_photos == Some(true)).collect();
        return if which.is_empty() { Err("No marked photo is still in Photos.") } else { Ok(which) };
    }
    match shots[current].in_photos {
        Some(true) => Ok(vec![current]),
        Some(false) => Err("Already deleted from Photos."),
        None => Err("Only photos inside the Photos library can be deleted here."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delete_targets_marked_first_then_current() {
        let shot = |in_photos| Shot { file: String::new(), detected_by: String::new(), text: String::new(), fields: None, photos_id: None, thumb: None, in_photos };
        let shots = vec![shot(Some(true)), shot(Some(true)), shot(Some(false)), shot(None)];
        assert_eq!(delete_targets(&shots, &BTreeSet::new(), 1), Ok(vec![1]));
        assert_eq!(delete_targets(&shots, &BTreeSet::from([0, 1]), 3), Ok(vec![0, 1])); // marks win over the selection
        assert!(delete_targets(&shots, &BTreeSet::new(), 2).is_err());
        assert!(delete_targets(&shots, &BTreeSet::new(), 3).is_err());
        assert!(delete_targets(&shots, &BTreeSet::from([2]), 0).is_err()); // marks left, none still in Photos
    }

    #[test]
    fn parses_python_output_and_labels() {
        // Shape written by screenshots_to_json.py, including a Clairic error and a missing text.
        let json = r#"{"ocr": "glm", "screenshots": [
            {"file": "a.png", "detected_by": "filename", "taken": "2026-11-14", "text": "\n  9:41 \n<\n·DUU\n Hello world \nmore"},
            {"file": "b.png", "detected_by": "exif-usercomment", "text": "", "fields": {"error": "HTTP 400"}},
            {"file": "", "photos_id": "0A1B2C3D-0000-4000-8000-0123456789AB/L0/001", "detected_by": "photokit-screenshot", "text": "x", "thumb": "AAAA"}
        ], "errors": [{"file": "c.jpg", "error": "bad"}], "photos_skipped": 3}"#;
        let r: Report = serde_json::from_str(json).unwrap();
        assert_eq!(r.ocr, "glm");
        assert_eq!(r.screenshots.len(), 3);
        assert_eq!(r.screenshots[2].key(), "0A1B2C3D-0000-4000-8000-0123456789AB/L0/001"); // iCloud-only: PhotoKit id
        assert_eq!(r.screenshots[0].key(), "a.png");
        assert_eq!(label(&r.screenshots[0]), "Hello world"); // clock and icon debris skipped
        assert_eq!(label(&r.screenshots[1]), "(no text)");
        assert!(r.screenshots[1].fields.is_some());
    }
}
