//! Review screenshots found by ../screenshots_to_json.py: list, image preview, OCR text.
//! Usage: shotsift <screenshots.json>   (launch.sh opens it in a frosted-glass Ghostty window)

mod photos;

use std::{error::Error, fs, path::Path, process::Command, time::Duration};

use image::ImageReader;
use ratatui::{
    Frame,
    crossterm::event::{self, Event, KeyCode, KeyEventKind},
    layout::{Constraint, Layout, Margin, Size},
    style::{Color, Style, Stylize},
    text::{Line, Span},
    widgets::{Block, BorderType, Clear, List, ListState, Padding, Paragraph, Scrollbar, ScrollbarState, Wrap},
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
    /// Some(true) in Photos, Some(false) deleted, None not a Photos-library file. Filled at startup.
    #[serde(skip)]
    in_photos: Option<bool>,
}

/// List label: first OCR line with 3+ letters, skipping clocks ("3:02") and icon debris ("<", "·DUU").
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

struct App {
    shots: Vec<Shot>,
    engine: String,
    list: ListState,
    scroll: u16,
    picker: Picker,
    image: Result<StatefulProtocol, String>,
    /// Index the decoded `image` belongs to; decoding is deferred until input goes idle.
    image_for: Option<usize>,
    confirm_delete: bool,
    status: Option<(String, Color)>,
}

impl App {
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
        self.image = ImageReader::open(&self.shots[i].file)
            .map_err(|e| e.to_string())
            .and_then(|r| r.with_guessed_format().map_err(|e| e.to_string()))
            .and_then(|r| r.decode().map_err(|e| e.to_string()))
            .map(|img| self.picker.new_resize_protocol(img));
    }

    fn current(&self) -> usize {
        self.list.selected().unwrap_or(0)
    }

    /// Move the current photo to Recently Deleted. The JSON file is never written by this app,
    /// so the OCR text for a deleted photo stays available.
    fn delete_current(&mut self) {
        let i = self.current();
        self.status = Some(match photos::delete(&self.shots[i].file) {
            Ok(()) => {
                self.shots[i].in_photos = Some(false);
                ("Moved to Recently Deleted in Photos. The OCR text stays in the JSON.".into(), GOOD)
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
        let name = Path::new(&shot.file).file_name().map_or(shot.file.clone(), |n| n.to_string_lossy().into());
        let chips = [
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
            .shots
            .iter()
            .enumerate()
            .map(|(n, s)| {
                let text = Span::raw(label(s));
                let text = if s.in_photos == Some(false) { text.fg(MUTED).crossed_out() } else { text };
                Line::from(vec![format!("{:>2}  ", n + 1).fg(MUTED), text])
            })
            .collect();
        let list = List::new(items)
            .block(card("Screenshots", Some(ACCENT)).padding(Padding::new(0, 1, 1, 0)))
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

        // Footer: last action's result if any, else keycaps.
        if let Some((msg, color)) = &self.status {
            f.render_widget(Line::from(msg.as_str()).fg(*color).bold().centered(), footer);
        } else {
            let hints = [
                ("↑↓", "move"),
                ("g G", "first · last"),
                ("PgUp PgDn", "scroll"),
                ("o", "open in Preview"),
                ("d", "delete from Photos"),
                ("q", "quit"),
            ];
            let spans: Vec<Span> =
                hints.iter().flat_map(|(k, d)| [chip(k.to_string(), TEXT), format!(" {d}    ").fg(MUTED)]).collect();
            f.render_widget(Line::from(spans).centered(), footer);
        }

        if self.confirm_delete {
            let area = f.area().centered(Constraint::Length(64), Constraint::Length(9));
            let dialog = card("Delete from Photos?", Some(DANGER));
            let body = vec![
                Line::from("Moves this photo to Recently Deleted (kept for 30 days)."),
                Line::from("macOS asks you to confirm once more."),
                Line::from("The OCR text stays in the JSON file.").fg(GOOD),
                Line::from(""),
                Line::from(vec![chip("y".into(), DANGER), " delete    ".fg(MUTED), chip("any other key".into(), TEXT), " cancel".fg(MUTED)]),
            ];
            f.render_widget(Clear, area);
            f.render_widget(Paragraph::new(body).block(dialog), area);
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
    let states = photos::library_state(&shots.iter().map(|s| s.file.as_str()).collect::<Vec<_>>());
    for (shot, state) in shots.iter_mut().zip(states) {
        shot.in_photos = state;
    }
    let mut app = App {
        image_for: None,
        confirm_delete: false,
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
            let (i, last) = (app.current(), app.shots.len() - 1);
            app.status = None;
            if app.confirm_delete {
                app.confirm_delete = false;
                if key.code == KeyCode::Char('y') {
                    terminal.draw(|f| app.draw(f))?; // close the dialog before macOS shows its own
                    app.delete_current();
                }
                continue;
            }
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                KeyCode::Down | KeyCode::Char('j') if i < last => app.select(i + 1),
                KeyCode::Up | KeyCode::Char('k') if i > 0 => app.select(i - 1),
                KeyCode::Home | KeyCode::Char('g') => app.select(0),
                KeyCode::End | KeyCode::Char('G') => app.select(last),
                KeyCode::PageDown | KeyCode::Char(' ') => app.scroll = app.scroll.saturating_add(10),
                KeyCode::PageUp => app.scroll = app.scroll.saturating_sub(10),
                KeyCode::Char('o') => {
                    // macOS `open` shows the full-size image in Preview; a failure is not worth crashing for.
                    let _ = Command::new("open").arg(&app.shots[i].file).spawn();
                }
                KeyCode::Char('d') => match app.shots[i].in_photos {
                    Some(true) => app.confirm_delete = true,
                    Some(false) => app.status = Some(("Already deleted from Photos.".into(), MUTED)),
                    None => app.status = Some(("Only photos inside the Photos library can be deleted here.".into(), MUTED)),
                },
                _ => {}
            }
        }
    })();
    ratatui::restore();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_python_output_and_labels() {
        // Shape written by screenshots_to_json.py, including a Clairic error and a missing text.
        let json = r#"{"ocr": "glm", "screenshots": [
            {"file": "a.png", "detected_by": "filename", "text": "\n  9:41 \n<\n·DUU\n Hello world \nmore"},
            {"file": "b.png", "detected_by": "exif-usercomment", "text": "", "fields": {"error": "HTTP 400"}}
        ], "errors": [{"file": "c.jpg", "error": "bad"}], "photos_skipped": 3}"#;
        let r: Report = serde_json::from_str(json).unwrap();
        assert_eq!(r.ocr, "glm");
        assert_eq!(r.screenshots.len(), 2);
        assert_eq!(label(&r.screenshots[0]), "Hello world"); // clock and icon debris skipped
        assert_eq!(label(&r.screenshots[1]), "(no text)");
        assert!(r.screenshots[1].fields.is_some());
    }
}
