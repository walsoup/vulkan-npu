//! Text and other flat pictures, as constant images. The graph adds them up, each with its own weight.
use crate::story::*;

/// 5x7 letters, one byte per column, lowest bit on top; from ' ' on.
const FONT: [[u8; 5]; 95] = [
    [0, 0, 0, 0, 0], [0, 0, 0x5F, 0, 0], [0, 7, 0, 7, 0], [0x14, 0x7F, 0x14, 0x7F, 0x14], [0x24, 0x2A, 0x7F, 0x2A, 0x12], [0x23, 0x13, 8, 0x64, 0x62], [0x36, 0x49, 0x56, 0x20, 0x50], [0, 0, 7, 0, 0],
    [0, 0x1C, 0x22, 0x41, 0], [0, 0x41, 0x22, 0x1C, 0], [0x2A, 0x1C, 0x7F, 0x1C, 0x2A], [8, 8, 0x3E, 8, 8], [0, 0x80, 0x60, 0, 0], [8, 8, 8, 8, 8], [0, 0x60, 0x60, 0, 0], [0x20, 0x10, 8, 4, 2],
    [0x3E, 0x51, 0x49, 0x45, 0x3E], [0, 0x42, 0x7F, 0x40, 0], [0x72, 0x49, 0x49, 0x49, 0x46], [0x21, 0x41, 0x49, 0x4D, 0x33], [0x18, 0x14, 0x12, 0x7F, 0x10], [0x27, 0x45, 0x45, 0x45, 0x39], [0x3C, 0x4A, 0x49, 0x49, 0x31], [0x41, 0x21, 0x11, 9, 7], [0x36, 0x49, 0x49, 0x49, 0x36], [0x46, 0x49, 0x49, 0x29, 0x1E],
    [0, 0, 0x14, 0, 0], [0, 0x40, 0x34, 0, 0], [0, 8, 0x14, 0x22, 0x41], [0x14, 0x14, 0x14, 0x14, 0x14], [0, 0x41, 0x22, 0x14, 8], [2, 1, 0x59, 9, 6], [0x3E, 0x41, 0x5D, 0x59, 0x4E],
    [0x7C, 0x12, 0x11, 0x12, 0x7C], [0x7F, 0x49, 0x49, 0x49, 0x36], [0x3E, 0x41, 0x41, 0x41, 0x22], [0x7F, 0x41, 0x41, 0x41, 0x3E], [0x7F, 0x49, 0x49, 0x49, 0x41], [0x7F, 9, 9, 9, 1], [0x3E, 0x41, 0x41, 0x51, 0x73], [0x7F, 8, 8, 8, 0x7F], [0, 0x41, 0x7F, 0x41, 0], [0x20, 0x40, 0x41, 0x3F, 1], [0x7F, 8, 0x14, 0x22, 0x41], [0x7F, 0x40, 0x40, 0x40, 0x40], [0x7F, 2, 0x1C, 2, 0x7F], [0x7F, 4, 8, 0x10, 0x7F],
    [0x3E, 0x41, 0x41, 0x41, 0x3E], [0x7F, 9, 9, 9, 6], [0x3E, 0x41, 0x51, 0x21, 0x5E], [0x7F, 9, 0x19, 0x29, 0x46], [0x26, 0x49, 0x49, 0x49, 0x32], [1, 1, 0x7F, 1, 1], [0x3F, 0x40, 0x40, 0x40, 0x3F], [0x1F, 0x20, 0x40, 0x20, 0x1F], [0x3F, 0x40, 0x38, 0x40, 0x3F], [0x63, 0x14, 8, 0x14, 0x63], [3, 4, 0x78, 4, 3], [0x61, 0x59, 0x49, 0x4D, 0x43],
    [0, 0x7F, 0x41, 0x41, 0], [2, 4, 8, 0x10, 0x20], [0, 0x41, 0x41, 0x7F, 0], [4, 2, 1, 2, 4], [0x40, 0x40, 0x40, 0x40, 0x40], [0, 3, 7, 8, 0],
    [0x20, 0x54, 0x54, 0x78, 0x40], [0x7F, 0x28, 0x44, 0x44, 0x38], [0x38, 0x44, 0x44, 0x44, 0x28], [0x38, 0x44, 0x44, 0x28, 0x7F], [0x38, 0x54, 0x54, 0x54, 0x18], [0, 8, 0x7E, 9, 2], [0x18, 0xA4, 0xA4, 0x9C, 0x78], [0x7F, 8, 4, 4, 0x78], [0, 0x44, 0x7D, 0x40, 0], [0x20, 0x40, 0x40, 0x3D, 0], [0x7F, 0x10, 0x28, 0x44, 0], [0, 0x41, 0x7F, 0x40, 0], [0x7C, 4, 0x78, 4, 0x78],
    [0x7C, 8, 4, 4, 0x78], [0x38, 0x44, 0x44, 0x44, 0x38], [0xFC, 0x18, 0x24, 0x24, 0x18], [0x18, 0x24, 0x24, 0x18, 0xFC], [0x7C, 8, 4, 4, 8], [0x48, 0x54, 0x54, 0x54, 0x24], [4, 4, 0x3F, 0x44, 0x24], [0x3C, 0x40, 0x40, 0x20, 0x7C], [0x1C, 0x20, 0x40, 0x20, 0x1C], [0x3C, 0x40, 0x30, 0x40, 0x3C], [0x44, 0x28, 0x10, 0x28, 0x44], [0x4C, 0x90, 0x90, 0x90, 0x7C], [0x44, 0x64, 0x54, 0x4C, 0x44],
    [0, 8, 0x36, 0x41, 0], [0, 0, 0x77, 0, 0], [0, 0x41, 0x36, 8, 0], [2, 1, 2, 4, 2],
];
/// Columns of a letter that are used, and its width with the gap after it.
fn glyph(c: char) -> (&'static [u8], usize) {
    if c == ' ' { return (&[], 4) }
    let g = &FONT[(c as usize).checked_sub(32).filter(|i| *i < 95).unwrap_or_else(|| panic!("no letter {c:?}"))];
    if c.is_ascii_digit() { return (g, 6) }
    let from = g.iter().position(|b| *b != 0).unwrap();
    let to = g.iter().rposition(|b| *b != 0).unwrap() + 1;
    (&g[from..to], to - from + 1)
}
pub fn width(s: &str) -> usize { s.chars().map(|c| glyph(c).1).sum::<usize>().saturating_sub(1) }
/// Fills lines up to `max` pixels.
pub fn wrap(s: &str, max: usize) -> Vec<String> {
    let mut v = vec![String::new()];
    for word in s.split(' ') {
        let l = v.last_mut().unwrap();
        let t = if l.is_empty() { word.to_string() } else { format!("{l} {word}") };
        if width(&t) <= max { *l = t } else { v.push(word.to_string()) }
    }
    v
}

/// A picture on a grid of 320 x 180, scaled up by whole pixels for bigger windows.
#[derive(Clone)]
pub struct Image { w: usize, h: usize, unit: usize, pub px: Vec<f32> }
impl Image {
    pub fn new(w: usize, h: usize, unit: usize) -> Image { Image { w, h, unit, px: vec![0.0; w * h] } }
    fn dot(&mut self, x: isize, y: isize, v: f32) {
        let u = self.unit as isize;
        for y in y * u..(y + 1) * u { for x in x * u..(x + 1) * u { if x >= 0 && y >= 0 && x < self.w as isize && y < self.h as isize { self.px[y as usize * self.w + x as usize] = v } } }
    }
    fn rect(mut self, [x0, y0, x1, y1]: [usize; 4], v: impl Fn(usize, usize) -> f32) -> Image { for y in y0..y1 { for x in x0..x1 { self.dot(x as isize, y as isize, v(x, y)) } } self }
    fn text(mut self, x: usize, y: usize, scale: usize, s: &str) -> Image {
        let mut at = x;
        for c in s.chars() {
            let (g, w) = glyph(c);
            for (i, col) in g.iter().enumerate() { for j in 0..8 { if col >> j & 1 == 1 { for a in 0..scale { for b in 0..scale { self.dot((at + i * scale + a) as isize, (y + j * scale + b) as isize, 1.0) } } } } }
            at += w * scale;
        }
        self
    }
    fn centred(self, y: usize, scale: usize, s: &str) -> Image { let x = (320 - width(s) * scale) / 2; self.text(x, y, scale, s) }
    /// Darkens what is around the ink, so it can be read on anything.
    fn outlined(mut self) -> Image {
        let ink: Vec<usize> = (0..self.px.len()).filter(|i| self.px[*i] == 1.0).collect();
        let u = self.unit as isize;
        for i in ink { for dy in -u..=u { for dx in -u..=u {
            let (x, y) = ((i % self.w) as isize + dx, (i / self.w) as isize + dy);
            if x >= 0 && y >= 0 && x < self.w as isize && y < self.h as isize { let p = &mut self.px[y as usize * self.w + x as usize]; if *p != 1.0 { *p = -0.5 } }
        } } }
        self
    }
}

pub const TEXT_X: usize = 14;
const TEXT_W: usize = 294;
const LINE: usize = 10;
/// Screen rows of the three regions, on the 180-row grid.
pub const TOP_H: usize = 26;
pub const MID_H: usize = 104;
pub const BOT_H: usize = 50;
/// The letters of the choice, and where its two answers are.
const ANSWERS: [(usize, &str); 2] = [(30, "Cut him."), (160, "Add yourself to him.")];
/// How far the typing has to get for a line to be complete, in pixels. (The choice takes a while, so
/// that nobody makes it by accident.)
pub fn typed(s: &str) -> f32 { if s == CHOICE { return 700.0 } let l = wrap(s, TEXT_W); (l.len() - 1) as f32 * TEXT_W as f32 + width(l.last().unwrap()) as f32 }

fn speech(im: Image, who: &str, what: &str) -> Image {
    if what == CHOICE { return ANSWERS.iter().fold(im.text(TEXT_X, 4, 1, who), |im, (x, s)| im.text(*x, 23, 1, s)) }
    let lines = wrap(what, TEXT_W);
    assert!(lines.len() <= 3, "too long: {what}");
    let y = if who.is_empty() { 11 } else { 17 };
    lines.iter().enumerate().fold(im.text(TEXT_X, 4, 1, who), |im, (i, l)| im.text(TEXT_X, y + i * LINE, 1, l))
}

/// Every picture the logic can ask for. Numbers come as (place, digit).
#[derive(Clone, Copy)]
pub enum Art {
    Line(&'static str, &'static str), Order, OrderNamed, Panel, Border, Name, More, Answer(usize), MoveName(usize), MoveMark(usize), Patches(usize), MoveHint(usize), Says(&'static str),
    Hud, Level(usize), Life(usize, usize), LifeMax(usize, usize), BarBack, BarRamp, BarFill, Spark(usize), Goal(usize), FoeName(&'static str), FoeBack, FoeRamp, FoeFill,
    Title, Subtitle, Start, Resume, Region(usize), LevelUp, HitFoe(usize, usize), HitEps(usize, usize), Now(usize), Great(usize), Talk,
}
pub fn draw(a: Art, w: usize, h: usize, unit: usize) -> Image {
    let new = || Image::new(w, h, unit);
    let digit = |x: usize, y: usize, scale: usize, n: usize| new().text(x, y, scale, &n.to_string()).outlined();
    match a {
        Art::Line(who, what) => speech(new(), who, what),
        Art::Order => new().rect([0, 11, 320, BOT_H], |x, y| ((y - 11) / LINE).min(3) as f32 * TEXT_W as f32 + x.saturating_sub(TEXT_X) as f32),
        Art::OrderNamed => new().rect([0, 17, 320, BOT_H], |x, y| ((y - 17) / LINE).min(3) as f32 * TEXT_W as f32 + x.saturating_sub(TEXT_X) as f32),
        Art::Panel => new().rect([5, 1, 315, BOT_H - 3], |_, _| 1.0),
        Art::Border => new().rect([5, 1, 315, BOT_H - 3], |x, y| if x == 5 || x == 314 || y == 1 || y == BOT_H - 4 { 1.0 } else { 0.0 }),
        Art::Name => new().rect([0, 3, 320, 13], |_, _| 1.0),
        Art::More => new().rect([302, 38, 309, 42], |x, y| if x.abs_diff(305) + (y - 38) < 4 { 1.0 } else { 0.0 }),
        Art::Answer(i) => new().text(ANSWERS[i].0 - 9, 23, 1, ">"),
        Art::MoveName(i) => new().text(26 + i * 74, 8, 1, MOVES[i].0),
        Art::MoveMark(i) => new().text(17 + i * 74, 8, 1, ">"),
        Art::Patches(n) => new().text(26 + 3 * 74 + 34, 8, 1, &format!("x{n}")),
        Art::MoveHint(i) => new().text(TEXT_X, 27, 1, MOVES[i].1),
        Art::Says(s) => new().text(TEXT_X, 18, 1, s),

        Art::Hud => new().text(6, 4, 1, "EPS").text(29, 4, 1, "LV").text(90, 4, 1, "/").text(6, 15, 1, "SPARK").outlined(),
        Art::Level(n) => digit(42, 4, 1, n),
        Art::Life(d, n) => digit([76, 82][d], 4, 1, n),
        Art::LifeMax(d, n) => digit([97, 103][d], 4, 1, n),
        Art::BarBack => new().rect([113, 4, 177, 11], |_, _| 1.0),
        Art::BarRamp => new().rect([114, 5, 176, 10], |x, _| (x - 113) as f32 / 62.0),
        Art::BarFill => new().rect([114, 5, 176, 10], |_, _| 1.0),
        Art::Spark(i) => new().rect([38 + i * 7, 16, 43 + i * 7, 21], |x, y| if x.abs_diff(40 + i * 7) + y.abs_diff(18) < 3 { 1.0 } else { 0.0 }),
        Art::Goal(i) => { let s = GOALS[i].2; new().text(314 - width(s), 15, 1, s).outlined() }
        Art::FoeName(s) => new().text(314 - width(s), 4, 1, s).outlined(),
        Art::FoeBack => new().rect([213, 14, 315, 21], |_, _| 1.0),
        Art::FoeRamp => new().rect([214, 15, 314, 20], |x, _| (x - 213) as f32 / 100.0),
        Art::FoeFill => new().rect([214, 15, 314, 20], |_, _| 1.0),

        Art::Title => new().centred(8, 6, "EPSILON").outlined(),
        Art::Subtitle => new().centred(58, 1, "a story about a very small weight").outlined(),
        Art::Start => new().centred(84, 1, "SPACE to begin").outlined(),
        Art::Resume => new().centred(78, 1, "SPACE to go on").centred(90, 1, "N for a new story").outlined(),
        Art::Region(i) => new().centred(16, 3, REGIONS[i].1).centred(44, 1, REGIONS[i].2).outlined(),
        Art::LevelUp => new().centred(20, 2, "LEVEL UP!").centred(40, 1, "life and strikes grow").outlined(),
        Art::HitFoe(d, n) => digit([196, 208][d], 18, 2, n),
        Art::HitEps(d, n) => digit([100, 112][d], 30, 2, n),
        Art::Now(i) => new().text([140, 176][i], 8, 4, "!").outlined(),
        Art::Great(i) => { let s = ["GREAT!", "BLOCKED!"][i]; new().text([224, 82][i], [22, 50][i], 1, s).outlined() }
        Art::Talk => new().centred(92, 1, "SPACE").outlined(),
    }
}
/// Heights of the three regions on the finished size.
pub fn split(h: usize) -> [usize; 3] { let u = h / 180; [TOP_H * u, MID_H * u, h - (TOP_H + MID_H) * u] }
